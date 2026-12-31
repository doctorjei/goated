// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "goat_ext.cuh"
#include "moe_experts.cuh"
#include "../routing.cuh"
#include <ATen/ops/empty.h>

namespace moe = goat;

static constexpr int64_t MOE_TOKENS = 8, SCRATCH_TENSORS = 15;

std::vector<at::Tensor> goat_experts_scratch(
    int device, int64_t tokens, int64_t hidden, int64_t intermediate, int64_t num_experts, int64_t experts_per_token)
{
    const int64_t slots = tokens * experts_per_token;
    const auto make = [&](std::initializer_list<int64_t> size, at::ScalarType type) {
        return at::zeros(size, at::TensorOptions().dtype(type).device(at::Device(at::kCUDA, device)));
    };
    return {
        make({slots, intermediate}, at::kFloat),
        make({slots, intermediate}, at::kFloat),
        make({slots, hidden}, at::kFloat),
        make({slots, (intermediate + 127) / 128}, at::kInt),
        make({tokens, (hidden + 127) / 128}, at::kInt),
        make({num_experts + 1}, at::kInt),
        make({num_experts}, at::kInt),
        make({slots}, at::kInt),
        make({moe::I4rPromptItems(slots, num_experts), 2}, at::kInt),
        make({1}, at::kInt),
        make({tokens, hidden}, at::kHalf),
        // goat_moe: router logits and the shared expert's gate, experts, weights, shared expert
        make({MOE_TOKENS, num_experts + 1}, at::kFloat),
        make({MOE_TOKENS, experts_per_token}, at::kInt),
        make({MOE_TOKENS, experts_per_token}, at::kFloat),
        make({MOE_TOKENS, hidden}, at::kHalf),
    };
}

bool goat_experts_supported(uint32_t type, uint32_t hidden, uint32_t intermediate)
{
    return moe::ExpertsSupported(type, hidden, intermediate);
}

static __half* half_ptr(const at::Tensor& t) { return reinterpret_cast<__half*>(t.data_ptr<c10::Half>()); }

// What a launch needs besides its inputs and its output
static moe::I4rExpertArgs expert_args(
    const std::vector<at::Tensor>& slabs, const std::vector<at::Tensor>& signs, uint32_t gate_type, uint32_t down_type,
    int64_t tokens, int64_t hidden, int64_t used, const std::vector<at::Tensor>& scratch)
{
    TORCH_CHECK((slabs.size() == 3 || slabs.size() == 1) && signs.size() == 5 && scratch.size() > 10, "goat experts: wrong number of tensors");
    TORCH_CHECK(scratch[0].size(0) >= tokens * used, "goat experts: scratch is too small");
    TORCH_CHECK(signs[0].numel() == hidden, "goat experts: bad width");
    moe::I4rExpertArgs a{};
    for (const auto& t : slabs)     // pinned host memory has the same address on the device
        TORCH_CHECK((t.is_cuda() || t.is_pinned()) && t.is_contiguous(), "goat experts: bad slabs");
    if (slabs.size() == 3)
    {
        a.gate = slabs[0].data_ptr<uint8_t>();
        a.up = slabs[1].data_ptr<uint8_t>();
        a.down = slabs[2].data_ptr<uint8_t>();
        a.n_experts = slabs[0].size(0);
    }
    else
    {
        // The address of every expert's slabs, from GoatExpertStore::tables
        TORCH_CHECK(slabs[0].is_cuda() && slabs[0].dtype() == at::kLong && slabs[0].dim() == 2 && slabs[0].size(0) == 3, "goat experts: bad table");
        const auto table = reinterpret_cast<const uint8_t* const*>(slabs[0].data_ptr<int64_t>());
        a.n_experts = slabs[0].size(1);
        a.gate_table = table;
        a.up_table = table + a.n_experts;
        a.down_table = table + 2 * a.n_experts;
    }
    a.su_experts = half_ptr(signs[0]);
    a.sv_gate = half_ptr(signs[1]);
    a.sv_up = half_ptr(signs[2]);
    a.su_down = half_ptr(signs[3]);
    a.sv_down = half_ptr(signs[4]);
    a.gate_part = scratch[0].data_ptr<float>();
    a.up_part = scratch[1].data_ptr<float>();
    a.down_part = scratch[2].data_ptr<float>();
    a.up_counters = reinterpret_cast<unsigned*>(scratch[3].data_ptr<int32_t>());
    a.down_counters = reinterpret_cast<unsigned*>(scratch[4].data_ptr<int32_t>());
    a.hidden = hidden;
    a.ff = signs[1].numel();
    a.used = used;
    a.n_tokens = tokens;
    a.group_offsets = scratch[5].data_ptr<int32_t>();
    a.group_cursor = scratch[6].data_ptr<int32_t>();
    a.group_slots = scratch[7].data_ptr<int32_t>();
    a.group_items = reinterpret_cast<int2*>(scratch[8].data_ptr<int32_t>());
    a.group_n_items = scratch[9].data_ptr<int32_t>();
    a.xr = half_ptr(scratch[10]);
    a.gate_type = gate_type;
    a.down_type = down_type;
    return a;
}

static void check(const at::Tensor& t, at::ScalarType type, int64_t numel, const char* name)
{
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == type && t.numel() == numel, "goat experts: bad ", name);
}

static void launch(const moe::I4rExpertArgs& a, cudaStream_t stream)
{
    TORCH_CHECK(moe::I4rGateUp(a, stream) && moe::I4rDown(a, stream), "goat experts: a kernel launch failed");
}

void goat_experts(
    const std::vector<at::Tensor>& slabs, const std::vector<at::Tensor>& signs, uint32_t gate_type, uint32_t down_type,
    at::Tensor x, at::Tensor experts, at::Tensor weights, at::Tensor shared, at::Tensor shared_gate, at::Tensor out,
    const std::vector<at::Tensor>& scratch)
{
    py::gil_scoped_release release;
    const int64_t n = x.size(0), hidden = x.size(1), used = experts.size(1);
    check(x, at::kFloat, n * hidden, "x");
    check(experts, at::kInt, n * used, "experts");
    check(weights, at::kFloat, n * used, "weights");
    check(shared, at::kFloat, n * hidden, "shared");
    check(shared_gate, at::kFloat, n, "shared_gate");
    check(out, at::kFloat, n * hidden, "out");

    const c10::cuda::CUDAGuard guard(x.device());
    auto a = expert_args(slabs, signs, gate_type, down_type, n, hidden, used, scratch);
    a.x = x.data_ptr<float>();
    a.ids = experts.data_ptr<int32_t>();
    a.weights = weights.data_ptr<float>();
    a.shared_out = shared.data_ptr<float>();
    a.shared_gate = shared_gate.data_ptr<float>();
    a.shared_gate_stride = 1;
    a.out = out.data_ptr<float>();
    launch(a, c10::cuda::getCurrentCUDAStream(x.device().index()).stream());
}

bool goat_moe_fits(int64_t tokens, int64_t hidden, int64_t num_experts, int64_t experts_per_token)
{
    return tokens <= MOE_TOKENS && routing_std_fused_fits(tokens, hidden, num_experts, experts_per_token);
}

void goat_moe(
    const std::vector<at::Tensor>& slabs, const std::vector<at::Tensor>& signs, uint32_t gate_type, uint32_t down_type,
    std::shared_ptr<BC_GatedMLP> shared_expert, const at::Tensor& gates, const at::Tensor& x, at::Tensor out,
    const std::vector<at::Tensor>& scratch, bool front, std::shared_ptr<GoatExpertStore> store, int64_t layer)
{
    py::gil_scoped_release release;
    const int64_t n = x.size(0), hidden = x.size(1), experts = gates.size(0) - 1;
    TORCH_CHECK((int64_t) scratch.size() == SCRATCH_TENSORS && n <= MOE_TOKENS, "goat_moe: too many tokens or bad scratch");
    const int64_t used = scratch[12].size(1);
    check(x, at::kHalf, n * hidden, "x");
    check(gates, at::kHalf, (experts + 1) * hidden, "gates");
    check(out, at::kFloat, n * hidden, "out");

    const c10::cuda::CUDAGuard guard(x.device());
    at::Tensor logits = scratch[11].narrow(0, 0, n), ids = scratch[12].narrow(0, 0, n), weights = scratch[13].narrow(0, 0, n);
    at::Tensor shared = scratch[14].narrow(0, 0, n).unsqueeze(0);
#if defined(USE_ROCM)
    const BC_LinearEXL3 *g = shared_expert->gate.get(), *u = shared_expert->up.get(), *d = shared_expert->down.get();
    front = front && g && u && d && !g->bias && !u->bias && !d->bias && g->mul1 && u->mul1 && d->mul1
        && shared_expert->act_silu && shared_expert->act_limit == 0.0f
        && moe_front(x, {g->trellis, u->trellis, d->trellis}, {g->suh, u->suh, d->suh}, {g->svh, u->svh, d->svh}, gates, logits,
                     ids, weights, (int) experts, shared);
#else
    front = false;
#endif
    if (!front) {
        routing_std_fused(x, gates, logits, ids, weights, (int) experts);
        if (store) store->routes(layer, ids, logits);
        shared_expert->run_bszN(x.unsqueeze(0), shared, false);
    }
    else if (store) store->routes(layer, ids, logits);
    auto a = expert_args(store ? std::vector<at::Tensor>{store->tables(layer)} : slabs, signs, gate_type, down_type, n, hidden, used, scratch);
    a.x_half = half_ptr(x);
    a.x_half_stride = hidden;
    a.ids = ids.data_ptr<int32_t>();
    a.weights = weights.data_ptr<float>();
    a.shared_half = half_ptr(shared);
    a.shared_gate = logits.data_ptr<float>() + experts;
    a.shared_gate_stride = experts + 1;
    a.out = out.data_ptr<float>();
    launch(a, c10::cuda::getCurrentCUDAStream(x.device().index()).stream());
}

bool goat_moe_prompt_fits(int device, int64_t tokens, int64_t hidden, int64_t num_experts, int64_t experts_per_token)
{
#if defined(USE_ROCM)
    return moe::I4rRotatedSlots(tokens, experts_per_token, hidden) && routing_prompt_fits(device, hidden, num_experts, experts_per_token);
#else
    return false;
#endif
}

void goat_moe_prompt(
    const std::vector<at::Tensor>& slabs, const std::vector<at::Tensor>& signs, uint32_t gate_type, uint32_t down_type,
    int64_t experts_per_token, const at::Tensor& gates, const at::Tensor& x, const at::Tensor& shared, at::Tensor out,
    std::shared_ptr<GoatExpertStore> store, int64_t layer)
{
#if defined(USE_ROCM)
    py::gil_scoped_release release;
    const int64_t n = x.size(0), hidden = x.size(1), used = experts_per_token, slots = n * used;
    TORCH_CHECK((store || slabs.size() == 3) && signs.size() == 5, "goat_moe_prompt: wrong number of tensors");
    const int64_t experts = store ? store->experts() : slabs[0].size(0), intermediate = signs[1].numel();
    TORCH_CHECK(goat_moe_prompt_fits(x.device().index(), n, hidden, experts, used), "goat_moe_prompt: unsupported shape");
    check(x, at::kHalf, n * hidden, "x");
    check(gates, at::kHalf, (experts + 1) * hidden, "gates");
    check(shared, at::kHalf, n * hidden, "shared");
    check(out, at::kHalf, n * hidden, "out");

    const c10::cuda::CUDAGuard guard(x.device());
    const auto make = [&](std::initializer_list<int64_t> size, at::ScalarType type) {
        return at::empty(size, at::TensorOptions().dtype(type).device(x.device()));
    };
    const at::Tensor ids = make({n, used}, at::kInt), weights = make({n, used}, at::kFloat), shared_gate = make({n}, at::kFloat);
    routing_prompt(x, gates, ids, weights, shared_gate);
    if (store) store->routes(layer, ids, c10::nullopt);
    // Prompt passes use neither the counters nor the up part; the slots' outputs are half
    const at::Tensor none = make({0}, at::kInt), zero = make({0}, at::kFloat);
    const std::vector<at::Tensor> scratch = {
        make({slots, intermediate}, at::kFloat), zero, make({(slots * hidden + 1) / 2}, at::kFloat), none, none,
        make({experts + 1}, at::kInt), make({experts}, at::kInt), make({slots}, at::kInt),
        make({moe::I4rPromptItems(slots, experts), 2}, at::kInt), make({1}, at::kInt), make({n, hidden}, at::kHalf),
    };
    auto a = expert_args(store ? std::vector<at::Tensor>{store->tables(layer)} : slabs, signs, gate_type, down_type, n, hidden, used, scratch);
    a.x_half = half_ptr(x);
    a.x_half_stride = hidden;
    a.ids = ids.data_ptr<int32_t>();
    a.weights = weights.data_ptr<float>();
    a.shared_half = half_ptr(shared);
    a.shared_gate = shared_gate.data_ptr<float>();
    a.shared_gate_stride = 1;
    a.out_half = half_ptr(out);
    launch(a, c10::cuda::getCurrentCUDAStream(x.device().index()).stream());
#else
    TORCH_CHECK(false, "goat_moe_prompt: not in this build");
#endif
}
