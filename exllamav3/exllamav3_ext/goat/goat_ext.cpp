// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>

#include "goat_ext.cuh"
#include "moe_experts.hpp"
#include "../gpu_guard.h"
#include "../routing.cuh"
#if defined(USE_ROCM)
    #include "../rocm/moe_front.cuh"
#endif
#include <ATen/ops/empty.h>

namespace moe = goat;

bool goat_experts_supported(uint32_t type, uint32_t hidden, uint32_t intermediate, uint32_t experts_per_token)
{
    return moe::ExpertsSupported(type, hidden, intermediate, experts_per_token);
}

static rtc_half* half_ptr(const at::Tensor& t) { return reinterpret_cast<rtc_half*>(t.data_ptr<c10::Half>()); }

static void check(const at::Tensor& t, at::ScalarType type, int64_t numel, const char* name)
{
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == type && t.numel() == numel, "goat experts: bad ", name);
}

static at::Tensor make(const at::Tensor& like, std::initializer_list<int64_t> size, at::ScalarType type)
{
    return at::empty(size, at::TensorOptions().dtype(type).device(like.device()));
}

static void run_experts(
    std::vector<at::Tensor> slabs, const std::vector<at::Tensor>& signs, uint32_t gate_type, uint32_t down_type,
    const at::Tensor& x, const at::Tensor& ids, const at::Tensor& weights, const at::Tensor& shared, const float* shared_gate,
    int64_t shared_gate_stride, const at::Tensor& out, const std::shared_ptr<GoatExpertStore>& store, int64_t layer)
{
    if (store) slabs = {store->tables(layer)};
    TORCH_CHECK((slabs.size() == 3 || slabs.size() == 1) && signs.size() == 5, "goat experts: wrong number of tensors");
    const int64_t n = x.size(0), hidden = x.size(1), used = ids.size(1), slots = n * used, ff = signs[1].numel();
    TORCH_CHECK(signs[0].numel() == hidden, "goat experts: bad width");
    check(x, at::kHalf, n * hidden, "x");
    check(ids, at::kInt, slots, "experts");
    check(weights, at::kFloat, slots, "weights");
    check(shared, at::kHalf, n * hidden, "shared");
    check(out, out.dtype() == at::kHalf ? at::kHalf : at::kFloat, n * hidden, "out");
    for (const auto& t : slabs) TORCH_CHECK(t.is_cuda() && t.is_contiguous(), "goat experts: bad slabs");

    moe::I4rExpertArgs a{};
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
        TORCH_CHECK(slabs[0].dtype() == at::kLong && slabs[0].dim() == 2 && slabs[0].size(0) == 3, "goat experts: bad table");
        const auto table = reinterpret_cast<const uint8_t* const*>(slabs[0].data_ptr<int64_t>());
        a.n_experts = slabs[0].size(1);
        a.gate_table = table;
        a.up_table = table + a.n_experts;
        a.down_table = table + 2 * a.n_experts;
    }
    a.gate_type = gate_type;
    a.down_type = down_type;
    a.hidden = hidden;
    a.ff = ff;
    a.used = used;
    a.n_tokens = n;
    a.su_experts = half_ptr(signs[0]);
    a.sv_gate = half_ptr(signs[1]);
    a.sv_up = half_ptr(signs[2]);
    a.su_down = half_ptr(signs[3]);
    a.sv_down = half_ptr(signs[4]);
    a.x_half = half_ptr(x);
    a.ids = ids.data_ptr<int32_t>();
    a.weights = weights.data_ptr<float>();
    a.shared_half = half_ptr(shared);
    a.shared_gate = shared_gate;
    a.shared_gate_stride = shared_gate_stride;
    if (out.dtype() == at::kHalf) a.out_half = half_ptr(out);
    else a.out = out.data_ptr<float>();

    const at::Tensor gate_part = make(x, {slots, ff}, at::kFloat);
    a.gate_part = gate_part.data_ptr<float>();
    at::Tensor down_part, xr, groups;
    if (moe::I4rPromptBatch(n))
    {
        const int64_t items = moe::I4rPromptItems(slots, a.n_experts);
        down_part = make(x, {slots, hidden}, at::kHalf);
        xr = make(x, {n, hidden}, at::kHalf);
        groups = make(x, {2 * items + 2 * (int64_t) a.n_experts + slots + 2}, at::kInt);
        a.down_part = half_ptr(down_part);
        a.xr = half_ptr(xr);
        int32_t* p = groups.data_ptr<int32_t>();
        a.group_items = reinterpret_cast<int2*>(p);
        a.group_offsets = p += 2 * items;
        a.group_cursor = p += a.n_experts + 1;
        a.group_slots = p += a.n_experts;
        a.group_n_items = p + slots;
    }
    const int device = x.device().index();
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream(device).stream();
    moe::I4rGateUp(a, device, stream);
    moe::I4rDown(a, device, stream);
}

void goat_experts(
    const std::vector<at::Tensor>& slabs, const std::vector<at::Tensor>& signs, uint32_t gate_type, uint32_t down_type,
    const at::Tensor& x, const at::Tensor& experts, const at::Tensor& weights, const at::Tensor& shared, const at::Tensor& shared_gate,
    at::Tensor out, std::shared_ptr<GoatExpertStore> store, int64_t layer)
{
    py::gil_scoped_release release;
    check(shared_gate, at::kFloat, x.size(0), "shared_gate");
    const Exl3DeviceGuard guard(x.device());
    if (store) store->routes(layer, experts, c10::nullopt);
    run_experts(slabs, signs, gate_type, down_type, x, experts, weights, shared, shared_gate.data_ptr<float>(), 1, out, store, layer);
}

bool goat_moe_fits(int64_t tokens, int64_t hidden, int64_t num_experts, int64_t experts_per_token)
{
    return routing_std_fused_fits(tokens, hidden, num_experts, experts_per_token);
}

void goat_moe(
    const std::vector<at::Tensor>& slabs, const std::vector<at::Tensor>& signs, uint32_t gate_type, uint32_t down_type,
    std::shared_ptr<BC_GatedMLP> shared_expert, int64_t experts_per_token, const at::Tensor& gates, const at::Tensor& x, at::Tensor out,
    std::shared_ptr<GoatExpertStore> store, int64_t layer)
{
    py::gil_scoped_release release;
    const int64_t n = x.size(0), hidden = x.size(1), experts = gates.size(0) - 1;
    check(gates, at::kHalf, (experts + 1) * hidden, "gates");

    const Exl3DeviceGuard guard(x.device());
    at::Tensor logits = make(x, {n, experts + 1}, at::kFloat), ids = make(x, {n, experts_per_token}, at::kInt);
    at::Tensor weights = make(x, {n, experts_per_token}, at::kFloat), shared = make(x, {1, n, hidden}, at::kHalf);
    bool front = false;
#if defined(USE_ROCM)
    const BC_LinearEXL3 *g = shared_expert->gate.get(), *u = shared_expert->up.get(), *d = shared_expert->down.get();
    front = g && u && d && !g->bias && !u->bias && !d->bias && g->mul1 && u->mul1 && d->mul1
        && shared_expert->act_silu && shared_expert->act_limit == 0.0f
        && moe_front(x, {g->trellis, u->trellis, d->trellis}, {g->suh, u->suh, d->suh}, {g->svh, u->svh, d->svh}, gates, logits,
                     ids, weights, (int) experts, shared);
#endif
    if (!front) routing_std_fused(x, gates, logits, ids, weights, (int) experts);
    if (store) store->routes(layer, ids, logits);
    if (!front) shared_expert->run_bszN(x.unsqueeze(0), shared, false);
    run_experts(slabs, signs, gate_type, down_type, x, ids, weights, shared, logits.data_ptr<float>() + experts, experts + 1, out, store, layer);
}

bool goat_moe_prompt_fits(int device, int64_t tokens, int64_t hidden, int64_t num_experts, int64_t experts_per_token)
{
#if defined(USE_ROCM)
    return moe::I4rPromptBatch(tokens) && routing_prompt_fits(device, hidden, num_experts, experts_per_token);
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
    const int64_t n = x.size(0), hidden = x.size(1), experts = gates.size(0) - 1;
    TORCH_CHECK(goat_moe_prompt_fits(x.device().index(), n, hidden, experts, experts_per_token), "goat_moe_prompt: unsupported shape");
    check(gates, at::kHalf, (experts + 1) * hidden, "gates");

    const Exl3DeviceGuard guard(x.device());
    const at::Tensor ids = make(x, {n, experts_per_token}, at::kInt), weights = make(x, {n, experts_per_token}, at::kFloat);
    const at::Tensor shared_gate = make(x, {n}, at::kFloat);
    routing_prompt(x, gates, ids, weights, shared_gate);
    if (store) store->routes(layer, ids, c10::nullopt);
    run_experts(slabs, signs, gate_type, down_type, x, ids, weights, shared, shared_gate.data_ptr<float>(), 1, out, store, layer);
#else
    TORCH_CHECK(false, "goat_moe_prompt: not in this build");
#endif
}
