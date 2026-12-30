#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

#include "goat_ext.cuh"
#include "moe_experts.cuh"

namespace moe = gufo::models::qwen4exp::rocm;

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
    };
}

bool goat_experts_supported(uint32_t type, uint32_t hidden, uint32_t intermediate)
{
    return moe::ExpertsSupported(type, hidden, intermediate);
}

void goat_experts(
    const std::vector<at::Tensor>& slabs, const std::vector<at::Tensor>& signs, uint32_t gate_type, uint32_t down_type,
    at::Tensor x, at::Tensor experts, at::Tensor weights, at::Tensor shared, at::Tensor shared_gate, at::Tensor out,
    const std::vector<at::Tensor>& scratch)
{
    py::gil_scoped_release release;
    TORCH_CHECK(slabs.size() == 3 && signs.size() == 5 && scratch.size() == 11, "goat_experts: wrong number of tensors");
    const int64_t n = x.size(0), hidden = x.size(1), used = experts.size(1), ff = signs[1].numel();
    const auto check = [&](const at::Tensor& t, at::ScalarType type, int64_t numel, const char* name) {
        TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == type && t.numel() == numel, "goat_experts: bad ", name);
    };
    check(x, at::kFloat, n * hidden, "x");
    check(experts, at::kInt, n * used, "experts");
    check(weights, at::kFloat, n * used, "weights");
    check(shared, at::kFloat, n * hidden, "shared");
    check(shared_gate, at::kFloat, n, "shared_gate");
    check(out, at::kFloat, n * hidden, "out");
    TORCH_CHECK(scratch[4].size(0) >= n && scratch[0].size(0) >= n * used, "goat_experts: scratch is too small");

    for (const auto& t : slabs)     // pinned host memory has the same address on the device
        TORCH_CHECK((t.is_cuda() || t.is_pinned()) && t.is_contiguous(), "goat_experts: bad slabs");

    const c10::cuda::CUDAGuard guard(x.device());
    moe::I4rExpertArgs a{};
    a.gate = slabs[0].data_ptr<uint8_t>();
    a.up = slabs[1].data_ptr<uint8_t>();
    a.down = slabs[2].data_ptr<uint8_t>();
    a.n_experts = slabs[0].size(0);
    const auto half = [](const at::Tensor& t) { return reinterpret_cast<__half*>(t.data_ptr<c10::Half>()); };
    a.su_experts = half(signs[0]);
    a.sv_gate = half(signs[1]);
    a.sv_up = half(signs[2]);
    a.su_down = half(signs[3]);
    a.sv_down = half(signs[4]);
    a.x = x.data_ptr<float>();
    a.ids = experts.data_ptr<int32_t>();
    a.weights = weights.data_ptr<float>();
    a.shared_out = shared.data_ptr<float>();
    a.shared_gate = shared_gate.data_ptr<float>();
    a.shared_gate_stride = 1;
    a.gate_part = scratch[0].data_ptr<float>();
    a.up_part = scratch[1].data_ptr<float>();
    a.down_part = scratch[2].data_ptr<float>();
    a.up_counters = reinterpret_cast<unsigned*>(scratch[3].data_ptr<int32_t>());
    a.down_counters = reinterpret_cast<unsigned*>(scratch[4].data_ptr<int32_t>());
    a.out = out.data_ptr<float>();
    a.hidden = hidden;
    a.ff = ff;
    a.used = used;
    a.n_tokens = n;
    a.group_offsets = scratch[5].data_ptr<int32_t>();
    a.group_cursor = scratch[6].data_ptr<int32_t>();
    a.group_slots = scratch[7].data_ptr<int32_t>();
    a.group_items = reinterpret_cast<int2*>(scratch[8].data_ptr<int32_t>());
    a.group_n_items = scratch[9].data_ptr<int32_t>();
    a.xr = half(scratch[10]);
    a.gate_type = gate_type;
    a.down_type = down_type;
    const auto stream = c10::cuda::getCurrentCUDAStream(x.device().index()).stream();
    TORCH_CHECK(moe::I4rGateUp(a, stream) && moe::I4rDown(a, stream), "goat_experts: a kernel launch failed");
}
