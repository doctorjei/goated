// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#include <cuda_fp16.h>
#include "exl3_group_kernel_rdna.cuh"
#include <cstdlib>
#include <mutex>
#include <utility>
#include <vector>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>

namespace exl3_group
{

template <int K, int T, bool GATED, bool CONVOLVED>
__global__ __launch_bounds__(MAX_THREADS) void group_kernel(Plan g)
{
    extern __shared__ __align__(16) unsigned char shared[];
    run<K, T, GATED, CONVOLVED>(g, blockIdx.x, shared);
}

template <int K, int T, bool GATED, bool CONVOLVED>
static void launch(const Plan& g, int rows, const Shape& s, cudaStream_t stream)
{
    if constexpr (T > 1)
        if (rows < T) return launch<K, T - 1, GATED, CONVOLVED>(g, rows, s, stream);
    const size_t shared = shared_bytes<K>(rows, s.per, s.waves, CONVOLVED);
    group_kernel<K, T, GATED, CONVOLVED><<<s.blocks, s.waves * WAVE, shared, stream>>>(g);
}

template <int K>
static void launch_format(const Plan& g, int rows, const Shape& s, bool gated, bool conv, cudaStream_t stream)
{
    if (conv) launch<K, MAX_ROWS, false, true>(g, rows, s, stream);
    else if (gated) launch<K, MAX_ROWS, true, false>(g, rows, s, stream);
    else launch<K, MAX_ROWS, false, false>(g, rows, s, stream);
}

Scratch scratch(int device, cudaStream_t stream)
{
    static std::mutex mu;
    static std::vector<std::pair<std::pair<int, cudaStream_t>, Scratch>> all;
    std::lock_guard<std::mutex> lock(mu);
    for (const auto& s : all)
        if (s.first.first == device && s.first.second == stream) return s.second;
    Scratch s = {};
    cuda_check(cudaMalloc(&s.partials, PARTIALS * sizeof(float)));
    cuda_check(cudaMalloc(&s.counters, COUNTERS * sizeof(unsigned)));
    cuda_check(cudaMemset(s.counters, 0, COUNTERS * sizeof(unsigned)));
    all.push_back({{device, stream}, s});
    return s;
}

}  // namespace exl3_group

// EXL3_GROUP=0 or exl3_group_enable(false): no launch fits, the projections run one by one
static bool enabled = [] { const char* e = std::getenv("EXL3_GROUP"); return !e || std::strcmp(e, "0"); }();

bool exl3_group_enable(bool on)
{
    return std::exchange(enabled, on);
}

bool exl3_group_fits(int device, int rows, int cols, const Exl3GroupMatrix* m, int count, int K, int cb)
{
    using namespace exl3_group;
    if (!enabled || strncmp(at::cuda::getDeviceProperties(device)->gcnArchName, "gfx11", 5)) return false;
    if (rows < 1 || rows > MAX_ROWS || cb != 2 || (K != 4 && K != 5) || count < 1 || count > EXL3_GROUP_MAX_MATRICES || cols <= 0 || cols % SEG) return false;
    for (int i = 0; i < count; ++i)
        if (!m[i].trellis || !m[i].suh || !m[i].svh || m[i].size_n <= 0 || m[i].size_n % SEG || m[i].size_n > 32768) return false;
    const Shape s = shape_of(m, count, cols);
    if (s.partials > PARTIALS || s.counters > COUNTERS) return false;
    return (K == 4 ? shared_bytes<4>(rows, s.per, s.waves, true) : shared_bytes<5>(rows, s.per, s.waves, true)) <= MAX_LDS;
}

bool exl3_group_launch(const void* x, const float* gate, int rows, int cols, const Exl3GroupMatrix* m, int count, int K, int cb, const Exl3GroupConv* conv, int device, cudaStream_t stream)
{
    using namespace exl3_group;
    if (!exl3_group_fits(device, rows, cols, m, count, K, cb) || (gate && conv)) return false;
    Plan g = make_plan(x, gate, cols, m, count, K, conv, scratch(device, stream));
    WeightsRange weights[EXL3_GROUP_MAX_MATRICES];
    for (int i = 0; i < count; ++i) weights[i] = weights_of(m[i], cols, K);
    g.mark = weights_ahead_read(device, weights, count);
    const Shape s = shape_of(m, count, cols);
    if (K == 4) launch_format<4>(g, rows, s, gate, conv, stream);
    else launch_format<5>(g, rows, s, gate, conv, stream);
    cuda_check(cudaPeekAtLastError());
    return true;
}

bool exl3_group_gemm
(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& gate,
    const std::vector<at::Tensor>& trellis,
    const std::vector<at::Tensor>& suh,
    const std::vector<at::Tensor>& svh,
    std::vector<at::Tensor> out,
    const std::vector<int64_t>& conv_channel,
    const c10::optional<at::Tensor>& conv_state,
    const c10::optional<at::Tensor>& conv_slot,
    const c10::optional<at::Tensor>& conv_weight,
    const c10::optional<at::Tensor>& conv_bias,
    const c10::optional<at::Tensor>& conv_out,
    bool conv_history,
    int chunk
)
{
    const size_t count = trellis.size(), parted = chunk ? 1 : 0;
    TORCH_CHECK(count >= 1 && count <= EXL3_GROUP_MAX_MATRICES && suh.size() == count && svh.size() == count && out.size() == count + parted, "exl3_group_gemm: bad lists");
    TORCH_CHECK(chunk >= 0 && chunk % 128 == 0, "exl3_group_gemm: bad chunk");
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim() == 2 && x.dtype() == (gate ? at::kFloat : at::kHalf), "exl3_group_gemm: bad input");
    TORCH_CHECK(!gate || (gate->sizes() == x.sizes() && gate->is_contiguous() && gate->dtype() == at::kFloat), "exl3_group_gemm: bad gate");
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    Exl3GroupMatrix m[EXL3_GROUP_MAX_MATRICES];
    const int K = (int) trellis[0].size(2) / 16;
    for (size_t i = 0; i < count; ++i)
    {
        TORCH_CHECK(trellis[i].is_contiguous() && trellis[i].dim() == 3 && trellis[i].size(2) == 16 * K && trellis[i].size(0) * 16 == x.size(1), "exl3_group_gemm: bad matrix");
        TORCH_CHECK(suh[i].dtype() == at::kHalf && svh[i].dtype() == at::kHalf && suh[i].numel() == x.size(1) && svh[i].numel() == trellis[i].size(1) * 16, "exl3_group_gemm: bad signs");
        const at::Tensor& y = out[i ? i + parted : 0];
        TORCH_CHECK(y.dim() == 2 && y.size(0) == x.size(0) && y.size(1) * (i || !chunk ? 1 : 2) == svh[i].numel() && (y.dtype() == at::kFloat || y.dtype() == at::kHalf), "exl3_group_gemm: bad output");
        if (!i && chunk)
        {
            TORCH_CHECK(out[1].sizes() == y.sizes() && out[1].strides() == y.strides() && out[1].dtype() == y.dtype() && y.size(1) % chunk == 0, "exl3_group_gemm: outputs of unequal form");
            m[i].out2 = out[1].data_ptr();
            m[i].chunk = chunk;
        }
        m[i].trellis = trellis[i].data_ptr();
        m[i].suh = (const half*) suh[i].data_ptr();
        m[i].svh = (const half*) svh[i].data_ptr();
        m[i].out = y.data_ptr();
        m[i].size_n = (int) svh[i].numel();
        m[i].out_stride = (int) y.stride(0);
        m[i].out_float = y.dtype() == at::kFloat;
        if (i < conv_channel.size()) m[i].conv = (int) conv_channel[i];
    }
    Exl3GroupConv c = {};
    if (conv_state)
    {
        c.state = conv_state->data_ptr();
        c.slot = (const int*) conv_slot->data_ptr();
        c.weight = conv_weight->data_ptr();
        c.bias = conv_bias ? conv_bias->data_ptr() : nullptr;
        c.out = conv_out->data_ptr();
        c.channels = (int) conv_out->size(-1);
        c.state_size = (int) conv_state->size(-1);
        c.history = conv_history;
    }
    return exl3_group_launch(x.data_ptr(), gate ? (const float*) gate->data_ptr() : nullptr, (int) x.size(0), (int) x.size(1), m, (int) count, K, 2,
                             conv_state ? &c : nullptr, x.get_device(), at::cuda::getCurrentCUDAStream().stream());
}
