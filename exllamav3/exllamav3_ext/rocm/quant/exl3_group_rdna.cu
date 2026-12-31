// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#include <cuda_fp16.h>
#include "exl3_group_kernel_rdna.cuh"
#include "../rdna3.cuh"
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

bool exl3_group_fits(int device, int rows, int cols, const Exl3GroupMatrix* m, int count, int K, int cb)
{
    using namespace exl3_group;
    if (!rdna3::supported(device)) return false;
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
