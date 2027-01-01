// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#include "exl3_group_plan.h"
#include "../rdna3.h"
#include "../../graph.cuh"
#include "../../rtc_kernel.h"
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace exl3_group
{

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
    if (!eager_kernels() || !rdna3_supported(device)) return false;
    if (rows < 1 || rows > MAX_ROWS || cb != 2 || (K != 4 && K != 5) || count < 1 || count > EXL3_GROUP_MAX_MATRICES || cols <= 0 || cols % SEG) return false;
    for (int i = 0; i < count; ++i)
        if (!m[i].trellis || !m[i].suh || !m[i].svh || m[i].size_n <= 0 || m[i].size_n % SEG || m[i].size_n > 32768) return false;
    const Shape s = shape_of(m, count, cols);
    if (s.partials > PARTIALS || s.counters > COUNTERS) return false;
    return shared_bytes(K, rows, s.per, s.waves, true) <= MAX_LDS;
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
    const std::string key = "exl3_group_rtc_" + std::to_string(K) + "_" + std::to_string(rows) + (gate ? "_g" : conv ? "_c" : "_") + std::to_string(s.waves);
    auto kernel = rtc_get_or_compile(
        device, key, {"rtc_kernels/exl3_group_rdna.cuh"}, "exl3_group_rtc",
        {{"K_BITS", std::to_string(K)}, {"K_ROWS", std::to_string(rows)}, {"K_GATED", gate ? "1" : "0"}, {"K_CONV", conv ? "1" : "0"}}, {},
        s.waves * WAVE, 1, 1);
    void* args[] = { &g };
    kernel->launch(s.blocks, 1, 1, args, stream, (int) shared_bytes(K, rows, s.per, s.waves, conv));
    return true;
}
