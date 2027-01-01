// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

// What weights_ahead.cpp shares with its kernel (rtc_kernels/weights_ahead_rdna.cuh), and with all kernels that read weights

constexpr int WEIGHTS_AHEAD_THREADS = 32;
constexpr int WEIGHTS_AHEAD_CHUNK = 16 << 10;              // what a warp reads at a time
constexpr int WEIGHTS_AHEAD_WINDOW = (12 << 20) / WEIGHTS_AHEAD_CHUNK;      // chunks ahead of the pass

// What a launch that reads weights stores as it starts; at: null for nothing
struct WeightsMark
{
    unsigned* at;
    unsigned value;
};

struct WeightsShared
{
    unsigned position;                          // the last mark
};

struct WeightsAhead
{
    const uint64_t* chunks;                     // their addresses, in the order of the pass
    WeightsShared* shared;
    unsigned base;                              // of the pass's marks
    int first, end;                             // chunks to read
};

#if defined(__HIPCC_RTC__)
// First thing in the kernel; block: its number among the blocks that read
__device__ __forceinline__ void weights_mark(const WeightsMark& m, int block)
{
    if (m.at && block == 0 && threadIdx.x == 0) __hip_atomic_store(m.at, m.value, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
#endif
