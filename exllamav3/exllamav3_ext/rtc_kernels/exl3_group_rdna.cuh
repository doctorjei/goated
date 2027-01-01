// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

// hipRTC kernel of a group of EXL3 matrices. K_BITS: 4 or 5; K_ROWS: 1 .. EXL3_GROUP_MAX_ROWS; K_GATED, K_CONV: with a gate, with a
// convolution

#include "rtc_exl3_group_rdna.cuh"

extern "C" __global__ __launch_bounds__(exl3_group::MAX_THREADS) void exl3_group_rtc(exl3_group::Plan g)
{
    extern __shared__ __align__(16) unsigned char shared[];
    exl3_group::run<K_BITS, K_ROWS, K_GATED, K_CONV>(g, blockIdx.x, shared);
}
