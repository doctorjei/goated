// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

#include <type_traits>
#include "hc_lanes.cuh"

// Products of a few rows with a transposed fp16 matrix: the arithmetic of routing_gemv_f32_kernel (the same chain per lane
// and the same shuffle tree, so the same bits), with all loads of a matrix row under way before the first is needed
#define RGF_WARPS 8
#define RGF_STEP 4                  // columns of x a lane loads at a time

template <int M, int COLS, typename T>      // rows of x; half2 columns to a lane
__device__ __forceinline__ void few_rows_dot
(
    const half* __restrict__ x,         // (M, k)
    const half* __restrict__ gate_t,    // (rows, k)
    T* __restrict__ scores,             // (M, rows)
    const int rows,
    const int first                     // row of the block's first warp
)
{
    static_assert(COLS % RGF_STEP == 0);
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row = first + warp;
    if (row < rows)
    {
        const half2* x2 = (const half2*) x;
        const half2* w2 = (const half2*) (gate_t + (size_t) row * COLS * 64);
        half2 xv[2][RGF_STEP][M];
        const auto load_x = [&](half2 (&v)[RGF_STEP][M], int j0)
        {
            #pragma unroll
            for (int j = 0; j < RGF_STEP; ++j)
                #pragma unroll
                for (int r = 0; r < M; ++r) v[j][r] = x2[(r * COLS + j0 + j) * 32 + lane];
        };
        load_x(xv[0], 0);
        half2 w[COLS];
        #pragma unroll
        for (int j = 0; j < COLS; ++j) w[j] = w2[j * 32 + lane];

        float sum[M] = {};
        #pragma unroll
        for (int j0 = 0; j0 < COLS; j0 += RGF_STEP)
        {
            const int at = j0 / RGF_STEP & 1;
            if (j0 + RGF_STEP < COLS) load_x(xv[at ^ 1], j0 + RGF_STEP);
            #pragma unroll
            for (int j = 0; j < RGF_STEP; ++j)
            {
                const float2 wf = __half22float2(w[j0 + j]);
                #pragma unroll
                for (int r = 0; r < M; ++r)
                {
                    const float2 xf = __half22float2(xv[at][j][r]);
                    sum[r] = fmaf(xf.x, wf.x, sum[r]);
                    sum[r] = fmaf(xf.y, wf.y, sum[r]);
                }
            }
            #if defined(USE_ROCM)
                // The loads after this step wait for its sums: hipcc otherwise puts all sums last, and x does not fit
                #pragma unroll
                for (int r = 0; r < M; ++r) asm volatile("" : "+v"(sum[r]));
            #endif
        }
        #pragma unroll
        for (int r = 0; r < M; ++r)
        {
            const float v = hc_warp_sum_lane0(sum[r]);
            if (lane != 0) continue;
            if constexpr (std::is_same_v<T, float>) scores[r * rows + row] = v;
            else scores[r * rows + row] = __float2half_rn(v);
        }
    }
}
