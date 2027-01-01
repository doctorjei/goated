// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

// NVRTC / hipRTC kernels for matrices in GGUF's blocks
//   KERNEL_KIND == 0: q6k_gemm_rtc          (K_B, K_M, K_TX_FP32, K_TY_FP32, Q6K_OUTPUTS)
//   KERNEL_KIND == 1: gguf_dequant_rows_rtc (K_Q6K, K_TY_FP32)

#include "rtc_q6k.cuh"

#define Q6K_THREADS 256

#if K_TY_FP32
using TY = float;
#else
using TY = rtc_half;
#endif

#if KERNEL_KIND == 0

/*

Few rows of activations against a matrix in GGUF's Q6_K blocks. Reading the blocks takes 0.82 bytes a weight instead of
the 2 of an fp16 copy, and the weights are reconstructed exactly.

A block of 256 threads owns OUTPUTS consecutive outputs. Thread t owns column t of every 256-value superblock, so its
place in the block layout never changes and its part of x stays in registers. Sums over the threads go through a
butterfly within each group of 32 (eight outputs at a time: every step halves the outputs a lane carries), then through
shared memory over the eight groups.

Q6_K superblock, 210 bytes for 256 values: ql[128] low nibbles, qh[64] upper two bits, int8 scales[16], half d.
value = d * scale[i / 16] * (q - 32)

*/

#if K_TX_FP32
using TX = float;
#else
using TX = rtc_half;
#endif

// B: superblocks per row of W, M: rows of x
extern "C" __global__ __launch_bounds__(Q6K_THREADS) void q6k_gemm_rtc
(
    const u8* __restrict__ w,
    const TX* __restrict__ x,
    TY* __restrict__ y,
    int size_n,
    i64 y_stride
)
{
    constexpr int B = K_B, M = K_M;
    __shared__ float part[8][Q6K_OUTPUTS * M];
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int group = t >> 5;

    // Place of value t in a superblock
    const int half_ = t >> 7;
    const int j = t & 127;
    const int ql_at = half_ * 64 + (j & 63);
    const int ql_shift = (j >> 6) * 4;
    const int qh_at = 128 + half_ * 32 + (j & 31);
    const int qh_shift = (j >> 5) * 2;
    const int sc_at = 192 + (t >> 4);

    float xs[B * M];
    RTC_UNROLL
    for (int b = 0; b < B; ++b)
        RTC_UNROLL
        for (int m = 0; m < M; ++m)
            xs[b * M + m] = q6k_load<TX>(x[(m * B + b) * 256 + t]);

    const int n0 = blockIdx.x * Q6K_OUTPUTS;
    const i64 row_bytes = B * Q6K_BLOCK_BYTES;

    for (int g = 0; g < Q6K_OUTPUTS; g += 8)
    {
        float acc[8 * M];
        RTC_UNROLL
        for (int i = 0; i < 8; ++i)
        {
            RTC_UNROLL
            for (int m = 0; m < M; ++m) acc[i * M + m] = 0.0f;
            // Past the end: the last output again, dropped below. A branch here would keep the loop from unrolling
            const u8* p = w + RTC_MIN(n0 + g + i, size_n - 1) * row_bytes;
            RTC_UNROLL
            for (int b = 0; b < B; ++b)
            {
                const u8* q = p + b * Q6K_BLOCK_BYTES;
                const int code = ((q[ql_at] >> ql_shift) & 15) | (((q[qh_at] >> qh_shift) & 3) << 4);
                const float d = rtc_h_to_f(*(const rtc_half*) (q + 208)) * (float) (i8) q[sc_at];
                const float v = d * (float) (code - 32);
                RTC_UNROLL
                for (int m = 0; m < M; ++m) acc[i * M + m] += v * xs[b * M + m];
            }
        }

        // Lanes whose bits 2, 1, 0 spell i end with output i, summed over the lanes that differ in those bits
        RTC_UNROLL
        for (int step = 0; step < 3; ++step)
        {
            const int h = 4 >> step;
            const bool up = lane & h;
            RTC_UNROLL
            for (int i = 0; i < 4; ++i)
                RTC_UNROLL
                for (int m = 0; m < M; ++m)
                {
                    if (i >= h) continue;
                    const float keep = up ? acc[(i + h) * M + m] : acc[i * M + m];
                    const float give = up ? acc[i * M + m] : acc[(i + h) * M + m];
                    acc[i * M + m] = keep + rtc_shfl_xor(give, h);
                }
        }
        RTC_UNROLL
        for (int m = 0; m < M; ++m)
        {
            float s = acc[m];
            s += rtc_shfl_xor(s, 8);
            s += rtc_shfl_xor(s, 16);
            if (lane < 8) part[group][m * Q6K_OUTPUTS + g + lane] = s;
        }
    }
    __syncthreads();

    for (int i = t; i < Q6K_OUTPUTS * M; i += Q6K_THREADS)
    {
        const int n = n0 + i % Q6K_OUTPUTS;
        if (n >= size_n) continue;
        float s = 0.0f;
        RTC_UNROLL
        for (int k = 0; k < 8; ++k) s += part[k][i];
        q6k_store(y + (i / Q6K_OUTPUTS) * y_stride + n, s);
    }
}

#else

// A thread to a value, a block of threads to a superblock of Q6_K or eight blocks of Q8_0 (half scale, int8 values[32])
extern "C" __global__ __launch_bounds__(256) void gguf_dequant_rows_rtc(const u8* __restrict__ rows, TY* __restrict__ out)
{
    const int t = threadIdx.x;
    float v;
    if constexpr (K_Q6K)
    {
        const u8* q = rows + (u64) blockIdx.x * Q6K_BLOCK_BYTES;
        const int j = t & 127;
        const int code = ((q[(t >> 7) * 64 + (j & 63)] >> ((j >> 6) * 4)) & 15) | (((q[128 + (t >> 7) * 32 + (j & 31)] >> ((j >> 5) * 2)) & 3) << 4);
        v = (float) (i8) q[192 + (t >> 4)] * rtc_h_to_f(*(const rtc_half*) (q + 208)) * (float) (code - 32);
    }
    else
    {
        const u8* q = rows + ((u64) blockIdx.x * 8 + (t >> 5)) * 34;
        v = (float) (i8) q[2 + (t & 31)] * rtc_h_to_f(*(const rtc_half*) q);
    }
    q6k_store(out + (u64) blockIdx.x * 256 + t, v);
}

#endif
