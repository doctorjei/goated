// Copyright (c) 2026 Jei Blanchard and, for what comes from Gufo as described below, the gufo contributors. MIT License

// hipRTC kernels
//   KERNEL_KIND == 0: q6k_quant_act_rtc (K_TX_FP32)
//   KERNEL_KIND == 1: q6k_wmma_rtc      (K_I, K_TY_FP32)
//
// Q6_K output layer on the integer matrix units of RDNA3 (gfx11). Ported from Gufo (license below),
// src/families/qwen/qwen4exp_engine/rocm/dflash2.hip: k_quant_act, k_gemv_q6k and what they use.
//
// Every 32 values of a row of x are scaled to int8 by their largest magnitude. A block of threads owns 16 outputs; each of
// its waves takes 128-value halves of the 256-value superblocks in turn, one WMMA per 16 weights that share a scale.

// MIT License
//
// Copyright (c) 2026 gufo contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "rtc_rdna3.cuh"
#include "rtc_q6k.cuh"

typedef int v4i __attribute__((ext_vector_type(4)));
typedef int v8i __attribute__((ext_vector_type(8)));
typedef int v4i_a2 __attribute__((ext_vector_type(4), aligned(2)));

constexpr int WAVES = 4;

// Place of the scale of row r in block b: a lane reads those of its rows (2i + half) with one or two 16-byte loads
RTC_INLINE u64 row_slot(u64 b, int r) { return b * 16 + (r & 1) * 8 + (r >> 1); }

#if KERNEL_KIND == 0

#if K_TX_FP32
using TX = float;
#else
using TX = rtc_half;
#endif

// x (nrows, K) -> qa [K / 32][2][16] v4i, qs [K / 32][16]
extern "C" __global__ __launch_bounds__(256) void q6k_quant_act_rtc(const TX* __restrict__ x, int nrows, int K, v4i* __restrict__ qa, float* __restrict__ qs)
{
    __shared__ __attribute__((aligned(16))) i8 sb[8][32];
    const int nb = K / 32;
    const int w = threadIdx.x / 32, l = threadIdx.x % 32;
    const int wid = blockIdx.x * 8 + w;
    if (wid >= 16 * nb) return;
    const int b = wid % nb, r = wid / nb;
    const u64 at = (u64) b * 32 + r;
    if (r >= nrows)
    {
        if (l == 0)
        {
            const v4i z = {0, 0, 0, 0};
            qa[at] = z;
            qa[at + 16] = z;
            qs[row_slot(b, r)] = 0.0f;
        }
        return;
    }
    const float v = q6k_load<TX>(x[(u64) r * K + b * 32 + l]);
    float mx = rtc_fabsf(v);
    mx = rtc_fmaxf(mx, rtc_shfl_xor(mx, 8));
    mx = rtc_fmaxf(mx, rtc_shfl_xor(mx, 4));
    mx = rtc_fmaxf(mx, rtc_shfl_xor(mx, 2));
    mx = rtc_fmaxf(mx, rtc_shfl_xor(mx, 1));
    mx = rtc_fmaxf(mx, rtc_permlanex16(mx));
    const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
    sb[w][l] = (i8) __float2int_rn(v * inv);
    __builtin_amdgcn_wave_barrier();
    if (l == 0)
    {
        qa[at] = *(const v4i*) &sb[w][0];
        qa[at + 16] = *(const v4i*) &sb[w][16];
        qs[row_slot(b, r)] = mx > 0.0f ? mx / 127.0f : 0.0f;
    }
}

#else

#if K_TY_FP32
using TY = float;
#else
using TY = rtc_half;
#endif

// Weights 32r .. 32r + 15 (or + 16 .. + 31) of a half superblock as signed bytes: q - 32
RTC_INLINE v4i q6_bytes(v4i lo, v4i hb, int r)
{
    const int m4 = 0x0F0F0F0F, m2 = 0x03030303, one = 0x01010101;
    const v4i q = ((lo >> (4 * (r >> 1))) & m4) | (((hb >> (2 * r)) & m2) << 4);
    // Bit 5 set: q & 31, else q | 0xE0
    const v4i b5 = (q >> 5) & one;
    return (q & 0x1F1F1F1F) | ((b5 ^ one) * 0xE0);
}

// I: pairs of rows a lane holds, 4 (up to 8 rows) or 8 (up to 16)
extern "C" __global__ __launch_bounds__(WAVES * 32) void q6k_wmma_rtc
(
    const u8* __restrict__ w,
    int K,
    const v4i* __restrict__ qa,
    const float* __restrict__ qs,
    TY* __restrict__ y,
    int nrows,
    int size_n,
    i64 y_stride
)
{
    constexpr int I = K_I;
    const int wave = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int c16 = lane & 15, half_ = lane >> 4;
    const int n0 = blockIdx.x * 16;
    const int nsb = K / 256;
    const u8* __restrict__ row = w + (u64) RTC_MIN(n0 + c16, size_n - 1) * nsb * 210;
    float acc[I];
    RTC_UNROLL
    for (int i = 0; i < I; ++i) acc[i] = 0.0f;
    const v8i z = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int u = wave; u < nsb * 2; u += WAVES)
    {
        const int s = u >> 1, n = u & 1;
        const u8* blk = row + (u64) s * 210;
        const u8* ql = blk + 64 * n;
        const u8* qh = blk + 128 + 32 * n;
        v4i L[4], H[2];
        RTC_UNROLL
        for (int i = 0; i < 4; ++i) L[i] = *(const v4i_a2*) (ql + 16 * i);
        H[0] = *(const v4i_a2*) qh;
        H[1] = *(const v4i_a2*) (qh + 16);
        i8 sc[8];
        __builtin_memcpy(sc, blk + 192 + 8 * n, 8);
        const float d = rtc_h_to_f(*(const rtc_half*) (blk + 208));
        RTC_UNROLL
        for (int r = 0; r < 4; ++r)
        {
            const u64 b = s * 8 + 4 * n + r;
            const float w0s = d * sc[2 * r], w1s = d * sc[2 * r + 1];
            const bool odd = r & 1;
            const v4i w0 = q6_bytes(odd ? L[2] : L[0], H[0], r), w1 = q6_bytes(odd ? L[3] : L[1], H[1], r);
            const v8i c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, qa[b * 32 + c16], true, w0, z, false);
            const v8i c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, qa[b * 32 + c16 + 16], true, w1, z, false);
            const float4* p = (const float4*) (qs + b * 16 + half_ * 8);
            float sa[I];
            const float4 a = p[0];
            sa[0] = a.x; sa[1] = a.y; sa[2] = a.z; sa[3] = a.w;
            if constexpr (I == 8)
            {
                const float4 e = p[1];
                sa[4] = e.x; sa[5] = e.y; sa[6] = e.z; sa[7] = e.w;
            }
            RTC_UNROLL
            for (int i = 0; i < I; ++i) acc[i] = fmaf(sa[i], fmaf(w0s, (float) c0[i], w1s * (float) c1[i]), acc[i]);      // as head_screen.cu does
        }
    }

    __shared__ float red[WAVES][2 * I][16];
    RTC_UNROLL
    for (int i = 0; i < I; ++i) red[wave][2 * i + half_][c16] = acc[i];
    __syncthreads();
    if (wave || n0 + c16 >= size_n) return;
    RTC_UNROLL
    for (int i = 0; i < I; ++i)
    {
        const int r = 2 * i + half_;
        if (r >= nrows) continue;
        float s = 0.0f;
        RTC_UNROLL
        for (int k = 0; k < WAVES; ++k) s += red[k][r][c16];
        q6k_store(y + r * y_stride + n0 + c16, s);
    }
}

#endif
