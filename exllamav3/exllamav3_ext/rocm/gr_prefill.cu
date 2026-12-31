// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#include "gr_prefill.cuh"
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cstring>
#include <mutex>
#include <type_traits>
#include "../util.h"
#include "../util.cuh"
#include "../hc_lanes.cuh"
#include "rdna_wmma.cuh"
#include "phases_rdna.cuh"

// Mix of GatedResidual (modules/hyperconnections.py) for prompt passes on the matrix cores of RDNA3, from the Q8_0 blocks of
// GGUF files, in two launches.
//
// The streams, 8192 values a token, are what bounds the mix of thousands of tokens: they are far larger than the caches, and
// the matrix cores need less time than moving them takes. So the first launch reads them once and does everything on the way.
// gr_down_kernel adds the sublayer output that is still pending, writes the streams back, sums their squares and projects
// them down; gr_up_kernel projects up and takes the gated mean.
//
// In between the mixes of a pass the streams are in tiles of 64 tokens x 32 columns, what the kernels take at a time. In rows,
// 32 KiB a token, the running blocks would touch more pages than the GPU keeps translations for, and memory would deliver
// a fifth of its bandwidth. gr_tile and gr_untile convert. For the same reason the pending update is put into tiles first:
// read in rows it doubled the time of 4096 tokens.
//
// Down: a block takes 64 tokens of one stream through 32 columns at a time. Each of its eight waves loads eight tokens and
// leaves them in LDS in fp16, scaled by the norm they had before the update, then multiplies all 64 with the weights of 32
// outputs; the new norm is known at the end and scales the sums. The last of the four streams' blocks adds them up.
//
// Up: a block takes 128 tokens through 32 columns of all streams, a wave 16 tokens. The weights pass through LDS.

namespace
{

constexpr int H = 4;                            // streams
constexpr int RANK = 256;
constexpr int COLS = 32;                        // columns of a Q8_0 block
constexpr int TOKENS = 64;                      // tokens of a block
constexpr int LDS_COLS = COLS + 8;              // keeps the lanes of a fragment read on different LDS banks
constexpr int SUMS = RANK + 8;                  // floats to a token's sums: outputs and gates of the down projection
constexpr int DOWN_THREADS = 256;
constexpr int UP_THREADS = 256;
constexpr int UP_TOKENS = 128;
constexpr int TILE = TOKENS * COLS;             // values of a tile

struct Q8Block { half d; int8_t q[COLS]; };
static_assert(sizeof(Q8Block) == 34);

struct Args
{
    const Q8Block* down;            // (RANK, H * D / 32)
    const Q8Block* up;              // (H * D, RANK / 32)
    const float* norm_w;            // (H, D), includes the + 1
    const float* inject;            // (H, D / 4, H, 4) or null: stream, columns / 4, gate, column
    void* tiles;                    // (blocks, H, D / 32, TOKENS, 32): the streams, float or scaled half
    float* rmr;                     // (blocks * TOKENS, H): their reciprocal norms
    const half* y_prev;             // (blocks, D / 32, TOKENS, 32) or null: the update that is pending, in tiles too
    const float* post_prev;         // (R, H): its gates
    half* mixed;                    // (R, D)
    float* post;                    // (R, H)
    float* sums;                    // (blocks, H, TOKENS, SUMS)
    half* t;                        // (blocks * TOKENS, RANK)
    unsigned* done;                 // (blocks): streams projected, zero between launches
    int tokens;
    float eps;
    float down_gain;                // powers of two that bring the weights into the range of fp16
    float up_gain;
};

typedef short short2_v __attribute__((ext_vector_type(2)));
typedef _Float16 half2_v __attribute__((ext_vector_type(2)));

// A barrier for shared memory only. The next step's weights may still be on their way, and __syncthreads waits for them
__device__ __forceinline__ void lds_barrier()
{
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
}

// The same lane of the other half of the wave
__device__ __forceinline__ uint32_t across(uint32_t v)
{
    return __builtin_amdgcn_permlanex16(0u, v, 0x76543210u, 0xfedcba98u, false, false);
}
__device__ __forceinline__ float across(float v) { return hc_permlanex16(v); }

// Sum over the eight consecutive lanes that share a token
__device__ __forceinline__ float sum8(float v)
{
    v += hc_xor<4>(v);
    v += hc_xor<2>(v);
    v += hc_xor<1>(v);
    return v;
}

__device__ __forceinline__ float4 widen(uint2 v)
{
    const half2_v a = __builtin_bit_cast(half2_v, v.x), b = __builtin_bit_cast(half2_v, v.y);
    return make_float4((float) a.x, (float) a.y, (float) b.x, (float) b.y);
}
__device__ __forceinline__ float4 widen(float4 v) { return v; }

// Four values of a stream in memory
template <typename S> using Four = std::conditional_t<std::is_same_v<S, float>, float4, uint2>;

// Streams in fp16 are stored times this. They start at a hundredth and stay below a hundred in Qwen4, so that all of their
// values have the full precision of fp16. The norms and gates take them as they are stored
template <typename S> constexpr float STREAM_SCALE = std::is_same_v<S, float> ? 1.0f : 32.0f;

__device__ __forceinline__ uint32_t narrow(float x, float y)
{
    half2_v v;
    v.x = (_Float16) x;
    v.y = (_Float16) y;
    return __builtin_bit_cast(uint32_t, v);
}

__device__ __forceinline__ float saturate_half(float x) { return __builtin_fminf(__builtin_fmaxf(x, -65504.0f), 65504.0f); }
__device__ __forceinline__ void store(float4* p, float4 v) { *p = v; }
__device__ __forceinline__ void store(uint2* p, float4 v)
{
    *p = make_uint2(narrow(saturate_half(v.x), saturate_half(v.y)), narrow(saturate_half(v.z), saturate_half(v.w)));
}

// Scale of a block's codes for expand
__device__ __forceinline__ half2_v code_scale(half d, float gain)
{
    const _Float16 v = (_Float16) (__half2float(d) * (gain * (1.0f / 256.0f)));
    return (half2_v) { v, v };
}

// 16 codes times the scale of their block; a code is converted as 256 times itself
__device__ __forceinline__ half16_t expand(uint4 q, half2_v scale)
{
    const uint32_t w[4] = { q.x, q.y, q.z, q.w };
    uint32_t f[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        const short2_v lo = __builtin_bit_cast(short2_v, (uint32_t) __builtin_amdgcn_perm(0u, w[i], 0x010c000cu));
        const short2_v hi = __builtin_bit_cast(short2_v, (uint32_t) __builtin_amdgcn_perm(0u, w[i], 0x030c020cu));
        f[2 * i] = __builtin_bit_cast(uint32_t, (half2_v) (__builtin_convertvector(lo, half2_v) * scale));
        f[2 * i + 1] = __builtin_bit_cast(uint32_t, (half2_v) (__builtin_convertvector(hi, half2_v) * scale));
    }
    half16_t r;
    __builtin_memcpy(&r, f, sizeof(r));
    return r;
}

__device__ __forceinline__ half16_t lds_fragment(const half* p)
{
    uint4 v[2];
    v[0] = ((const uint4*) p)[0];
    v[1] = ((const uint4*) p)[1];
    half16_t r;
    __builtin_memcpy(&r, v, sizeof(r));
    return r;
}

__device__ __forceinline__ uint4 load_codes(const int8_t* p)
{
    uint4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ float sigmoid(float x) { return __builtin_amdgcn_rcpf(1.0f + __expf(-x)); }

// The columns of a stream are tiles in a row
template <typename S, int D>
__device__ __forceinline__ S* tile_at(const Args& a, int block, int h, int step)
{
    return (S*) a.tiles + (((size_t) block * H + h) * (D / COLS) + step) * TILE;
}

// S: type of the streams
template <typename S, int D, bool UPDATE, bool GATES>
__global__ __launch_bounds__(DOWN_THREADS) void gr_down_kernel(Args a)
{
    using S4 = Four<S>;
    constexpr int STEPS = D / COLS;
    constexpr int TILES = TOKENS / 16;
    __shared__ __attribute__((aligned(16))) half x_s[2][TOKENS][LDS_COLS];
    __shared__ float scale_s[TOKENS];
    __shared__ bool last_s;

    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const bool upper = lane >= 16;
    const int h = blockIdx.x, block = blockIdx.y;

    // A lane holds four columns of two tokens. Rows past the last token repeat its update and are never read
    const int part = lane % 8 * 4;
    int row[2];
    float pending[2], guess[2];
    S4* s_at[2];
    const uint2* y_at[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j)
    {
        row[j] = wave * 8 + j * 4 + lane / 8;
        const size_t token = min(block * TOKENS + row[j], a.tokens - 1);
        pending[j] = UPDATE ? a.post_prev[token * H + h] * STREAM_SCALE<S> : 0.0f;
        guess[j] = a.rmr[(size_t) (block * TOKENS + row[j]) * H + h];
        s_at[j] = (S4*) (tile_at<S, D>(a, block, h, 0) + row[j] * COLS + part);
        y_at[j] = (const uint2*) (a.y_prev + (size_t) block * STEPS * TILE + row[j] * COLS + part);
    }
    const float4* norm_at = (const float4*) (a.norm_w + h * D + part);
    const float4* inject_at = (const float4*) a.inject + (h * D + part) / 4 * H;
    // The output of a lane. Each half of a wave multiplies with the columns its own lanes hold, so the 16 outputs of the lower
    // half and the 16 of the upper one go in as they are, then crossed over
    const Q8Block* w_at = a.down + ((size_t) (wave * 32 + lane) * H + h) * STEPS;

    // All loads run one step ahead
    S4 s[2];
    float4 norm, inject[H];
    uint2 y[2];
    uint4 q[2];
    half d;
    const auto fetch = [&] (int step)
    {
        #pragma unroll
        for (int j = 0; j < 2; ++j) s[j] = s_at[j][step * (TILE / 4)];
        if constexpr (UPDATE)
            #pragma unroll
            for (int j = 0; j < 2; ++j) y[j] = y_at[j][step * (TILE / 4)];
        norm = norm_at[step * (COLS / 4)];
        if constexpr (GATES)
            #pragma unroll
            for (int g = 0; g < H; ++g) inject[g] = inject_at[step * (COLS / 4) * H + g];
        q[0] = load_codes(w_at[step].q);
        q[1] = load_codes(w_at[step].q + 16);
        d = w_at[step].d;
    };
    const auto updated = [&] (int j)
    {
        float4 v = widen(s[j]);
        if constexpr (UPDATE)
        {
            const float4 u = widen(y[j]);
            v.x = __fmaf_rn(pending[j], u.x, v.x);
            v.y = __fmaf_rn(pending[j], u.y, v.y);
            v.z = __fmaf_rn(pending[j], u.z, v.z);
            v.w = __fmaf_rn(pending[j], u.w, v.w);
        }
        return v;
    };
    const auto squares = [] (float4 v, float sum)
    {
        return __fmaf_rn(v.w, v.w, __fmaf_rn(v.z, v.z, __fmaf_rn(v.y, v.y, __fmaf_rn(v.x, v.x, sum))));
    };

    fetch(0);
    float total[2] = {}, gate[2][H] = {};
    WmmaFragC sum[TILES][2];                    // the half's own outputs, the other half's
    #pragma unroll
    for (int i = 0; i < 2 * TILES; ++i) sum[i / 2][i % 2].clear();
    #pragma nounroll
    for (int step = 0; step < STEPS; ++step)
    {
        const int slot = step & 1;
        #pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            const float4 v = updated(j);
            if constexpr (UPDATE) store(s_at[j] + step * (TILE / 4), v);
            total[j] = squares(v, total[j]);
            const float4 x = make_float4(v.x * guess[j] * norm.x, v.y * guess[j] * norm.y,
                                         v.z * guess[j] * norm.z, v.w * guess[j] * norm.w);
            if constexpr (GATES)
                #pragma unroll
                for (int g = 0; g < H; ++g)
                    gate[j][g] = __fmaf_rn(x.w, inject[g].w, __fmaf_rn(x.z, inject[g].z,
                                 __fmaf_rn(x.y, inject[g].y, __fmaf_rn(x.x, inject[g].x, gate[j][g]))));
            *(uint2*) &x_s[slot][row[j]][part] = make_uint2(narrow(x.x, x.y), narrow(x.z, x.w));
        }
        const uint4 codes[2] = { q[0], q[1] };
        const half scale = d;
        if (step + 1 < STEPS) fetch(step + 1);
        lds_barrier();

        const half2_v ds = code_scale(scale, a.down_gain);
        #pragma unroll
        for (int k = 0; k < 2; ++k)
        {
            WmmaFragB own, other;
            own.data = expand(codes[k], ds);
            uint32_t f[8];
            __builtin_memcpy(f, &own.data, sizeof(f));
            #pragma unroll
            for (int i = 0; i < 8; ++i) f[i] = across(f[i]);
            __builtin_memcpy(&other.data, f, sizeof(f));
            #pragma unroll
            for (int i = 0; i < TILES; ++i)
            {
                WmmaFragA x;
                x.data = lds_fragment(&x_s[slot][i * 16 + lane % 16][k * 16]);
                rdna_wmma::mma_sync(sum[i][0], x, own);
                rdna_wmma::mma_sync(sum[i][1], x, other);
            }
        }
    }

    // The exact norms, then this stream's share of the outputs
    float* sums = a.sums + ((size_t) block * H + h) * TOKENS * SUMS;
    #pragma unroll
    for (int j = 0; j < 2; ++j)
    {
        const float r = __builtin_amdgcn_rsqf(sum8(total[j]) * (1.0f / D) + a.eps * (STREAM_SCALE<S> * STREAM_SCALE<S>));
        const float scale = r * __builtin_amdgcn_rcpf(guess[j]);
        #pragma unroll
        for (int g = 0; g < H; ++g) gate[j][g] = sum8(gate[j][g]) * scale;
        if (lane % 8 == 0)
        {
            scale_s[row[j]] = scale;
            a.rmr[(size_t) (block * TOKENS + row[j]) * H + h] = r;
            if constexpr (GATES)
                *(float4*) (sums + row[j] * SUMS + RANK) = make_float4(gate[j][0], gate[j][1], gate[j][2], gate[j][3]);
        }
    }
    lds_barrier();
    const float unit = __builtin_amdgcn_rcpf(a.down_gain);
    #pragma unroll
    for (int i = 0; i < TILES; ++i)
    {
        const int r = i * 16 + lane % 16;
        const float scale = scale_s[r] * unit;
        #pragma unroll
        for (int k = 0; k < 2; ++k)
        {
            // The halves of a wave hold every other output: 2 * c + upper
            const bool crossed = upper != (k == 1);
            float v[8];
            #pragma unroll
            for (int c = 0; c < 4; ++c)
            {
                const float s0 = crossed ? sum[i][1][c] : sum[i][0][c], s1 = crossed ? sum[i][1][c + 4] : sum[i][0][c + 4];
                const float other = across(upper ? s0 : s1);
                v[2 * c] = (upper ? other : s0) * scale;
                v[2 * c + 1] = (upper ? s1 : other) * scale;
            }
            float4* dst = (float4*) (sums + r * SUMS + wave * 32 + k * 16 + (upper ? 8 : 0));
            dst[0] = make_float4(v[0], v[1], v[2], v[3]);
            dst[1] = make_float4(v[4], v[5], v[6], v[7]);
        }
    }

    // The last stream of the tokens adds up all four
    const bool last = finish(&a.done[block], H);
    if (threadIdx.x == 0) last_s = last;
    __syncthreads();
    if (!last_s) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    const int r = threadIdx.x / 4, t0 = block * TOKENS + r, c0 = threadIdx.x % 4 * (RANK / 4);
    const float* src = a.sums + ((size_t) block * H * TOKENS + r) * SUMS;
    #pragma nounroll
    for (int c = 0; c < RANK / 4; c += 16)
    {
        float4 v[4][H];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int j = 0; j < H; ++j) v[i][j] = *(const float4*) (src + j * TOKENS * SUMS + c0 + c + i * 4);
        uint32_t out[8];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const auto silu = [] (float x0, float x1, float x2, float x3)
            {
                const float x = (x0 + x1 + x2 + x3) * (1.0f / H);
                return x * sigmoid(x);
            };
            out[2 * i] = narrow(silu(v[i][0].x, v[i][1].x, v[i][2].x, v[i][3].x), silu(v[i][0].y, v[i][1].y, v[i][2].y, v[i][3].y));
            out[2 * i + 1] = narrow(silu(v[i][0].z, v[i][1].z, v[i][2].z, v[i][3].z), silu(v[i][0].w, v[i][1].w, v[i][2].w, v[i][3].w));
        }
        uint4* dst = (uint4*) (a.t + (size_t) t0 * RANK + c0 + c);
        dst[0] = make_uint4(out[0], out[1], out[2], out[3]);
        dst[1] = make_uint4(out[4], out[5], out[6], out[7]);
    }
    if (GATES && c0 == 0 && t0 < a.tokens)
    {
        float4 v[H];
        #pragma unroll
        for (int j = 0; j < H; ++j) v[j] = *(const float4*) (src + j * TOKENS * SUMS + RANK);
        const auto gated = [] (float x0, float x1, float x2, float x3) { return 2.0f * sigmoid((x0 + x1 + x2 + x3) * (1.0f / H)); };
        *(float4*) (a.post + (size_t) t0 * H) = make_float4(gated(v[0].x, v[1].x, v[2].x, v[3].x), gated(v[0].y, v[1].y, v[2].y, v[3].y),
                                                            gated(v[0].z, v[1].z, v[2].z, v[3].z), gated(v[0].w, v[1].w, v[2].w, v[3].w));
    }
    __syncthreads();
    if (threadIdx.x == 0) clear(&a.done[block]);
}

// 16 consecutive values of a stream
template <typename S> struct Run;
template <> struct Run<float>
{
    float4 v[4];
    __device__ __forceinline__ void load(const float* p)
    {
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = ((const float4*) p)[i];
    }
    // The values of every other column, 2 * i + upper, of this half of the wave in own and of the other half in other
    __device__ __forceinline__ void split(bool upper, float (&own)[8], float (&other)[8]) const
    {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            own[2 * i] = upper ? v[i].y : v[i].x;
            own[2 * i + 1] = upper ? v[i].w : v[i].z;
            other[2 * i] = across(upper ? v[i].x : v[i].y);
            other[2 * i + 1] = across(upper ? v[i].z : v[i].w);
        }
    }
};
template <> struct Run<half>
{
    uint4 v[2];
    __device__ __forceinline__ void load(const half* p)
    {
        v[0] = ((const uint4*) p)[0];
        v[1] = ((const uint4*) p)[1];
    }
    __device__ __forceinline__ void split(bool upper, float (&own)[8], float (&other)[8]) const
    {
        const uint32_t w[8] = { v[0].x, v[0].y, v[0].z, v[0].w, v[1].x, v[1].y, v[1].z, v[1].w };
        const int shift = upper ? 16 : 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            own[i] = (float) __builtin_bit_cast(half2_v, w[i] >> shift).x;
            other[i] = (float) __builtin_bit_cast(half2_v, across(w[i]) >> shift).x;
        }
    }
};

template <typename S, int D>
__global__ __launch_bounds__(UP_THREADS) void gr_up_kernel(Args a)
{
    constexpr int STEPS = D / COLS;
    constexpr int WINDOWS = RANK / 32;
    __shared__ __attribute__((aligned(16))) half w_s[2][H * COLS][LDS_COLS];    // slot, stream and column, rank
    __shared__ __attribute__((aligned(16))) float norm_s[H][2][16];             // stream, half of the wave, column

    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const bool upper = lane >= 16;
    const int block = blockIdx.y, step = blockIdx.x, col = step * COLS;
    const int row = block * UP_TOKENS + wave * 16 + lane % 16, token = min(row, a.tokens - 1);

    // The streams load while the gates are computed: each half of the wave 16 columns of its tokens
    Run<S> s[H];
    #pragma unroll
    for (int h = 0; h < H; ++h)
        s[h].load(tile_at<S, D>(a, token / TOKENS, h, step) + token % TOKENS * COLS + (upper ? 16 : 0));
    const float4 rmr = *(const float4*) (a.rmr + (size_t) token * H);

    // The weights of a column of a stream to two threads, half a window each
    const int target = threadIdx.x % (H * COLS), part = threadIdx.x / (H * COLS) * 16;
    const int target_row = target / COLS * D + col + target % COLS;
    const float norm = a.norm_w[target_row];
    const Q8Block* w_at = a.up + (size_t) target_row * WINDOWS;
    const uint4* t_at = (const uint4*) (a.t + (size_t) token * RANK);
    uint4 q, t[4];
    half d;
    const auto fetch = [&] (int window)
    {
        q = load_codes(w_at[window].q + part);
        d = w_at[window].d;
        #pragma unroll
        for (int i = 0; i < 4; ++i) t[i] = t_at[window * 4 + i];
    };
    fetch(0);
    WmmaFragC z[H][2];
    #pragma unroll
    for (int i = 0; i < 2 * H; ++i) z[i / 2][i % 2].clear();
    #pragma nounroll
    for (int window = 0; window < WINDOWS; ++window)
    {
        const int slot = window & 1;
        const half16_t e = expand(q, code_scale(d, a.up_gain));
        uint4 v[2];
        __builtin_memcpy(v, &e, sizeof(v));
        uint4* dst = (uint4*) &w_s[slot][target][part];
        dst[0] = v[0];
        dst[1] = v[1];
        WmmaFragA x[2];
        __builtin_memcpy(&x[0].data, &t[0], sizeof(half16_t));
        __builtin_memcpy(&x[1].data, &t[2], sizeof(half16_t));
        if (window + 1 < WINDOWS) fetch(window + 1);
        lds_barrier();
        #pragma unroll
        for (int k = 0; k < 2; ++k)
            #pragma unroll
            for (int i = 0; i < 2 * H; ++i)
            {
                WmmaFragB w;
                w.data = lds_fragment(&w_s[slot][i * 16 + lane % 16][k * 16]);
                rdna_wmma::mma_sync(z[i / 2][i % 2], x[k], w);
            }
    }
    if (threadIdx.x < H * COLS) norm_s[target / COLS][target & 1][target % COLS / 2] = norm * (1.0f / H);
    lds_barrier();

    // Column 2 * i + half of each tile to a lane, as the fragments have them
    const float unit = -1.4426950408889634f * __builtin_amdgcn_rcpf(a.up_gain);
    const float r[H] = { rmr.x, rmr.y, rmr.z, rmr.w };
    float out[16] = {};
    #pragma unroll
    for (int h = 0; h < H; ++h)
    {
        float own[8], other[8], v[16];
        s[h].split(upper, own, other);
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            v[i] = upper ? other[i] : own[i];
            v[8 + i] = upper ? own[i] : other[i];
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const float4 n = *(const float4*) &norm_s[h][upper][i * 4];
            const float nw[4] = { n.x, n.y, n.z, n.w };
            #pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const int c = i * 4 + j;
                const float g = __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(z[h][c / 8][c % 8] * unit));
                out[c] = __fmaf_rn(g * r[h], v[c] * nw[j], out[c]);
            }
        }
    }
    uint32_t m[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        const uint32_t k0 = narrow(out[(upper ? 8 : 0) + 2 * i], out[(upper ? 8 : 0) + 2 * i + 1]);
        const uint32_t o0 = across(narrow(out[(upper ? 0 : 8) + 2 * i], out[(upper ? 0 : 8) + 2 * i + 1]));
        const uint32_t even = upper ? o0 : k0, odd = upper ? k0 : o0;
        m[2 * i] = (even & 0xffffu) | (odd << 16);
        m[2 * i + 1] = (even >> 16) | (odd & 0xffff0000u);
    }
    if (row < a.tokens)
    {
        uint4* dst = (uint4*) (a.mixed + (size_t) token * D + col + (upper ? 16 : 0));
        dst[0] = make_uint4(m[0], m[1], m[2], m[3]);
        dst[1] = make_uint4(m[4], m[5], m[6], m[7]);
    }
}

// Rows to tiles and back. A block takes 64 tokens of a stream in pieces of 16 tokens x 512 columns, a KiB or more in a row on
// either side: long enough for the translations of the pages to pay
constexpr int PIECE = 512;

struct RowArgs
{
    void* rows;                     // (R, HS, D)
    void* tiles;                    // (blocks, HS, D / 32, TOKENS, 32)
    float* rmr;
    const void* y_prev;
    const float* post_prev;
    int tokens;
    float eps;
};

// HS: H, the streams, with their norms, or 1, a sublayer output
template <typename T, typename S, int HS, int D>
__global__ __launch_bounds__(DOWN_THREADS) void gr_tile_kernel(RowArgs a)
{
    constexpr float SCALE = HS == H ? STREAM_SCALE<S> : 1.0f;
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32, h = blockIdx.x, block = blockIdx.y;
    S* tiles = (S*) a.tiles + ((size_t) block * HS + h) * TOKENS * D;
    #pragma nounroll
    for (int r = wave * 2; r < TOKENS; r += 16)
    {
        const T* src[2];
        float sum[2] = {};
        #pragma unroll
        for (int j = 0; j < 2; ++j) src[j] = (const T*) a.rows + ((size_t) min(block * TOKENS + r + j, a.tokens - 1) * HS + h) * D + lane * 4;
        #pragma nounroll
        for (int c = 0; c < D; c += PIECE)
        {
            Four<T> v[2][PIECE / 128];
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int i = 0; i < PIECE / 128; ++i) v[j][i] = *(const Four<T>*) (src[j] + c + i * 128);
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int i = 0; i < PIECE / 128; ++i)
                {
                    float4 x = widen(v[j][i]);
                    x.x *= SCALE;
                    x.y *= SCALE;
                    x.z *= SCALE;
                    x.w *= SCALE;
                    if constexpr (HS == H)
                        sum[j] = __fmaf_rn(x.w, x.w, __fmaf_rn(x.z, x.z, __fmaf_rn(x.y, x.y, __fmaf_rn(x.x, x.x, sum[j]))));
                    store((Four<S>*) (tiles + (c / COLS + i * 4 + lane / 8) * TILE + (r + j) * COLS + lane % 8 * 4), x);
                }
        }
        if constexpr (HS == H)
            #pragma unroll
            for (int j = 0; j < 2; ++j)
            {
                float v = sum[j] + across(sum[j]);
                v += hc_xor<8>(v);
                v = sum8(v);
                if (lane == 0) a.rmr[(size_t) (block * TOKENS + r + j) * H + h] = __builtin_amdgcn_rsqf(v * (1.0f / D) + a.eps * (SCALE * SCALE));
            }
    }
}

template <typename S, typename Y, int D>
__global__ __launch_bounds__(DOWN_THREADS) void gr_untile_kernel(RowArgs a)
{
    constexpr bool UPDATE = !std::is_void_v<Y>;
    using Y4 = std::conditional_t<UPDATE, Y, uint2>;
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32, h = blockIdx.x, block = blockIdx.y;
    const S* tiles = (const S*) a.tiles + ((size_t) block * H + h) * TOKENS * D;
    #pragma nounroll
    for (int r = wave * 2; r < TOKENS; r += 16)
    {
        size_t token[2];
        float pending[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            token[j] = min(block * TOKENS + r + j, a.tokens - 1);
            pending[j] = UPDATE ? a.post_prev[token[j] * H + h] : 0.0f;
        }
        #pragma nounroll
        for (int c = 0; c < D; c += PIECE)
        {
            Four<S> v[2][PIECE / 128];
            Y4 y[2][PIECE / 128];
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int i = 0; i < PIECE / 128; ++i)
                {
                    v[j][i] = *(const Four<S>*) (tiles + (c / COLS + i * 4 + lane / 8) * TILE + (r + j) * COLS + lane % 8 * 4);
                    if constexpr (UPDATE) y[j][i] = ((const Y4*) a.y_prev)[(token[j] * D + c + i * 128) / 4 + lane];
                }
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                #pragma unroll
                for (int i = 0; i < PIECE / 128; ++i)
                {
                    float4 x = widen(v[j][i]);
                    x.x *= 1.0f / STREAM_SCALE<S>;
                    x.y *= 1.0f / STREAM_SCALE<S>;
                    x.z *= 1.0f / STREAM_SCALE<S>;
                    x.w *= 1.0f / STREAM_SCALE<S>;
                    if constexpr (UPDATE)
                    {
                        const float4 u = widen(y[j][i]);
                        x.x = __fmaf_rn(pending[j], u.x, x.x);
                        x.y = __fmaf_rn(pending[j], u.y, x.y);
                        x.z = __fmaf_rn(pending[j], u.z, x.z);
                        x.w = __fmaf_rn(pending[j], u.w, x.w);
                    }
                    if (block * TOKENS + r + j < a.tokens) *(float4*) ((float*) a.rows + (token[j] * H + h) * D + c + i * 128 + lane * 4) = x;
                }
        }
    }
}

// Counters of finished streams, zero between launches, shared by the mixes of a device
constexpr int MAX_BLOCKS = 1024;

unsigned* counters(int device)
{
    static std::mutex mu;
    static unsigned* c[32] = {};
    TORCH_CHECK(device >= 0 && device < 32, "gr_prefill: device index");
    std::lock_guard<std::mutex> lk(mu);
    if (!c[device])
    {
        unsigned* n;
        cuda_check(cudaMalloc(&n, sizeof(unsigned) * MAX_BLOCKS));
        cuda_check(cudaMemset(n, 0, sizeof(unsigned) * MAX_BLOCKS));
        c[device] = n;
    }
    return c[device];
}

template <typename S, int D, bool GATES>
void launch(const Args& a, cudaStream_t stream)
{
    const dim3 grid(H, (a.tokens + TOKENS - 1) / TOKENS);
    if (a.y_prev)
    {
        gr_down_kernel<S, D, true, GATES><<<grid, DOWN_THREADS, 0, stream>>>(a);
    }
    else
    {
        gr_down_kernel<S, D, false, GATES><<<grid, DOWN_THREADS, 0, stream>>>(a);
    }
    gr_up_kernel<S, D><<<dim3(D / COLS, (a.tokens + UP_TOKENS - 1) / UP_TOKENS), UP_THREADS, 0, stream>>>(a);
}

template <typename S, int D>
void untile(const RowArgs& a, bool y_half, cudaStream_t stream)
{
    const int blocks = (a.tokens + TOKENS - 1) / TOKENS;
    if (!a.y_prev)
    {
        gr_untile_kernel<S, void, D><<<dim3(H, blocks), DOWN_THREADS, 0, stream>>>(a);
    }
    else if (y_half)
    {
        gr_untile_kernel<S, uint2, D><<<dim3(H, blocks), DOWN_THREADS, 0, stream>>>(a);
    }
    else
    {
        gr_untile_kernel<S, float4, D><<<dim3(H, blocks), DOWN_THREADS, 0, stream>>>(a);
    }
}

bool dense(const at::Tensor& t, int64_t numel) { return t.is_cuda() && t.is_contiguous() && t.numel() == numel; }

int64_t padded(int64_t tokens) { return (tokens + TOKENS - 1) / TOKENS * TOKENS; }

void check_tiles(const at::Tensor& tiles, const at::Tensor& rmr, int64_t tokens, int64_t D)
{
    TORCH_CHECK_FLOAT_HALF(tiles);
    TORCH_CHECK_DTYPE(rmr, kFloat);
    TORCH_CHECK(gr_prefill_supported(tiles.device().index(), D, RANK), "gr_prefill: unsupported shape or device");
    TORCH_CHECK(tokens > 0 && dense(tiles, padded(tokens) * H * D) && dense(rmr, padded(tokens) * H), "gr_prefill: bad tiles");
}

// Whether y_prev is half, or false without one
bool check_pending(const c10::optional<at::Tensor>& y_prev, const c10::optional<at::Tensor>& post_prev, int64_t tokens, int64_t D)
{
    TORCH_CHECK(y_prev.has_value() == post_prev.has_value(), "gr_prefill: pass both of y_prev and post_prev or none");
    if (!y_prev) return false;
    TORCH_CHECK_FLOAT_HALF(y_prev.value());
    TORCH_CHECK_DTYPE(post_prev.value(), kFloat);
    TORCH_CHECK(dense(y_prev.value(), tokens * D) && dense(post_prev.value(), tokens * H), "gr_prefill: bad y_prev or post_prev");
    return y_prev->dtype() == at::kHalf;
}

}

bool gr_prefill_supported(int device, int64_t hidden, int64_t rank)
{
    return hidden == 2048 && rank == RANK && !strncmp(at::cuda::getDeviceProperties(device)->gcnArchName, "gfx11", 5);
}

// Streams to tiles for gr_prefill, padded to a multiple of 64 tokens
void gr_tile
(
    const at::Tensor& streams,                  // (R, H, D) float
    at::Tensor tiles,                           // (padded R * H * D) float or half
    at::Tensor rmr,                             // (padded R * H) float: reciprocal norms, for gr_prefill
    double rms_eps
)
{
    TORCH_CHECK_DTYPE(streams, kFloat);
    TORCH_CHECK(streams.dim() == 3 && streams.size(1) == H && streams.is_contiguous() && streams.is_cuda(), "gr_tile: streams shape");
    const int64_t R = streams.size(0), D = streams.size(2);
    check_tiles(tiles, rmr, R, D);
    const at::cuda::OptionalCUDAGuard device_guard(streams.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const RowArgs a = { streams.data_ptr(), tiles.data_ptr(), (float*) rmr.data_ptr(), nullptr, nullptr, (int) R, (float) rms_eps };
    if (tiles.dtype() == at::kHalf)
    {
        gr_tile_kernel<float, half, H, 2048><<<dim3(H, padded(R) / TOKENS), DOWN_THREADS, 0, stream>>>(a);
    }
    else
    {
        gr_tile_kernel<float, float, H, 2048><<<dim3(H, padded(R) / TOKENS), DOWN_THREADS, 0, stream>>>(a);
    }
    cuda_check(cudaPeekAtLastError());
}

// The streams of tiles, with a pending update of theirs if given
void gr_untile
(
    const at::Tensor& tiles,
    at::Tensor streams,                         // (R, H, D) float out
    const c10::optional<at::Tensor>& y_prev,    // (R, D) float or half
    const c10::optional<at::Tensor>& post_prev  // (R, H) float
)
{
    TORCH_CHECK_DTYPE(streams, kFloat);
    TORCH_CHECK_FLOAT_HALF(tiles);
    TORCH_CHECK(streams.dim() == 3 && streams.size(1) == H && streams.is_contiguous() && streams.is_cuda(), "gr_untile: streams shape");
    const int64_t R = streams.size(0), D = streams.size(2);
    TORCH_CHECK(D == 2048 && R > 0 && dense(tiles, padded(R) * H * D), "gr_untile: bad tiles");
    const bool y_half = check_pending(y_prev, post_prev, R, D);
    const at::cuda::OptionalCUDAGuard device_guard(streams.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const RowArgs a = { streams.data_ptr(), tiles.data_ptr(), nullptr, y_prev ? y_prev->data_ptr() : nullptr,
                        post_prev ? (const float*) post_prev->data_ptr() : nullptr, (int) R, 0.0f };
    if (tiles.dtype() == at::kHalf) untile<half, 2048>(a, y_half, stream);
    else                            untile<float, 2048>(a, y_half, stream);
    cuda_check(cudaPeekAtLastError());
}

void gr_prefill
(
    at::Tensor tiles,                           // (padded R * H * D) float or half: from gr_tile, updated in place if y_prev is given
    at::Tensor rmr,                             // (padded R * H) float: goes with the tiles
    const at::Tensor& down,                     // (RANK, H * D / 32 * 34) uint8: Q8_0 blocks
    const at::Tensor& up,                       // (H * D, RANK / 32 * 34) uint8
    const at::Tensor& norm_w,                   // (H, D) float, includes the + 1
    const c10::optional<at::Tensor>& inject,    // (H, D / 4, H, 4) float: stream, columns / 4, gate, column
    double down_gain,                           // powers of two: the largest weight times its gain should be about 1000
    double up_gain,
    double rms_eps,
    c10::optional<at::Tensor> post,             // (R, H) float out, with inject
    at::Tensor mixed,                           // (R, D) half out
    const c10::optional<at::Tensor>& y_prev,    // (R, D) float or half: deferred hc_apply y
    const c10::optional<at::Tensor>& post_prev, // (R, H) float: its gates
    int64_t slab                                // tokens to a pair of launches, rounded up to a multiple of 64
)
{
    TORCH_CHECK_DTYPE(down, kByte);
    TORCH_CHECK_DTYPE(up, kByte);
    TORCH_CHECK_DTYPE(norm_w, kFloat);
    TORCH_CHECK_DTYPE(mixed, kHalf);
    TORCH_CHECK(mixed.dim() == 2, "gr_prefill: output shape");
    const int64_t R = mixed.size(0), D = mixed.size(1);
    if (!R) return;
    check_tiles(tiles, rmr, R, D);
    TORCH_CHECK(dense(down, RANK * H * D / 32 * 34) && dense(up, RANK * H * D / 32 * 34) && dense(norm_w, H * D) && dense(mixed, R * D),
                "gr_prefill: bad operands");
    TORCH_CHECK(inject.has_value() == post.has_value(), "gr_prefill: pass both of inject and post or none");
    TORCH_CHECK(slab > 0, "gr_prefill: bad slab");
    slab = padded(std::min<int64_t>(slab, MAX_BLOCKS * TOKENS));
    const bool y_half = check_pending(y_prev, post_prev, R, D);
    TORCH_CHECK(!y_prev || mixed.data_ptr() != y_prev->data_ptr(), "gr_prefill: mixed and y_prev must not alias");

    const at::cuda::OptionalCUDAGuard device_guard(mixed.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t room = std::min(slab, padded(R));
    const at::Tensor sums = at::empty({ room * H * SUMS }, rmr.options());
    const at::Tensor t = at::empty({ room * RANK }, mixed.options());
    at::Tensor y;
    if (y_prev) y = at::empty({ room * D }, mixed.options());
    Args a = {};
    a.down = (const Q8Block*) down.data_ptr();
    a.up = (const Q8Block*) up.data_ptr();
    a.norm_w = (const float*) norm_w.data_ptr();
    a.sums = (float*) sums.data_ptr();
    a.t = (half*) t.data_ptr();
    a.done = counters(mixed.device().index());
    a.eps = (float) rms_eps;
    a.down_gain = (float) down_gain;
    a.up_gain = (float) up_gain;
    if (inject)
    {
        TORCH_CHECK_DTYPE(inject.value(), kFloat);
        TORCH_CHECK_DTYPE(post.value(), kFloat);
        TORCH_CHECK(dense(inject.value(), H * H * D) && dense(post.value(), R * H), "gr_prefill: bad inject or post");
        a.inject = (const float*) inject->data_ptr();
    }
    for (int64_t r0 = 0; r0 < R; r0 += slab)
    {
        a.tokens = (int) std::min(slab, R - r0);
        a.tiles = (char*) tiles.data_ptr() + r0 * H * D * tiles.element_size();
        a.rmr = (float*) rmr.data_ptr() + r0 * H;
        a.mixed = (half*) mixed.data_ptr() + r0 * D;
        if (post) a.post = (float*) post->data_ptr() + r0 * H;
        if (y_prev)
        {
            a.y_prev = (const half*) y.data_ptr();
            a.post_prev = (const float*) post_prev->data_ptr() + r0 * H;
            const RowArgs u = { (char*) y_prev->data_ptr() + r0 * D * y_prev->element_size(), y.data_ptr(), nullptr, nullptr, nullptr, a.tokens, 0.0f };
            const dim3 grid(1, padded(a.tokens) / TOKENS);
            if (y_half)
            {
                gr_tile_kernel<half, half, 1, 2048><<<grid, DOWN_THREADS, 0, stream>>>(u);
            }
            else
            {
                gr_tile_kernel<float, half, 1, 2048><<<grid, DOWN_THREADS, 0, stream>>>(u);
            }
        }
        const auto go = [&] (auto s)
        {
            if (inject) launch<decltype(s), 2048, true>(a, stream);
            else        launch<decltype(s), 2048, false>(a, stream);
        };
        if (tiles.dtype() == at::kHalf) go(half());
        else                            go(float());
    }
    cuda_check(cudaPeekAtLastError());
}
