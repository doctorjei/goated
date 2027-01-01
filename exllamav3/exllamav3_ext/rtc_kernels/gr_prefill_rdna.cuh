// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

// hipRTC kernels, all with K_HIDDEN
//   KERNEL_KIND == 0: gr_down_rtc   (K_UPDATE: an update is pending, K_GATES: with the gates of the next one)
//   KERNEL_KIND == 1: gr_up_rtc
//   KERNEL_KIND == 2: gr_tile_rtc   (K_STREAMS, K_ROWS_HALF: type of the rows)
//   KERNEL_KIND == 3: gr_untile_rtc (K_UPDATE, K_ROWS_HALF: type of the update)
//
// Mix of GatedResidual (modules/hyperconnections.py) for prompt passes on the matrix cores of RDNA3, from the Q8_0 blocks of
// GGUF files, in two launches.
//
// The streams, 8192 values a token, are what bounds the mix of thousands of tokens: they are far larger than the caches, and
// the matrix cores need less time than moving them takes. So the first launch reads them once and does everything on the way.
// gr_down_rtc adds the sublayer output that is still pending, writes the streams back, sums their squares and projects
// them down; gr_up_rtc projects up and takes the gated mean.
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

#include "rtc_rdna3.cuh"
#include "rtc_phases_rdna.cuh"
#include "rocm/gr_prefill_args.cuh"

using namespace gr_prompt;

struct gr_prompt::Q8Block { rtc_half d; i8 q[COLS]; };
static_assert(sizeof(Q8Block) == 34);

typedef i16 short2_v __attribute__((ext_vector_type(2)));

// The same lane of the other half of the wave
RTC_INLINE u32 across(u32 v)
{
    return __builtin_amdgcn_permlanex16(0u, v, 0x76543210u, 0xfedcba98u, false, false);
}
RTC_INLINE float across(float v) { return rtc_permlanex16(v); }

// Sum over the eight consecutive lanes that share a token
RTC_INLINE float sum8(float v)
{
    v += rtc_shfl_xor(v, 4);
    v += rtc_shfl_xor(v, 2);
    v += rtc_shfl_xor(v, 1);
    return v;
}

RTC_INLINE float4 widen(uint2 v)
{
    const half2_v a = __builtin_bit_cast(half2_v, v.x), b = __builtin_bit_cast(half2_v, v.y);
    return make_float4((float) a.x, (float) a.y, (float) b.x, (float) b.y);
}
RTC_INLINE float4 widen(float4 v) { return v; }

// Streams in tiles are fp16 times this. They start at a hundredth and stay below a hundred in Qwen4, so that all of their
// values have the full precision of fp16. The norms and gates take them as they are stored
constexpr float STREAM_SCALE = 32.0f;

RTC_INLINE float saturate_half(float x) { return __builtin_fminf(__builtin_fmaxf(x, -65504.0f), 65504.0f); }
RTC_INLINE void store(uint2* p, float4 v)
{
    *p = make_uint2(narrow(saturate_half(v.x), saturate_half(v.y)), narrow(saturate_half(v.z), saturate_half(v.w)));
}

// Scale of a block's codes for expand
RTC_INLINE half2_v code_scale(rtc_half d, float gain)
{
    const _Float16 v = (_Float16) (rtc_h_to_f(d) * (gain * (1.0f / 256.0f)));
    return (half2_v) { v, v };
}

// 16 codes times the scale of their block; a code is converted as 256 times itself
RTC_INLINE half16_t expand(uint4 q, half2_v scale)
{
    const u32 w[4] = { q.x, q.y, q.z, q.w };
    u32 f[8];
    RTC_UNROLL
    for (int i = 0; i < 4; ++i)
    {
        const short2_v lo = __builtin_bit_cast(short2_v, (u32) __builtin_amdgcn_perm(0u, w[i], 0x010c000cu));
        const short2_v hi = __builtin_bit_cast(short2_v, (u32) __builtin_amdgcn_perm(0u, w[i], 0x030c020cu));
        f[2 * i] = __builtin_bit_cast(u32, (half2_v) (__builtin_convertvector(lo, half2_v) * scale));
        f[2 * i + 1] = __builtin_bit_cast(u32, (half2_v) (__builtin_convertvector(hi, half2_v) * scale));
    }
    half16_t r;
    __builtin_memcpy(&r, f, sizeof(r));
    return r;
}

RTC_INLINE uint4 load_codes(const i8* p)
{
    uint4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

// The columns of a stream are tiles in a row
template <int D>
RTC_INLINE rtc_half* tile_at(const Args& a, int block, int h, int step)
{
    return a.tiles + (((u64) block * H + h) * (D / COLS) + step) * TILE;
}

#if KERNEL_KIND == 0

extern "C" __global__ __launch_bounds__(DOWN_THREADS) void gr_down_rtc(Args a)
{
    constexpr int D = K_HIDDEN;
    constexpr bool UPDATE = K_UPDATE, GATES = K_GATES;
    constexpr int STEPS = D / COLS;
    constexpr int TILES = TOKENS / 16;
    __shared__ __attribute__((aligned(16))) rtc_half x_s[2][TOKENS][LDS_COLS];
    __shared__ float scale_s[TOKENS];
    __shared__ bool last_s;

    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const bool upper = lane >= 16;
    const int h = blockIdx.x, block = blockIdx.y;

    // A lane holds four columns of two tokens. Rows past the last token repeat its update and are never read
    const int part = lane % 8 * 4;
    int row[2];
    float pending[2], guess[2];
    uint2* s_at[2];
    const uint2* y_at[2];
    RTC_UNROLL
    for (int j = 0; j < 2; ++j)
    {
        row[j] = wave * 8 + j * 4 + lane / 8;
        const u64 token = min(block * TOKENS + row[j], a.tokens - 1);
        pending[j] = UPDATE ? a.post_prev[token * H + h] * STREAM_SCALE : 0.0f;
        guess[j] = a.rmr[(u64) (block * TOKENS + row[j]) * H + h];
        s_at[j] = (uint2*) (tile_at<D>(a, block, h, 0) + row[j] * COLS + part);
        y_at[j] = (const uint2*) (a.y_prev + (u64) block * STEPS * TILE + row[j] * COLS + part);
    }
    const float4* norm_at = (const float4*) (a.norm_w + h * D + part);
    const float4* inject_at = (const float4*) a.inject + (h * D + part) / 4 * H;
    // The output of a lane. Each half of a wave multiplies with the columns its own lanes hold, so the 16 outputs of the lower
    // half and the 16 of the upper one go in as they are, then crossed over
    const Q8Block* w_at = a.down + ((u64) (wave * 32 + lane) * H + h) * STEPS;

    // All loads run one step ahead
    uint2 s[2];
    float4 norm, inject[H];
    uint2 y[2];
    uint4 q[2];
    rtc_half d;
    const auto fetch = [&] (int step)
    {
        RTC_UNROLL
        for (int j = 0; j < 2; ++j) s[j] = s_at[j][step * (TILE / 4)];
        if constexpr (UPDATE)
            RTC_UNROLL
            for (int j = 0; j < 2; ++j) y[j] = y_at[j][step * (TILE / 4)];
        norm = norm_at[step * (COLS / 4)];
        if constexpr (GATES)
            RTC_UNROLL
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
    float8_t sum[TILES][2];                    // the half's own outputs, the other half's
    RTC_UNROLL
    for (int i = 0; i < 2 * TILES; ++i) sum[i / 2][i % 2] = (float8_t) 0.0f;
    #pragma nounroll
    for (int step = 0; step < STEPS; ++step)
    {
        const int slot = step & 1;
        RTC_UNROLL
        for (int j = 0; j < 2; ++j)
        {
            const float4 v = updated(j);
            if constexpr (UPDATE) store(s_at[j] + step * (TILE / 4), v);
            total[j] = squares(v, total[j]);
            const float4 x = make_float4(v.x * guess[j] * norm.x, v.y * guess[j] * norm.y,
                                         v.z * guess[j] * norm.z, v.w * guess[j] * norm.w);
            if constexpr (GATES)
                RTC_UNROLL
                for (int g = 0; g < H; ++g)
                    gate[j][g] = __fmaf_rn(x.w, inject[g].w, __fmaf_rn(x.z, inject[g].z,
                                 __fmaf_rn(x.y, inject[g].y, __fmaf_rn(x.x, inject[g].x, gate[j][g]))));
            *(uint2*) &x_s[slot][row[j]][part] = make_uint2(narrow(x.x, x.y), narrow(x.z, x.w));
        }
        const uint4 codes[2] = { q[0], q[1] };
        const rtc_half scale = d;
        if (step + 1 < STEPS) fetch(step + 1);
        lds_barrier();

        const half2_v ds = code_scale(scale, a.down_gain);
        RTC_UNROLL
        for (int k = 0; k < 2; ++k)
        {
            half16_t own, other;
            own = expand(codes[k], ds);
            u32 f[8];
            __builtin_memcpy(f, &own, sizeof(f));
            RTC_UNROLL
            for (int i = 0; i < 8; ++i) f[i] = across(f[i]);
            __builtin_memcpy(&other, f, sizeof(f));
            RTC_UNROLL
            for (int i = 0; i < TILES; ++i)
            {
                half16_t x;
                x = lds_fragment(&x_s[slot][i * 16 + lane % 16][k * 16]);
                sum[i][0] = wmma(own, x, sum[i][0]);
                sum[i][1] = wmma(other, x, sum[i][1]);
            }
        }
    }

    // The exact norms, then this stream's share of the outputs
    float* sums = a.sums + ((u64) block * H + h) * TOKENS * SUMS;
    RTC_UNROLL
    for (int j = 0; j < 2; ++j)
    {
        const float r = __builtin_amdgcn_rsqf(sum8(total[j]) * (1.0f / D) + a.eps * (STREAM_SCALE * STREAM_SCALE));
        const float scale = r * __builtin_amdgcn_rcpf(guess[j]);
        RTC_UNROLL
        for (int g = 0; g < H; ++g) gate[j][g] = sum8(gate[j][g]) * scale;
        if (lane % 8 == 0)
        {
            scale_s[row[j]] = scale;
            a.rmr[(u64) (block * TOKENS + row[j]) * H + h] = r;
            if constexpr (GATES)
                *(float4*) (sums + row[j] * SUMS + RANK) = make_float4(gate[j][0], gate[j][1], gate[j][2], gate[j][3]);
        }
    }
    lds_barrier();
    const float unit = __builtin_amdgcn_rcpf(a.down_gain);
    RTC_UNROLL
    for (int i = 0; i < TILES; ++i)
    {
        const int r = i * 16 + lane % 16;
        const float scale = scale_s[r] * unit;
        RTC_UNROLL
        for (int k = 0; k < 2; ++k)
        {
            // The halves of a wave hold every other output: 2 * c + upper
            const bool crossed = upper != (k == 1);
            float v[8];
            RTC_UNROLL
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
    const float* src = a.sums + ((u64) block * H * TOKENS + r) * SUMS;
    #pragma nounroll
    for (int c = 0; c < RANK / 4; c += 16)
    {
        float4 v[4][H];
        RTC_UNROLL
        for (int i = 0; i < 4; ++i)
            RTC_UNROLL
            for (int j = 0; j < H; ++j) v[i][j] = *(const float4*) (src + j * TOKENS * SUMS + c0 + c + i * 4);
        u32 out[8];
        RTC_UNROLL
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
        uint4* dst = (uint4*) (a.t + (u64) t0 * RANK + c0 + c);
        dst[0] = make_uint4(out[0], out[1], out[2], out[3]);
        dst[1] = make_uint4(out[4], out[5], out[6], out[7]);
    }
    if (GATES && c0 == 0 && t0 < a.tokens)
    {
        float4 v[H];
        RTC_UNROLL
        for (int j = 0; j < H; ++j) v[j] = *(const float4*) (src + j * TOKENS * SUMS + RANK);
        const auto gated = [] (float x0, float x1, float x2, float x3) { return 2.0f * sigmoid((x0 + x1 + x2 + x3) * (1.0f / H)); };
        *(float4*) (a.post + (u64) t0 * H) = make_float4(gated(v[0].x, v[1].x, v[2].x, v[3].x), gated(v[0].y, v[1].y, v[2].y, v[3].y),
                                                            gated(v[0].z, v[1].z, v[2].z, v[3].z), gated(v[0].w, v[1].w, v[2].w, v[3].w));
    }
    __syncthreads();
    if (threadIdx.x == 0) clear(&a.done[block]);
}

#elif KERNEL_KIND == 1

// 16 consecutive values of a stream
struct Run
{
    uint4 v[2];
    RTC_INLINE void load(const rtc_half* p)
    {
        v[0] = ((const uint4*) p)[0];
        v[1] = ((const uint4*) p)[1];
    }
    // The values of every other column, 2 * i + upper, of this half of the wave in own and of the other half in other
    RTC_INLINE void split(bool upper, float (&own)[8], float (&other)[8]) const
    {
        const u32 w[8] = { v[0].x, v[0].y, v[0].z, v[0].w, v[1].x, v[1].y, v[1].z, v[1].w };
        const int shift = upper ? 16 : 0;
        RTC_UNROLL
        for (int i = 0; i < 8; ++i)
        {
            own[i] = (float) __builtin_bit_cast(half2_v, w[i] >> shift).x;
            other[i] = (float) __builtin_bit_cast(half2_v, across(w[i]) >> shift).x;
        }
    }
};

extern "C" __global__ __launch_bounds__(UP_THREADS) void gr_up_rtc(Args a)
{
    constexpr int D = K_HIDDEN;
    constexpr int STEPS = D / COLS;
    constexpr int WINDOWS = RANK / 32;
    __shared__ __attribute__((aligned(16))) rtc_half w_s[2][H * COLS][LDS_COLS]; // slot, stream and column, rank
    __shared__ __attribute__((aligned(16))) float norm_s[H][2][16];             // stream, half of the wave, column

    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32;
    const bool upper = lane >= 16;
    const int block = blockIdx.y, step = blockIdx.x, col = step * COLS;
    const int row = block * UP_TOKENS + wave * 16 + lane % 16, token = min(row, a.tokens - 1);

    // The streams load while the gates are computed: each half of the wave 16 columns of its tokens
    Run s[H];
    RTC_UNROLL
    for (int h = 0; h < H; ++h)
        s[h].load(tile_at<D>(a, token / TOKENS, h, step) + token % TOKENS * COLS + (upper ? 16 : 0));
    const float4 rmr = *(const float4*) (a.rmr + (u64) token * H);

    // The weights of a column of a stream to two threads, half a window each
    const int target = threadIdx.x % (H * COLS), part = threadIdx.x / (H * COLS) * 16;
    const int target_row = target / COLS * D + col + target % COLS;
    const float norm = a.norm_w[target_row];
    const Q8Block* w_at = a.up + (u64) target_row * WINDOWS;
    const uint4* t_at = (const uint4*) (a.t + (u64) token * RANK);
    uint4 q, t[4];
    rtc_half d;
    const auto fetch = [&] (int window)
    {
        q = load_codes(w_at[window].q + part);
        d = w_at[window].d;
        RTC_UNROLL
        for (int i = 0; i < 4; ++i) t[i] = t_at[window * 4 + i];
    };
    fetch(0);
    float8_t z[H][2];
    RTC_UNROLL
    for (int i = 0; i < 2 * H; ++i) z[i / 2][i % 2] = (float8_t) 0.0f;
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
        half16_t x[2];
        __builtin_memcpy(&x[0], &t[0], sizeof(half16_t));
        __builtin_memcpy(&x[1], &t[2], sizeof(half16_t));
        if (window + 1 < WINDOWS) fetch(window + 1);
        lds_barrier();
        RTC_UNROLL
        for (int k = 0; k < 2; ++k)
            RTC_UNROLL
            for (int i = 0; i < 2 * H; ++i)
            {
                half16_t w;
                w = lds_fragment(&w_s[slot][i * 16 + lane % 16][k * 16]);
                z[i / 2][i % 2] = wmma(w, x[k], z[i / 2][i % 2]);
            }
    }
    if (threadIdx.x < H * COLS) norm_s[target / COLS][target & 1][target % COLS / 2] = norm * (1.0f / H);
    lds_barrier();

    // Column 2 * i + half of each tile to a lane, as the fragments have them
    const float unit = -1.4426950408889634f * __builtin_amdgcn_rcpf(a.up_gain);
    const float r[H] = { rmr.x, rmr.y, rmr.z, rmr.w };
    float out[16] = {};
    RTC_UNROLL
    for (int h = 0; h < H; ++h)
    {
        float own[8], other[8], v[16];
        s[h].split(upper, own, other);
        RTC_UNROLL
        for (int i = 0; i < 8; ++i)
        {
            v[i] = upper ? other[i] : own[i];
            v[8 + i] = upper ? own[i] : other[i];
        }
        RTC_UNROLL
        for (int i = 0; i < 4; ++i)
        {
            const float4 n = *(const float4*) &norm_s[h][upper][i * 4];
            const float nw[4] = { n.x, n.y, n.z, n.w };
            RTC_UNROLL
            for (int j = 0; j < 4; ++j)
            {
                const int c = i * 4 + j;
                const float g = __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(z[h][c / 8][c % 8] * unit));
                out[c] = __fmaf_rn(g * r[h], v[c] * nw[j], out[c]);
            }
        }
    }
    u32 m[8];
    RTC_UNROLL
    for (int i = 0; i < 4; ++i)
    {
        const u32 k0 = narrow(out[(upper ? 8 : 0) + 2 * i], out[(upper ? 8 : 0) + 2 * i + 1]);
        const u32 o0 = across(narrow(out[(upper ? 0 : 8) + 2 * i], out[(upper ? 0 : 8) + 2 * i + 1]));
        const u32 even = upper ? o0 : k0, odd = upper ? k0 : o0;
        m[2 * i] = (even & 0xffffu) | (odd << 16);
        m[2 * i + 1] = (even >> 16) | (odd & 0xffff0000u);
    }
    if (row < a.tokens)
    {
        uint4* dst = (uint4*) (a.mixed + (u64) token * D + col + (upper ? 16 : 0));
        dst[0] = make_uint4(m[0], m[1], m[2], m[3]);
        dst[1] = make_uint4(m[4], m[5], m[6], m[7]);
    }
}

#else

// Rows to tiles and back. A block takes 64 tokens of a stream in pieces of 16 tokens x 512 columns, a KiB or more in a row on
// either side: long enough for the translations of the pages to pay
constexpr int PIECE = 512;

// Four values of a row
#if K_ROWS_HALF
using T = uint2;
#else
using T = float4;
#endif

#if KERNEL_KIND == 2

// HS: H, the streams, with their norms, or 1, a sublayer output
extern "C" __global__ __launch_bounds__(DOWN_THREADS) void gr_tile_rtc(RowArgs a)
{
    constexpr int HS = K_STREAMS, D = K_HIDDEN;
    constexpr float SCALE = HS == H ? STREAM_SCALE : 1.0f;
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32, h = blockIdx.x, block = blockIdx.y;
    rtc_half* tiles = a.tiles + ((u64) block * HS + h) * TOKENS * D;
    #pragma nounroll
    for (int r = wave * 2; r < TOKENS; r += 16)
    {
        const T* src[2];
        float sum[2] = {};
        RTC_UNROLL
        for (int j = 0; j < 2; ++j) src[j] = (const T*) a.rows + (((u64) min(block * TOKENS + r + j, a.tokens - 1) * HS + h) * D) / 4 + lane;
        #pragma nounroll
        for (int c = 0; c < D; c += PIECE)
        {
            T v[2][PIECE / 128];
            RTC_UNROLL
            for (int j = 0; j < 2; ++j)
                RTC_UNROLL
                for (int i = 0; i < PIECE / 128; ++i) v[j][i] = src[j][(c + i * 128) / 4];
            RTC_UNROLL
            for (int j = 0; j < 2; ++j)
                RTC_UNROLL
                for (int i = 0; i < PIECE / 128; ++i)
                {
                    float4 x = widen(v[j][i]);
                    x.x *= SCALE;
                    x.y *= SCALE;
                    x.z *= SCALE;
                    x.w *= SCALE;
                    if constexpr (HS == H)
                        sum[j] = __fmaf_rn(x.w, x.w, __fmaf_rn(x.z, x.z, __fmaf_rn(x.y, x.y, __fmaf_rn(x.x, x.x, sum[j]))));
                    store((uint2*) (tiles + (c / COLS + i * 4 + lane / 8) * TILE + (r + j) * COLS + lane % 8 * 4), x);
                }
        }
        if constexpr (HS == H)
            RTC_UNROLL
            for (int j = 0; j < 2; ++j)
            {
                float v = sum[j] + across(sum[j]);
                v += rtc_shfl_xor(v, 8);
                v = sum8(v);
                if (lane == 0) a.rmr[(u64) (block * TOKENS + r + j) * H + h] = __builtin_amdgcn_rsqf(v * (1.0f / D) + a.eps * (SCALE * SCALE));
            }
    }
}

#else

extern "C" __global__ __launch_bounds__(DOWN_THREADS) void gr_untile_rtc(RowArgs a)
{
    constexpr int D = K_HIDDEN;
    constexpr bool UPDATE = K_UPDATE;
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32, h = blockIdx.x, block = blockIdx.y;
    const rtc_half* tiles = a.tiles + ((u64) block * H + h) * TOKENS * D;
    #pragma nounroll
    for (int r = wave * 2; r < TOKENS; r += 16)
    {
        u64 token[2];
        float pending[2];
        RTC_UNROLL
        for (int j = 0; j < 2; ++j)
        {
            token[j] = min(block * TOKENS + r + j, a.tokens - 1);
            pending[j] = UPDATE ? a.post_prev[token[j] * H + h] : 0.0f;
        }
        #pragma nounroll
        for (int c = 0; c < D; c += PIECE)
        {
            uint2 v[2][PIECE / 128];
            T y[2][PIECE / 128];
            RTC_UNROLL
            for (int j = 0; j < 2; ++j)
                RTC_UNROLL
                for (int i = 0; i < PIECE / 128; ++i)
                {
                    v[j][i] = *(const uint2*) (tiles + (c / COLS + i * 4 + lane / 8) * TILE + (r + j) * COLS + lane % 8 * 4);
                    if constexpr (UPDATE) y[j][i] = ((const T*) a.y_prev)[(token[j] * D + c + i * 128) / 4 + lane];
                }
            RTC_UNROLL
            for (int j = 0; j < 2; ++j)
                RTC_UNROLL
                for (int i = 0; i < PIECE / 128; ++i)
                {
                    float4 x = widen(v[j][i]);
                    x.x *= 1.0f / STREAM_SCALE;
                    x.y *= 1.0f / STREAM_SCALE;
                    x.z *= 1.0f / STREAM_SCALE;
                    x.w *= 1.0f / STREAM_SCALE;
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

#endif
#endif
