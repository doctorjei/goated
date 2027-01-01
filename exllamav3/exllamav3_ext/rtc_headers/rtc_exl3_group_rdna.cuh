// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

/*

EXL3 matrices times up to eight rows for RDNA3, one launch for all matrices that read the same rows.

- A block owns 128 outputs (a band) and a contiguous slice of the input, in segments of 128. A warp stages a segment for every
  row: x * suh, a 128-point Hadamard transform in registers, rounded to fp16 into LDS.
- While weights stream, a load waits a microsecond or more behind them, whatever its size: a warp issues every load, its first
  codes included, before it uses one.
- A step is two tiles of the input by the upper or the lower four output tiles of the band: two runs of consecutive tiles, which
  a warp reads as whole cache lines. The warps take the slice's steps in turn. A lane needs words that others loaded, so codes
  pass through LDS; those of the next step are requested as soon as they are there.
- The codebook is computed in registers. Packed fp16 dot products accumulate into fp32, 8 outputs x rows to a lane. Lanes that
  share an output add up, then the warps, through LDS, each in a place of its own, in a fixed order after one barrier.
- With a split input, blocks write partial sums, and the last one to finish a row's band (arrival counter, which it resets) adds
  them in a fixed order. One warp per row applies the output transform and svh. No floating-point atomics, no second launch.
- A matrix is split in the same way at every number of rows: the order of the sums does not depend on it, and the rows of a
  verification pass come out bit for bit as they would alone.

*/

#include "rtc_rdna3.cuh"
#include "rtc_hadamard.cuh"
#include "rocm/weights_ahead_args.cuh"
#include "rocm/quant/exl3_group_args.cuh"

namespace exl3_group
{

constexpr float ROTATION = 0.088388347648f;     // 1 / sqrt(128)

typedef _Float16 half4_v __attribute__((ext_vector_type(4)));
typedef float float32_v __attribute__((ext_vector_type(32)));
typedef u32 uint16_v __attribute__((ext_vector_type(16)));
// The same at any word or half word
typedef u32 uint2_w __attribute__((ext_vector_type(2), aligned(4)));
typedef u32 uint2_s __attribute__((ext_vector_type(2), aligned(2)));
typedef u32 uint4_w __attribute__((ext_vector_type(4), aligned(4)));
typedef u16 bf16;

// Global memory: through a generic pointer the compiler emits flat loads, which waits for LDS also wait for
template <typename T> using Global = const __attribute__((address_space(1))) T;

// A register takes its value here: the compiler neither waits for it earlier nor folds what made it into what follows
template <typename V>
RTC_INLINE void pin(V& v) { asm volatile("" : "+v"(v)); }

// A barrier for LDS alone: __syncthreads would also wait for every global load in flight
RTC_INLINE void sync_shared()
{
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Hadamard transform of 128 values, four consecutive ones to a lane
RTC_INLINE void rotate(float4_v& v, int lane)
{
    pin(v);     // products are rounded before the first sums
    const float a = v.x + v.y, b = v.x - v.y, c = v.z + v.w, d = v.z - v.w;
    float r[4] = {a + c, b + d, a - c, b - d};
    rtc_shuffle_had_f4x32(r[0], r[1], r[2], r[3], lane);
    v = float4_v{r[0] * ROTATION, r[1] * ROTATION, r[2] * ROTATION, r[3] * ROTATION};
}

RTC_INLINE float4_v widen(half4_v v) { return float4_v{(float) v.x, (float) v.y, (float) v.z, (float) v.w}; }

// Tiles of 16 x 16 values: 8 * K words read from the most significant bit as one circular bitstream. The 16-bit state of value i
// ends with bit K (i + 1) - 1. Lane l decodes values 8 l .. 8 l + 7, four pairs: pair k is at output (l >> 2) + 8 (k >> 1) and
// inputs 2 (l & 3) + 8 (k & 1) and the next

// The eight states of a lane in 64 bits, most significant first
struct Window { u32 hi, lo; };

template <int K> struct Tile;

template <>
struct Tile<5>
{
    static constexpr int WORDS = 40;
    // The states are bits 40 l - 11 .. 40 l + 39, never at the start of a word. Where the first word is, in bytes, in a tile
    // that lies behind a copy of its last word
    __device__ static __forceinline__ int place(int lane) { return (((40 * lane - 11) >> 5) + 1) * 4; }
    __device__ static __forceinline__ int shift(int lane) { return 32 - ((40 * lane - 11) & 31); }
    struct Part { u32 w[3]; };
    __device__ static __forceinline__ Window window(const Part& p, int shift)
    {
        return {__builtin_amdgcn_alignbit(p.w[0], p.w[1], shift), __builtin_amdgcn_alignbit(p.w[1], p.w[2], shift)};
    }
};

template <>
struct Tile<4>
{
    static constexpr int WORDS = 32;
    // Bits 32 l - 12 .. 32 l + 31
    __device__ static __forceinline__ int place(int lane) { return lane * 4; }
    __device__ static __forceinline__ int shift(int) { return 0; }
    struct Part { u32 w[2]; };
    __device__ static __forceinline__ Window window(const Part& p, int) { return {p.w[0], p.w[1]}; }
};

// The codebook's constants in scalar registers, for a whole kernel: as literals each would lengthen every instruction below
struct Constants
{
    u32 low, low1, high, one, scale, bias;
    RTC_INLINE Constants() :
        low(scalar(0xD12Du)), low1(scalar(0xD12Cu)), high(scalar(0x83DCu)), one(scalar(0x64006400u)), scale(scalar(0x1EEE1EEEu)),
        bias(scalar(0xC931C931u)) {}
private:
    __device__ static __forceinline__ u32 scalar(u32 c)
    {
        u32 s;
        asm("" : "=s"(s) : "0"(c));
        return s;
    }
};

// The numbers of a window's eight states, as four pairs: with a the byte sum of s * 0x83DCD12D (mod 2^32), the single fp16 FMA
// (1024 + a) * 0x1EEE + 0xC931.
//
// The hash takes two full-rate 16-bit multiply-adds, which ignore what lies above a state in its register, so nothing is masked.
// In place: w.high = s * 0x83DC, and then s * 0xD12C + w is the hash, for w holds s and that product. The byte sums, at most
// 1020, are added to the fp16 bits of 1024 by v_sad_u8, and by v_sad_hi_u8 into the high half.
//
// Assembly, because the order matters: the eight states advance in step, so no instruction waits for the one before it, which
// would stall the SIMD for all its warps; the compiler cannot space out assembly itself.
#define HASH_HIGH(p) "v_mad_u16 %[" p "], %[" p "], %[high], 0 op_sel:[0,0,0,1]\n\t"
#define HASH_LOW(p) "v_mad_u32_u16 %[" p "], %[" p "], %[low1], %[" p "]\n\t"
#define HASH_NUMBERS \
    "v_sad_u8 %[p0], %[p0], 0, %[one]\n\t" \
    "v_sad_u8 %[p2], %[p2], 0, %[one]\n\t" \
    "v_sad_u8 %[p4], %[p4], 0, %[one]\n\t" \
    "v_sad_u8 %[p6], %[p6], 0, %[one]\n\t" \
    "v_sad_hi_u8 %[p0], %[p1], 0, %[p0]\n\t" \
    "v_sad_hi_u8 %[p2], %[p3], 0, %[p2]\n\t" \
    "v_sad_hi_u8 %[p4], %[p5], 0, %[p4]\n\t" \
    "v_sad_hi_u8 %[p6], %[p7], 0, %[p6]\n\t" \
    "v_pk_fma_f16 %[p0], %[p0], %[scale], %[bias]\n\t" \
    "v_pk_fma_f16 %[p2], %[p2], %[scale], %[bias]\n\t" \
    "v_pk_fma_f16 %[p4], %[p4], %[scale], %[bias]\n\t" \
    "v_pk_fma_f16 %[p6], %[p6], %[scale], %[bias]"
#define HASH_OPERANDS \
    : [p0] "=&v"(p0), [p1] "=&v"(p1), [p2] "=&v"(p2), [p3] "=&v"(p3), [p4] "=&v"(p4), [p5] "=&v"(p5), [p6] "=&v"(p6), [p7] "=&v"(p7) \
    : [hi] "v"(v.hi), [lo] "v"(v.lo), [low] "s"(k.low), [low1] "s"(k.low1), [high] "s"(k.high), [one] "s"(k.one), [scale] "s"(k.scale), \
      [bias] "s"(k.bias)

template <int K>
RTC_INLINE void numbers(const Window& v, const Constants& k, half2_v (&pair)[4])
{
    u32 p0, p1, p2, p3, p4, p5, p6, p7;
    if constexpr (K == 5)
        // The first state is the high half of hi and starts a register of its own
        asm("v_lshrrev_b32 %[p1], 11, %[hi]\n\t"
            "v_lshrrev_b32 %[p2], 6, %[hi]\n\t"
            "v_lshrrev_b32 %[p3], 1, %[hi]\n\t"
            "v_alignbit_b32 %[p4], %[hi], %[lo], 28\n\t"
            "v_alignbit_b32 %[p5], %[hi], %[lo], 23\n\t"
            "v_alignbit_b32 %[p6], %[hi], %[lo], 18\n\t"
            "v_lshrrev_b32 %[p7], 13, %[lo]\n\t"
            "v_mad_u32_u16 %[p0], %[hi], %[low], 0 op_sel:[1,0,0,0]\n\t"
            HASH_HIGH("p1") HASH_HIGH("p2") HASH_HIGH("p3") HASH_HIGH("p4") HASH_HIGH("p5") HASH_HIGH("p6") HASH_HIGH("p7")
            "v_mad_u16 %[p0], %[hi], %[high], %[p0] op_sel:[1,0,1,1]\n\t"
            HASH_LOW("p1") HASH_LOW("p2") HASH_LOW("p3") HASH_LOW("p4") HASH_LOW("p5") HASH_LOW("p6") HASH_LOW("p7")
            HASH_NUMBERS HASH_OPERANDS);
    else
        asm("v_alignbit_b32 %[p0], %[hi], %[lo], 28\n\t"
            "v_alignbit_b32 %[p1], %[hi], %[lo], 24\n\t"
            "v_alignbit_b32 %[p2], %[hi], %[lo], 20\n\t"
            "v_lshrrev_b32 %[p3], 16, %[lo]\n\t"
            "v_lshrrev_b32 %[p4], 12, %[lo]\n\t"
            "v_lshrrev_b32 %[p5], 8, %[lo]\n\t"
            "v_lshrrev_b32 %[p6], 4, %[lo]\n\t"
            "v_mov_b32 %[p7], %[lo]\n\t"
            HASH_HIGH("p0") HASH_HIGH("p1") HASH_HIGH("p2") HASH_HIGH("p3") HASH_HIGH("p4") HASH_HIGH("p5") HASH_HIGH("p6") HASH_HIGH("p7")
            HASH_LOW("p0") HASH_LOW("p1") HASH_LOW("p2") HASH_LOW("p3") HASH_LOW("p4") HASH_LOW("p5") HASH_LOW("p6") HASH_LOW("p7")
            HASH_NUMBERS HASH_OPERANDS);
    pair[0] = as_half2(p0);
    pair[1] = as_half2(p2);
    pair[2] = as_half2(p4);
    pair[3] = as_half2(p6);
}

// The sum of one of the two outputs of a lane's rows of tile i that the lane stores, over the lanes that share it: even lanes
// have the first output, odd ones the second
template <int T>
RTC_INLINE float gather(const float (&acc)[8][T], int i, int t, int lane)
{
    const bool odd = lane & 1;
    const float lo = acc[2 * i][t], hi = acc[2 * i + 1][t];
    const float s = (odd ? hi : lo) + rtc_dpp<RTC_DPP_QUAD_XOR1>(odd ? lo : hi);
    return s + rtc_dpp<RTC_DPP_QUAD_XOR2>(s);
}
RTC_INLINE int gathered_output(int lane) { return (lane >> 2) + 8 * (lane & 1); }

// True in every lane of the last of `expected` warps to get here, which sees what the others stored before, and resets the counter
RTC_INLINE bool last_arrival(unsigned* counter, int expected)
{
    __threadfence();
    int before = 0;
    if (threadIdx.x % WAVE == 0)
    {
        before = (int) atomicAdd(counter, 1u);
        if (before == expected - 1) atomicExch(counter, 0u);
    }
    const bool last = __builtin_amdgcn_readfirstlane(before) == expected - 1;
    if (last) __threadfence();
    return last;
}

// The convolution of the band's outputs v, one row to a warp. xs: (CONV - 1 + T) x 128 floats of LDS
template <int T>
RTC_INLINE void convolve(const Exl3GroupConv& c, const float4_v& v, int first, int wave, int lane, const uint4_v (&weights)[2],
                                         const uint2_v& bias, const uint2_v (&state)[4], float* xs)
{
    const auto wide = [](u32 w, int i) { return __uint_as_float(i ? w & 0xffff0000u : w << 16); };
    float before[4][CONV];                      // channel, position: what the state held
    if (wave == 0)
        RTC_UNROLL
        for (int i = 0; i < 4; ++i)
        {
            before[i][0] = wide(state[i].x, 0);
            before[i][1] = wide(state[i].x, 1);
            before[i][2] = wide(state[i].y, 0);
            before[i][3] = wide(state[i].y, 1);
            RTC_UNROLL
            for (int k = 1; k < CONV; ++k) xs[(k - 1) * SEG + 4 * lane + i] = before[i][k];
        }
    ((float4_v*) (xs + (CONV - 1 + wave) * SEG))[lane] = v;
    sync_shared();
    float4_v at[CONV];
    RTC_UNROLL
    for (int k = 0; k < CONV; ++k) at[k] = ((const float4_v*) (xs + (wave + k) * SEG))[lane];
    bf16* out = (bf16*) c.out + (u64) wave * c.channels + first + 4 * lane;
    u32 packed[2];
    RTC_UNROLL
    for (int i = 0; i < 4; ++i)
    {
        const uint2_v w = i & 1 ? weights[i >> 1].zw : weights[i >> 1].xy;
        float a = c.bias ? wide(i & 2 ? bias.y : bias.x, i & 1) : 0.0f;
        a = fmaf(wide(w.x, 0), at[0][i], a);
        a = fmaf(wide(w.x, 1), at[1][i], a);
        a = fmaf(wide(w.y, 0), at[2][i], a);
        a = fmaf(wide(w.y, 1), at[3][i], a);
        a *= 1.0f / (1.0f + __expf(-a));
        const u32 b = rtc_f_to_bf16(a);
        packed[i >> 1] = i & 1 ? packed[i >> 1] | b << 16 : b;
    }
    *(uint2_v*) out = uint2_v{packed[0], packed[1]};
    if (wave != 0) return;

    // The state after the rows
    const int size = c.history ? c.state_size : CONV, total = CONV + T;
    const int count = min(size, total), to = size - count, from = total - count;
    bf16* s = (bf16*) c.state + ((u64) *c.slot * c.channels + first + 4 * lane) * c.state_size;
    #pragma nounroll
    for (int j = 0; j < count; ++j)
    {
        const int p = from + j;
        RTC_UNROLL
        for (int i = 0; i < 4; ++i)
        {
            const float x = p == 0 ? before[i][0] : xs[(max(p, 1) - 1) * SEG + 4 * lane + i];
            s[(u64) i * c.state_size + to + j] = rtc_f_to_bf16(x);
        }
    }
}

// Block `block` of a plan. shared: shared_bytes of LDS
template <int K, int T, bool GATED, bool CONVOLVED>
RTC_INLINE void run(const Plan& g, const int block, unsigned char* shared)
{
    weights_mark(g.mark, block);
    typedef Tile<K> Code;
    constexpr int TILE = Code::WORDS * 4;
    constexpr int RUN = 4 * TILE;               // half the tiles of a band and an input tile
    const int lane = threadIdx.x % WAVE;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x) / WAVE, waves = blockDim.x / WAVE;

    int mi = 0;
    while (mi + 1 < g.count && block >= g.part[mi + 1].begin) ++mi;
    const Part a = g.part[mi];
    const int band = (block - a.begin) / a.splits, split = (block - a.begin) % a.splits;
    const int first = split * a.per;
    const int segments = min(g.cols / SEG, first + a.per) - first;

    // Everything the kernel reads is on its way before any of it is used. A warp stages one segment for every row, and finishes
    // one row
    const bool stages = wave < segments;
    const bool conv = CONVOLVED && a.conv >= 0;
    half4_v su, sv;
    uint16_v x;                                 // plain input: two words of halves a row
    float32_v xf, gate;                         // gated input: four values a row
    uint4_v weights[2];
    uint2_v bias, state[4];
    int slot = 0;
    if (wave < T)
    {
        sv = ((const half4_v*) (a.sv + band * SEG))[lane];
        if constexpr (CONVOLVED)
            if (conv)
            {
                const u64 channel = a.conv + band * SEG + 4 * lane;
                const uint4_v* w = (const uint4_v*) ((const bf16*) g.conv.weight + channel * CONV);
                weights[0] = w[0];
                weights[1] = w[1];
                if (g.conv.bias) bias = *(const uint2_v*) ((const bf16*) g.conv.bias + channel);
                if (wave == 0) slot = *g.conv.slot;
            }
    }
    if (stages)
    {
        const int at = (first + wave) * SEG;
        su = ((const half4_v*) (a.su + at))[lane];
        RTC_UNROLL
        for (int t = 0; t < T; ++t)
            if constexpr (GATED)
            {
                const float4_v v = ((const float4_v*) ((const float*) g.x + (u64) t * g.cols + at))[lane];
                const float4_v u = ((const float4_v*) (g.gate + (u64) t * g.cols + at))[lane];
                RTC_UNROLL
                for (int i = 0; i < 4; ++i)
                {
                    xf[4 * t + i] = v[i];
                    gate[4 * t + i] = u[i];
                }
            }
            else
            {
                const uint2_v v = ((const uint2_v*) ((const rtc_half*) g.x + (u64) t * g.cols + at))[lane];
                x[2 * t] = v.x;
                x[2 * t + 1] = v.y;
            }
    }

    // The codes of a step are two runs of four tiles, of neighboring input tiles: whole lines, read past the caches, 8 K bytes
    // a lane. Unit u of the step's 16 K, 16 bytes each, is lane u's in the first load, lane u - 32's in the second; with 5 bits
    // the third takes half units
    const int pairs = segments * 4;             // of input tiles
    const int groups = waves / 2;               // of warps, one for each pair in turn
    const u32 stride = a.stride;
    Global<u8>* codes = (Global<u8>*) a.codes + (u64) (first * 8) * stride + (u64) band * (2 * RUN) + (wave & 1) * RUN;
    const auto offset = [&](int unit) { return (u32) (unit * 16) + (unit >= RUN / 16 ? stride - RUN : 0u); };
    const u32 off0 = offset(lane), off1 = offset(32 + lane), off2 = offset(64) + lane * 8;
    uint4_v c0, c1;
    uint2_v c2;
    const auto load = [&](int pair)
    {
        Global<u8>* p = codes + (u64) pair * (2 * stride);
        c0 = __builtin_nontemporal_load((Global<uint4_v>*) (p + off0));
        c1 = __builtin_nontemporal_load((Global<uint4_v>*) (p + off1));
        if constexpr (K == 5) c2 = __builtin_nontemporal_load((Global<uint2_v>*) (p + off2));
    };
    load(min(wave / 2, pairs - 1));

    _Float16* xs = (_Float16*) shared;
    if (stages)
    {
        pin(su);
        if constexpr (GATED) { pin(xf); pin(gate); }
        else pin(x);
        const float4_v s = widen(su);
        #pragma nounroll
        for (int t = 0; t < T; ++t)
        {
            float4_v v;
            if constexpr (GATED)
                RTC_UNROLL
                for (int i = 0; i < 4; ++i)
                {
                    const float u = gate[4 * t + i];
                    v[i] = xf[4 * t + i] * (u / (1.0f + __expf(-u))) * s[i];
                }
            else
            {
                const half2_v lo = as_half2(x[2 * t]), hi = as_half2(x[2 * t + 1]);
                v = float4_v{(float) lo.x * s.x, (float) lo.y * s.y, (float) hi.x * s.z, (float) hi.y * s.w};
            }
            rotate(v, lane);
            ((half4_v*) (xs + (wave * T + t) * SEG))[lane] = half4_v{(_Float16) v.x, (_Float16) v.y, (_Float16) v.z, (_Float16) v.w};
        }
    }
    if constexpr (CONVOLVED)
        if (conv && wave == 0)
        {
            // After the inputs, for this waits for the slot
            const bf16* s = (const bf16*) g.conv.state + ((u64) slot * g.conv.channels + a.conv + band * SEG + 4 * lane) * g.conv.state_size + g.conv.from;
            RTC_UNROLL
            for (int i = 0; i < 4; ++i) state[i] = *(const uint2_s*) (s + (u64) i * g.conv.state_size);
        }
    sync_shared();

    // Places of the codes in the warp's LDS. Word w of the step lies at word w + w / WORDS + 1. The last word of a tile goes once
    // more before the tile, the last of another load to its own place again
    unsigned char* const staged = shared + (u64) T * SEG * 2 * a.per + (u64) wave * staged_bytes(K);
    const auto place = [](int word) { return (word + word / Code::WORDS + 1) * 4; };
    const auto again = [&](int word) { return (word + 1) % Code::WORDS == 0 ? place(word) - TILE : place(word); };
    const int put0 = place(4 * lane), put1 = place(128 + 4 * lane), put2 = place(256 + 2 * lane);
    const int end0 = again(4 * lane + 3), end1 = again(131 + 4 * lane), end2 = again(257 + 2 * lane);
    const int window = Code::place(lane), shift = Code::shift(lane);
    const Constants constants;

    // Eight sums a lane, over the pairs of the warp's group in their order
    float acc[8][T];
    RTC_UNROLL
    for (int r = 0; r < 8; ++r)
        RTC_UNROLL
        for (int t = 0; t < T; ++t) acc[r][t] = 0.0f;
    #pragma nounroll
    for (int pair = wave / 2; pair < pairs;)
    {
        pin(c0);
        pin(c1);
        if constexpr (K == 5) pin(c2);
        *(uint4_w*) (staged + put0) = c0;
        *(u32*) (staged + end0) = c0.w;
        *(uint4_w*) (staged + put1) = c1;
        *(u32*) (staged + end1) = c1.w;
        if constexpr (K == 5)
        {
            *(uint2_w*) (staged + put2) = c2;
            *(u32*) (staged + end2) = c2.y;
        }
        asm volatile("" ::: "memory");
        const half2_v* in = (const half2_v*) (xs + ((pair >> 2) * T * SEG + (pair & 3) * 32 + 2 * (lane & 3)));
        pair += groups;
        if (pair < pairs) load(pair);

        half2_v xin[T][4];
        RTC_UNROLL
        for (int t = 0; t < T; ++t)
            RTC_UNROLL
            for (int k = 0; k < 4; ++k) xin[t][k] = in[t * (SEG / 2) + 4 * k];
        typename Code::Part part[8];
        RTC_UNROLL
        for (int i = 0; i < 8; ++i) part[i] = *(const typename Code::Part*) (staged + window + i * (TILE + 4));
        RTC_UNROLL
        for (int i = 0; i < 8; ++i)
        {
            half2_v values[4];
            numbers<K>(Code::window(part[i], shift), constants, values);
            RTC_UNROLL
            for (int k = 0; k < 4; ++k)
                RTC_UNROLL
                for (int t = 0; t < T; ++t)
                {
                    float& s = acc[i % 4 * 2 + (k >> 1)][t];
                    s = __builtin_amdgcn_fdot2(values[k], xin[t][i / 4 * 2 + (k & 1)], s, false);
                }
        }
    }
    sync_shared();

    // Lanes that share an output add up; then each pair of warps leaves its sums in a place of its own, and after a barrier they
    // add in the pairs' order, so that the result is deterministic
    float* const sums = (float*) shared;
    RTC_UNROLL
    for (int t = 0; t < T; ++t)
    {
        float* const s = sums + (wave / 2 * T + t) * SEG + (wave & 1) * 64 + gathered_output(lane);
        RTC_UNROLL
        for (int r = 0; r < 4; ++r) s[r * 16] = gather(acc, r, t, lane);
    }
    sync_shared();

    // One warp a row
    if (wave >= T) return;
    float4_v out = {0.0f, 0.0f, 0.0f, 0.0f};
    const float4_v* own = (const float4_v*) (sums + wave * SEG) + lane;
    #pragma nounroll
    for (int p = 0; p < groups; p += 4)
    {
        float4_v part[4];
        RTC_UNROLL
        for (int i = 0; i < 4; ++i) part[i] = own[(p + i) * T * 32];
        RTC_UNROLL
        for (int i = 0; i < 4; ++i)
        {
            out += part[i];
            pin(out);
        }
    }
    if (a.splits > 1)
    {
        // The last block to finish a row's band adds the splits' sums, in their order. A convolution needs all rows of a band in
        // one block
        float4_v* const partials = (float4_v*) a.partials + (band * T + wave) * a.splits * 32 + lane;
        partials[split * 32] = out;
        if (conv)
        {
            __threadfence();
            sync_shared();
            bool* const last = (bool*) shared;
            if (wave == 0)
            {
                const bool l = last_arrival(a.counters + band * T, a.splits);
                if (lane == 0) *last = l;
            }
            sync_shared();
            const bool l = *last;
            sync_shared();
            if (!l) return;
            __threadfence();
        }
        else if (!last_arrival(a.counters + band * T + wave, a.splits)) return;
        out = float4_v{0.0f, 0.0f, 0.0f, 0.0f};
        #pragma nounroll
        for (int p = 0; p < a.splits; p += 4)
        {
            float4_v part[4];
            RTC_UNROLL
            for (int i = 0; i < 4; ++i) part[i] = partials[min(p + i, a.splits - 1) * 32];
            RTC_UNROLL
            for (int i = 0; i < 4; ++i)
            {
                if (p + i < a.splits) out += part[i];
                pin(out);
            }
        }
    }
    rotate(out, lane);
    out *= widen(sv);
    if constexpr (CONVOLVED)
        if (conv)
            return convolve<T>(g.conv, out, a.conv + band * SEG, wave, lane, weights, bias, state, sums + (u64) groups * T * SEG);
    void* to = a.out;
    int first_out = band * SEG;
    if (a.chunk)
    {
        const int c = first_out / a.chunk;
        if (c & 1) to = a.out2;
        first_out = (c >> 1) * a.chunk + first_out % a.chunk;
    }
    const u64 at = (u64) wave * a.out_stride + first_out;
    if (a.out_float) ((float4_v*) ((float*) to + at))[lane] = out;
    else ((half4_v*) ((rtc_half*) to + at))[lane] = half4_v{(_Float16) out.x, (_Float16) out.y, (_Float16) out.z, (_Float16) out.w};
}

}  // namespace exl3_group
