// Copyright (c) 2026 Jei Blanchard and, for what comes from Gufo as described below, the gufo contributors. MIT License

#include <cuda_fp16.h>
#include "head_screen.cuh"
#include <cstring>
#include <ATen/ATen.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "util.h"
#include "util.cuh"
#include "hc_lanes.cuh"
#if defined(USE_ROCM)
    #include "rocm/weights_ahead.cuh"
#else
    struct WeightsMark {};
    __device__ __forceinline__ void weights_mark(const WeightsMark&, int) {}
#endif

/*

The largest logits of an output layer in Q6_K blocks without the others. A sketch of the layer, an eighth of its size, gives
an upper bound for every logit; only the few outputs whose bound reaches the logits already known get theirs computed, with
the arithmetic of the full product. Ported from Gufo (license below), src/families/qwen/qwen4exp_mmq: head_sketch.hpp,
head_screen.hpp and q6k_head_screen.hip.cpp.

Sketch (after RaBitQ, Gao and Long 2024). The rows share a direction u, their mean's, which holds a good part of their norm. A
row w is c u + r, and v = R r its remainder under a fixed random rotation R (rotate). The first code has the sign of each value,
the second says which of +-1 and +-3 is nearer to it in units of the row's root mean square. With s a code of the row and
f = |v|^2 / (s . v)

    w . x = c (u . x) + f s . R x + (v - f s) . R x

Bound. v - f s is orthogonal to v and the rotation makes its direction uniform among those, so the last term is a sum of mean 0
whose tails are at most a normal distribution's with the deviation |v - f s| |x| / sqrt(K - 1). The rotated input is rounded to
PLANES bits with a fixed random offset per column: a second error of mean 0, independent of the first, of terms within
intervals of |f s_j| times the step (Hoeffding). The two together exceed 8.3256 = sqrt(100 ln 2) deviations with a probability of
at most 2^-50 for a row and an input. Only a row that belongs to the result can be lost by an excess. The caller names the
deviations: a draft, which nothing depends on, makes do with a few. ROUNDING, relative to |w| |x|, covers the float arithmetic of
the full product, of the rotations and of the bound itself.

A screen is six launches: the input's codes, a bound for every output (each group of outputs nominates its best estimate), the
exact logits of the nominees, the threshold they set, the exact logits of the outputs whose bound reaches it, and the choice.

*/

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

namespace head_screen_impl
{

constexpr int SUPER_BYTES = 210;        // Q6_K superblock of 256 values
constexpr int GROUP = 256;              // outputs of a block of threads of the screen, one per thread
constexpr int ROTATE_THREADS = 64;
constexpr int SHARDS = 256;             // nominees per input
constexpr int MAX_M = 8;                // inputs per screen
constexpr int MAX_TOP = 64;
constexpr int KEPT = 2048;              // exact logits an input can keep
constexpr int PLANES = 5;
constexpr int INPUT_MAX = (1 << (PLANES - 1)) - 1;
constexpr float ROUNDING = 2e-5f;
constexpr float FAR_VALUE = 0.996f;     // values further than this many root mean squares from 0 take +-3

// A row's coefficients next to a code: f, the length of v / f - s and, for the first code, c (bf16), for the second one |s|.
// Lengths are rounded up
struct Coef
{
    float f;
    uint16_t c;
    uint16_t error;
};

// A sketch, with R the rows rounded up to whole groups: the direction u, the first codes (word w of row r of a group is word
// w % 4 of uint4 256 (w / 4) + r of the group's), R coefficients, the second codes row by row, and R coefficients
template <int K>
struct Sketch
{
    float* direction;
    uint4* first;
    Coef* first_coef;
    uint32_t* second;
    Coef* second_coef;

    __host__ __device__ static size_t padded(int64_t rows) { return (size_t) (rows + GROUP - 1) / GROUP * GROUP; }
    __host__ __device__ static size_t bytes(int64_t rows) { return sizeof(float) * K + padded(rows) * (K / 8 + sizeof(Coef)) * 2; }
    __host__ __device__ Sketch(void* p, int64_t rows)
    {
        direction = (float*) p;
        first = (uint4*) (direction + K);
        first_coef = (Coef*) (first + padded(rows) * (K / 128));
        second = (uint32_t*) (first_coef + padded(rows));
        second_coef = (Coef*) (second + padded(rows) * (K / 32));
    }
};

// An input as the sketch takes it: its rotated values k in PLANES bits (two's complement, a value is k times step) and what
// the bounds need of it. Bit b of the values 32 w to 32 w + 31, w = 4 j + c, at [j][b][c]; and their upper four bits, those of
// values g, g + 4, ..., g + 28, at [j][g][c]
template <int K>
struct Query
{
    uint32_t planes[K / 128][PLANES][4];
    uint32_t high[K / 128][4][4];
    float step;
    int sum;            // of k
    float shared;       // dot product with the shared direction
    float norm;
    float code, input;  // squares of the bound's two terms, per unit of a row
};

// An input as the full product takes it. On RDNA3 (rocm/q6k_wmma.cuh) that is int8 with a scale for every 32 values
#if defined(USE_ROCM)
    #define HEAD_INT8_INPUT 1
#else
    #define HEAD_INT8_INPUT 0
#endif
template <int K>
struct Input
{
#if HEAD_INT8_INPUT
    alignas(16) uint32_t q[K / 32][8];
    float s[K / 32];
#else
    float v[K];
#endif
};

struct Entry
{
    uint32_t row;
    float logit;
};

template <int K>
struct Scratch
{
    unsigned long long best[MAX_M][SHARDS];     // each shard's nominee; zero between screens
    float exact[MAX_M][SHARDS];                 // and its logit
    float threshold[MAX_M];
    unsigned count[MAX_M];                      // of the logits that reach the threshold; more than fit in kept are not all there
    Query<K> query[MAX_M];
    Input<K> input[MAX_M];
    Entry kept[MAX_M][KEPT];
};

// The outputs that take part: those below prefix and from tail up to end. Groups count through both parts, slots are their rows
struct Range
{
    int prefix, tail, end;

    __host__ __device__ int head_groups() const { return (prefix + GROUP - 1) / GROUP; }
    __host__ __device__ int groups() const { return head_groups() + (tail < end ? (end + GROUP - 1) / GROUP - tail / GROUP : 0); }
    // -1 for a slot without an output
    __device__ __forceinline__ int row(int slot) const
    {
        const int g = slot / GROUP, h = head_groups();
        if (g < h) return slot < prefix ? slot : -1;
        const int r = (tail / GROUP + g - h) * GROUP + slot % GROUP;
        return r >= tail && r < end ? r : -1;
    }
};

// Lanes

#if defined(USE_ROCM)
    #define HEAD_UNIFORM const __attribute__((address_space(4)))        // constant during the launch: scalar loads
    __device__ __forceinline__ uint32_t ballot(bool v) { return __builtin_amdgcn_ballot_w32(v); }
    __device__ __forceinline__ uint32_t from_lane(uint32_t v, int lane) { return __builtin_amdgcn_readlane(v, lane); }
#else
    #define HEAD_UNIFORM const
    __device__ __forceinline__ uint32_t ballot(bool v) { return __ballot_sync(0xffffffffu, v); }
    __device__ __forceinline__ uint32_t from_lane(uint32_t v, int lane) { return __shfl_sync(0xffffffffu, v, lane); }
#endif

template <int O>
__device__ __forceinline__ uint32_t lane_xor(uint32_t v) { return __float_as_uint(hc_xor<O>(__uint_as_float(v))); }

template <int O = 16>
__device__ __forceinline__ int lane_sum(int v)
{
    v += (int) lane_xor<O>((uint32_t) v);
    if constexpr (O > 1) return lane_sum<O / 2>(v);
    else return v;
}

template <int O = 16>
__device__ __forceinline__ uint32_t lane_max(uint32_t v)
{
    v = max(v, lane_xor<O>(v));
    if constexpr (O > 1) return lane_max<O / 2>(v);
    else return v;
}

__device__ __forceinline__ float lane_sum(float v) { return hc_xor_sum<1, 32>(v, 0xffffffffu); }

// Order-preserving unsigned image of a float: a larger float, a larger word, and every float above 0
__device__ __forceinline__ uint32_t order(float f)
{
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// The word a row is nominated with: the larger estimate, then the lower row
__device__ __forceinline__ unsigned long long nomination(float v, int row)
{
    return ((unsigned long long) order(v) << 32) | (0xffffffffu - (uint32_t) row);
}
__device__ __forceinline__ int nominated(unsigned long long key) { return (int) (0xffffffffu - (uint32_t) key); }

// Values 32b .. 32b + 31 of an output's row
__device__ __forceinline__ void row_values(const uint8_t* row, int b, float (&v)[32])
{
    const uint8_t* p = row + (b >> 3) * SUPER_BYTES;
    const int n = (b >> 2) & 1, r = b & 3;
    const uint8_t* lo = p + 64 * n + 32 * (r & 1);
    const uint8_t* hi = p + 128 + 32 * n;
    const int8_t* scales = (const int8_t*) p + 192 + 8 * n + 2 * r;
    const float d = __half2float(*(const half*) (p + 208));
    const float s0 = d * scales[0], s1 = d * scales[1];
    #pragma unroll
    for (int j = 0; j < 32; ++j)
    {
        const int code = ((lo[j] >> (4 * (r >> 1))) & 15) | (((hi[j] >> (2 * r)) & 3) << 4);
        v[j] = (j < 16 ? s0 : s1) * (float) (code - 32);
    }
}

// Rotation

// Random bits of column i in draw r (MurmurHash3's finalizer of a counter)
__device__ __forceinline__ uint32_t random_bits(int r, int i)
{
    uint32_t h = (uint32_t) (r * 4096 + i + 1) * 0x9E3779B9u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    h *= 0xC2B2AE35u;
    h ^= h >> 16;
    return h;
}

// The rotated value v of column i, in units of the input's step, rounded up with a probability of its fraction: an error of
// mean 0 for every v
__device__ __forceinline__ int round_input(float v, int i)
{
    const float u = (float) (random_bits(3, i) >> 8) * 0x1p-24f;
    return min((int) floorf(v + u), INPUT_MAX);
}

// 8-point Walsh-Hadamard transform, not normalized
__device__ __forceinline__ void hadamard8(float (&v)[8])
{
    #pragma unroll
    for (int s = 4; s > 0; s >>= 1)
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            if (i & s) continue;
            const float a = v[i], b = v[i + s];
            v[i] = a + b;
            v[i + s] = a - b;
        }
}

// Rotates the K values in shared memory with a block of ROTATE_THREADS: three rounds of random signs and orthonormal 512-point
// Walsh-Hadamard transforms, whose parts are shuffled into each other in between. Behind barriers on both sides
template <int K>
__device__ __forceinline__ void rotate(float (&a)[K])
{
    constexpr int POINTS = 512, PARTS = K / POINTS;
    static_assert(ROTATE_THREADS == POINTS / 8 && K % POINTS == 0, "whole transforms");
    const int tid = threadIdx.x;
    // The thread's i-th value of a step over base-8 digit p
    const auto at = [&](int p, int i)
    {
        const int low = tid & ((1 << (3 * p)) - 1);
        return ((tid >> (3 * p)) << (3 * p + 3)) | (i << (3 * p)) | low;
    };
    constexpr float NORMAL = 0x1.6a09e6p-14f;       // 512^(-3/2), all three transforms' factors
    __syncthreads();
    #pragma unroll
    for (int round = 0; round < 3; ++round)
        #pragma unroll
        for (int p = 2; p >= 0; --p)
        {
            float v[PARTS][8];
            #pragma unroll
            for (int c = 0; c < PARTS; ++c)
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    const int j = c * POINTS + at(p, i);
                    if (p == 2)
                    {
                        const float x = a[round == 0 ? j : j % PARTS * POINTS + j / PARTS];
                        v[c][i] = __uint_as_float(__float_as_uint(x) ^ (random_bits(round, j) & 0x80000000u));
                    }
                    else v[c][i] = a[j];
                }
            // The shuffled values are other threads'
            if (p == 2 && round > 0) __syncthreads();
            #pragma unroll
            for (int c = 0; c < PARTS; ++c)
            {
                hadamard8(v[c]);
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    a[c * POINTS + at(p, i)] = round == 2 && p == 0 ? v[c][i] * NORMAL : v[c][i];
            }
            __syncthreads();
        }
}

// Sums of x and y over a rotation's block of threads (part in shared memory)
__device__ __forceinline__ float2 block_sums(float x, float y, float2 (&part)[2])
{
    x = lane_sum(x);
    y = lane_sum(y);
    if (threadIdx.x % 32 == 0) part[threadIdx.x / 32] = make_float2(x, y);
    __syncthreads();
    const float2 sum = make_float2(part[0].x + part[1].x, part[0].y + part[1].y);
    __syncthreads();
    return sum;
}

// Sketch

// sums [group][column]: each column's sum over the group's rows, a thread per 32 columns
template <int K>
__global__ __launch_bounds__(K / 32) void group_sums_kernel(const uint8_t* __restrict__ w, float* __restrict__ sums, int rows)
{
    float sum[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) sum[j] = 0.0f;
    const int b = threadIdx.x, first = blockIdx.x * GROUP;
    for (int row = first; row < min(first + GROUP, rows); ++row)
    {
        float v[32];
        row_values(w + (size_t) row * (K / 256) * SUPER_BYTES, b, v);
        #pragma unroll
        for (int j = 0; j < 32; ++j) sum[j] += v[j];
    }
    #pragma unroll
    for (int j = 0; j < 32; ++j) sums[(size_t) blockIdx.x * K + b * 32 + j] = sum[j];
}

// The half that is not below v
__device__ __forceinline__ uint16_t half_above(float v)
{
    const half h = __float2half(v);
    uint16_t bits;
    memcpy(&bits, &h, sizeof(bits));
    return __half2float(h) < v ? bits + 1 : bits;
}
__device__ __forceinline__ float half_bits(uint16_t bits)
{
    half h;
    memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

// A row's codes and coefficients, a block of threads per row. flags[0]: a row too large or too small to square, flags[1]: a row
// that is not zero
template <int K>
__global__ __launch_bounds__(ROTATE_THREADS) void encode_kernel(const uint8_t* __restrict__ w, void* __restrict__ sketch, int rows, int* __restrict__ flags)
{
    constexpr int B = K / 32;
    __shared__ float a[K];
    __shared__ float2 part[2];
    const Sketch<K> sk(sketch, rows);
    const int row = blockIdx.x, tid = threadIdx.x;
    float shared = 0.0f, whole = 0.0f;
    for (int b = tid; b < B; b += ROTATE_THREADS)
    {
        float v[32];
        row_values(w + (size_t) row * (K / 256) * SUPER_BYTES, b, v);
        #pragma unroll
        for (int j = 0; j < 32; ++j)
        {
            a[b * 32 + j] = v[j];
            shared += v[j] * sk.direction[b * 32 + j];
            whole += v[j] * v[j];
        }
    }
    const float2 sums = block_sums(shared, whole, part);
    // The stored c is what the remainder leaves out
    const uint32_t c = (__float_as_uint(sums.x) + 0x8000u) & 0xffff0000u;
    for (int i = tid; i < K; i += ROTATE_THREADS) a[i] -= __uint_as_float(c) * sk.direction[i];
    rotate(a);
    float square = 0.0f, one = 0.0f;
    for (int i = tid; i < K; i += ROTATE_THREADS)
    {
        square += a[i] * a[i];
        one += fabsf(a[i]);
    }
    const float2 s = block_sums(square, one, part);
    const float step = FAR_VALUE * sqrtf(s.x / K);
    float dot = 0.0f, codes = 0.0f;
    for (int i = tid; i < K; i += ROTATE_THREADS)
    {
        const float m = fabsf(a[i]) >= step ? 3.0f : 1.0f;
        dot += m * fabsf(a[i]);
        codes += m * m;
    }
    const float2 t = block_sums(dot, codes, part);
    uint32_t* first = (uint32_t*) sk.first;
    for (int word = tid; word < B; word += ROTATE_THREADS)
    {
        uint32_t sign = 0, near = 0;
        #pragma unroll
        for (int i = 0; i < 32; ++i)
        {
            const float v = a[32 * word + i];
            const uint32_t up = v >= 0.0f, far_ = fabsf(v) >= step;
            sign |= up << i;
            near |= (uint32_t) (far_ == up) << i;       // the code 2 (2 up - 1) + (2 bit - 1): -3, -1, 1, 3
        }
        first[(((size_t) (row / GROUP) * (K / 128) + word / 4) * GROUP + row % GROUP) * 4 + word % 4] = sign;
        sk.second[(size_t) row * B + word] = near;
    }
    if (tid == 0)
    {
        const bool some = s.x > 0.0f;
        const float f1 = some ? s.x / s.y : 0.0f, f2 = some ? s.x / t.x : 0.0f;
        // |v / f - s|^2 = |s|^2 - |v / f|^2
        const float e1 = some ? sqrtf(fmaxf((float) K - s.x / (f1 * f1), 0.0f)) : 0.0f;
        const float e2 = some ? sqrtf(fmaxf(t.y - s.x / (f2 * f2), 0.0f)) : 0.0f;
        Coef k1, k2;
        k1.f = f1; k1.c = (uint16_t) (c >> 16); k1.error = half_above(e1 * 1.0001f);
        k2.f = f2; k2.c = half_above(sqrtf(t.y) * 1.0001f); k2.error = half_above(e2 * 1.0001f);
        sk.first_coef[row] = k1;
        sk.second_coef[row] = k2;
        if (!(sums.y < 1e30f) || (sums.y > 0.0f && sums.y < 1e-24f)) atomicOr(&flags[0], 1);
        if (sums.y > 0.0f) atomicOr(&flags[1], 1);
    }
}

// Screen

__device__ __forceinline__ float load(half v) { return __half2float(v); }
__device__ __forceinline__ float load(float v) { return v; }

// An input for the full product and, rotated and rounded, for the sketch; a block of threads per input
template <int K, typename TX>
__global__ __launch_bounds__(ROTATE_THREADS) void prepare_kernel(const TX* __restrict__ x, const float* __restrict__ direction, Scratch<K>* __restrict__ scratch, const float sigmas)
{
    constexpr int B = K / 32;
    __shared__ float a[K];
    __shared__ float2 part[2];
    const int tid = threadIdx.x;
    x += (size_t) blockIdx.x * K;
    Input<K>& in = scratch->input[blockIdx.x];
    float shared = 0.0f, square = 0.0f;
    for (int b = tid; b < B; b += ROTATE_THREADS)
    {
        float v[32];
        #pragma unroll
        for (int j = 0; j < 32; ++j) v[j] = load(x[b * 32 + j]);
#if HEAD_INT8_INPUT
        // As quant_act does
        float mx = 0.0f;
        #pragma unroll
        for (int j = 0; j < 32; ++j) mx = fmaxf(mx, fabsf(v[j]));
        const float inv = mx > 0.0f ? 127.0f / mx : 0.0f, s = mx > 0.0f ? mx / 127.0f : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            uint32_t word = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const int q = (int8_t) __float2int_rn(v[4 * i + j] * inv);
                word |= (uint32_t) (q & 255) << (8 * j);
                v[4 * i + j] = s * (float) q;
            }
            in.q[b][i] = word;
        }
        in.s[b] = s;
#endif
        #pragma unroll
        for (int j = 0; j < 32; ++j)
        {
#if !HEAD_INT8_INPUT
            in.v[b * 32 + j] = v[j];
#endif
            a[b * 32 + j] = v[j];
            shared += v[j] * direction[b * 32 + j];
            square += v[j] * v[j];
        }
    }
    const float2 whole = block_sums(shared, square, part);
    rotate(a);
    float top = 0.0f;
    for (int i = tid; i < K; i += ROTATE_THREADS) top = fmaxf(top, fabsf(a[i]));
    top = hc_xor_max<1, 32>(top, 0xffffffffu);
    if (tid % 32 == 0) part[tid / 32].x = top;
    __syncthreads();
    top = fmaxf(part[0].x, part[1].x);
    __syncthreads();
    const float step = top / (float) INPUT_MAX;
    const float inverse = step > 0.0f ? 1.0f / step : 0.0f;
    Query<K>& q = scratch->query[blockIdx.x];
    int sum = 0;
    for (int word = tid; word < B; word += ROTATE_THREADS)
    {
        uint32_t planes[PLANES], high[4];
        #pragma unroll
        for (int b = 0; b < PLANES; ++b) planes[b] = 0;
        #pragma unroll
        for (int g = 0; g < 4; ++g) high[g] = 0;
        #pragma unroll
        for (int i = 0; i < 32; ++i)
        {
            const int k = round_input(a[32 * word + i] * inverse, 32 * word + i);
            sum += k;
            #pragma unroll
            for (int b = 0; b < PLANES; ++b) planes[b] |= ((uint32_t) (k >> b) & 1u) << i;
            high[i % 4] |= ((uint32_t) (k >> 1) & 15u) << (i / 4 * 4);
        }
        #pragma unroll
        for (int b = 0; b < PLANES; ++b) q.planes[word / 4][b][word % 4] = planes[b];
        #pragma unroll
        for (int g = 0; g < 4; ++g) q.high[word / 4][g][word % 4] = high[g];
    }
    const float total = block_sums((float) sum, 0.0f, part).x;
    if (tid) return;
    // Values that are not finite make every bound NaN or infinite: all outputs are candidates
    q.step = step;
    q.sum = (int) total;
    q.shared = whole.x;
    q.norm = sqrtf(whole.y) * 1.0001f;
    q.code = sigmas * sigmas * whole.y * 1.0002f / (float) (K - 1);
    q.input = sigmas * sigmas * 0.25f * step * step;
}

// What a row's bound adds to f times its code's estimate, over f: error is |v / f - s|, length |s|
template <int K>
__device__ __forceinline__ float slack(const Query<K>& q, float error, float length)
{
    return sqrtf(error * error * q.code + length * length * q.input) + ROUNDING * length * q.norm;
}

// The part of a row's logit along the shared direction, and its rounding
template <int K>
__device__ __forceinline__ float2 along(const Query<K>& q, const Coef& coef)
{
    const float c = __uint_as_float((uint32_t) coef.c << 16);
    return make_float2(c * q.shared, ROUNDING * fabsf(c) * q.norm);
}

#if defined(USE_ROCM)
// n += the set bits of x & plane. One unit the compiler cannot take apart: from the expression it schedules every AND before
// the counts and spills
__device__ __forceinline__ void count_bits(uint32_t x, uint32_t plane, int& n)
{
    uint32_t both;
    asm("v_and_b32_e32 %1, %2, %3\n\tv_bcnt_u32_b32 %0, %1, %0" : "+v"(n), "=&v"(both) : "s"(plane), "v"(x));
}

// n += the products of x's eight four-bit values (unsigned) and y's (signed)
__device__ __forceinline__ void dot_nibbles(uint32_t x, uint32_t y, int& n)
{
    asm("v_dot8_i32_iu4 %0, %1, %2, %0 neg_lo:[0,1,0]" : "+v"(n) : "v"(x), "s"(y));
}
#endif

// Bounds of the M prepared inputs from the first codes, written to out [M][slot], a thread per output. Each warp nominates its
// best output by the estimate
template <int K, int M>
__global__ __launch_bounds__(GROUP) void screen_kernel(void* __restrict__ sketch, const int rows, const Range range, float* __restrict__ out, Scratch<K>* __restrict__ scratch, const WeightsMark mark)
{
    weights_mark(mark, blockIdx.x);
    constexpr int STEPS = K / 128;
    const int slot = blockIdx.x * GROUP + threadIdx.x, row = range.row(slot), slots = gridDim.x * GROUP;
    const int from = blockIdx.x < range.head_groups() ? blockIdx.x : range.tail / GROUP + blockIdx.x - range.head_groups();
    const Sketch<K> sk(sketch, rows);
    const uint4* at = sk.first + (size_t) from * STEPS * GROUP + threadIdx.x;
    const Coef coef = sk.first_coef[from * GROUP + threadIdx.x];
    // The loop's body stays below the 32 KB instruction cache of RDNA3
    constexpr int CHUNK = M <= 3 ? STEPS : STEPS / 4;
    static_assert(STEPS % CHUNK == 0, "whole chunks");
    int low[M], high[M];
    #pragma unroll
    for (int t = 0; t < M; ++t) low[t] = high[t] = 0;
    #pragma nounroll
    for (int first = 0; first < STEPS; first += CHUNK)
    {
        uint32_t c[CHUNK][4];
        #pragma unroll
        for (int j = 0; j < CHUNK; ++j)
        {
#if defined(USE_ROCM)
            // Once a pass: not worth a place in a cache
            const auto v = __builtin_nontemporal_load((const __attribute__((address_space(1))) uint32_t (__attribute__((ext_vector_type(4)))*)) (at + (first + j) * GROUP));
#else
            const uint4 v = at[(first + j) * GROUP];
#endif
            c[j][0] = v.x; c[j][1] = v.y; c[j][2] = v.z; c[j][3] = v.w;
        }
        #pragma unroll
        for (int j = 0; j < CHUNK; ++j)
        {
#if defined(USE_ROCM)
            // The input's low bits are counted, its upper four summed by dot products: bits g, g + 4, ... of each word as eight
            // four-bit values
            uint32_t ones[4][4];
            #pragma unroll
            for (int g = 0; g < 4; ++g)
                #pragma unroll
                for (int i = 0; i < 4; ++i) ones[g][i] = (c[j][i] >> g) & 0x11111111u;
            #pragma unroll
            for (int t = 0; t < M; ++t)
            {
                const auto* q = (HEAD_UNIFORM Query<K>*) &scratch->query[t];
                #pragma unroll
                for (int i = 0; i < 4; ++i) count_bits(c[j][i], q->planes[first + j][0][i], low[t]);
                #pragma unroll
                for (int g = 0; g < 4; ++g)
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) dot_nibbles(ones[g][i], q->high[first + j][g][i], high[t]);
            }
#else
            #pragma unroll
            for (int t = 0; t < M; ++t)
            {
                const auto* q = (HEAD_UNIFORM Query<K>*) &scratch->query[t];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    low[t] += __popc(c[j][i] & q->planes[first + j][0][i]);
                    #pragma unroll
                    for (int b = 1; b < PLANES; ++b)
                        high[t] += (b == PLANES - 1 ? -(1 << (b - 1)) : 1 << (b - 1)) * __popc(c[j][i] & q->planes[first + j][b][i]);
                }
            }
#endif
        }
    }
    const float error = half_bits(coef.error);
    #pragma unroll
    for (int t = 0; t < M; ++t)
    {
        const Query<K>& q = scratch->query[t];
        const float dot = q.step * (float) (2 * (2 * high[t] + low[t]) - q.sum);
        const float2 shared = along(q, coef);
        unsigned long long best = 0;
        if (row >= 0)
        {
            const float v = coef.f * dot + shared.x;
            if (v == v) best = nomination(v, row);
        }
        out[(size_t) t * slots + slot] = row >= 0 ? coef.f * (dot + slack(q, error, sqrtf((float) K))) + (shared.x + shared.y) : -INFINITY;
        // The warp's largest: the maximum of the upper words, then of the lower ones of the lanes that have it
        const uint32_t mine = (uint32_t) (best >> 32), upper = lane_max(mine);
        const uint32_t lower = lane_max(mine == upper ? (uint32_t) best : 0u);
        if (threadIdx.x % 32 == 0 && upper)
            atomicMax(&scratch->best[t][(slot / 32) % SHARDS], ((unsigned long long) upper << 32) | lower);
    }
}

// The inputs among inputs (bit t for input t, the same in every lane) whose bound of a row from both codes reaches their
// threshold too, for a warp. The first code's sum is taken back from the row's first bound
template <int K>
__device__ __forceinline__ uint32_t second_screen(const Sketch<K>& sk, const float* __restrict__ bounds, const Scratch<K>* __restrict__ scratch,
                                                  size_t slots, int slot, int row, uint32_t inputs, int lane)
{
    constexpr int B = K / 32, WORDS = (B + 31) / 32;
    const uint32_t* codes = sk.second + (size_t) row * B;
    uint32_t bits[WORDS];
    #pragma unroll
    for (int i = 0; i < WORDS; ++i) bits[i] = lane + 32 * i < B ? codes[lane + 32 * i] : 0u;
    const Coef one = sk.first_coef[row], two = sk.second_coef[row];
    uint32_t kept = 0;
    for (uint32_t left = inputs; left; left &= left - 1)
    {
        const int t = __ffs((int) left) - 1;
        const Query<K>& q = scratch->query[t];
        int s = 0;
        #pragma unroll
        for (int i = 0; i < WORDS; ++i)
        {
            const int w = min(lane + 32 * i, B - 1);
            #pragma unroll
            for (int b = 0; b < PLANES; ++b)
                s += (b == PLANES - 1 ? -(1 << b) : 1 << b) * __popc(bits[i] & q.planes[w / 4][b][w % 4]);
        }
        s = 2 * lane_sum(s) - q.sum;
        const float2 shared = along(q, one);
        const float whole = shared.x + shared.y;
        const float first = one.f > 0.0f ? (bounds[t * slots + slot] - whole) / one.f - slack(q, half_bits(one.error), sqrtf((float) K)) : 0.0f;
        const float bound = two.f * (2.0f * first + q.step * (float) s + slack(q, half_bits(two.error), half_bits(two.c))) + whole;
        if (!(bound < scratch->threshold[t])) kept |= 1u << t;
    }
    return kept;
}

// Exact logits. A lane takes the 32 values of every 32nd block of its place; lane 4t ends with input t's logit
template <int K, int M>
struct Exact
{
    static constexpr int B = K / 32, OWN = (B + 31) / 32;
    struct Shared
    {
        float scale[M][B], part[M][B];
    };
    int lane;
#if HEAD_INT8_INPUT
    typedef uint32_t words __attribute__((ext_vector_type(4)));
    typedef uint32_t words_a2 __attribute__((ext_vector_type(4), aligned(2)));
    words q[M][OWN][2];
#else
    const Input<K>* x;
#endif

    __device__ __forceinline__ void load(const Input<K>* in, Shared& sh)
    {
        lane = threadIdx.x % 32;
#if HEAD_INT8_INPUT
        #pragma unroll
        for (int t = 0; t < M; ++t)
            #pragma unroll
            for (int i = 0; i < OWN; ++i)
            {
                const int b = min(lane + 32 * i, B - 1);
                q[t][i][0] = ((const words*) in[t].q[b])[0];
                q[t][i][1] = ((const words*) in[t].q[b])[1];
                sh.scale[t][b] = in[t].s[b];
            }
#else
        x = in;
#endif
    }

    __device__ __forceinline__ float logits(const uint8_t* __restrict__ w, int row, Shared& sh) const
    {
        const uint8_t* p0 = w + (size_t) row * (K / 256) * SUPER_BYTES;
#if HEAD_INT8_INPUT
        // The products and the order of gemm in rocm/q6k_wmma.cuh: four sums over every fourth half superblock
        #pragma unroll
        for (int i = 0; i < OWN; ++i)
        {
            const int b = min(lane + 32 * i, B - 1);
            const uint8_t* p = p0 + (b >> 3) * SUPER_BYTES;
            const int n = (b >> 2) & 1, r = b & 3;
            const words_a2 *lo = (const words_a2*) (p + 64 * n + 32 * (r & 1)), *hi = (const words_a2*) (p + 128 + 32 * n);
            const int8_t* scales = (const int8_t*) p + 192 + 8 * n + 2 * r;
            const float d = __half2float(*(const half*) (p + 208)), s0 = d * scales[0], s1 = d * scales[1];
            int c[M][2];
            #pragma unroll
            for (int t = 0; t < M; ++t) c[t][0] = c[t][1] = 0;
            #pragma unroll
            for (int h = 0; h < 2; ++h)
            {
                const words u = ((lo[h] >> (uint32_t) (4 * (r >> 1))) & 0x0F0F0F0Fu) | (((hi[h] >> (uint32_t) (2 * r)) & 0x03030303u) << 4u);
                const words s = (u & 0x1F1F1F1Fu) | ((((u >> 5u) & 0x01010101u) ^ 0x01010101u) * 0xE0u);        // u - 32
                #pragma unroll
                for (int t = 0; t < M; ++t)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) c[t][h] = __builtin_amdgcn_sudot4(true, (int) s[j], true, (int) q[t][i][h][j], c[t][h], false);
            }
            #pragma unroll
            for (int t = 0; t < M; ++t) sh.part[t][b] = fmaf(s0, (float) c[t][0], s1 * (float) c[t][1]);
        }
        __syncthreads();
        float acc = 0.0f;
        const int t = lane >> 2;
        if (t < M)
            for (int u = lane & 3; u < B / 4; u += 4)
                #pragma unroll
                for (int r = 0; r < 4; ++r) acc = fmaf(sh.scale[t][4 * u + r], sh.part[t][4 * u + r], acc);
        const float a2 = hc_xor<2>(acc);
        const float sum = acc + hc_xor<1>(acc) + a2 + hc_xor<1>(a2);
        __syncthreads();
        return sum;
#else
        float sum[M];
        #pragma unroll
        for (int t = 0; t < M; ++t) sum[t] = 0.0f;
        #pragma unroll
        for (int i = 0; i < OWN; ++i)
        {
            const int b = lane + 32 * i;
            if (b >= B) continue;
            float u[32];
            row_values(p0, b, u);
            #pragma unroll
            for (int t = 0; t < M; ++t)
                #pragma unroll
                for (int j = 0; j < 32; ++j) sum[t] += u[j] * x[t].v[32 * b + j];
        }
        float mine = 0.0f;
        #pragma unroll
        for (int t = 0; t < M; ++t)
        {
            const float s = lane_sum(sum[t]);
            if (t == lane >> 2) mine = s;
        }
        return mine;
#endif
    }
};

// Block (s, t): the exact logit of shard s's nominee for input t, -inf for none or one that is not finite. Clears the shard
template <int K>
__global__ __launch_bounds__(32) void nominee_kernel(const uint8_t* __restrict__ w, Scratch<K>* __restrict__ scratch)
{
    __shared__ typename Exact<K, 1>::Shared sh;
    const int s = blockIdx.x, t = blockIdx.y;
    const unsigned long long key = scratch->best[t][s];
    float v = -INFINITY;
    if (key)
    {
        Exact<K, 1> exact;
        exact.load(&scratch->input[t], sh);
        v = exact.logits(w, nominated(key), sh);
    }
    if (threadIdx.x == 0)
    {
        scratch->best[t][s] = 0;
        scratch->exact[t][s] = isfinite(v) ? v : -INFINITY;
    }
}

// Block t: input t's threshold, the top-th largest logit of its nominees (-inf when fewer are finite)
template <int K>
__global__ __launch_bounds__(SHARDS) void threshold_kernel(Scratch<K>* __restrict__ scratch, const int top)
{
    __shared__ float e[SHARDS];
    const int t = blockIdx.x, i = threadIdx.x;
    e[i] = scratch->exact[t][i];
    __syncthreads();
    const float v = e[i];
    int rank = 0;
    for (int j = 0; j < SHARDS; ++j) rank += e[j] > v || (e[j] == v && j < i);
    if (rank == top - 1)
    {
        scratch->threshold[t] = v;
        scratch->count[t] = 0;
    }
}

// The exact logits of the outputs whose bounds reach an input's threshold (or are NaN), kept when they reach it too. A warp per
// 32 slots computes the candidates of every input one after the other, each for all of them: neighbouring inputs share many
template <int K, int M>
__global__ __launch_bounds__(32) void rescore_kernel
(
    const uint8_t* __restrict__ w,
    void* __restrict__ sketch,
    const int rows,
    const Range range,
    const float* __restrict__ bounds,
    Scratch<K>* __restrict__ scratch,
    const bool wide
)
{
    __shared__ typename Exact<K, M>::Shared sh;
    const int lane = threadIdx.x, slots = gridDim.x * 32;
    // Many candidates are most of them low (common) tokens: warps take slots spread over the whole head. Few are found faster in
    // neighbouring slots
    const int slot = wide ? blockIdx.x + lane * gridDim.x : 32 * blockIdx.x + lane;
    uint32_t inputs = 0;
    #pragma unroll
    for (int t = 0; t < M; ++t)
        inputs |= (uint32_t) !(bounds[(size_t) t * slots + slot] < scratch->threshold[t]) << t;
    const int row = range.row(slot);
    if (row < 0) inputs = 0;
    uint32_t pending = ballot(inputs != 0);
    if (!pending) return;
    const Sketch<K> sk(sketch, rows);
    Exact<K, M> exact;
    exact.load(scratch->input, sh);
    #pragma nounroll
    while (pending)
    {
        const int at = __ffs((int) pending) - 1;
        pending &= pending - 1;
        const int r = (int) from_lane((uint32_t) row, at), sl = (int) from_lane((uint32_t) slot, at);
        const uint32_t of = second_screen(sk, bounds, scratch, slots, sl, r, from_lane(inputs, at), lane);
        if (!of) continue;
        const float v = exact.logits(w, r, sh);
        const int t = lane >> 2;
        if ((lane & 3) == 0 && t < M && ((of >> t) & 1u) && isfinite(v) && v >= scratch->threshold[t])
        {
            const unsigned n = atomicAdd(&scratch->count[t], 1u);
            if (n < KEPT)
            {
                Entry e;
                e.row = (uint32_t) r;
                e.logit = v;
                scratch->kept[t][n] = e;
            }
        }
    }
}

// The top largest of the kept logits in order, ties to the lower output. none stands in the places without one: all of them when
// not every logit found room and there is no place for values, which tells the caller
template <int K>
__global__ __launch_bounds__(256) void choose_kernel
(
    const Scratch<K>* __restrict__ scratch,
    const int top,
    const float scale,
    float* __restrict__ values,             // (M, top) or null
    int64_t* __restrict__ indices,          // (M, top)
    const int64_t none
)
{
    __shared__ Entry e[KEPT];
    const int t = blockIdx.x;
    unsigned n = scratch->count[t];
    if (n > KEPT) n = values ? KEPT : 0;
    for (int k = threadIdx.x; k < top; k += 256)
        if (k >= n)
        {
            indices[t * top + k] = none;
            if (values) values[t * top + k] = -INFINITY;
        }
    for (unsigned i = threadIdx.x; i < n; i += 256) e[i] = scratch->kept[t][i];
    __syncthreads();
    for (unsigned i = threadIdx.x; i < n; i += 256)
    {
        const Entry m = e[i];
        int rank = 0;
        for (unsigned j = 0; j < n && rank < top; ++j) rank += e[j].logit > m.logit || (e[j].logit == m.logit && e[j].row < m.row);
        if (rank < top)
        {
            indices[t * top + rank] = m.row;
            if (values) values[t * top + rank] = m.logit * scale;
        }
    }
}

template <int K, int M, typename TX>
static void launch
(
    const uint8_t* w, void* sketch, void* scratch, const TX* x, int rows, const Range& range, int m, int top, float sigmas,
    float scale, float* values, int64_t* indices, int64_t none, int device, cudaStream_t stream
)
{
    if constexpr (M > 1)
        if (m < M) return launch<K, M - 1, TX>(w, sketch, scratch, x, rows, range, m, top, sigmas, scale, values, indices, none, device, stream);
    Scratch<K>* s = (Scratch<K>*) scratch;
    float* bounds = (float*) (s + 1);
    prepare_kernel<K, TX><<<M, ROTATE_THREADS, 0, stream>>>(x, (const float*) sketch, s, sigmas);
    WeightsMark mark = {};
#if defined(USE_ROCM)
    // The first codes of the outputs that take part
    const uint4* codes = Sketch<K>(sketch, rows).first;
    constexpr size_t PER_GROUP = GROUP * (K / 8);
    const int h = range.head_groups();
    const WeightsRange read[] = {{codes, h * PER_GROUP}, {(const char*) codes + range.tail / GROUP * PER_GROUP, (range.groups() - h) * PER_GROUP}};
    mark = weights_ahead_read(device, read, range.groups() > h ? 2 : 1);
#endif
    screen_kernel<K, M><<<range.groups(), GROUP, 0, stream>>>(sketch, rows, range, bounds, s, mark);
    nominee_kernel<K><<<dim3(SHARDS, M), 32, 0, stream>>>(w, s);
    threshold_kernel<K><<<M, SHARDS, 0, stream>>>(s, top);
    rescore_kernel<K, M><<<range.groups() * (GROUP / 32), 32, 0, stream>>>(w, sketch, rows, range, bounds, s, top > 1);
    choose_kernel<K><<<M, 256, 0, stream>>>(s, top, scale, values, indices, none);
}

template <int K>
static at::Tensor build(const at::Tensor& w, cudaStream_t stream)
{
    const int rows = (int) w.size(0), groups = (rows + GROUP - 1) / GROUP;
    const at::TensorOptions on = w.options();
    at::Tensor sums = at::empty({groups, K}, on.dtype(at::kFloat));
    group_sums_kernel<K><<<groups, K / 32, 0, stream>>>((const uint8_t*) w.data_ptr(), (float*) sums.data_ptr(), rows);
    cuda_check(cudaPeekAtLastError());
    at::Tensor mean = sums.to(at::kDouble).sum(0);
    const double norm = mean.norm().item<double>();
    if (!std::isfinite(norm)) return at::Tensor();
    if (norm > 0.0) mean = mean / norm;

    at::Tensor sketch = at::empty({(int64_t) Sketch<K>::bytes(rows)}, on.dtype(at::kByte));
    sketch.narrow(0, 0, K * sizeof(float)).view(at::kFloat).copy_(mean);
    at::Tensor flags = at::zeros({2}, on.dtype(at::kInt));
    encode_kernel<K><<<rows, ROTATE_THREADS, 0, stream>>>((const uint8_t*) w.data_ptr(), sketch.data_ptr(), rows, (int*) flags.data_ptr());
    cuda_check(cudaPeekAtLastError());
    flags = flags.cpu();
    return flags[0].item<int>() || !flags[1].item<int>() ? at::Tensor() : sketch;
}

static void check_head(const at::Tensor& w)
{
    TORCH_CHECK(w.is_cuda() && w.dim() == 2 && w.is_contiguous() && w.dtype() == at::kShort && w.size(1) * 2 == 8 * SUPER_BYTES && w.size(0) > 0 &&
                w.size(0) < (1ll << 31) - GROUP, "head_screen: the head must be Q6_K rows of 2048 values, as int16");
}

}  // namespace head_screen_impl

bool head_screen_supported(int device)
{
#if defined(USE_ROCM)
    return !strncmp(at::cuda::getDeviceProperties(device)->gcnArchName, "gfx11", 5);
#else
    return true;
#endif
}

c10::optional<at::Tensor> head_sketch(const at::Tensor& w)
{
    using namespace head_screen_impl;
    check_head(w);
    const at::cuda::OptionalCUDAGuard device_guard(w.device());
    if (!head_screen_supported(w.device().index())) return c10::nullopt;
    at::Tensor sketch = build<2048>(w, at::cuda::getCurrentCUDAStream().stream());
    return sketch.defined() ? c10::optional<at::Tensor>(sketch) : c10::nullopt;
}

at::Tensor head_screen_scratch(const at::Tensor& w)
{
    using namespace head_screen_impl;
    check_head(w);
    // Room for a group more than the head has: a prefix and a tail can both take part of one
    const int64_t slots = Sketch<2048>::padded(w.size(0)) + GROUP;
    at::Tensor scratch = at::empty({(int64_t) sizeof(Scratch<2048>) + slots * MAX_M * (int64_t) sizeof(float)}, w.options().dtype(at::kByte));
    scratch.narrow(0, 0, sizeof(Scratch<2048>)).zero_();
    return scratch;
}

void head_screen
(
    const at::Tensor& w,
    const at::Tensor& sketch,
    at::Tensor scratch,
    const at::Tensor& x,
    int64_t prefix,
    int64_t tail,
    int64_t end,
    double sigmas,
    double scale,
    const c10::optional<at::Tensor>& values,
    at::Tensor indices,
    int64_t none
)
{
    using namespace head_screen_impl;
    constexpr int K = 2048;
    check_head(w);
    const int64_t rows = w.size(0), slots = Sketch<K>::padded(rows) + GROUP;
    TORCH_CHECK(sketch.is_cuda() && sketch.device() == w.device() && sketch.dtype() == at::kByte && sketch.numel() == (int64_t) Sketch<K>::bytes(rows), "head_screen: not this head's sketch");
    TORCH_CHECK(scratch.is_cuda() && scratch.device() == w.device() && scratch.dtype() == at::kByte &&
                scratch.numel() == (int64_t) sizeof(Scratch<K>) + slots * MAX_M * (int64_t) sizeof(float), "head_screen: not this head's scratch");
    TORCH_CHECK(x.is_cuda() && x.device() == w.device() && x.dim() == 2 && x.size(1) == K && x.is_contiguous() && (x.dtype() == at::kHalf || x.dtype() == at::kFloat),
                "head_screen: x must be rows of 2048 half or float");
    TORCH_CHECK(prefix > 0 && prefix <= rows && (tail >= end || (tail >= prefix && end <= rows)), "head_screen: bad range of outputs");
    TORCH_CHECK(indices.is_cuda() && indices.dim() == 2 && indices.size(0) == x.size(0) && indices.is_contiguous() && indices.dtype() == at::kLong, "head_screen: indices must be (rows, top) int64");
    TORCH_CHECK(!values || (values->sizes() == indices.sizes() && values->is_contiguous() && values->dtype() == at::kFloat && values->device() == w.device()), "head_screen: values must be (rows, top) float");
    const int64_t top = indices.size(1);
    TORCH_CHECK(top >= 1 && top <= MAX_TOP, "head_screen: at most 64 logits per row");
    TORCH_CHECK(sigmas > 0.0, "head_screen: bad bound");

    const at::cuda::OptionalCUDAGuard device_guard(w.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    Range range;
    range.prefix = (int) prefix;
    range.tail = (int) tail;
    range.end = (int) (tail < end ? end : 0);
    if (tail >= end) range.tail = 0;
    for (int64_t a = 0; a < x.size(0); a += MAX_M)
    {
        const int m = (int) MIN(x.size(0) - a, (int64_t) MAX_M);
        const auto go = [&](const auto* p)
        {
            launch<K, MAX_M>((const uint8_t*) w.data_ptr(), sketch.data_ptr(), scratch.data_ptr(), p + a * K, (int) rows, range, m, (int) top, (float) sigmas, (float) scale,
                             values ? (float*) values->data_ptr() + a * top : nullptr, (int64_t*) indices.data_ptr() + a * top, none, w.device().index(), stream);
        };
        if (x.dtype() == at::kHalf) go((const half*) x.data_ptr());
        else go((const float*) x.data_ptr());
    }
    cuda_check(cudaPeekAtLastError());
}
