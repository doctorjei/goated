// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

// Dimensions, buffers and arguments of the kernels of rtc_kernels/head_screen.cuh, for them and their launchers (head_screen.cpp)

#if defined(__CUDACC_RTC__) || defined(__HIPCC_RTC__)
    #define HEAD_BOTH __host__ __device__
#else
    #define HEAD_BOTH
#endif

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
    unsigned short c;
    unsigned short error;
};

// A sketch, with R the rows rounded up to whole groups: the direction u, the first codes (word w of row r of a group is word
// w % 4 of uint4 256 (w / 4) + r of the group's), R coefficients, the second codes row by row, and R coefficients
template <int K>
struct Sketch
{
    float* direction;
    uint4* first;
    Coef* first_coef;
    unsigned* second;
    Coef* second_coef;

    HEAD_BOTH static size_t padded(long long rows) { return (size_t) (rows + GROUP - 1) / GROUP * GROUP; }
    HEAD_BOTH static size_t bytes(long long rows) { return sizeof(float) * K + padded(rows) * (K / 8 + sizeof(Coef)) * 2; }
    HEAD_BOTH Sketch(void* p, long long rows)
    {
        direction = (float*) p;
        first = (uint4*) (direction + K);
        first_coef = (Coef*) (first + padded(rows) * (K / 128));
        second = (unsigned*) (first_coef + padded(rows));
        second_coef = (Coef*) (second + padded(rows) * (K / 32));
    }
};

// An input as the sketch takes it: its rotated values k in PLANES bits (two's complement, a value is k times step) and what
// the bounds need of it. Bit b of the values 32 w to 32 w + 31, w = 4 j + c, at [j][b][c]; and their upper four bits, those of
// values g, g + 4, ..., g + 28, at [j][g][c]
template <int K>
struct Query
{
    unsigned planes[K / 128][PLANES][4];
    unsigned high[K / 128][4][4];
    float step;
    int sum;            // of k
    float shared;       // dot product with the shared direction
    float norm;
    float code, input;  // squares of the bound's two terms, per unit of a row
};

// An input as the full product takes it. On RDNA3 (rtc_kernels/q6k_wmma_rdna.cuh) that is int8 with a scale for every 32 values
#if defined(USE_ROCM) || defined(__HIPCC_RTC__)
    #define HEAD_INT8_INPUT 1
#else
    #define HEAD_INT8_INPUT 0
#endif
template <int K>
struct Input
{
#if HEAD_INT8_INPUT
    alignas(16) unsigned q[K / 32][8];
    float s[K / 32];
#else
    float v[K];
#endif
};

struct Entry
{
    unsigned row;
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

    HEAD_BOTH int head_groups() const { return (prefix + GROUP - 1) / GROUP; }
    HEAD_BOTH int groups() const { return head_groups() + (tail < end ? (end + GROUP - 1) / GROUP - tail / GROUP : 0); }
#if defined(__CUDACC_RTC__) || defined(__HIPCC_RTC__)
    // -1 for a slot without an output
    __device__ __forceinline__ int row(int slot) const
    {
        const int g = slot / GROUP, h = head_groups();
        if (g < h) return slot < prefix ? slot : -1;
        const int r = (tail / GROUP + g - h) * GROUP + slot % GROUP;
        return r >= tail && r < end ? r : -1;
    }
#endif
};

}  // namespace head_screen_impl
