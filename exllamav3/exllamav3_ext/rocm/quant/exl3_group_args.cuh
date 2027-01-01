// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

// What the launchers of EXL3 groups (exl3_group_rdna.cpp) share with their kernels (rtc_headers/rtc_exl3_group_rdna.cuh), after
// those of rocm/weights_ahead_args.cuh

struct rtc_half;

constexpr int EXL3_GROUP_MAX_ROWS = 8;
constexpr int EXL3_GROUP_MAX_MATRICES = 12;

// Depthwise causal convolution with SiLU over the rows, consecutive positions of one sequence, of the outputs that name a channel
struct Exl3GroupConv
{
    void* state;                // [slots][channels][state_size] bf16: the inputs before the rows, four from place `from` on
    const int* slot;
    const void* weight;         // [channels][4] bf16
    const void* bias;           // [channels] bf16 or null
    void* out;                  // [rows][channels] bf16
    int channels;
    int state_size;
    bool history;               // the state keeps its last state_size inputs, not only four
    int from = 0;
};

namespace exl3_group
{

constexpr int WAVE = 32;
constexpr int SEG = 128;                        // values of a transform
constexpr int MAX_SEGMENTS = 16;
constexpr int MAX_THREADS = MAX_SEGMENTS * WAVE;
constexpr int CONV = 4;                         // taps of the convolution

struct Part
{
    const uint8_t* codes;
    const rtc_half* su;
    const rtc_half* sv;
    void* out;
    void* out2;                                 // takes every second chunk of the outputs
    float* partials;
    unsigned* counters;
    uint32_t stride;                            // bytes from one input tile to the next
    int begin;                                  // its first block
    int splits;                                 // of the input
    int per;                                    // segments to a split
    int out_stride;
    int out_float;
    int chunk;                                  // 0: all outputs go to out
    int conv;
};
struct Plan
{
    Part part[EXL3_GROUP_MAX_MATRICES];
    const void* x;
    const float* gate;
    Exl3GroupConv conv;
    WeightsMark mark;
    int count;
    int cols;
};

// Bytes of LDS a warp stages its codes in: a step's tiles, each behind a copy of its last word, which the first lane reads before
// the tile's first
constexpr int staged_bytes(int K) { return 8 * (8 * K + 1) * 4; }

}  // namespace exl3_group
