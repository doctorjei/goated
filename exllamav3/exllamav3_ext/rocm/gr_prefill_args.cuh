// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

// Dimensions and arguments of the kernels of rtc_kernels/gr_prefill_rdna.cuh, for them and their launchers (gr_prefill.cpp)

struct rtc_half;

namespace gr_prompt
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

struct Q8Block;                                 // block_q8_0

struct Args
{
    const Q8Block* down;            // (RANK, H * D / 32)
    const Q8Block* up;              // (H * D, RANK / 32)
    const float* norm_w;            // (H, D), includes the + 1
    const float* inject;            // (H, D / 4, H, 4) or null: stream, columns / 4, gate, column
    rtc_half* tiles;                // (blocks, H, D / 32, TOKENS, 32): the streams, scaled
    float* rmr;                     // (blocks * TOKENS, H): their reciprocal norms
    const rtc_half* y_prev;         // (blocks, D / 32, TOKENS, 32) or null: the update that is pending, in tiles too
    const float* post_prev;         // (R, H): its gates
    rtc_half* mixed;                // (R, D)
    float* post;                    // (R, H)
    float* sums;                    // (blocks, H, TOKENS, SUMS)
    rtc_half* t;                    // (blocks * TOKENS, RANK)
    unsigned* done;                 // (blocks): streams projected, zero between launches
    int tokens;
    float eps;
    float down_gain;                // powers of two that bring the weights into the range of fp16
    float up_gain;
};

struct RowArgs
{
    void* rows;                     // (R, HS, D)
    rtc_half* tiles;                // (blocks, HS, D / 32, TOKENS, 32)
    float* rmr;
    const void* y_prev;
    const float* post_prev;
    int tokens;
    float eps;
};

}  // namespace gr_prompt
