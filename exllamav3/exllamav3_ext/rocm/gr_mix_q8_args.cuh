// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

// Dimensions and arguments of the kernel of rtc_kernels/gr_mix_q8_rdna.cuh, for it and its launcher (gr_mix_q8.cpp). After weights_ahead_args.cuh

struct rtc_half;

namespace gr_mix
{

constexpr unsigned THREADS = 256;
constexpr unsigned WAVES = THREADS / 32;
constexpr unsigned H = 4;                       // streams
constexpr int MAX_R = 8;
constexpr unsigned MAX_D = 2560;
constexpr unsigned MAX_LR = 320;

struct Q8Weights;                               // block_q8_0
struct Q8Values { float d; signed char q[32]; };

struct Args
{
    const Q8Weights* down;          // (LR, H * D)
    const Q8Weights* up;            // (H * D, LR)
    const float* norm_w;            // (H, D), includes the + 1
    const float* inject_w;          // (H, H * D) or null
    float* streams;                 // (R, H, D)
    const void* y_prev;             // (R, D) or null: output of the sublayer before, not added yet
    const float* post_prev;         // (R, H): its gates
    bool y_half;
    float* xn;                      // (R, H, D) normalized streams
    Q8Values* xq;                   // the same in int8
    rtc_half* mixed;                // (R, D)
    float* post;                    // (R, H)
    float eps;
    WeightsMark mark;
};

struct State
{
    unsigned taken[3];              // items taken: norm rows, down tiles, units of the up projection
    unsigned done[3];               // norm rows, down tiles and units finished
    unsigned loading;               // down tiles whose weight loads are issued
    unsigned exited;                // blocks finished
    float down[MAX_R * MAX_LR];
    float dots[MAX_R * H * (MAX_D / 32)];       // inject sums of the waves
};

}  // namespace gr_mix
