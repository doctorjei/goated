// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

#include <ATen/Tensor.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "../weights_ahead.cuh"
#include "exl3_group_args.cuh"

// EXL3 matrices (mul1 codebook, 4 or 5 bits) times the same few rows, in one launch: for RDNA3. See exl3_group_rdna.cpp

struct Exl3GroupMatrix
{
    const void* trellis;        // [cols / 16][size_n / 16] tiles
    const void* suh;            // [cols]
    const void* svh;            // [size_n]
    void* out;                  // [rows][out_stride], float or half
    int size_n;                 // outputs, a multiple of 128
    int out_stride;
    bool out_float;
    int conv = -1;              // the channel of the convolution that takes the first output, -1: none, the outputs go to out
    void* out2 = nullptr;       // with chunk, a multiple of 128: chunks of the outputs go to out and out2 in turn
    int chunk = 0;
};

// Whether the matrices can go into one launch
bool exl3_group_fits(int device, int rows, int cols, const Exl3GroupMatrix* m, int count, int K, int cb);

// y_i = W_i x for every matrix. x: [rows][cols] half. With gate: x and gate are [rows][cols] float, and silu(gate) * x is the
// input. False, with nothing launched, where exl3_group_fits is
bool exl3_group_launch
(
    const void* x,
    const float* gate,
    int rows,
    int cols,
    const Exl3GroupMatrix* m,
    int count,
    int K,
    int cb,
    const Exl3GroupConv* conv,
    int device,
    cudaStream_t stream
);

namespace exl3_group
{

// Partial sums and arrival counters (zero between launches), for the launches of a stream
struct Scratch { float* partials; unsigned* counters; };
constexpr size_t PARTIALS = 1 << 20, COUNTERS = 1 << 13;
Scratch scratch(int device, cudaStream_t stream);

}  // namespace exl3_group
