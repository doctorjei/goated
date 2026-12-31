// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

#include <ATen/Tensor.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <vector>

// EXL3 matrices (mul1 codebook, 4 or 5 bits) times the same few rows, in one launch: for RDNA3. See exl3_group_rdna.cu

constexpr int EXL3_GROUP_MAX_ROWS = 8;
constexpr int EXL3_GROUP_MAX_MATRICES = 12;

struct Exl3GroupMatrix
{
    const void* trellis;        // [cols / 16][size_n / 16] tiles
    const half* suh;            // [cols]
    const half* svh;            // [size_n]
    void* out;                  // [rows][out_stride], float or half
    int size_n;                 // outputs, a multiple of 128
    int out_stride;
    bool out_float;
    int conv = -1;              // the channel of the convolution that takes the first output, -1: none, the outputs go to out
    void* out2 = nullptr;       // with chunk, a multiple of 128: chunks of the outputs go to out and out2 in turn
    int chunk = 0;
};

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

// Switches the launches on or off; returns what was set before
bool exl3_group_enable(bool on);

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

// For tests: matrices as lists of tensors
bool exl3_group_gemm
(
    const at::Tensor& x,
    const c10::optional<at::Tensor>& gate,
    const std::vector<at::Tensor>& trellis,
    const std::vector<at::Tensor>& suh,
    const std::vector<at::Tensor>& svh,
    std::vector<at::Tensor> out,
    const std::vector<int64_t>& conv_channel,
    const c10::optional<at::Tensor>& conv_state,
    const c10::optional<at::Tensor>& conv_slot,
    const c10::optional<at::Tensor>& conv_weight,
    const c10::optional<at::Tensor>& conv_bias,
    const c10::optional<at::Tensor>& conv_out,
    bool conv_history,
    int chunk                                   // the first matrix's outputs go to the first two tensors in turn, 0: no
);
