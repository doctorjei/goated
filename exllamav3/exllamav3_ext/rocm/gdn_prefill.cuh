// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

#include <ATen/Tensor.h>
#include <cuda_fp16.h>
#include <cstdint>

bool gdn_prefill_supported(int device, int64_t k_head_dim, int64_t v_head_dim);

void gdn_prefill
(
    const at::Tensor& qkv,
    const at::Tensor& a,
    const at::Tensor& b,
    const at::Tensor& z,
    const at::Tensor& consts,
    const at::Tensor& state_in,
    at::Tensor state_out,
    at::Tensor out,
    int64_t num_k_heads,
    double beta_scale,
    double norm_eps,
    int64_t gate_act
);

constexpr int GDN_STEP_ROWS = 8;
constexpr int GDN_STEP_KEPT = 16;

// The rows of a decode step of one sequence, up to GDN_STEP_ROWS, after the tokens kept of the steps before that the state does
// not hold yet, up to GDN_STEP_KEPT, for heads of 128 (gdn_prefill.cu)
struct GdnStep
{
    const half* x;              // [rows][hidden]
    const half* ba;             // [2 * v_heads][hidden]: to the betas, then to the decays
    const half* ba_bias;        // [2 * v_heads] or null
    const float* consts;        // dt_bias [v_heads], a_log [v_heads], weight of the output norm [128]
    const uint16_t* qkv;        // [rows][(2 * k_heads + v_heads) * 128] bf16, convolved
    const half* z;              // [rows][v_heads * 128]: output gate
    float* g;                   // [rows][v_heads] out: logarithms of the decays
    uint16_t* beta;             // [rows][v_heads] out: bf16
    half* out;                  // [rows][v_heads * 128]
    const uint16_t* kept_qkv;   // of the tokens kept: what their steps had as qkv, g and beta
    const float* kept_g;
    const uint16_t* kept_beta;
    const void* state_in;       // [v_heads][128][128]: value head, key, value, before the tokens kept
    void* state_out;            // after them, may be state_in, or null: not wanted
    int rows;
    int kept;
    int hidden;
    int k_heads;
    int v_heads;
    float beta_scale;
    float norm_eps;
    bool gate_silu;             // z gates through SiLU instead of sigmoid
};

bool gdn_step_supported(int64_t hidden, int64_t k_heads, int64_t v_heads);
void gdn_step(const GdnStep& s, bool state_half, cudaStream_t stream);
