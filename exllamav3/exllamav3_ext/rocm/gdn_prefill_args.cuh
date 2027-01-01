// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

// Arguments of the kernels of rtc_kernels/gdn_prefill_rdna.cuh, for them and their launchers (gdn_prefill.cpp)

struct rtc_half;

constexpr int GDN_STEP_ROWS = 8;
constexpr int GDN_STEP_KEPT = 16;

struct GdnPrefill
{
    const uint16_t* qkv;        // (T, (2 * KH + VH) * DIM) bf16, convolved
    const float* a;             // (T, VH)
    const float* b;             // (T, VH)
    const rtc_half* z;          // (T, VH * DIM)
    const float* consts;        // dt_bias (VH), a_log (VH), weight of the output norm (DIM)
    const void* state_in;       // (VH, DIM, DIM): value head, key, value
    void* state_out;
    rtc_half* out;              // (T, VH * DIM)
    int tokens;
    int k_heads;
    int v_heads;
    float beta_scale;
    float norm_eps;
    bool gate_silu;             // z gates through SiLU instead of sigmoid
};

// The rows of a decode step of one sequence, up to GDN_STEP_ROWS, after the tokens kept of the steps before that the state does
// not hold yet, up to GDN_STEP_KEPT, for heads of 128 (gdn_step_rtc)
struct GdnStep
{
    const rtc_half* x;          // [rows][hidden]
    const rtc_half* ba;         // [2 * v_heads][hidden]: to the betas, then to the decays
    const rtc_half* ba_bias;    // [2 * v_heads] or null
    const float* consts;        // dt_bias [v_heads], a_log [v_heads], weight of the output norm [128]
    const uint16_t* qkv;        // [rows][(2 * k_heads + v_heads) * 128] bf16, convolved
    const rtc_half* z;          // [rows][v_heads * 128]: output gate
    float* g;                   // [rows][v_heads] out: logarithms of the decays
    uint16_t* beta;             // [rows][v_heads] out: bf16
    rtc_half* out;              // [rows][v_heads * 128]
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
