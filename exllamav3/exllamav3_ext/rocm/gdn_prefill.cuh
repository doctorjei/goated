// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

#include <ATen/Tensor.h>
#include <cuda_runtime.h>
#include <cstdint>
#include "gdn_prefill_args.cuh"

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

bool gdn_step_supported(int64_t hidden, int64_t k_heads, int64_t v_heads);
void gdn_step(const GdnStep& s, bool state_half, cudaStream_t stream);
