// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

#include <ATen/Tensor.h>
#include <array>

// routing_std_fused and the shared expert of the layer, an EXL3 gated MLP without biases (trellis, suh and svh of gate, up and
// down). x and y: float16, shape (m, k). False, with nothing launched, where there is no kernel for them
bool moe_front
(
    const at::Tensor& x,
    const std::array<at::Tensor, 3>& trellis,
    const std::array<at::Tensor, 3>& suh,
    const std::array<at::Tensor, 3>& svh,
    const at::Tensor& gates,
    at::Tensor scores,
    at::Tensor experts,
    at::Tensor weights,
    int num_experts,
    at::Tensor y
);

// Softmax routing of the many rows of a prompt pass, with the gate of a shared expert in the last row of gates
bool routing_prompt_fits(int device, int64_t k, int64_t num_experts, int64_t used);
void routing_prompt
(
    const at::Tensor& x,
    const at::Tensor& gates,
    at::Tensor experts,
    at::Tensor weights,
    at::Tensor shared_gate
);
