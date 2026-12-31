// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

#include <ATen/Tensor.h>
#include "../libtorch/mlp.h"
#include "expert_store.hpp"

// Routed experts in a Goat format (goat_format.hpp), weighted and summed, plus the gated shared expert.
// slabs: gate, up, down, each [experts, slab bytes], or one tensor with the address of each (GoatExpertStore::tables); signs: su of gate and up, sv of gate, sv of up, su and sv of down.
// scratch comes from goat_experts_scratch and may be shared by every layer of a device.
void goat_experts(
    const std::vector<at::Tensor>& slabs,
    const std::vector<at::Tensor>& signs,
    uint32_t gate_type,
    uint32_t down_type,
    at::Tensor x,               // [tokens, hidden] float
    at::Tensor experts,         // [tokens, experts per token] int
    at::Tensor weights,         // [tokens, experts per token] float
    at::Tensor shared,          // [tokens, hidden] float
    at::Tensor shared_gate,     // [tokens] float, before the sigmoid
    at::Tensor out,             // [tokens, hidden] float
    const std::vector<at::Tensor>& scratch
);

// A whole expert layer for the few tokens of a decode step (goat_moe_fits): router, shared expert and routed experts.
void goat_moe(
    const std::vector<at::Tensor>& slabs,
    const std::vector<at::Tensor>& signs,
    uint32_t gate_type,
    uint32_t down_type,
    std::shared_ptr<BC_GatedMLP> shared_expert,
    const at::Tensor& gates,    // [experts + 1, hidden] half: the router's rows, then the shared expert's gate
    const at::Tensor& x,        // [tokens, hidden] half
    at::Tensor out,             // [tokens, hidden] float
    const std::vector<at::Tensor>& scratch,
    bool front,                 // router and shared expert in one launch where there is a kernel for it
    std::shared_ptr<GoatExpertStore> store = nullptr,   // holds the experts, as its layer `layer`, instead of slabs
    int64_t layer = 0
);

bool goat_moe_fits(int64_t tokens, int64_t hidden, int64_t num_experts, int64_t experts_per_token);

// The layer in a prompt pass, goat_moe_prompt_fits, for the output of its shared expert.
void goat_moe_prompt(
    const std::vector<at::Tensor>& slabs,
    const std::vector<at::Tensor>& signs,
    uint32_t gate_type,
    uint32_t down_type,
    int64_t experts_per_token,
    const at::Tensor& gates,    // as for goat_moe
    const at::Tensor& x,        // [tokens, hidden] half
    const at::Tensor& shared,   // [tokens, hidden] half, before its gate
    at::Tensor out,             // [tokens, hidden] half
    std::shared_ptr<GoatExpertStore> store = nullptr,   // as for goat_moe
    int64_t layer = 0
);

bool goat_moe_prompt_fits(int device, int64_t tokens, int64_t hidden, int64_t num_experts, int64_t experts_per_token);

// Scratch of goat_experts and goat_moe for up to `tokens` tokens. The counters in it have to stay as the kernels leave them.
std::vector<at::Tensor> goat_experts_scratch(
    int device, int64_t tokens, int64_t hidden, int64_t intermediate, int64_t num_experts, int64_t experts_per_token);

bool goat_experts_supported(uint32_t type, uint32_t hidden, uint32_t intermediate);
