#pragma once

#include <ATen/Tensor.h>

// Routed experts in a Goat format (goat_format.hpp), weighted and summed, plus the gated shared expert.
// slabs: gate, up, down, each [experts, slab bytes]; signs: su of gate and up, sv of gate, sv of up, su and sv of down.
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

// Scratch of goat_experts for up to `tokens` tokens. The counters in it have to stay as the kernels leave them.
std::vector<at::Tensor> goat_experts_scratch(
    int device, int64_t tokens, int64_t hidden, int64_t intermediate, int64_t num_experts, int64_t experts_per_token);

bool goat_experts_supported(uint32_t type, uint32_t hidden, uint32_t intermediate);
