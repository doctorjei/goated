// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

#include <cuda_runtime.h>

#include "expert_args.cuh"

namespace goat
{

/// Whether the kernels take experts of GGUF type `type`, this hidden size, this expert width and `used` experts per token.
bool ExpertsSupported(unsigned type, unsigned hidden, unsigned ff, unsigned used);
/// Leaves the down input of every slot in gate_part.
void I4rGateUp(const I4rExpertArgs& a, int device, cudaStream_t stream);
/// Reads gate_part and shared_half; writes out.
void I4rDown(const I4rExpertArgs& a, int device, cudaStream_t stream);

}  // namespace goat
