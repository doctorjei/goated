// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

#include <cstring>
#include <ATen/Tensor.h>
#include <ATen/cuda/CUDAContext.h>

inline bool rdna3_supported(int device) { return !strncmp(at::cuda::getDeviceProperties(device)->gcnArchName, "gfx11", 5); }

inline bool dense(const at::Tensor& t, int64_t numel) { return t.is_cuda() && t.is_contiguous() && t.numel() == numel; }
