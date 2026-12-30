#pragma once

#include <ATen/Tensor.h>

// y = x @ W^T for a matrix W kept in GGUF's Q6_K blocks, one row of the file per output (an output layer).
// w: [outputs, row bytes / 2] int16, x: [rows, K] half or float with K = 2048, y: [rows, outputs]
// half or float.
void gguf_q6k_gemm(const at::Tensor& w, const at::Tensor& x, at::Tensor y);
