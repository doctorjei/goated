// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

#include <ATen/Tensor.h>

// y = x @ W^T for a matrix W kept in GGUF's Q6_K blocks, one row of the file per output (an output layer).
// w: [outputs, row bytes / 2] int16, x: [rows, K] half or float with K = 2048, y: [rows, outputs]
// half or float.
void gguf_q6k_gemm(const at::Tensor& w, const at::Tensor& x, at::Tensor y);

// The values of a table's rows in Q8_0 (type 8) or Q6_K (type 14) blocks, as half or float. rows: any dtype, on the
// device or in pinned host memory; out: a whole number of 256 values, on the device
void gguf_dequant_rows(const at::Tensor& rows, int type, at::Tensor out);
