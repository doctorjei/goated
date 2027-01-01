// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

#include <ATen/Tensor.h>

#define HEAD_SCREEN_EXACT 8.3256

// Screened output layer: the largest logits of a matrix W kept in GGUF's Q6_K blocks (gguf_q6k_gemm) for a few rows of x, from a
// sketch of W, computing exactly only those that can be among them. See rtc_kernels/head_screen.cuh

bool head_screen_supported(int device);

// The sketch of a head, about 528 bytes an output. None for one that cannot have it (values that are not finite, or all zero).
// Waits for the device
c10::optional<at::Tensor> head_sketch(const at::Tensor& w);

// What a screen of this head works in. Nothing in it is needed afterwards
at::Tensor head_screen_scratch(const at::Tensor& w);

// For every row of x the top largest logits among the outputs below prefix and from tail up to end (tail >= end: no such part)
// w: [outputs, 840] int16, x: [rows, 2048] half or float
// sigmas: deviations the bounds allow for. HEAD_SCREEN_EXACT loses an output with a probability of 2^-50; with 3 it is about one in
// a thousand, for much less work when many outputs are close, as in the lists of a drafter
// values: [rows, top] float, the logits in descending order times scale, or nullopt
// indices: [rows, top] int64, the outputs; it may be the device's view of pinned memory
// none: index in the places without a logit. Without values that is all of them when the screen could not decide (input that is
// not finite, more than 2048 equal logits): the full product has to
void head_screen
(
    const at::Tensor& w,
    const at::Tensor& sketch,
    at::Tensor scratch,
    const at::Tensor& x,
    int64_t prefix,
    int64_t tail,
    int64_t end,
    double sigmas,
    double scale,
    const c10::optional<at::Tensor>& values,
    at::Tensor indices,
    int64_t none
);
