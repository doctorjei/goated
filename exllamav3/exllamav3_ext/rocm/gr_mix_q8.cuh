// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

#include <ATen/Tensor.h>

bool gr_mix_q8_supported(int device, int64_t hidden, int64_t rank);

void gr_mix_q8
(
    at::Tensor streams,
    const at::Tensor& down,
    const at::Tensor& up,
    const at::Tensor& norm_w,
    const c10::optional<at::Tensor>& inject,
    double rms_eps,
    c10::optional<at::Tensor> post,
    at::Tensor mixed,
    const c10::optional<at::Tensor>& y_prev,
    const c10::optional<at::Tensor>& post_prev,
    const c10::optional<at::Tensor>& next
);
