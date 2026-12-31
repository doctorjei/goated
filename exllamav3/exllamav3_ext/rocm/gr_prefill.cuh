// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

#include <ATen/Tensor.h>

bool gr_prefill_supported(int device, int64_t hidden, int64_t rank);

void gr_tile
(
    const at::Tensor& streams,
    at::Tensor tiles,
    at::Tensor rmr,
    double rms_eps
);

void gr_untile
(
    const at::Tensor& tiles,
    at::Tensor streams,
    const c10::optional<at::Tensor>& y_prev,
    const c10::optional<at::Tensor>& post_prev
);

void gr_prefill
(
    at::Tensor tiles,
    at::Tensor rmr,
    const at::Tensor& down,
    const at::Tensor& up,
    const at::Tensor& norm_w,
    const c10::optional<at::Tensor>& inject,
    double down_gain,
    double up_gain,
    double rms_eps,
    c10::optional<at::Tensor> post,
    at::Tensor mixed,
    const c10::optional<at::Tensor>& y_prev,
    const c10::optional<at::Tensor>& post_prev,
    int64_t slab
);
