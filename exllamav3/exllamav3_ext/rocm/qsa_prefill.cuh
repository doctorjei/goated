// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

#include <ATen/Tensor.h>

constexpr int QSA_ATTEND_MAX_ROWS = 8;          // tokens of a call of qsa_attend_rows

bool qsa_prefill_supported
(
    int device,
    int64_t heads,
    int64_t kv_heads,
    int64_t head_dim,
    int64_t index_heads,
    int64_t index_dim,
    int64_t top_blocks,
    int64_t ratio,
    int64_t page
);

void qsa_select
(
    const at::Tensor& q_idx,
    const at::Tensor& pooled,
    const at::Tensor& table,
    int64_t pos0,
    at::Tensor lists,
    at::Tensor counts
);

void qsa_attend
(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& lists,
    const at::Tensor& counts,
    int64_t pos0,
    double scale,
    const c10::optional<at::Tensor>& gate,
    at::Tensor out
);

// Whether decode steps use qsa_attend_rows: on by default, off with EXL3_QSA_ROWS=0. Setting it returns the previous state
bool qsa_rows_enabled();
bool qsa_rows_enable(bool on);

void qsa_attend_rows
(
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& chosen,
    const at::Tensor& table,
    int64_t pos0,
    double scale,
    const c10::optional<at::Tensor>& gate,
    at::Tensor out
);
