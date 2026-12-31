#pragma once

#include <ATen/Tensor.h>
#include <array>
#include <cuda_runtime.h>

// Deterministic int8 router projection (routing_gemm.cu)
bool routing_gemm_det_fits(const at::Tensor& hidden, const at::Tensor& gate_i8, const at::Tensor& gate_sb, const at::Tensor& scores);
void routing_gemm_det_(const at::Tensor& hidden, const at::Tensor& gate_i8, const at::Tensor& gate_sb, at::Tensor& scores, cudaStream_t stream);
void routing_gemm_det(const at::Tensor& hidden, const at::Tensor& gate_i8, const at::Tensor& gate_sb, at::Tensor scores);
void det_quant_weight(const at::Tensor& w, at::Tensor w_i8, at::Tensor w_s);
void det_quant_upx(const at::Tensor& upx, at::Tensor w_i8, at::Tensor w_s);
void det_math_test(const at::Tensor& x, at::Tensor y);

void routing_ds3_group
(
    const at::Tensor& scores,
    const c10::optional<at::Tensor>& bias,
    at::Tensor topk_indices,
    at::Tensor topk_weights,
    const float scaling_factor,
    const int act_fn,
    const int n_group,
    const int topk_group
);

void routing_gemv_f32
(
    const at::Tensor& hidden,
    const at::Tensor& gate_t,
    at::Tensor scores
);

void routing_ds3_nogroup
(
    const at::Tensor& hidden,
    const at::Tensor& gate,
    at::Tensor scores,
    const c10::optional<at::Tensor>& bias,
    at::Tensor topk_indices,
    at::Tensor topk_weights,
    const float scaling_factor,
    const c10::optional<at::Tensor>& gate_t,
    const int act_fn
,
    const c10::optional<at::Tensor>& gate_i8,
    const c10::optional<at::Tensor>& gate_sb
);

void routing_ds3_nogroup_logits
(
    at::Tensor scores,
    const c10::optional<at::Tensor>& bias,
    at::Tensor topk_indices,
    at::Tensor topk_weights,
    const float scaling_factor,
    const bool use_topk,
    const int act_fn
);

void moe_split_map
(
    at::Tensor sel,
    const at::Tensor& map,
    const c10::optional<at::Tensor>& hist,
    at::Tensor sel_cpu,
    const int64_t first_cpu_slot
);

void moe_split_issue
(
    at::Tensor sel,
    const c10::optional<at::Tensor>& map,
    const c10::optional<at::Tensor>& hist,
    const at::Tensor& y,
    const at::Tensor& w,
    int64_t h_sel_ptr,
    int64_t h_x_ptr,
    int64_t h_w_ptr,
    at::Tensor dev_count,
    const int64_t slot_idx,
    const int64_t hi,
    const int64_t first_cpu
);

void moe_split_collect_add
(
    at::Tensor final_out,
    int64_t h_out_ptr,
    const at::Tensor& dev_count,
    const int64_t slot_idx,
    const int64_t ho
);

void routing_sel_norm
(
    const at::Tensor& hidden,
    const at::Tensor& gate,
    at::Tensor scores,
    const at::Tensor& selected,
    at::Tensor weights,
    const float scaling_factor,
    const c10::optional<at::Tensor>& gate_t,
    const int act_fn
,
    const c10::optional<at::Tensor>& gate_i8,
    const c10::optional<at::Tensor>& gate_sb
);

void routing_std
(
    const at::Tensor& hidden,
    const at::Tensor& gate,
    at::Tensor scores,
    at::Tensor topk_indices,
    at::Tensor topk_weights,
    const c10::optional<at::Tensor>& per_expert_scale,
    const c10::optional<at::Tensor>& gate_t,
    const c10::optional<at::Tensor>& bias
,
    const c10::optional<at::Tensor>& gate_i8,
    const c10::optional<at::Tensor>& gate_sb
);

void routing_gemv
(
    const at::Tensor& hidden,
    const at::Tensor& gate,
    const c10::optional<at::Tensor>& gate_t,
    const c10::optional<at::Tensor>& gate_i8,
    const c10::optional<at::Tensor>& gate_sb,
    at::Tensor& scores,
    cudaStream_t stream
);

bool routing_std_fused_fits(int64_t m, int64_t k, int64_t num_experts, int64_t K);
void routing_std_fused
(
    const at::Tensor& hidden,
    const at::Tensor& gate_t,
    at::Tensor scores,
    at::Tensor topk_indices,
    at::Tensor topk_weights,
    int num_experts
);

#if defined(USE_ROCM)
// routing_std_fused and the shared expert of the layer, an EXL3 gated MLP without biases (trellis, suh and svh of gate, up and
// down). x and y: float16, shape (m, k). False, with nothing launched, where there is no kernel for them
bool moe_front
(
    const at::Tensor& x,
    const std::array<at::Tensor, 3>& trellis,
    const std::array<at::Tensor, 3>& suh,
    const std::array<at::Tensor, 3>& svh,
    const at::Tensor& gates,
    at::Tensor scores,
    at::Tensor experts,
    at::Tensor weights,
    int num_experts,
    at::Tensor y
);

// Softmax routing of the many rows of a prompt pass, with the gate of a shared expert in the last row of gates
bool routing_prompt_fits(int device, int64_t k, int64_t num_experts, int64_t used);
void routing_prompt
(
    const at::Tensor& x,
    const at::Tensor& gates,
    at::Tensor experts,
    at::Tensor weights,
    at::Tensor shared_gate
);
#endif

void routing_std_logits
(
    at::Tensor scores,
    at::Tensor topk_indices,
    at::Tensor topk_weights,
    const c10::optional<at::Tensor>& per_expert_scale,
    const bool use_topk,
    const c10::optional<at::Tensor>& bias = c10::nullopt
);
