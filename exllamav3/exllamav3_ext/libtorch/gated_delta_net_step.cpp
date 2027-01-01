// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#include <Python.h>
#include "gated_delta_net.h"
#include "exl3_group.h"
#include "../gpu_guard.h"
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include "../util.h"
#if defined(USE_ROCM)
    #include "../rocm/gdn_prefill.cuh"
#endif
#include "../gdn.cuh"

bool BC_GatedDeltaNetSplit::set_step(at::Tensor consts, at::Tensor z, at::Tensor out)
{
#if defined(USE_ROCM)
    const auto plain = [] (const at::Tensor& t, at::ScalarType dtype) { return t.scalar_type() == dtype && t.is_contiguous(); };
    const int64_t hidden = ba_weight_t.defined() ? ba_weight_t.size(1) : 0;
    const int device = consts.get_device();
    if (kda || gdp || has_lower_bound || !qkv_proj || !z_proj || norm->gate_first || norm->w_groups != 1 ||
        !gdn_prefill_supported(device, k_head_dim, v_head_dim) || !gdn_step_supported(hidden, num_k_heads, num_v_heads) ||
        !plain(ba_weight_t, at::kHalf) || (ba_bias && !plain(*ba_bias, at::kHalf)) ||
        conv1d_weight.size(1) != 4 || !plain(conv1d_weight, at::kBFloat16) || (conv1d_bias && !plain(*conv1d_bias, at::kBFloat16)))
        return false;
    TORCH_CHECK(plain(consts, at::kFloat) && consts.numel() == 2 * num_v_heads + v_head_dim && plain(z, at::kHalf) && plain(out, at::kHalf) &&
                z.size(0) >= GDN_STEP_ROWS && z.size(1) == num_v_heads * v_head_dim && out.sizes() == z.sizes(), "BC_GatedDeltaNetSplit::set_step: bad statics");
    Exl3Group in, last;
    in.add_conv(*qkv_proj, 0);
    in.add(*z_proj, z);
    last.add_conv(*o_proj, 0);
    if (!in.fits_rows(GDN_STEP_ROWS, (int) hidden, device) || !last.fits_rows(GDN_STEP_ROWS, (int) out.size(1), device)) return false;
    step_consts = std::move(consts);
    step_z = std::move(z);
    step_out = std::move(out);
    return true;
#else
    return false;
#endif
}

void BC_GatedDeltaNetSplit::run_step
(
    const at::Tensor& x,                // (1, R, hidden) half
    at::Tensor& y,                      // (1, R, hidden) half or float
    const at::Tensor& conv_state,       // (slots, F, 4 + history) bf16
    const at::Tensor& recurrent_state,  // (2 * slots, 1, Nv, 128, 128) half or float
    const at::Tensor& staged_conv,      // (rows, F) bf16
    const at::Tensor& staged_beta,      // (rows, Nv) bf16
    const at::Tensor& staged_g,         // (rows, Nv) float
    const at::Tensor& slots,            // the sequence's slot on the device
    int state_row,                      // of recurrent_state
    int conv_from,                      // column of the conv ring at which the four inputs before this pass begin
    int kept_from,                      // the staged rows of the tokens that the recurrent state does not hold yet
    int kept,                           // and their number
    int staged_from,                    // those that take this pass
    bool write                          // bring the tokens kept into the recurrent state
)
{
#if defined(USE_ROCM)
    py::gil_scoped_release release;
    Exl3DeviceGuard device_guard(x.device());
    const int R = (int) x.size(1), F = (int) staged_conv.size(1), device = x.get_device();
    TORCH_CHECK(step_consts.defined() && x.size(0) == 1 && x.scalar_type() == at::kHalf && x.is_contiguous() &&
                staged_from + R <= staged_conv.size(0) && kept_from + kept <= staged_conv.size(0) &&
                conv_from >= 0 && conv_from + 4 <= conv_state.size(2), "BC_GatedDeltaNetSplit::run_step: bad operands");
    const auto staged = [] (const at::Tensor& t, int row) { return (char*) t.data_ptr() + row * t.size(1) * t.element_size(); };

    const Exl3GroupConv conv =
    {
        conv_state.data_ptr(), (const int*) slots.data_ptr(), conv1d_weight.data_ptr(), conv1d_bias ? conv1d_bias->data_ptr() : nullptr,
        staged(staged_conv, staged_from), F, (int) conv_state.size(2), true, conv_from
    };
    Exl3Group in;
    in.add_conv(*qkv_proj, 0);
    in.add(*z_proj, step_z);
    TORCH_CHECK(in.launch(x, nullptr, &conv), "BC_GatedDeltaNetSplit::run_step: input projections");

    GdnStep s;
    s.x = (const rtc_half*) x.data_ptr();
    s.ba = (const rtc_half*) ba_weight_t.data_ptr();
    s.ba_bias = ba_bias ? (const rtc_half*) ba_bias->data_ptr() : nullptr;
    s.consts = (const float*) step_consts.data_ptr();
    s.qkv = (const uint16_t*) staged(staged_conv, staged_from);
    s.z = (const rtc_half*) step_z.data_ptr();
    s.g = (float*) staged(staged_g, staged_from);
    s.beta = (uint16_t*) staged(staged_beta, staged_from);
    s.out = (rtc_half*) step_out.data_ptr();
    s.kept_qkv = (const uint16_t*) staged(staged_conv, kept_from);
    s.kept_g = (const float*) staged(staged_g, kept_from);
    s.kept_beta = (const uint16_t*) staged(staged_beta, kept_from);
    s.state_in = (char*) recurrent_state.data_ptr() + (size_t) state_row * num_v_heads * k_head_dim * v_head_dim * recurrent_state.element_size();
    s.state_out = write ? (void*) s.state_in : nullptr;
    s.rows = R;
    s.kept = kept;
    s.hidden = (int) x.size(2);
    s.k_heads = num_k_heads;
    s.v_heads = num_v_heads;
    s.beta_scale = beta_scale;
    s.norm_eps = norm->rms_norm_eps;
    s.gate_silu = norm->gate_act == 0;
    gdn_step(s, recurrent_state.scalar_type() == at::kHalf, at::cuda::getCurrentCUDAStream(device).stream());

    Exl3Group last;
    last.add(*o_proj, y);
    TORCH_CHECK(last.launch(step_out.data_ptr(), R, (int) step_out.size(1), device), "BC_GatedDeltaNetSplit::run_step: output projection");
#else
    TORCH_CHECK(false, "BC_GatedDeltaNetSplit::run_step: not in this build");
#endif
}
