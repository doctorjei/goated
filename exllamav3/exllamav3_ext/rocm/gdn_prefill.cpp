// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#include "gdn_prefill.cuh"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <pybind11/pybind11.h>
#include <string>
#include "../gpu_guard.h"
#include "../util.h"
#include "../rtc_kernel.h"
#include "rdna3.h"

namespace
{

constexpr int DIM = 128;            // keys and values of a head
constexpr int THREADS = 256;
constexpr int STEP_CHUNKS = 10;     // times 256: the widest input of a decode step

void launch(int device, int kind, bool state_half, int v_heads, const void* arguments, cudaStream_t stream)
{
    static const char* names[] = { "gdn_prefill_rtc", "gdn_step_rtc" };
    auto kernel = rtc_get_or_compile(
        device, std::string(names[kind]) + (state_half ? "_h" : "_f"), {"rtc_kernels/gdn_prefill_rdna.cuh"}, names[kind],
        {{"KERNEL_KIND", std::to_string(kind)}, {"K_STATE_HALF", state_half ? "1" : "0"}}, {}, THREADS, 1, 1);
    void* args[] = { const_cast<void*>(arguments) };
    kernel->launch(v_heads, 1, 1, args, stream);
}

}

bool gdn_prefill_supported(int device, int64_t k_head_dim, int64_t v_head_dim)
{
    return k_head_dim == DIM && v_head_dim == DIM && rdna3_supported(device);
}

void gdn_prefill
(
    const at::Tensor& qkv,          // (T, (2 * KH + VH) * 128) bf16: convolved q, k and v
    const at::Tensor& a,            // (T, VH) float
    const at::Tensor& b,            // (T, VH) float
    const at::Tensor& z,            // (T, VH * 128) half: output gate
    const at::Tensor& consts,       // (2 * VH + 128) float: dt_bias, a_log, weight of the output norm
    const at::Tensor& state_in,     // (VH, 128, 128) half or float: value head, key, value
    at::Tensor state_out,           // the same, may be state_in
    at::Tensor out,                 // (T, VH * 128) half out
    int64_t num_k_heads,
    double beta_scale,
    double norm_eps,
    int64_t gate_act                // 0: SiLU, 1: sigmoid
)
{
    const int64_t T = qkv.size(0), VH = a.size(-1), KH = num_k_heads;
    TORCH_CHECK_DTYPE(qkv, kBFloat16);
    TORCH_CHECK_DTYPE(a, kFloat);
    TORCH_CHECK_DTYPE(b, kFloat);
    TORCH_CHECK_DTYPE(z, kHalf);
    TORCH_CHECK_DTYPE(consts, kFloat);
    TORCH_CHECK_DTYPE(out, kHalf);
    TORCH_CHECK(state_in.dtype() == state_out.dtype() && (state_in.dtype() == at::kHalf || state_in.dtype() == at::kFloat),
                "gdn_prefill: the states must both be half or both float");
    TORCH_CHECK(gdn_prefill_supported(qkv.device().index(), DIM, DIM), "gdn_prefill: unsupported device");
    TORCH_CHECK(KH > 0 && VH % KH == 0 && dense(qkv, T * (2 * KH + VH) * DIM) && dense(a, T * VH) && dense(b, T * VH) &&
                dense(z, T * VH * DIM) && dense(consts, 2 * VH + DIM) && dense(state_in, VH * DIM * DIM) &&
                dense(state_out, VH * DIM * DIM) && dense(out, T * VH * DIM), "gdn_prefill: bad operands");
    if (!T) return;

    const Exl3DeviceGuard device_guard(qkv.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    GdnPrefill g = {};
    g.qkv = (const uint16_t*) qkv.data_ptr();
    g.a = (const float*) a.data_ptr();
    g.b = (const float*) b.data_ptr();
    g.z = (const rtc_half*) z.data_ptr();
    g.consts = (const float*) consts.data_ptr();
    g.state_in = state_in.data_ptr();
    g.state_out = state_out.data_ptr();
    g.out = (rtc_half*) out.data_ptr();
    g.tokens = (int) T;
    g.k_heads = (int) KH;
    g.v_heads = (int) VH;
    g.beta_scale = (float) beta_scale;
    g.norm_eps = (float) norm_eps;
    g.gate_silu = gate_act == 0;
    launch(qkv.device().index(), 0, state_in.dtype() == at::kHalf, (int) VH, &g, stream);
}

bool gdn_step_supported(int64_t hidden, int64_t k_heads, int64_t v_heads)
{
    return hidden > 0 && hidden % 256 == 0 && hidden <= 256 * STEP_CHUNKS && k_heads > 0 && v_heads % k_heads == 0;
}

void gdn_step(const GdnStep& s, bool state_half, cudaStream_t stream)
{
    TORCH_CHECK(s.rows > 0 && s.rows <= GDN_STEP_ROWS && s.kept >= 0 && s.kept <= GDN_STEP_KEPT &&
                gdn_step_supported(s.hidden, s.k_heads, s.v_heads), "gdn_step: unsupported shape");
    launch(at::cuda::current_device(), 1, state_half, s.v_heads, &s, stream);
}
