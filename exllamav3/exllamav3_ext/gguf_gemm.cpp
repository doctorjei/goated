// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#include "gguf_gemm.cuh"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <string>
#include "gpu_guard.h"
#include "util.h"
#include "rtc_kernel.h"
#if defined(USE_ROCM)
    #include "rocm/rdna3.h"
#endif

#define Q6K_BLOCK_BYTES 210
#define Q6K_MAX_M 8                 // rows of x per launch
#define Q6K_THREADS 256
#define Q6K_OUTPUTS 32              // outputs per block of threads

static void q6k_run(const at::Tensor& w, const at::Tensor& x, at::Tensor& y, cudaStream_t stream)
{
    const bool xf = x.dtype() == at::kFloat, yf = y.dtype() == at::kFloat;
    const int N = (int) w.size(0);
    const int64_t y_stride = y.stride(0);
    for (int64_t a = 0; a < x.size(0); a += Q6K_MAX_M)
    {
        const std::string m = std::to_string(MIN(x.size(0) - a, (int64_t) Q6K_MAX_M));
        auto kernel = rtc_get_or_compile(
            w.get_device(), "q6k_gemm_" + m + (xf ? "_f" : "_h") + (yf ? "f" : "h"), {"rtc_kernels/gguf_gemm.cuh"}, "q6k_gemm_rtc",
            {{"KERNEL_KIND", "0"}, {"K_B", "8"}, {"K_M", m}, {"K_TX_FP32", xf ? "1" : "0"}, {"K_TY_FP32", yf ? "1" : "0"},
             {"Q6K_OUTPUTS", std::to_string(Q6K_OUTPUTS)}}, {}, Q6K_THREADS, 1, 1);
        const void* wp = w.data_ptr();
        const void* xp = (const char*) x.data_ptr() + a * x.size(1) * x.element_size();
        void* yp = (char*) y.data_ptr() + a * y_stride * y.element_size();
        void* args[] = { &wp, &xp, &yp, (void*) &N, (void*) &y_stride };
        kernel->launch(CEIL_DIVIDE(N, Q6K_OUTPUTS), 1, 1, args, stream);
    }
}

#if defined(USE_ROCM)
// On the matrix cores (rtc_kernels/q6k_wmma_rdna.cuh)
static void q6k_run_rdna(const at::Tensor& w, const at::Tensor& x, at::Tensor& y, cudaStream_t stream)
{
    constexpr int WAVES = 4;
    constexpr int MAX_M = 16;       // rows of x per launch: one WMMA tile
    const bool xf = x.dtype() == at::kFloat, yf = y.dtype() == at::kFloat;
    const int K = (int) x.size(1), N = (int) w.size(0), nb = K / 32;
    const int64_t y_stride = y.stride(0);
    at::Tensor scratch = at::empty({(int64_t) nb * 16 * (32 + 4)}, x.options().dtype(at::kByte));
    void* qa = scratch.data_ptr();
    void* qs = (uint8_t*) qa + (size_t) nb * 32 * 16;
    auto quant = rtc_get_or_compile(
        w.get_device(), std::string("q6k_quant_act_") + (xf ? "f" : "h"), {"rtc_kernels/q6k_wmma_rdna.cuh"}, "q6k_quant_act_rtc",
        {{"KERNEL_KIND", "0"}, {"K_TX_FP32", xf ? "1" : "0"}}, {}, 256, 1, 1);
    for (int64_t a = 0; a < x.size(0); a += MAX_M)
    {
        int m = (int) MIN(x.size(0) - a, (int64_t) MAX_M);
        const void* wp = w.data_ptr();
        const void* xp = (const char*) x.data_ptr() + a * K * x.element_size();
        void* yp = (char*) y.data_ptr() + a * y_stride * y.element_size();
        void* to_bytes[] = { &xp, &m, (void*) &K, &qa, &qs };
        quant->launch(CEIL_DIVIDE(16 * nb, 8), 1, 1, to_bytes, stream);
        const std::string pairs = m <= 8 ? "4" : "8";
        auto kernel = rtc_get_or_compile(
            w.get_device(), "q6k_wmma_" + pairs + (yf ? "_f" : "_h"), {"rtc_kernels/q6k_wmma_rdna.cuh"}, "q6k_wmma_rtc",
            {{"KERNEL_KIND", "1"}, {"K_I", pairs}, {"K_TY_FP32", yf ? "1" : "0"}}, {}, WAVES * 32, 1, 1);
        void* args[] = { &wp, (void*) &K, &qa, &qs, &yp, &m, (void*) &N, (void*) &y_stride };
        kernel->launch(CEIL_DIVIDE(N, 16), 1, 1, args, stream);
    }
}
#endif

void gguf_q6k_gemm(const at::Tensor& w, const at::Tensor& x, at::Tensor y)
{
    TORCH_CHECK(w.is_cuda() && w.device() == x.device() && w.device() == y.device(), "gguf_q6k_gemm: tensors must share a CUDA device");
    TORCH_CHECK(w.dim() == 2 && x.dim() == 2 && y.dim() == 2 && w.is_contiguous() && x.is_contiguous() && y.stride(1) == 1,
                "gguf_q6k_gemm: bad layout");
    TORCH_CHECK_DTYPE(w, kShort);
    TORCH_CHECK(x.size(1) == 2048 && w.size(1) * 2 == 8 * Q6K_BLOCK_BYTES,
                "gguf_q6k_gemm: bad width");
    TORCH_CHECK(y.size(0) == x.size(0) && y.size(1) == w.size(0), "gguf_q6k_gemm: bad output shape");
    const bool xf = x.dtype() == at::kFloat, yf = y.dtype() == at::kFloat;
    TORCH_CHECK((xf || x.dtype() == at::kHalf) && (yf || y.dtype() == at::kHalf), "gguf_q6k_gemm: x and y must be half or float");
    if (!x.size(0) || !w.size(0)) return;

    const Exl3DeviceGuard device_guard(w.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
#if defined(USE_ROCM)
    if (rdna3_supported(w.get_device())) return q6k_run_rdna(w, x, y, stream);
#endif
    q6k_run(w, x, y, stream);
}

void gguf_dequant_rows(const at::Tensor& rows, int type, at::Tensor out)
{
    const bool q6k = type == 14, yf = out.dtype() == at::kFloat;
    TORCH_CHECK(q6k || type == 8, "gguf_dequant_rows: unsupported type");
    TORCH_CHECK(yf || out.dtype() == at::kHalf, "gguf_dequant_rows: out must be half or float");
    TORCH_CHECK(out.is_cuda() && (rows.is_cuda() ? rows.device() == out.device() : rows.is_pinned()), "gguf_dequant_rows: bad devices");
    const int64_t blocks = out.numel() / 256;
    TORCH_CHECK(out.numel() == blocks * 256 && (int64_t) rows.nbytes() == blocks * (q6k ? Q6K_BLOCK_BYTES : 8 * 34) &&
                rows.is_contiguous() && out.is_contiguous(), "gguf_dequant_rows: bad shapes");
    if (!blocks) return;

    const Exl3DeviceGuard device_guard(out.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    auto kernel = rtc_get_or_compile(
        out.get_device(), std::string("gguf_dequant_rows_") + (q6k ? "q6k" : "q8") + (yf ? "_f" : "_h"), {"rtc_kernels/gguf_gemm.cuh"}, "gguf_dequant_rows_rtc",
        {{"KERNEL_KIND", "1"}, {"K_Q6K", q6k ? "1" : "0"}, {"K_TY_FP32", yf ? "1" : "0"}}, {}, 256, 1, 1);
    const void* in = rows.data_ptr();
    void* p = out.data_ptr();
    void* args[] = { &in, &p };
    kernel->launch((int) blocks, 1, 1, args, stream);
}
