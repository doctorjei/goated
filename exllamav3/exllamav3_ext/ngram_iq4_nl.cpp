// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#include "ngram.cuh"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include "gpu_guard.h"
#include "util.h"
#include "rtc_kernel.h"

#define IQ4_NL_WORDS 9
#define IQ4_NL_THREADS 128

void ngram_iq4_nl_rows
(
    const at::Tensor& rows,                     // (U, dim / 32 * 9) 16-bit words, CUDA or pinned
    const c10::optional<at::Tensor>& index,     // (n) int64, CUDA or pinned: the stored row of each row of out
    at::Tensor out                              // (n, dim) half CUDA
)
{
    TORCH_CHECK(out.is_cuda() && out.dtype() == at::kHalf && out.dim() == 2 && out.is_contiguous(), "ngram_iq4_nl_rows: out must be (n, dim) half");
    const auto readable = [&](const at::Tensor& t) { return t.is_contiguous() && (t.is_cuda() ? t.device() == out.device() : t.is_pinned()); };
    const int64_t n = out.size(0), dim = out.size(1);
    TORCH_CHECK(rows.dim() == 2 && rows.element_size() == 2 && dim % 32 == 0 && rows.size(1) == dim / 32 * IQ4_NL_WORDS && readable(rows),
                "ngram_iq4_nl_rows: bad rows");
    TORCH_CHECK(index ? index->dtype() == at::kLong && index->numel() == n && readable(*index) : rows.size(0) == n, "ngram_iq4_nl_rows: bad index");
    if (!n || !dim) return;

    const Exl3DeviceGuard device_guard(out.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t blocks = n * (dim / 32);
    static const char* name = "ngram_iq4_nl_rtc";
    auto kernel = rtc_get_or_compile(out.get_device(), name, {"rtc_kernels/ngram_iq4_nl.cuh"}, name, {}, {}, IQ4_NL_THREADS, 1, 1);
    const void* in = rows.data_ptr();
    const void* ix = index ? index->data_ptr() : nullptr;
    void* to = out.data_ptr();
    const int row_blocks = (int) (dim / 32);
    void* args[] = { &in, &ix, &to, (void*) &blocks, (void*) &row_blocks };
    kernel->launch((int) CEIL_DIVIDE(blocks, IQ4_NL_THREADS), 1, 1, args, stream);
}
