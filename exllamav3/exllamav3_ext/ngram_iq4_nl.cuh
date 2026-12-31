// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

// Included by ngram.cu.

// Rows of GGUF's IQ4_NL blocks, nine 16-bit words to 32 values: an fp16 scale, then 16 bytes with the level indices of values 0..15
// in their low nibbles and of 16..31 in their high ones. A thread to a block
#define IQ4_NL_WORDS 9
#define IQ4_NL_THREADS 128

__device__ __forceinline__ float iq4_nl_level(unsigned int i)
{
    // -127 -104 -83 -65 -49 -35 -22 -10, 1 13 25 38 53 69 89 113
    const unsigned long long t = (i & 8) ? 0x7159453526190d01ull : 0xf6eaddcfbfad9881ull;
    return (float) (int8_t) (t >> ((i & 7) * 8));
}

__global__ __launch_bounds__(IQ4_NL_THREADS)
void ngram_iq4_nl_kernel
(
    const uint16_t* __restrict__ rows,
    const int64_t* __restrict__ index,
    half* __restrict__ out,
    const int64_t num_blocks,
    const int row_blocks
)
{
    const int64_t i = (int64_t) blockIdx.x * IQ4_NL_THREADS + threadIdx.x;
    if (i >= num_blocks) return;
    const int64_t row = i / row_blocks;
    const uint16_t* q = rows + ((index ? index[row] : row) * row_blocks + i % row_blocks) * IQ4_NL_WORDS;
    half* o = out + i * 32;
    const float scale = __half2float(*(const half*) q);
    #pragma unroll
    for (int w = 0; w < IQ4_NL_WORDS - 1; ++w)
    {
        const unsigned int c = q[1 + w];
        o[2 * w]      = __float2half_rn(iq4_nl_level(c & 15) * scale);
        o[2 * w + 1]  = __float2half_rn(iq4_nl_level((c >> 8) & 15) * scale);
        o[2 * w + 16] = __float2half_rn(iq4_nl_level((c >> 4) & 15) * scale);
        o[2 * w + 17] = __float2half_rn(iq4_nl_level(c >> 12) * scale);
    }
}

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

    const at::cuda::OptionalCUDAGuard device_guard(out.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int64_t blocks = n * (dim / 32);
    ngram_iq4_nl_kernel<<<(unsigned int) CEIL_DIVIDE(blocks, IQ4_NL_THREADS), IQ4_NL_THREADS, 0, stream>>>
    (
        (const uint16_t*) rows.data_ptr(),
        index ? (const int64_t*) index->data_ptr() : nullptr,
        (half*) out.data_ptr(),
        blocks,
        (int) (dim / 32)
    );
    cuda_check(cudaPeekAtLastError());
}
