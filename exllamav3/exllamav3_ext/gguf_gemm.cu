// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#include <cuda_fp16.h>
#include "gguf_gemm.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "util.h"
#include "util.cuh"
#if defined(USE_ROCM)
    #include "rocm/hc_dpp_rdna.cuh"
#endif

/*

Few rows of activations against a matrix in GGUF's Q6_K blocks. Reading the blocks takes 0.82 bytes a weight instead of
the 2 of an fp16 copy, and the weights are reconstructed exactly.

A block of 256 threads owns OUTPUTS consecutive outputs. Thread t owns column t of every 256-value superblock, so its
place in the block layout never changes and its part of x stays in registers. Sums over the threads go through a
butterfly within each group of 32 (eight outputs at a time: every step halves the outputs a lane carries), then through
shared memory over the eight groups.

Q6_K superblock, 210 bytes for 256 values: ql[128] low nibbles, qh[64] upper two bits, int8 scales[16], half d.
value = d * scale[i / 16] * (q - 32)

*/

#define Q6K_BLOCK_BYTES 210
#define Q6K_MAX_M 8                 // rows of x per launch
#define Q6K_THREADS 256
#ifndef Q6K_OUTPUTS
#define Q6K_OUTPUTS 32              // outputs per block of threads
#endif

template <typename T> __device__ __forceinline__ float q6k_load(T v);
template <> __device__ __forceinline__ float q6k_load<half>(half v) { return __half2float(v); }
template <> __device__ __forceinline__ float q6k_load<float>(float v) { return v; }
__device__ __forceinline__ void q6k_store(half* p, float v) { *p = __float2half(v); }
__device__ __forceinline__ void q6k_store(float* p, float v) { *p = v; }

#if defined(USE_ROCM)
    #include "rocm/q6k_wmma.cuh"
#endif

// __shfl_xor(v, o, 32) for a power of two o known at compile time once the loops are unrolled. ROCm's own is a round trip
// through shared memory
__device__ __forceinline__ float q6k_xor(float v, int o)
{
#if defined(USE_ROCM)
    switch (o)
    {
        case 1: return hc_xor16<1>(v);
        case 2: return hc_xor16<2>(v);
        case 4: return hc_xor16<4>(v);
        case 8: return hc_xor16<8>(v);
        default: return hc_permlanex16(v);
    }
#else
    return __shfl_xor_sync(0xffffffffu, v, o, 32);
#endif
}

// B: superblocks per row of W, M: rows of x
template <int B, int M, typename TX, typename TY>
__global__ __launch_bounds__(Q6K_THREADS) void q6k_gemm_kernel
(
    const uint8_t* __restrict__ w,
    const TX* __restrict__ x,
    TY* __restrict__ y,
    int size_n,
    int64_t y_stride
)
{
    __shared__ float part[8][Q6K_OUTPUTS * M];
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int group = t >> 5;

    // Place of value t in a superblock
    const int half_ = t >> 7;
    const int j = t & 127;
    const int ql_at = half_ * 64 + (j & 63);
    const int ql_shift = (j >> 6) * 4;
    const int qh_at = 128 + half_ * 32 + (j & 31);
    const int qh_shift = (j >> 5) * 2;
    const int sc_at = 192 + (t >> 4);

    float xs[B * M];
    #pragma unroll
    for (int b = 0; b < B; ++b)
        #pragma unroll
        for (int m = 0; m < M; ++m)
            xs[b * M + m] = q6k_load<TX>(x[(m * B + b) * 256 + t]);

    const int n0 = blockIdx.x * Q6K_OUTPUTS;
    const int64_t row_bytes = B * Q6K_BLOCK_BYTES;

    for (int g = 0; g < Q6K_OUTPUTS; g += 8)
    {
        float acc[8 * M];
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            #pragma unroll
            for (int m = 0; m < M; ++m) acc[i * M + m] = 0.0f;
            // Past the end: the last output again, dropped below. A branch here would keep the loop from unrolling
            const uint8_t* p = w + MIN(n0 + g + i, size_n - 1) * row_bytes;
            #pragma unroll
            for (int b = 0; b < B; ++b)
            {
                const uint8_t* q = p + b * Q6K_BLOCK_BYTES;
                const int code = ((q[ql_at] >> ql_shift) & 15) | (((q[qh_at] >> qh_shift) & 3) << 4);
                const float d = __half2float(*(const half*) (q + 208)) * (float) (int8_t) q[sc_at];
                const float v = d * (float) (code - 32);
                #pragma unroll
                for (int m = 0; m < M; ++m) acc[i * M + m] += v * xs[b * M + m];
            }
        }

        // Lanes whose bits 2, 1, 0 spell i end with output i, summed over the lanes that differ in those bits
        #pragma unroll
        for (int step = 0; step < 3; ++step)
        {
            const int h = 4 >> step;
            const bool up = lane & h;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int m = 0; m < M; ++m)
                {
                    if (i >= h) continue;
                    const float keep = up ? acc[(i + h) * M + m] : acc[i * M + m];
                    const float give = up ? acc[i * M + m] : acc[(i + h) * M + m];
                    acc[i * M + m] = keep + q6k_xor(give, h);
                }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m)
        {
            float s = acc[m];
            s += q6k_xor(s, 8);
            s += q6k_xor(s, 16);
            if (lane < 8) part[group][m * Q6K_OUTPUTS + g + lane] = s;
        }
    }
    __syncthreads();

    for (int i = t; i < Q6K_OUTPUTS * M; i += Q6K_THREADS)
    {
        const int n = n0 + i % Q6K_OUTPUTS;
        if (n >= size_n) continue;
        float s = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) s += part[k][i];
        q6k_store(y + (i / Q6K_OUTPUTS) * y_stride + n, s);
    }
}

template <int B, int M, typename TX, typename TY>
static void q6k_launch(const uint8_t* w, const TX* x, TY* y, int m, int size_n, int64_t y_stride, cudaStream_t stream)
{
    if constexpr (M > 1)
        if (m < M) return q6k_launch<B, M - 1, TX, TY>(w, x, y, m, size_n, y_stride, stream);
    q6k_gemm_kernel<B, M, TX, TY><<<CEIL_DIVIDE(size_n, Q6K_OUTPUTS), Q6K_THREADS, 0, stream>>>(w, x, y, size_n, y_stride);
}

template <typename TX, typename TY>
static void q6k_run(const at::Tensor& w, const at::Tensor& x, at::Tensor& y, cudaStream_t stream)
{
    const int64_t rows = x.size(0);
    for (int64_t a = 0; a < rows; a += Q6K_MAX_M)
        q6k_launch<8, Q6K_MAX_M, TX, TY>
        (
            (const uint8_t*) w.data_ptr(), (const TX*) x.data_ptr() + a * x.size(1), (TY*) y.data_ptr() + a * y.stride(0),
            (int) MIN(rows - a, (int64_t) Q6K_MAX_M), (int) w.size(0), y.stride(0), stream
        );
}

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

    const at::cuda::OptionalCUDAGuard device_guard(w.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
#if defined(USE_ROCM)
    if (q6k_rdna::supported(w.device().index()))
    {
        if (xf && yf)  q6k_rdna::run<float, float>(w, x, y, stream);
        else if (xf)   q6k_rdna::run<float, half>(w, x, y, stream);
        else if (yf)   q6k_rdna::run<half, float>(w, x, y, stream);
        else           q6k_rdna::run<half, half>(w, x, y, stream);
        cuda_check(cudaPeekAtLastError());
        return;
    }
#endif
    if (xf && yf)  q6k_run<float, float>(w, x, y, stream);
    else if (xf)   q6k_run<float, half>(w, x, y, stream);
    else if (yf)   q6k_run<half, float>(w, x, y, stream);
    else           q6k_run<half, half>(w, x, y, stream);
    cuda_check(cudaPeekAtLastError());
}

// A thread to a value, a block of threads to a superblock of Q6_K or eight blocks of Q8_0 (half scale, int8 values[32])
template <bool Q6K, typename TY>
__global__ __launch_bounds__(256) void gguf_dequant_rows_kernel(const uint8_t* __restrict__ rows, TY* __restrict__ out)
{
    const int t = threadIdx.x;
    float v;
    if constexpr (Q6K)
    {
        const uint8_t* q = rows + (size_t) blockIdx.x * Q6K_BLOCK_BYTES;
        const int j = t & 127;
        const int code = ((q[(t >> 7) * 64 + (j & 63)] >> ((j >> 6) * 4)) & 15) | (((q[128 + (t >> 7) * 32 + (j & 31)] >> ((j >> 5) * 2)) & 3) << 4);
        v = (float) (int8_t) q[192 + (t >> 4)] * __half2float(*(const half*) (q + 208)) * (float) (code - 32);
    }
    else
    {
        const uint8_t* q = rows + ((size_t) blockIdx.x * 8 + (t >> 5)) * 34;
        v = (float) (int8_t) q[2 + (t & 31)] * __half2float(*(const half*) q);
    }
    q6k_store(out + (size_t) blockIdx.x * 256 + t, v);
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

    const at::cuda::OptionalCUDAGuard device_guard(out.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const auto launch = [&](auto* p)
    {
        const uint8_t* in = (const uint8_t*) rows.data_ptr();
        if (q6k) gguf_dequant_rows_kernel<true><<<(unsigned int) blocks, 256, 0, stream>>>(in, p);
        else     gguf_dequant_rows_kernel<false><<<(unsigned int) blocks, 256, 0, stream>>>(in, p);
    };
    if (yf) launch((float*) out.data_ptr());
    else    launch((half*) out.data_ptr());
    cuda_check(cudaPeekAtLastError());
}
