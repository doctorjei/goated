// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

// Included by routing.cu, whose limits and types it uses.

// Products of a few rows with a transposed fp16 matrix: the arithmetic of routing_gemv_f32_kernel (the same chain per lane
// and the same shuffle tree, so the same bits), with all loads of a matrix row under way before the first is needed
#define RGF_WARPS 8
#define RGF_STEP 4                  // columns of x a lane loads at a time

template <int M, int COLS, typename T>      // rows of x; half2 columns to a lane
__device__ __forceinline__ void few_rows_dot
(
    const half* __restrict__ x,         // (M, k)
    const half* __restrict__ gate_t,    // (rows, k)
    T* __restrict__ scores,             // (M, rows)
    const int rows,
    const int first                     // row of the block's first warp
)
{
    static_assert(COLS % RGF_STEP == 0);
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row = first + warp;
    if (row < rows)
    {
        const half2* x2 = (const half2*) x;
        const half2* w2 = (const half2*) (gate_t + (size_t) row * COLS * 64);
        half2 xv[2][RGF_STEP][M];
        const auto load_x = [&](half2 (&v)[RGF_STEP][M], int j0)
        {
            #pragma unroll
            for (int j = 0; j < RGF_STEP; ++j)
                #pragma unroll
                for (int r = 0; r < M; ++r) v[j][r] = x2[(r * COLS + j0 + j) * 32 + lane];
        };
        load_x(xv[0], 0);
        half2 w[COLS];
        #pragma unroll
        for (int j = 0; j < COLS; ++j) w[j] = w2[j * 32 + lane];

        float sum[M] = {};
        #pragma unroll
        for (int j0 = 0; j0 < COLS; j0 += RGF_STEP)
        {
            const int at = j0 / RGF_STEP & 1;
            if (j0 + RGF_STEP < COLS) load_x(xv[at ^ 1], j0 + RGF_STEP);
            #pragma unroll
            for (int j = 0; j < RGF_STEP; ++j)
            {
                const float2 wf = __half22float2(w[j0 + j]);
                #pragma unroll
                for (int r = 0; r < M; ++r)
                {
                    const float2 xf = __half22float2(xv[at][j][r]);
                    sum[r] = fmaf(xf.x, wf.x, sum[r]);
                    sum[r] = fmaf(xf.y, wf.y, sum[r]);
                }
            }
            #if defined(USE_ROCM)
                // The loads after this step wait for its sums: hipcc otherwise puts all sums last, and x does not fit
                #pragma unroll
                for (int r = 0; r < M; ++r) asm volatile("" : "+v"(sum[r]));
            #endif
        }
        #pragma unroll
        for (int r = 0; r < M; ++r)
        {
            const float v = hc_warp_sum_lane0(sum[r]);
            if (lane != 0) continue;
            if constexpr (std::is_same_v<T, float>) scores[r * rows + row] = v;
            else scores[r * rows + row] = __float2half_rn(v);
        }
    }
}

template <int M, int COLS>
__global__ __launch_bounds__(RGF_WARPS * 32)
void few_rows_gemm_kernel(const half* __restrict__ x, const half* __restrict__ w_t, half* __restrict__ y, const int rows)
{
    few_rows_dot<M, COLS>(x, w_t, y, rows, blockIdx.x * RGF_WARPS);
}

// Experts and weights of one row from its logits, by one warp, as routing_std_topk_kernel
__device__ __forceinline__ void routing_std_select(const float* logits, int* indices, float* weights, const int num_experts, const int K)
{
    const int lane = threadIdx.x % 32;
    float e;
    int out_idx;
    warp_topk_shared(logits, nullptr, num_experts, K, e, out_idx);
    const float max_logit = __shfl_sync(0xffffffffu, e, 0);     // lane 0 has the best
    e = lane < K ? exp_det(e - max_logit) : 0.0f;
    e /= warp_reduce_sum_first_k(e, K) + 1e-20f;
    if (lane < K)
    {
        indices[lane] = out_idx;
        weights[lane] = __half2float(__float2half_rn(e));
    }
}

// Softmax routing of a few rows by blocks 0 .. blocks - 1: the last one to arrive selects from the finished products as
// routing_std_topk_kernel does, one warp to a row of x, and resets the counter. gate_t may have rows past the experts'
// (the gate of a shared expert); their products are only stored
template <int M, int COLS>
__device__ __forceinline__ void routing_std_fused_block
(
    const half* __restrict__ x,         // (M, k)
    const half* __restrict__ gate_t,    // (rows, k)
    float* __restrict__ scores,         // (M, rows)
    int* __restrict__ topk_indices,     // (M, K)
    float* __restrict__ topk_weights,   // (M, K)
    const int rows,
    const int num_experts,
    const int K,
    unsigned int* counter,
    const int block,
    const unsigned int blocks
)
{
    static_assert(M <= RGF_WARPS);
    __shared__ bool sh_last;
    const int warp = threadIdx.x / 32;
    few_rows_dot<M, COLS>(x, gate_t, scores, rows, block * RGF_WARPS);

    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) sh_last = atomicAdd(counter, 1u) == blocks - 1;
    __syncthreads();
    if (!sh_last) return;
    __threadfence();
    if (threadIdx.x == 0) *counter = 0u;
    if (warp < M) routing_std_select(scores + warp * rows, topk_indices + warp * K, topk_weights + warp * K, num_experts, K);
}

__device__ unsigned int g_routing_std_fused_counter;

template <int M, int COLS>
__global__ __launch_bounds__(RGF_WARPS * 32)
void routing_std_fused_kernel
(
    const half* __restrict__ x,
    const half* __restrict__ gate_t,
    float* __restrict__ scores,
    int* __restrict__ topk_indices,
    float* __restrict__ topk_weights,
    const int rows,
    const int num_experts,
    const int K
)
{
    routing_std_fused_block<M, COLS>(x, gate_t, scores, topk_indices, topk_weights, rows, num_experts, K, &g_routing_std_fused_counter, blockIdx.x, gridDim.x);
}

template <int M, int COLS>
static void routing_std_fused_launch
(
    int m, const half* x, const half* gate_t, float* scores, int* topk_indices, float* topk_weights,
    int rows, int num_experts, int K, cudaStream_t stream
)
{
    if constexpr (M > 1)
        if (m < M) return routing_std_fused_launch<M - 1, COLS>(m, x, gate_t, scores, topk_indices, topk_weights, rows, num_experts, K, stream);
    routing_std_fused_kernel<M, COLS><<<CEIL_DIVIDE(rows, RGF_WARPS), RGF_WARPS * 32, 0, stream>>>
        (x, gate_t, scores, topk_indices, topk_weights, rows, num_experts, K);
}

template <int M, int COLS>
static void few_rows_gemm_launch(int m, const half* x, const half* w_t, half* y, int rows, cudaStream_t stream)
{
    if constexpr (M > 1)
        if (m < M) return few_rows_gemm_launch<M - 1, COLS>(m, x, w_t, y, rows, stream);
    few_rows_gemm_kernel<M, COLS><<<CEIL_DIVIDE(rows, RGF_WARPS), RGF_WARPS * 32, 0, stream>>>(x, w_t, y, rows);
}

bool few_rows_gemm_fits(int64_t m, int64_t k)
{
    return m >= 1 && m <= 8 && (k == 2048 || k == 2560);
}

/*
Product of up to 8 rows with a transposed matrix (few_rows_gemm_fits)

x: float16, shape (m, k)
w_t: float16, shape (n, k)
y: float16, shape (m, n)
*/

void few_rows_gemm(const at::Tensor& x, const at::Tensor& w_t, at::Tensor y)
{
    const at::cuda::OptionalCUDAGuard device_guard(y.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(x, kHalf);
    TORCH_CHECK_DTYPE(w_t, kHalf);
    TORCH_CHECK_DTYPE(y, kHalf);
    TORCH_CHECK(w_t.dim() == 2 && few_rows_gemm_fits(x.numel() / w_t.size(1), w_t.size(1)), "few_rows_gemm: unsupported shape");
    const int64_t n = w_t.size(0), k = w_t.size(1), m = x.numel() / k;
    TORCH_CHECK(x.numel() == m * k && y.numel() == m * n && x.is_contiguous() && w_t.is_contiguous() && y.is_contiguous(),
                "few_rows_gemm: bad operands");
    const auto launch = k == 2048 ? few_rows_gemm_launch<8, 32> : few_rows_gemm_launch<8, 40>;
    launch((int) m, (const half*) x.data_ptr(), (const half*) w_t.data_ptr(), (half*) y.data_ptr(), (int) n, stream);
    cuda_check(cudaPeekAtLastError());
}

bool routing_std_fused_fits(int64_t m, int64_t k, int64_t num_experts, int64_t K)
{
    return few_rows_gemm_fits(m, k) && num_experts <= MAX_NUM_EXPERTS && K >= 1 && K <= MAX_K && K <= num_experts;
}

/*
Softmax routing of up to 8 rows (routing_std_fused_fits)

hidden: float16, shape (m, k)
gate_t: transposed router gate, float16, shape (num_experts + n, k): rows past the experts' are projected as well
scores: float32, shape (m, num_experts + n)
topk_indices: int32, shape (m, K)
topk_weights: float32, shape (m, K)
*/

void routing_std_fused
(
    const at::Tensor& hidden,
    const at::Tensor& gate_t,
    at::Tensor scores,
    at::Tensor topk_indices,
    at::Tensor topk_weights,
    int num_experts
)
{
    const at::cuda::OptionalCUDAGuard device_guard(scores.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(hidden, kHalf);
    TORCH_CHECK_DTYPE(gate_t, kHalf);
    TORCH_CHECK_DTYPE(scores, kFloat);
    TORCH_CHECK_DTYPE(topk_indices, kInt);
    TORCH_CHECK_DTYPE(topk_weights, kFloat);
    TORCH_CHECK(hidden.dim() == 2 && gate_t.dim() == 2 && topk_indices.dim() == 2, "routing_std_fused: expected matrices");
    const int64_t m = hidden.size(0), k = hidden.size(1), rows = gate_t.size(0), K = topk_indices.size(1);
    const auto dense = [](const at::Tensor& t, int64_t numel) { return t.is_contiguous() && t.numel() == numel; };
    TORCH_CHECK(routing_std_fused_fits(m, k, num_experts, K) && rows >= num_experts, "routing_std_fused: unsupported shape");
    TORCH_CHECK(dense(hidden, m * k) && dense(gate_t, rows * k) && dense(scores, m * rows) &&
                dense(topk_indices, m * K) && dense(topk_weights, m * K), "routing_std_fused: bad operands");
    const auto launch = k == 2048 ? routing_std_fused_launch<8, 32> : routing_std_fused_launch<8, 40>;
    launch
    (
        (int) m, (const half*) hidden.data_ptr(), (const half*) gate_t.data_ptr(), (float*) scores.data_ptr(),
        (int*) topk_indices.data_ptr(), (float*) topk_weights.data_ptr(), (int) rows, num_experts, (int) K, stream
    );
    cuda_check(cudaPeekAtLastError());
}

#if defined(USE_ROCM)
    #include "rocm/moe_front_rdna.cuh"
    #include "rocm/moe_prompt_rdna.cuh"
#endif
