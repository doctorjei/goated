// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

// Included by routing.cu, whose limits and types it uses.

#include "routing_dot.cuh"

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

bool routing_std_fused_fits(int64_t m, int64_t k, int64_t num_experts, int64_t K)
{
    return m >= 1 && m <= 8 && (k == 2048 || k == 2560) && num_experts <= MAX_NUM_EXPERTS && K >= 1 && K <= MAX_K && K <= num_experts;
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
