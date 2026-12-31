// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

// RDNA3: softmax router of a prompt pass and the gate of the shared expert in one launch, on the matrix cores.
//
// A block takes 128 tokens, a warp 16 of them with all experts. The gates pass through LDS in windows of 32 columns, x comes
// from memory as it is. Logits add up in float, as in the kernels for a few rows, and stay in registers until a warp selects
// the experts of its tokens, four at a time.
// Included by routing.cu.

#include "../hc_lanes.cuh"
#include "rdna_wmma.cuh"

namespace moe_prompt_rdna
{

constexpr int WARPS = 8;
constexpr int THREADS = WARPS * 32;
constexpr int TOKENS = WARPS * 16;
constexpr int EXPERTS = 256;
constexpr int TILES = EXPERTS / 16;
constexpr int WINDOW = 32;                      // columns staged at a time
constexpr int STRIDE = WINDOW + 8;              // keeps the lanes of a fragment read on different LDS banks
constexpr int PICK = 4;                         // tokens of a warp whose logits are in LDS at the same time

typedef _Float16 half2_v __attribute__((ext_vector_type(2)));
// uint4 is a struct: the compiler leaves one in memory that is only copied
typedef uint32_t quad __attribute__((ext_vector_type(4)));

// Takes a copy: __builtin_bit_cast of an element of a vector reads element 0, whichever it is given
__device__ __forceinline__ half2_v as_half2(uint32_t v) { return __builtin_bit_cast(half2_v, v); }

__device__ __forceinline__ half16_t lds_fragment(const half* p)
{
    quad v[2];
    v[0] = ((const quad*) p)[0];
    v[1] = ((const quad*) p)[1];
    half16_t r;
    __builtin_memcpy(&r, v, sizeof(r));
    return r;
}

// warp_topk_shared and the softmax of routing_std_select, with the lanes' reductions in DPP
__device__ __forceinline__ void select(const float* logits, int* experts, float* weights, int used)
{
    constexpr int OWN = EXPERTS / 32;
    const int lane = threadIdx.x % 32;
    float own[OWN];
    #pragma unroll
    for (int j = 0; j < OWN; ++j) own[j] = logits[lane + 32 * j];
    float logit = 0.0f, best_logit = 0.0f;
    int expert = 0;
    #pragma nounroll
    for (int k = 0; k < used; ++k)
    {
        float best = own[0];
        int at = 0;
        #pragma unroll
        for (int j = 1; j < OWN; ++j)
            if (own[j] > best)
            {
                best = own[j];
                at = j;
            }
        const float top = hc_xor_max<1, 32>(best, 0xffffffffu);
        const int src = __builtin_ctz(__builtin_amdgcn_ballot_w32(best == top));    // ties: the lowest lane
        const int winner = __builtin_amdgcn_readlane(lane + 32 * at, src);
        if (k == 0) best_logit = top;
        if (lane == k)
        {
            logit = top;
            expert = winner;
        }
        #pragma unroll
        for (int j = 0; j < OWN; ++j)
            if (lane == src && j == at) own[j] = -1.0e30f;
    }
    const float e = lane < used ? exp_det(logit - best_logit) : 0.0f;
    const float sum = hc_xor_sum<1, 32>(e, 0xffffffffu);
    if (lane < used)
    {
        experts[lane] = expert;
        weights[lane] = __half2float(__float2half_rn(e / (sum + 1e-20f)));
    }
}

template <int K>
__global__ __launch_bounds__(THREADS) void router_kernel
(
    const half* __restrict__ x,                 // (tokens, K)
    const half* __restrict__ gates,             // (EXPERTS + 1, K)
    int* __restrict__ experts,                  // (tokens, used)
    float* __restrict__ weights,                // (tokens, used)
    float* __restrict__ shared_gate,            // (tokens)
    const int tokens,
    const int used
)
{
    constexpr int STEPS = K / WINDOW;
    __shared__ __attribute__((aligned(16))) union
    {
        half gates[2][EXPERTS][STRIDE];
        float logits[WARPS][PICK][EXPERTS];
    } sh;

    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const bool upper = lane >= 16;
    const int first = blockIdx.x * TOKENS + warp * 16;
    // Rows past the last token repeat it and are never stored
    const quad* x_at = (const quad*) (x + (size_t) min(first + lane % 16, tokens - 1) * K);
    const quad* w_at = (const quad*) (gates + (size_t) threadIdx.x * K);
    const quad* g_at = (const quad*) (gates + (size_t) EXPERTS * K) + upper;

    // The next step's values are on their way while this one's multiply
    quad xn[4], wn[4], gn[2];
    const auto fetch = [&] (int step)
    {
        #pragma unroll
        for (int i = 0; i < 4; ++i) xn[i] = x_at[step * 4 + i];
        #pragma unroll
        for (int i = 0; i < 4; ++i) wn[i] = w_at[step * 4 + i];
        #pragma unroll
        for (int i = 0; i < 2; ++i) gn[i] = g_at[step * 4 + i * 2];
    };
    // The shared expert's gate: eight of every 16 columns to a half of the warp
    const auto dot = [] (quad u, quad v, float g)
    {
        g = __builtin_amdgcn_fdot2(as_half2(u.x), as_half2(v.x), g, false);
        g = __builtin_amdgcn_fdot2(as_half2(u.y), as_half2(v.y), g, false);
        g = __builtin_amdgcn_fdot2(as_half2(u.z), as_half2(v.z), g, false);
        return __builtin_amdgcn_fdot2(as_half2(u.w), as_half2(v.w), g, false);
    };
    fetch(0);
    WmmaFragC z[TILES];
    #pragma unroll
    for (int i = 0; i < TILES; ++i) z[i].clear();
    float g = 0.0f;
    #pragma nounroll
    for (int step = 0; step < STEPS; ++step)
    {
        const int slot = step & 1;
        quad* dst = (quad*) sh.gates[slot][threadIdx.x];
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[i] = wn[i];
        WmmaFragA a[2];
        __builtin_memcpy(&a[0].data, &xn[0], sizeof(half16_t));
        __builtin_memcpy(&a[1].data, &xn[2], sizeof(half16_t));
        g = dot(upper ? xn[1] : xn[0], gn[0], g);
        g = dot(upper ? xn[3] : xn[2], gn[1], g);
        asm volatile("" : "+v"(g));             // summed before the next values load
        if (step + 1 < STEPS) fetch(step + 1);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");      // LDS alone, not the loads in flight
        __builtin_amdgcn_s_barrier();
        asm volatile("" ::: "memory");
        #pragma unroll
        for (int k = 0; k < 2; ++k)
            #pragma unroll
            for (int i = 0; i < TILES; ++i)
            {
                WmmaFragB w;
                w.data = lds_fragment(&sh.gates[slot][i * 16 + lane % 16][k * 16]);
                rdna_wmma::mma_sync(z[i], a[k], w);
            }
    }

    g += hc_xor<16>(g);
    if (!upper && first + lane < tokens) shared_gate[first + lane] = g;

    // A lane holds every other expert, 2 * i + upper, of its token
    #pragma nounroll
    for (int p = 0; p < 16; p += PICK)
    {
        __syncthreads();
        const int r = lane % 16 - p;
        if (r >= 0 && r < PICK)
            #pragma unroll
            for (int i = 0; i < TILES; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j) sh.logits[warp][r][i * 16 + 2 * j + upper] = z[i][j];
        __syncthreads();
        #pragma nounroll
        for (int q = 0; q < PICK; ++q)
        {
            const int token = first + p + q;
            if (token < tokens) select(sh.logits[warp][q], experts + (size_t) token * used, weights + (size_t) token * used, used);
        }
    }
}

}  // namespace moe_prompt_rdna

bool routing_prompt_fits(int device, int64_t k, int64_t num_experts, int64_t used)
{
    return k == 2048 && num_experts == moe_prompt_rdna::EXPERTS && used >= 1 && used <= 32
        && !strncmp(at::cuda::getDeviceProperties(device)->gcnArchName, "gfx11", 5);
}

void routing_prompt
(
    const at::Tensor& x,                        // (tokens, k) half
    const at::Tensor& gates,                    // (experts + 1, k) half: the router's rows, then the shared expert's gate
    at::Tensor experts,                         // (tokens, used) int
    at::Tensor weights,                         // (tokens, used) float
    at::Tensor shared_gate                      // (tokens) float, before the sigmoid
)
{
    using namespace moe_prompt_rdna;
    TORCH_CHECK_DTYPE(x, kHalf);
    TORCH_CHECK_DTYPE(gates, kHalf);
    TORCH_CHECK_DTYPE(experts, kInt);
    TORCH_CHECK_DTYPE(weights, kFloat);
    TORCH_CHECK_DTYPE(shared_gate, kFloat);
    const auto dense = [](const at::Tensor& t, int64_t numel) { return t.is_cuda() && t.is_contiguous() && t.numel() == numel; };
    TORCH_CHECK(x.dim() == 2 && gates.dim() == 2 && experts.dim() == 2, "routing_prompt: expected matrices");
    const int64_t n = x.size(0), k = x.size(1), used = experts.size(1);
    TORCH_CHECK(n > 0 && routing_prompt_fits(x.device().index(), k, gates.size(0) - 1, used), "routing_prompt: unsupported shape");
    TORCH_CHECK(dense(x, n * k) && dense(gates, (EXPERTS + 1) * k) && dense(experts, n * used) && dense(weights, n * used) &&
                dense(shared_gate, n), "routing_prompt: bad operands");
    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    router_kernel<2048><<<(n + TOKENS - 1) / TOKENS, THREADS, 0, stream>>>
        ((const half*) x.data_ptr(), (const half*) gates.data_ptr(), (int*) experts.data_ptr(), (float*) weights.data_ptr(),
         (float*) shared_gate.data_ptr(), (int) n, (int) used);
    cuda_check(cudaPeekAtLastError());
}
