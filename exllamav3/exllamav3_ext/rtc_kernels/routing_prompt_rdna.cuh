// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

// hipRTC kernel routing_prompt_rtc (K_HIDDEN)
//
// RDNA3: softmax router of a prompt pass and the gate of the shared expert in one launch, on the matrix cores.
//
// A block takes 128 tokens, a warp 16 of them with all experts. The gates pass through LDS in windows of 32 columns, x comes
// from memory as it is. Logits add up in float, as in the kernels for a few rows, and stay in registers until a warp selects
// the experts of its tokens, four at a time.

#include "rtc_rdna3.cuh"
#include "rtc_det_gemm.cuh"

constexpr int WARPS = 8;
constexpr int THREADS = WARPS * 32;
constexpr int TOKENS = WARPS * 16;
constexpr int EXPERTS = 256;
constexpr int TILES = EXPERTS / 16;
constexpr int WINDOW = 32;                      // columns staged at a time
constexpr int STRIDE = WINDOW + 8;              // keeps the lanes of a fragment read on different LDS banks
constexpr int PICK = 4;                         // tokens of a warp whose logits are in LDS at the same time

// warp_topk_shared and the softmax of routing_std_select (routing.cuh), with the lanes' reductions in DPP
RTC_INLINE void select(const float* logits, int* experts, float* weights, int used)
{
    constexpr int OWN = EXPERTS / 32;
    const int lane = threadIdx.x % 32;
    float own[OWN];
    RTC_UNROLL
    for (int j = 0; j < OWN; ++j) own[j] = logits[lane + 32 * j];
    float logit = 0.0f, best_logit = 0.0f;
    int expert = 0;
    #pragma nounroll
    for (int k = 0; k < used; ++k)
    {
        float best = own[0];
        int at = 0;
        RTC_UNROLL
        for (int j = 1; j < OWN; ++j)
            if (own[j] > best)
            {
                best = own[j];
                at = j;
            }
        const float top = xor_max<1, 32>(best);
        const int src = __builtin_ctz(__builtin_amdgcn_ballot_w32(best == top));    // ties: the lowest lane
        const int winner = __builtin_amdgcn_readlane(lane + 32 * at, src);
        if (k == 0) best_logit = top;
        if (lane == k)
        {
            logit = top;
            expert = winner;
        }
        RTC_UNROLL
        for (int j = 0; j < OWN; ++j)
            if (lane == src && j == at) own[j] = -1.0e30f;
    }
    const float e = lane < used ? rtc_exp_det(logit - best_logit) : 0.0f;
    const float sum = xor_sum<1, 32>(e);
    if (lane < used)
    {
        experts[lane] = expert;
        weights[lane] = rtc_h_to_f(rtc_f_to_h(e / (sum + 1e-20f)));
    }
}

extern "C" __global__ __launch_bounds__(THREADS) void routing_prompt_rtc
(
    const rtc_half* __restrict__ x,             // (tokens, K)
    const rtc_half* __restrict__ gates,         // (EXPERTS + 1, K)
    int* __restrict__ experts,                  // (tokens, used)
    float* __restrict__ weights,                // (tokens, used)
    float* __restrict__ shared_gate,            // (tokens)
    const int tokens,
    const int used
)
{
    constexpr int K = K_HIDDEN, STEPS = K / WINDOW;
    __shared__ __attribute__((aligned(16))) union
    {
        rtc_half gates[2][EXPERTS][STRIDE];
        float logits[WARPS][PICK][EXPERTS];
    } sh;

    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const bool upper = lane >= 16;
    const int first = blockIdx.x * TOKENS + warp * 16;
    // Rows past the last token repeat it and are never stored
    const uint4_v* x_at = (const uint4_v*) (x + (u64) min(first + lane % 16, tokens - 1) * K);
    const uint4_v* w_at = (const uint4_v*) (gates + (u64) threadIdx.x * K);
    const uint4_v* g_at = (const uint4_v*) (gates + (u64) EXPERTS * K) + upper;

    // The next step's values are on their way while this one's multiply
    uint4_v xn[4], wn[4], gn[2];
    const auto fetch = [&] (int step)
    {
        RTC_UNROLL
        for (int i = 0; i < 4; ++i) xn[i] = x_at[step * 4 + i];
        RTC_UNROLL
        for (int i = 0; i < 4; ++i) wn[i] = w_at[step * 4 + i];
        RTC_UNROLL
        for (int i = 0; i < 2; ++i) gn[i] = g_at[step * 4 + i * 2];
    };
    // The shared expert's gate: eight of every 16 columns to a half of the warp
    const auto dot = [] (uint4_v u, uint4_v v, float g)
    {
        g = __builtin_amdgcn_fdot2(as_half2(u.x), as_half2(v.x), g, false);
        g = __builtin_amdgcn_fdot2(as_half2(u.y), as_half2(v.y), g, false);
        g = __builtin_amdgcn_fdot2(as_half2(u.z), as_half2(v.z), g, false);
        return __builtin_amdgcn_fdot2(as_half2(u.w), as_half2(v.w), g, false);
    };
    fetch(0);
    float8_t z[TILES];
    RTC_UNROLL
    for (int i = 0; i < TILES; ++i) z[i] = (float8_t) 0.0f;
    float g = 0.0f;
    #pragma nounroll
    for (int step = 0; step < STEPS; ++step)
    {
        const int slot = step & 1;
        uint4_v* dst = (uint4_v*) sh.gates[slot][threadIdx.x];
        RTC_UNROLL
        for (int i = 0; i < 4; ++i) dst[i] = wn[i];
        const half16_t a[2] = { fragment(xn[0], xn[1]), fragment(xn[2], xn[3]) };
        g = dot(upper ? xn[1] : xn[0], gn[0], g);
        g = dot(upper ? xn[3] : xn[2], gn[1], g);
        asm volatile("" : "+v"(g));             // summed before the next values load
        if (step + 1 < STEPS) fetch(step + 1);
        lds_barrier();
        RTC_UNROLL
        for (int k = 0; k < 2; ++k)
            RTC_UNROLL
            for (int i = 0; i < TILES; ++i)
            {
                const half16_t w = lds_fragment(&sh.gates[slot][i * 16 + lane % 16][k * 16]);
                z[i] = wmma(w, a[k], z[i]);
            }
    }

    g += rtc_permlanex16(g);
    if (!upper && first + lane < tokens) shared_gate[first + lane] = g;

    // A lane holds every other expert, 2 * i + upper, of its token
    #pragma nounroll
    for (int p = 0; p < 16; p += PICK)
    {
        __syncthreads();
        const int r = lane % 16 - p;
        if (r >= 0 && r < PICK)
            RTC_UNROLL
            for (int i = 0; i < TILES; ++i)
                RTC_UNROLL
                for (int j = 0; j < 8; ++j) sh.logits[warp][r][i * 16 + 2 * j + upper] = z[i][j];
        __syncthreads();
        #pragma nounroll
        for (int q = 0; q < PICK; ++q)
        {
            const int token = first + p + q;
            if (token < tokens) select(sh.logits[warp][q], experts + (u64) token * used, weights + (u64) token * used, used);
        }
    }
}
