// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

// RDNA: everything a MoE layer computes before its routed experts, for the few tokens of a decode step, in two launches: the
// softmax router (with the gate of the shared expert) next to gate and up projection of the shared expert, a gated SiLU MLP in
// EXL3; then its down projection, which applies the activation to its input. The projections are those of
// quant/exl3_group_rdna.cu.
// Included by routing.cu after few_rows_dot and routing_std_select.

#include "quant/exl3_group_kernel_rdna.cuh"
#include <mutex>

namespace moe_front_rdna
{

constexpr int MAX_ROWS = EXL3_GROUP_MAX_ROWS;
constexpr int THREADS = RGF_WARPS * 32;
static_assert(MAX_ROWS <= RGF_WARPS);

struct Router
{
    const half* x;                              // (M, 64 COLS)
    const half* gates;                          // (rows, 64 COLS), rows past the experts are only projected
    float* scores;                              // (M, rows)
    int* experts;                               // (M, used)
    float* weights;                             // (M, used)
    unsigned* arrived;                          // blocks done, zero between launches
    int rows, num_experts, used;
};

// Blocks of the projections first, then the router's as in routing_std_fused_kernel
template <int M, int COLS>
__global__ __launch_bounds__(THREADS) void kernel(exl3_group::Plan g, Router r, int first)
{
    extern __shared__ __align__(16) unsigned char shared[];
    if ((int) blockIdx.x < first) return exl3_group::run<5, M, false, false>(g, blockIdx.x, shared);

    __shared__ bool last;
    const int warp = threadIdx.x / 32;
    few_rows_dot<M, COLS>(r.x, r.gates, r.scores, r.rows, (blockIdx.x - first) * RGF_WARPS);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0)
    {
        last = atomicAdd(r.arrived, 1u) == gridDim.x - first - 1;
        if (last) atomicExch(r.arrived, 0u);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (warp < M)
        routing_std_select(r.scores + warp * r.rows, r.experts + warp * r.used, r.weights + warp * r.used, r.num_experts, r.used);
}

template <int M, int COLS>
static void launch(int rows, const exl3_group::Plan& g, const Router& r, int first, size_t shared, cudaStream_t stream)
{
    if constexpr (M > 1)
        if (rows < M) return launch<M - 1, COLS>(rows, g, r, first, shared, stream);
    kernel<M, COLS><<<first + CEIL_DIVIDE(r.rows, RGF_WARPS), THREADS, shared, stream>>>(g, r, first);
}

// The router's counter and the outputs of gate and up, shared by the layers of a device
struct Scratch { unsigned* arrived; float* gu; size_t width; };

static Scratch scratch(int device, size_t width)
{
    static std::mutex mu;
    static Scratch s[32] = {};
    TORCH_CHECK(device >= 0 && device < 32, "moe_front: device index");
    std::lock_guard<std::mutex> lk(mu);
    Scratch& t = s[device];
    if (!t.arrived)
    {
        cuda_check(cudaMalloc(&t.arrived, sizeof(unsigned)));
        cuda_check(cudaMemset(t.arrived, 0, sizeof(unsigned)));
    }
    if (t.width < width)
    {
        if (t.gu) cuda_check(cudaFree(t.gu));       // waits for the launches that use it
        cuda_check(cudaMalloc(&t.gu, 2 * MAX_ROWS * width * sizeof(float)));
        t.width = width;
    }
    return t;
}

struct Parts { Exl3GroupMatrix gu[2], down; int blocks; size_t shared; };

// Gate, up and down as matrices of launches; false: no kernels for them
static bool parts(int device, int64_t m, int64_t k, const std::array<at::Tensor, 3>& trellis, const std::array<at::Tensor, 3>& suh,
                  const std::array<at::Tensor, 3>& svh, Parts& p)
{
    const int64_t n = suh[2].numel();
    for (int i = 0; i < 3; ++i)
    {
        const auto dense = [](const at::Tensor& t, int64_t numel) { return t.is_cuda() && t.is_contiguous() && t.numel() == numel && t.dtype() == at::kHalf; };
        const bool codes = trellis[i].is_cuda() && trellis[i].is_contiguous() && (int64_t) trellis[i].nbytes() == k * n / 8 * 5;
        if (!codes || !dense(suh[i], i < 2 ? k : n) || !dense(svh[i], i < 2 ? n : k)) return false;
        Exl3GroupMatrix& w = i < 2 ? p.gu[i] : p.down;
        w = {trellis[i].data_ptr(), (const half*) suh[i].data_ptr(), (const half*) svh[i].data_ptr(), nullptr, (int) (i < 2 ? n : k), (int) (i < 2 ? n : k), i < 2};
    }
    if ((k != 2048 && k != 2560) || !exl3_group_fits(device, (int) m, (int) k, p.gu, 2, 5, 2) || !exl3_group_fits(device, (int) m, (int) n, &p.down, 1, 5, 2)) return false;
    const exl3_group::Shape s = exl3_group::shape_of(p.gu, 2, (int) k);
    p.blocks = s.blocks;
    p.shared = exl3_group::shared_bytes<5>((int) m, s.per, s.waves, false);
    return s.waves == RGF_WARPS;
}

}  // namespace moe_front_rdna

bool moe_front
(
    const at::Tensor& x,
    const std::array<at::Tensor, 3>& trellis,
    const std::array<at::Tensor, 3>& suh,
    const std::array<at::Tensor, 3>& svh,
    const at::Tensor& gates,
    at::Tensor scores,
    at::Tensor experts,
    at::Tensor weights,
    int num_experts,
    at::Tensor y
)
{
    using namespace moe_front_rdna;
    const int64_t k = gates.size(1), m = x.numel() / k, rows = gates.size(0), used = experts.size(-1);
    const int device = x.device().index();
    Parts p;
    if (m < 1 || m > MAX_ROWS || num_experts > MAX_NUM_EXPERTS || used < 1 || used > MAX_K || used > num_experts || !parts(device, m, k, trellis, suh, svh, p))
        return false;
    const auto dense = [](const at::Tensor& t, int64_t numel, at::ScalarType type) { return t.is_cuda() && t.is_contiguous() && t.numel() == numel && t.dtype() == type; };
    TORCH_CHECK(rows >= num_experts && dense(x, m * k, at::kHalf) && dense(gates, rows * k, at::kHalf) && dense(scores, m * rows, at::kFloat) &&
                dense(experts, m * used, at::kInt) && dense(weights, m * used, at::kFloat) && dense(y, m * k, at::kHalf), "moe_front: bad operands");

    const at::cuda::OptionalCUDAGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int n = (int) suh[2].numel();
    const Scratch s = scratch(device, n);
    p.gu[0].out = s.gu;
    p.gu[1].out = s.gu + m * n;
    p.down.out = y.data_ptr();
    const Router r =
    {
        (const half*) x.data_ptr(), (const half*) gates.data_ptr(), (float*) scores.data_ptr(), (int*) experts.data_ptr(),
        (float*) weights.data_ptr(), s.arrived, (int) rows, num_experts, (int) used
    };
    exl3_group::Plan g = exl3_group::make_plan(x.data_ptr(), nullptr, (int) k, p.gu, 2, 5, nullptr, exl3_group::scratch(device, stream));
    const WeightsRange read[] = {{gates.data_ptr(), gates.nbytes()}, exl3_group::weights_of(p.gu[0], (int) k, 5), exl3_group::weights_of(p.gu[1], (int) k, 5)};
    g.mark = weights_ahead_read(device, read, 3);
    const auto start = k == 2048 ? launch<MAX_ROWS, 32> : launch<MAX_ROWS, 40>;
    start((int) m, g, r, p.blocks, p.shared, stream);
    cuda_check(cudaPeekAtLastError());
    return exl3_group_launch(s.gu + m * n, s.gu, (int) m, n, &p.down, 1, 5, 2, nullptr, device, stream);
}
