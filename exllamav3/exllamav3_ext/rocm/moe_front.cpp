// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

// RDNA: everything a MoE layer computes before its routed experts, for the few tokens of a decode step, in two launches: the
// softmax router (with the gate of the shared expert) next to gate and up projection of the shared expert, a gated SiLU MLP in
// EXL3; then its down projection, which applies the activation to its input. The projections are those of
// quant/exl3_group_rdna.cpp.

#include "moe_front.cuh"
#include "quant/exl3_group_plan.h"
#include <ATen/cuda/CUDAContext.h>
#include <mutex>
#include <string>
#include "../gpu_guard.h"
#include "../routing.cuh"
#include "../rtc_kernel.h"
#include "rdna3.h"

namespace
{

constexpr int MAX_ROWS = EXL3_GROUP_MAX_ROWS;
constexpr int WARPS = 8, MAX_NUM_EXPERTS = 512, MAX_K = 32;     // of rtc_kernels/routing.cuh
constexpr int TOKENS = 128, EXPERTS = 256;                      // of rtc_kernels/routing_prompt_rdna.cuh

// The outputs of gate and up, shared by the layers of a device
struct Scratch { float* gu; size_t width; };

Scratch scratch(int device, size_t width)
{
    static std::mutex mu;
    static Scratch s[32] = {};
    TORCH_CHECK(device >= 0 && device < 32, "moe_front: device index");
    std::lock_guard<std::mutex> lk(mu);
    Scratch& t = s[device];
    if (t.width < width)
    {
        if (t.gu) cuda_check(cudaFree(t.gu));       // waits for the launches that use it
        cuda_check(cudaMalloc(&t.gu, 2 * MAX_ROWS * width * sizeof(float)));
        t.width = width;
    }
    return t;
}

struct Parts { Exl3GroupMatrix gu[2], down; int blocks; size_t shared; };

bool dense(const at::Tensor& t, int64_t numel, at::ScalarType type) { return ::dense(t, numel) && t.dtype() == type; }

// Gate, up and down as matrices of launches; false: no kernels for them
bool parts(int device, int64_t m, int64_t k, const std::array<at::Tensor, 3>& trellis, const std::array<at::Tensor, 3>& suh,
           const std::array<at::Tensor, 3>& svh, Parts& p)
{
    const int64_t n = suh[2].numel();
    for (int i = 0; i < 3; ++i)
    {
        const bool codes = ::dense(trellis[i], trellis[i].numel()) && (int64_t) trellis[i].nbytes() == k * n / 8 * 5;
        if (!codes || !dense(suh[i], i < 2 ? k : n, at::kHalf) || !dense(svh[i], i < 2 ? n : k, at::kHalf)) return false;
        Exl3GroupMatrix& w = i < 2 ? p.gu[i] : p.down;
        w = {trellis[i].data_ptr(), suh[i].data_ptr(), svh[i].data_ptr(), nullptr, (int) (i < 2 ? n : k), (int) (i < 2 ? n : k), i < 2};
    }
    if ((k != 2048 && k != 2560) || !exl3_group_fits(device, (int) m, (int) k, p.gu, 2, 5, 2) || !exl3_group_fits(device, (int) m, (int) n, &p.down, 1, 5, 2)) return false;
    const exl3_group::Shape s = exl3_group::shape_of(p.gu, 2, (int) k);
    p.blocks = s.blocks;
    p.shared = exl3_group::shared_bytes(5, (int) m, s.per, s.waves, false);
    return s.waves == WARPS;
}

}  // namespace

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
    const int64_t k = gates.size(1), m = x.numel() / k, rows = gates.size(0), used = experts.size(-1);
    const int device = x.device().index();
    Parts p;
    if (m < 1 || m > MAX_ROWS || num_experts > MAX_NUM_EXPERTS || used < 1 || used > MAX_K || used > num_experts || !parts(device, m, k, trellis, suh, svh, p))
        return false;
    TORCH_CHECK(rows >= num_experts && dense(x, m * k, at::kHalf) && dense(gates, rows * k, at::kHalf) && dense(scores, m * rows, at::kFloat) &&
                dense(experts, m * used, at::kInt) && dense(weights, m * used, at::kFloat) && dense(y, m * k, at::kHalf), "moe_front: bad operands");

    const Exl3DeviceGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int n = (int) suh[2].numel();
    const Scratch s = scratch(device, n);
    p.gu[0].out = s.gu;
    p.gu[1].out = s.gu + m * n;
    p.down.out = y.data_ptr();
    exl3_group::Plan g = exl3_group::make_plan(x.data_ptr(), nullptr, (int) k, p.gu, 2, 5, nullptr, exl3_group::scratch(device, stream));
    const WeightsRange read[] = {{gates.data_ptr(), gates.nbytes()}, exl3_group::weights_of(p.gu[0], (int) k, 5), exl3_group::weights_of(p.gu[1], (int) k, 5)};
    g.mark = weights_ahead_read(device, read, 3);
    const std::string rows_m = std::to_string(m), cols = std::to_string(k / 64);
    auto kernel = rtc_get_or_compile(
        device, "moe_front_rdna_m" + rows_m + "_c" + cols, {"rtc_kernels/routing.cuh"}, "moe_front_rdna_rtc",
        {{"KERNEL_KIND", "19"}, {"K_M", rows_m}, {"K_COLS", cols}}, {}, WARPS * 32, 1, 1);
    const void *xp = x.data_ptr(), *wp = gates.data_ptr();
    void *sp = scores.data_ptr(), *ip = experts.data_ptr(), *tp = weights.data_ptr(), *cp = routing_fused_counter(device).data_ptr();
    int E = (int) rows, K = (int) used;
    void* args[] = { &g, &xp, &wp, &sp, &ip, &tp, &cp, &E, &num_experts, &K, &p.blocks };
    kernel->launch(p.blocks + CEIL_DIVIDE(E, WARPS), 1, 1, args, stream, (int) p.shared);
    return exl3_group_launch(s.gu + m * n, s.gu, (int) m, n, &p.down, 1, 5, 2, nullptr, device, stream);
}

bool routing_prompt_fits(int device, int64_t k, int64_t num_experts, int64_t used)
{
    return k == 2048 && num_experts == EXPERTS && used >= 1 && used <= 32
        && rdna3_supported(device);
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
    TORCH_CHECK_DTYPE(x, kHalf);
    TORCH_CHECK_DTYPE(gates, kHalf);
    TORCH_CHECK_DTYPE(experts, kInt);
    TORCH_CHECK_DTYPE(weights, kFloat);
    TORCH_CHECK_DTYPE(shared_gate, kFloat);
    TORCH_CHECK(x.dim() == 2 && gates.dim() == 2 && experts.dim() == 2, "routing_prompt: expected matrices");
    const int64_t n = x.size(0), k = x.size(1), used = experts.size(1);
    TORCH_CHECK(n > 0 && routing_prompt_fits(x.device().index(), k, gates.size(0) - 1, used), "routing_prompt: unsupported shape");
    TORCH_CHECK(dense(x, n * k) && dense(gates, (EXPERTS + 1) * k) && dense(experts, n * used) && dense(weights, n * used) &&
                dense(shared_gate, n), "routing_prompt: bad operands");
    const Exl3DeviceGuard device_guard(x.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    auto kernel = rtc_get_or_compile(
        x.device().index(), "routing_prompt_rdna", {"rtc_kernels/routing_prompt_rdna.cuh"}, "routing_prompt_rtc", {{"K_HIDDEN", std::to_string(k)}}, {}, TOKENS * 2, 1, 1);
    const void *xp = x.data_ptr(), *wp = gates.data_ptr();
    void *ip = experts.data_ptr(), *tp = weights.data_ptr(), *gp = shared_gate.data_ptr();
    int tokens = (int) n, K = (int) used;
    void* args[] = { &xp, &wp, &ip, &tp, &gp, &tokens, &K };
    kernel->launch(CEIL_DIVIDE(tokens, TOKENS), 1, 1, args, stream);
}
