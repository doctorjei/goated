// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#include "gr_mix_q8.cuh"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <mutex>
#include <string>
#include "../gpu_guard.h"
#include "../util.h"
#include "../rtc_kernel.h"
#include "rdna3.h"
#include "weights_ahead.cuh"
#include "gr_mix_q8_args.cuh"

using namespace gr_mix;

namespace
{

// Counters (zero between launches) and intermediate results, shared by the mixes of a device
struct Scratch { State* st; float* xn; Q8Values* xq; };

Scratch scratch(int device)
{
    static std::mutex mu;
    static Scratch s[32] = {};
    TORCH_CHECK(device >= 0 && device < 32, "gr_mix_q8: device index");
    std::lock_guard<std::mutex> lk(mu);
    if (!s[device].st)
    {
        Scratch n;
        cuda_check(cudaMalloc(&n.xn, sizeof(float) * MAX_R * H * MAX_D));
        cuda_check(cudaMalloc(&n.xq, sizeof(Q8Values) * MAX_R * H * (MAX_D / 32)));
        cuda_check(cudaMalloc(&n.st, sizeof(State)));
        cuda_check(cudaMemset(n.st, 0, sizeof(State)));
        s[device] = n;
    }
    return s[device];
}

}  // namespace

bool gr_mix_q8_supported(int device, int64_t hidden, int64_t rank)
{
    return ((hidden == 2048 && rank == 256) || (hidden == 2560 && rank == 320))
        && rdna3_supported(device);
}

void gr_mix_q8
(
    at::Tensor streams,                         // (R, H, D) float, updated in place if y_prev is given
    const at::Tensor& down,                     // (LR, H * D / 32 * 34) uint8: Q8_0 blocks
    const at::Tensor& up,                       // (H * D, LR / 32 * 34) uint8
    const at::Tensor& norm_w,                   // (H, D) float, includes the + 1
    const c10::optional<at::Tensor>& inject,    // (H, H * D) float
    double rms_eps,
    c10::optional<at::Tensor> post,             // (R, H) float out, with inject
    at::Tensor mixed,                           // (R, D) half out
    const c10::optional<at::Tensor>& y_prev,    // (R, D) float or half: deferred hc_apply y
    const c10::optional<at::Tensor>& post_prev  // (R, H) float: its gates
)
{
    TORCH_CHECK_DTYPE(streams, kFloat);
    TORCH_CHECK_DTYPE(down, kByte);
    TORCH_CHECK_DTYPE(up, kByte);
    TORCH_CHECK_DTYPE(norm_w, kFloat);
    TORCH_CHECK_DTYPE(mixed, kHalf);
    TORCH_CHECK(streams.dim() == 3 && streams.size(1) == H, "gr_mix_q8: streams shape");
    const int64_t R = streams.size(0), D = streams.size(2), LR = down.size(0);
    TORCH_CHECK(R <= MAX_R && gr_mix_q8_supported(streams.device().index(), D, LR), "gr_mix_q8: unsupported shape or device");
    TORCH_CHECK(dense(streams, R * H * D) && dense(down, LR * H * D / 32 * 34) && dense(up, LR * H * D / 32 * 34) &&
                dense(norm_w, H * D) && dense(mixed, R * D), "gr_mix_q8: bad operands");
    TORCH_CHECK(inject.has_value() == post.has_value() && y_prev.has_value() == post_prev.has_value(), "gr_mix_q8: pass both or none");
    if (!R) return;

    const Exl3DeviceGuard device_guard(streams.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const Scratch s = scratch(streams.device().index());
    Args a = {};
    a.down = (const Q8Weights*) down.data_ptr();
    a.up = (const Q8Weights*) up.data_ptr();
    a.norm_w = (const float*) norm_w.data_ptr();
    a.streams = (float*) streams.data_ptr();
    a.xn = s.xn;
    a.xq = s.xq;
    a.mixed = (rtc_half*) mixed.data_ptr();
    a.eps = (float) rms_eps;
    if (inject)
    {
        TORCH_CHECK_DTYPE(inject.value(), kFloat);
        TORCH_CHECK_DTYPE(post.value(), kFloat);
        TORCH_CHECK(dense(inject.value(), H * H * D) && dense(post.value(), R * H), "gr_mix_q8: bad inject or post");
        a.inject_w = (const float*) inject->data_ptr();
        a.post = (float*) post->data_ptr();
    }
    if (y_prev)
    {
        TORCH_CHECK_FLOAT_HALF(y_prev.value());
        TORCH_CHECK_DTYPE(post_prev.value(), kFloat);
        TORCH_CHECK(dense(y_prev.value(), R * D) && dense(post_prev.value(), R * H), "gr_mix_q8: bad y_prev or post_prev");
        TORCH_CHECK(mixed.data_ptr() != y_prev->data_ptr(), "gr_mix_q8: mixed and y_prev must not alias");
        a.y_prev = y_prev->data_ptr();
        a.post_prev = (const float*) post_prev->data_ptr();
        a.y_half = y_prev->dtype() == at::kHalf;
    }
    const WeightsRange read[] = {{down.data_ptr(), down.nbytes()}, {up.data_ptr(), up.nbytes()}, {inject ? inject->data_ptr() : nullptr, inject ? inject->nbytes() : 0}};
    a.mark = weights_ahead_read(streams.device().index(), read, inject ? 3 : 2);
    const std::string rows = std::to_string(R), hidden = std::to_string(D);
    auto kernel = rtc_get_or_compile(
        streams.device().index(), "gr_mix_q8_" + rows + "_" + hidden, {"rtc_kernels/gr_mix_q8_rdna.cuh"}, "gr_mix_q8_rtc",
        {{"K_ROWS", rows}, {"K_HIDDEN", hidden}, {"K_RANK", std::to_string(LR)}}, {}, THREADS, 1, 1);
    void* args[] = { &a, (void*) &s.st };
    // A block to each down tile and unit, so that every unit can load its weights early
    kernel->launch((int) (LR / WAVES + D / 32), 1, 1, args, stream);
}
