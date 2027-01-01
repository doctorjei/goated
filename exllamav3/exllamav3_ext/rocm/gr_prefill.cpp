// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#include "gr_prefill.cuh"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <mutex>
#include <string>
#include "../gpu_guard.h"
#include "../util.h"
#include "../rtc_kernel.h"
#include "rdna3.h"
#include "gr_prefill_args.cuh"

using namespace gr_prompt;

namespace
{

// Counters of finished streams, zero between launches, shared by the mixes of a device
constexpr int MAX_BLOCKS = 1024;

unsigned* counters(int device)
{
    static std::mutex mu;
    static unsigned* c[32] = {};
    TORCH_CHECK(device >= 0 && device < 32, "gr_prefill: device index");
    std::lock_guard<std::mutex> lk(mu);
    if (!c[device])
    {
        unsigned* n;
        cuda_check(cudaMalloc(&n, sizeof(unsigned) * MAX_BLOCKS));
        cuda_check(cudaMemset(n, 0, sizeof(unsigned) * MAX_BLOCKS));
        c[device] = n;
    }
    return c[device];
}

enum { DOWN, UP, TILES, ROWS };      // KERNEL_KIND
using Define = std::pair<std::string, std::string>;

// first, second: the kernel's own defines
void launch(int device, int kind, int hidden, int gx, int gy, const void* arguments, cudaStream_t stream, Define first = {"K_UPDATE", "0"}, Define second = {"K_GATES", "0"})
{
    static const char* names[] = { "gr_down_rtc", "gr_up_rtc", "gr_tile_rtc", "gr_untile_rtc" };
    auto kernel = rtc_get_or_compile(
        device, std::string(names[kind]) + "_" + std::to_string(hidden) + "_" + first.second + "_" + second.second, {"rtc_kernels/gr_prefill_rdna.cuh"}, names[kind],
        {{"KERNEL_KIND", std::to_string(kind)}, {"K_HIDDEN", std::to_string(hidden)}, first, second}, {}, kind == UP ? UP_THREADS : DOWN_THREADS, 1, 1);
    void* args[] = { const_cast<void*>(arguments) };
    kernel->launch(gx, gy, 1, args, stream);
}

int64_t padded(int64_t tokens) { return (tokens + TOKENS - 1) / TOKENS * TOKENS; }

void check_tiles(const at::Tensor& tiles, const at::Tensor& rmr, int64_t tokens, int64_t D)
{
    TORCH_CHECK_DTYPE(tiles, kHalf);
    TORCH_CHECK_DTYPE(rmr, kFloat);
    TORCH_CHECK(gr_prefill_supported(tiles.device().index(), D, RANK), "gr_prefill: unsupported shape or device");
    TORCH_CHECK(tokens > 0 && dense(tiles, padded(tokens) * H * D) && dense(rmr, padded(tokens) * H), "gr_prefill: bad tiles");
}

// Whether y_prev is half, or false without one
bool check_pending(const c10::optional<at::Tensor>& y_prev, const c10::optional<at::Tensor>& post_prev, int64_t tokens, int64_t D)
{
    TORCH_CHECK(y_prev.has_value() == post_prev.has_value(), "gr_prefill: pass both of y_prev and post_prev or none");
    if (!y_prev) return false;
    TORCH_CHECK_FLOAT_HALF(y_prev.value());
    TORCH_CHECK_DTYPE(post_prev.value(), kFloat);
    TORCH_CHECK(dense(y_prev.value(), tokens * D) && dense(post_prev.value(), tokens * H), "gr_prefill: bad y_prev or post_prev");
    return y_prev->dtype() == at::kHalf;
}

}

bool gr_prefill_supported(int device, int64_t hidden, int64_t rank)
{
    return hidden == 2048 && rank == RANK && rdna3_supported(device);
}

// Streams to tiles for gr_prefill, padded to a multiple of 64 tokens
void gr_tile
(
    const at::Tensor& streams,                  // (R, H, D) float
    at::Tensor tiles,                           // (padded R * H * D) half
    at::Tensor rmr,                             // (padded R * H) float: reciprocal norms, for gr_prefill
    double rms_eps
)
{
    TORCH_CHECK_DTYPE(streams, kFloat);
    TORCH_CHECK(streams.dim() == 3 && streams.size(1) == H && streams.is_contiguous() && streams.is_cuda(), "gr_tile: streams shape");
    const int64_t R = streams.size(0), D = streams.size(2);
    check_tiles(tiles, rmr, R, D);
    const Exl3DeviceGuard device_guard(streams.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const RowArgs a = { streams.data_ptr(), (rtc_half*) tiles.data_ptr(), (float*) rmr.data_ptr(), nullptr, nullptr, (int) R, (float) rms_eps };
    launch(streams.device().index(), TILES, (int) D, H, (int) (padded(R) / TOKENS), &a, stream, {"K_STREAMS", std::to_string(H)}, {"K_ROWS_HALF", "0"});
}

// The streams of tiles, with a pending update of theirs if given
void gr_untile
(
    const at::Tensor& tiles,
    at::Tensor streams,                         // (R, H, D) float out
    const c10::optional<at::Tensor>& y_prev,    // (R, D) float or half
    const c10::optional<at::Tensor>& post_prev  // (R, H) float
)
{
    TORCH_CHECK_DTYPE(streams, kFloat);
    TORCH_CHECK_DTYPE(tiles, kHalf);
    TORCH_CHECK(streams.dim() == 3 && streams.size(1) == H && streams.is_contiguous() && streams.is_cuda(), "gr_untile: streams shape");
    const int64_t R = streams.size(0), D = streams.size(2);
    TORCH_CHECK(D == 2048 && R > 0 && dense(tiles, padded(R) * H * D), "gr_untile: bad tiles");
    const bool y_half = check_pending(y_prev, post_prev, R, D);
    const Exl3DeviceGuard device_guard(streams.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const RowArgs a = { streams.data_ptr(), (rtc_half*) tiles.data_ptr(), nullptr, y_prev ? y_prev->data_ptr() : nullptr,
                        post_prev ? (const float*) post_prev->data_ptr() : nullptr, (int) R, 0.0f };
    launch(streams.device().index(), ROWS, (int) D, H, (int) (padded(R) / TOKENS), &a, stream, {"K_UPDATE", y_prev ? "1" : "0"}, {"K_ROWS_HALF", y_half ? "1" : "0"});
}

void gr_prefill
(
    at::Tensor tiles,                           // (padded R * H * D) half: from gr_tile, updated in place if y_prev is given
    at::Tensor rmr,                             // (padded R * H) float: goes with the tiles
    const at::Tensor& down,                     // (RANK, H * D / 32 * 34) uint8: Q8_0 blocks
    const at::Tensor& up,                       // (H * D, RANK / 32 * 34) uint8
    const at::Tensor& norm_w,                   // (H, D) float, includes the + 1
    const c10::optional<at::Tensor>& inject,    // (H, D / 4, H, 4) float: stream, columns / 4, gate, column
    double down_gain,                           // powers of two: the largest weight times its gain should be about 1000
    double up_gain,
    double rms_eps,
    c10::optional<at::Tensor> post,             // (R, H) float out, with inject
    at::Tensor mixed,                           // (R, D) half out
    const c10::optional<at::Tensor>& y_prev,    // (R, D) float or half: deferred hc_apply y
    const c10::optional<at::Tensor>& post_prev, // (R, H) float: its gates
    int64_t slab                                // tokens to a pair of launches, rounded up to a multiple of 64
)
{
    TORCH_CHECK_DTYPE(down, kByte);
    TORCH_CHECK_DTYPE(up, kByte);
    TORCH_CHECK_DTYPE(norm_w, kFloat);
    TORCH_CHECK_DTYPE(mixed, kHalf);
    TORCH_CHECK(mixed.dim() == 2, "gr_prefill: output shape");
    const int64_t R = mixed.size(0), D = mixed.size(1);
    if (!R) return;
    check_tiles(tiles, rmr, R, D);
    TORCH_CHECK(dense(down, RANK * H * D / 32 * 34) && dense(up, RANK * H * D / 32 * 34) && dense(norm_w, H * D) && dense(mixed, R * D),
                "gr_prefill: bad operands");
    TORCH_CHECK(inject.has_value() == post.has_value(), "gr_prefill: pass both of inject and post or none");
    TORCH_CHECK(slab > 0, "gr_prefill: bad slab");
    slab = padded(std::min<int64_t>(slab, MAX_BLOCKS * TOKENS));
    const bool y_half = check_pending(y_prev, post_prev, R, D);
    TORCH_CHECK(!y_prev || mixed.data_ptr() != y_prev->data_ptr(), "gr_prefill: mixed and y_prev must not alias");

    const Exl3DeviceGuard device_guard(mixed.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const int device = mixed.device().index();
    const int64_t room = std::min(slab, padded(R));
    const at::Tensor sums = at::empty({ room * H * SUMS }, rmr.options());
    const at::Tensor t = at::empty({ room * RANK }, mixed.options());
    at::Tensor y;
    if (y_prev) y = at::empty({ room * D }, mixed.options());
    Args a = {};
    a.down = (const Q8Block*) down.data_ptr();
    a.up = (const Q8Block*) up.data_ptr();
    a.norm_w = (const float*) norm_w.data_ptr();
    a.sums = (float*) sums.data_ptr();
    a.t = (rtc_half*) t.data_ptr();
    a.done = counters(device);
    a.eps = (float) rms_eps;
    a.down_gain = (float) down_gain;
    a.up_gain = (float) up_gain;
    if (inject)
    {
        TORCH_CHECK_DTYPE(inject.value(), kFloat);
        TORCH_CHECK_DTYPE(post.value(), kFloat);
        TORCH_CHECK(dense(inject.value(), H * H * D) && dense(post.value(), R * H), "gr_prefill: bad inject or post");
        a.inject = (const float*) inject->data_ptr();
    }
    for (int64_t r0 = 0; r0 < R; r0 += slab)
    {
        a.tokens = (int) std::min(slab, R - r0);
        const int blocks = (int) (padded(a.tokens) / TOKENS);
        a.tiles = (rtc_half*) ((c10::Half*) tiles.data_ptr() + r0 * H * D);
        a.rmr = (float*) rmr.data_ptr() + r0 * H;
        a.mixed = (rtc_half*) ((c10::Half*) mixed.data_ptr() + r0 * D);
        if (post) a.post = (float*) post->data_ptr() + r0 * H;
        if (y_prev)
        {
            a.y_prev = (const rtc_half*) y.data_ptr();
            a.post_prev = (const float*) post_prev->data_ptr() + r0 * H;
            const RowArgs u = { (char*) y_prev->data_ptr() + r0 * D * y_prev->element_size(), (rtc_half*) y.data_ptr(), nullptr, nullptr, nullptr, a.tokens, 0.0f };
            launch(device, TILES, (int) D, 1, blocks, &u, stream, {"K_STREAMS", "1"}, {"K_ROWS_HALF", y_half ? "1" : "0"});
        }
        launch(device, DOWN, (int) D, H, blocks, &a, stream, {"K_UPDATE", y_prev ? "1" : "0"}, {"K_GATES", inject ? "1" : "0"});
        launch(device, UP, (int) D, (int) D / COLS, (a.tokens + UP_TOKENS - 1) / UP_TOKENS, &a, stream);
    }
}
