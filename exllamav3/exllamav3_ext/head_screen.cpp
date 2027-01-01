// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#include "head_screen.cuh"
#include <cmath>
#include <string>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include "gpu_guard.h"
#include "util.h"
#include "rtc_kernel.h"
#include "head_screen_args.cuh"
#if defined(USE_ROCM)
    #include "rocm/rdna3.h"
    #include "rocm/weights_ahead.cuh"
#endif

namespace head_screen_impl
{

constexpr int K = 2048;

enum { GROUP_SUMS, ENCODE, PREPARE, SCREEN, NOMINEE, THRESHOLD, RESCORE, CHOOSE };     // KERNEL_KIND

static std::shared_ptr<RTCKernel> kernel(int device, int kind, int m = 1, bool x_float = false)
{
    static const struct { const char* name; int threads; } kernels[] = {
        {"head_group_sums_rtc", K / 32}, {"head_encode_rtc", ROTATE_THREADS}, {"head_prepare_rtc", ROTATE_THREADS}, {"head_screen_rtc", GROUP},
        {"head_nominee_rtc", 32}, {"head_threshold_rtc", SHARDS}, {"head_rescore_rtc", 32}, {"head_choose_rtc", 256}};
    const auto& k = kernels[kind];
    return rtc_get_or_compile(
        device, std::string(k.name) + "_" + std::to_string(m) + (x_float ? "_f" : ""), {"rtc_kernels/head_screen.cuh"}, k.name,
        {{"KERNEL_KIND", std::to_string(kind)}, {"K_M", std::to_string(m)}, {"K_TX_FP32", x_float ? "1" : "0"}}, {}, k.threads, 1, 1);
}

static void launch
(
    const void* w, void* sketch, void* scratch, const void* x, bool x_float, int rows, const Range& range, int m, int top, float sigmas,
    float scale, float* values, int64_t* indices, int64_t none, int device, cudaStream_t stream
)
{
    const int groups = range.groups();
    void* bounds = (Scratch<K>*) scratch + 1;
    void* prepare_args[] = { &x, &sketch, &scratch, &sigmas };
    kernel(device, PREPARE, 1, x_float)->launch(m, 1, 1, prepare_args, stream);
#if defined(USE_ROCM)
    // The first codes of the outputs that take part
    const uint4* codes = Sketch<K>(sketch, rows).first;
    constexpr size_t PER_GROUP = GROUP * (K / 8);
    const int h = range.head_groups();
    const WeightsRange read[] = {{codes, h * PER_GROUP}, {(const char*) codes + range.tail / GROUP * PER_GROUP, (groups - h) * PER_GROUP}};
    WeightsMark mark = weights_ahead_read(device, read, groups > h ? 2 : 1);
#else
    int mark = 0;       // not a parameter of the kernel
#endif
    void* screen_args[] = { &sketch, &rows, (void*) &range, &bounds, &scratch, &mark };
    kernel(device, SCREEN, m)->launch(groups, 1, 1, screen_args, stream);
    void* nominee_args[] = { &w, &scratch };
    kernel(device, NOMINEE)->launch(SHARDS, m, 1, nominee_args, stream);
    void* threshold_args[] = { &scratch, &top };
    kernel(device, THRESHOLD)->launch(m, 1, 1, threshold_args, stream);
    bool wide = top > 1;
    void* rescore_args[] = { &w, &sketch, &rows, (void*) &range, &bounds, &scratch, &wide };
    kernel(device, RESCORE, m)->launch(groups * (GROUP / 32), 1, 1, rescore_args, stream);
    void* choose_args[] = { &scratch, &top, &scale, &values, &indices, &none };
    kernel(device, CHOOSE)->launch(m, 1, 1, choose_args, stream);
}

static at::Tensor build(const at::Tensor& w, cudaStream_t stream)
{
    const int rows = (int) w.size(0), groups = (rows + GROUP - 1) / GROUP;
    const at::TensorOptions on = w.options();
    at::Tensor sums = at::empty({groups, K}, on.dtype(at::kFloat));
    const int device = w.device().index();
    const void* wp = w.data_ptr();
    void* to_sums = sums.data_ptr();
    void* sum_args[] = { &wp, &to_sums, (void*) &rows };
    kernel(device, GROUP_SUMS)->launch(groups, 1, 1, sum_args, stream);
    at::Tensor mean = sums.to(at::kDouble).sum(0);
    const double norm = mean.norm().item<double>();
    if (!std::isfinite(norm)) return at::Tensor();
    if (norm > 0.0) mean = mean / norm;

    at::Tensor sketch = at::empty({(int64_t) Sketch<K>::bytes(rows)}, on.dtype(at::kByte));
    sketch.narrow(0, 0, K * sizeof(float)).view(at::kFloat).copy_(mean);
    at::Tensor flags = at::zeros({2}, on.dtype(at::kInt));
    void *sp = sketch.data_ptr(), *fp = flags.data_ptr();
    void* encode_args[] = { &wp, &sp, (void*) &rows, &fp };
    kernel(device, ENCODE)->launch(rows, 1, 1, encode_args, stream);
    flags = flags.cpu();
    return flags[0].item<int>() || !flags[1].item<int>() ? at::Tensor() : sketch;
}

static void check_head(const at::Tensor& w)
{
    TORCH_CHECK(w.is_cuda() && w.dim() == 2 && w.is_contiguous() && w.dtype() == at::kShort && w.size(1) * 2 == 8 * SUPER_BYTES && w.size(0) > 0 &&
                w.size(0) < (1ll << 31) - GROUP, "head_screen: the head must be Q6_K rows of 2048 values, as int16");
}

}  // namespace head_screen_impl

bool head_screen_supported(int device)
{
#if defined(USE_ROCM)
    return rdna3_supported(device);
#else
    return true;
#endif
}

c10::optional<at::Tensor> head_sketch(const at::Tensor& w)
{
    using namespace head_screen_impl;
    check_head(w);
    const Exl3DeviceGuard device_guard(w.device());
    if (!head_screen_supported(w.device().index())) return c10::nullopt;
    at::Tensor sketch = build(w, at::cuda::getCurrentCUDAStream().stream());
    return sketch.defined() ? c10::optional<at::Tensor>(sketch) : c10::nullopt;
}

at::Tensor head_screen_scratch(const at::Tensor& w)
{
    using namespace head_screen_impl;
    check_head(w);
    // Room for a group more than the head has: a prefix and a tail can both take part of one
    const int64_t slots = Sketch<2048>::padded(w.size(0)) + GROUP;
    at::Tensor scratch = at::empty({(int64_t) sizeof(Scratch<2048>) + slots * MAX_M * (int64_t) sizeof(float)}, w.options().dtype(at::kByte));
    scratch.narrow(0, 0, sizeof(Scratch<2048>)).zero_();
    return scratch;
}

void head_screen
(
    const at::Tensor& w,
    const at::Tensor& sketch,
    at::Tensor scratch,
    const at::Tensor& x,
    int64_t prefix,
    int64_t tail,
    int64_t end,
    double sigmas,
    double scale,
    const c10::optional<at::Tensor>& values,
    at::Tensor indices,
    int64_t none
)
{
    using namespace head_screen_impl;
    check_head(w);
    const int64_t rows = w.size(0), slots = Sketch<K>::padded(rows) + GROUP;
    TORCH_CHECK(sketch.is_cuda() && sketch.device() == w.device() && sketch.dtype() == at::kByte && sketch.numel() == (int64_t) Sketch<K>::bytes(rows), "head_screen: not this head's sketch");
    TORCH_CHECK(scratch.is_cuda() && scratch.device() == w.device() && scratch.dtype() == at::kByte &&
                scratch.numel() == (int64_t) sizeof(Scratch<K>) + slots * MAX_M * (int64_t) sizeof(float), "head_screen: not this head's scratch");
    TORCH_CHECK(x.is_cuda() && x.device() == w.device() && x.dim() == 2 && x.size(1) == K && x.is_contiguous() && (x.dtype() == at::kHalf || x.dtype() == at::kFloat),
                "head_screen: x must be rows of 2048 half or float");
    TORCH_CHECK(prefix > 0 && prefix <= rows && (tail >= end || (tail >= prefix && end <= rows)), "head_screen: bad range of outputs");
    TORCH_CHECK(indices.is_cuda() && indices.dim() == 2 && indices.size(0) == x.size(0) && indices.is_contiguous() && indices.dtype() == at::kLong, "head_screen: indices must be (rows, top) int64");
    TORCH_CHECK(!values || (values->sizes() == indices.sizes() && values->is_contiguous() && values->dtype() == at::kFloat && values->device() == w.device()), "head_screen: values must be (rows, top) float");
    const int64_t top = indices.size(1);
    TORCH_CHECK(top >= 1 && top <= MAX_TOP, "head_screen: at most 64 logits per row");
    TORCH_CHECK(sigmas > 0.0, "head_screen: bad bound");

    const Exl3DeviceGuard device_guard(w.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    Range range;
    range.prefix = (int) prefix;
    range.tail = (int) tail;
    range.end = (int) (tail < end ? end : 0);
    if (tail >= end) range.tail = 0;
    for (int64_t a = 0; a < x.size(0); a += MAX_M)
    {
        const int m = (int) MIN(x.size(0) - a, (int64_t) MAX_M);
        const void* px = (const char*) x.data_ptr() + a * K * x.element_size();
        float* to_values = values ? (float*) values->data_ptr() + a * top : nullptr;
        launch(w.data_ptr(), sketch.data_ptr(), scratch.data_ptr(), px, x.dtype() == at::kFloat, (int) rows, range, m, (int) top, (float) sigmas, (float) scale,
               to_values, (int64_t*) indices.data_ptr() + a * top, none, w.device().index(), stream);
    }
}
