// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

#include "linear.h"

#if defined(USE_ROCM)

#include "../rocm/quant/exl3_group_rdna.cuh"
#include <ATen/cuda/CUDAContext.h>

// Whole EXL3 projections of the same few rows for one launch (exl3_group_launch)
struct Exl3Group
{
    Exl3GroupMatrix m[EXL3_GROUP_MAX_MATRICES];
    int count = 0;
    int K = 0;
    bool fits = true;

    // Outputs go to out, a row after the other. With chunk: chunks of them to out and out2 in turn
    void add(const BC_LinearEXL3& l, const at::Tensor& out, const at::Tensor* out2 = nullptr, int chunk = 0)
    {
        const int n = (int) l.svh.numel(), width = (int) out.size(-1);
        fits = fits && out.is_contiguous() && width == (out2 ? n / 2 : n) && (out.dtype() == at::kFloat || out.dtype() == at::kHalf)
            && (!out2 || (out2->is_contiguous() && out2->sizes() == out.sizes() && out2->dtype() == out.dtype() && chunk % 128 == 0 && width % chunk == 0));
        if (Exl3GroupMatrix* w = matrix(l))
        {
            w->out = out.data_ptr();
            w->out_stride = width;
            w->out_float = out.dtype() == at::kFloat;
            if (out2)
            {
                w->out2 = out2->data_ptr();
                w->chunk = chunk;
            }
        }
    }

    // Outputs are channels of the convolution, from the given one on
    void add_conv(const BC_LinearEXL3& l, int channel)
    {
        if (Exl3GroupMatrix* w = matrix(l)) w->conv = channel;
    }

    // x: (.., cols) half, or float with a gate of the same shape: silu(gate) * x. False with nothing launched
    bool launch(const at::Tensor& x, const at::Tensor* gate = nullptr, const Exl3GroupConv* conv = nullptr) const
    {
        const int cols = (int) x.size(-1);
        if (!x.is_contiguous() || x.dtype() != (gate ? at::kFloat : at::kHalf)
            || (gate && (!gate->is_contiguous() || gate->dtype() != at::kFloat || gate->numel() != x.numel()))) return false;
        return launch(x.data_ptr(), (int) (x.numel() / cols), cols, x.device().index(), gate ? (const float*) gate->data_ptr() : nullptr, conv);
    }

    bool launch(const void* x, int rows, int cols, int device, const float* gate = nullptr, const Exl3GroupConv* conv = nullptr) const
    {
        return fits && count && exl3_group_launch(x, gate, rows, cols, m, count, K, 2, conv, device, at::cuda::getCurrentCUDAStream(device).stream());
    }

    bool fits_rows(int rows, int cols, int device) const { return fits && count && exl3_group_fits(device, rows, cols, m, count, K, 2); }

private:
    Exl3GroupMatrix* matrix(const BC_LinearEXL3& l)
    {
        fits = fits && count < EXL3_GROUP_MAX_MATRICES && l.mul1 && !l.bias && l.K == (int) l.K && (!count || K == (int) l.K)
            && l.suh.dtype() == at::kHalf && l.svh.dtype() == at::kHalf;
        if (!fits) return nullptr;
        K = (int) l.K;
        Exl3GroupMatrix* w = &m[count++];
        *w = {l.trellis.data_ptr(), (const half*) l.suh.data_ptr(), (const half*) l.svh.data_ptr(), nullptr, (int) l.svh.numel(), 0, false};
        return w;
    }
};

#endif
