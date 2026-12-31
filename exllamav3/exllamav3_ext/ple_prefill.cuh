// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

// Included by ple.cu, whose weight readers it uses.

// Prompt passes of one sequence with a conv, in two launches per slab and without the transposed copies the conv takes from ATen
// (rows of a power of two of columns, read across: the add behind it alone took longer than everything else together).
// By the same identities as in decode the first one leaves a gate per token and stream, and the normed gated values as rows below
// those of the conv state. The second runs the conv along the rows and adds the update into the streams

// The gate of a token and stream and the reciprocal norm of its gated values, from the sums of key^2, query^2, their weighted
// product and value^2
__device__ __forceinline__ void ple_gate(const float (&sums)[4], const int D, const float rms_eps, const float gate_scale, float (&out)[2])
{
    const float g = sums[2] * (rsqrtf(sums[0] / (float) D + rms_eps) * rsqrtf(sums[1] / (float) D + rms_eps)) * gate_scale;
    const float r = sqrtf(fmaxf(fabsf(g), 1e-6f));
    const float ss = g > 0.0f ? r : (g < 0.0f ? -r : 0.0f);
    const float gate = __fdividef(1.0f, 1.0f + __expf(-ss));
    out[0] = gate;
    out[1] = rsqrtf((gate * gate * sums[3]) / (float) D + rms_eps);
}

template <typename weight_t>
__global__ __launch_bounds__(PLE_DEC_THREADS)
void ple_prefill_gate_kernel
(
    const float* __restrict__ streams,          // (S, H, D) fp32
    const half* __restrict__ key,               // (S, H, D) fp16
    const half* __restrict__ value,             // (S, D) fp16
    const weight_t* __restrict__ norm_key_w,    // (H, D)
    const weight_t* __restrict__ norm_query_w,  // (H, D)
    const weight_t* __restrict__ norm_conv_w,   // (H, D)
    float* __restrict__ gates,                  // (S, H) out
    half* __restrict__ normed,                  // (S, H, D) fp16 out
    const int H,
    const int D,
    const float rms_eps,
    const float norm_bias,
    const float gate_scale
)
{
    __shared__ float s_sums[4][PLE_DEC_THREADS / 32];
    __shared__ float s_params[2];

    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int num_warps = PLE_DEC_THREADS / 32;
    const int columns = D >> 2;
    const int row = blockIdx.x / H;
    const int h = blockIdx.x % H;
    const half4* k_row = (const half4*) (key + (size_t) blockIdx.x * D);
    const float4* q_row = (const float4*) (streams + (size_t) blockIdx.x * D);
    const half4* v_row = (const half4*) (value + (size_t) row * D);
    half4* n_row = (half4*) (normed + (size_t) blockIdx.x * D);
    const weight_t* wk_row = norm_key_w + (size_t) h * D;
    const weight_t* wq_row = norm_query_w + (size_t) h * D;
    const weight_t* wc_row = norm_conv_w + (size_t) h * D;

    float a[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int col = tid; col < columns; col += PLE_DEC_THREADS)
    {
        float4 k, q, v, wk, wq;
        ple_read_half4<true>(k, k_row + col);
        READ128(q, q_row + col);
        ple_read_half4<false>(v, v_row + col);
        ple_read_weight4(wk, wk_row, col);
        ple_read_weight4(wq, wq_row, col);
        a[0] += k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w;
        a[1] += q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
        a[2] += (k.x * (wk.x + norm_bias)) * (q.x * (wq.x + norm_bias)) + (k.y * (wk.y + norm_bias)) * (q.y * (wq.y + norm_bias))
              + (k.z * (wk.z + norm_bias)) * (q.z * (wq.z + norm_bias)) + (k.w * (wk.w + norm_bias)) * (q.w * (wq.w + norm_bias));
        a[3] += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            a[i] += __shfl_xor_sync(0xffffffff, a[i], off);
        if (lane == 0) s_sums[i][warp] = a[i];
    }
    __syncthreads();
    if (tid == 0)
    {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            a[i] = 0.0f;
            #pragma unroll
            for (int w = 0; w < num_warps; ++w)
                a[i] += s_sums[i][w];
        }
        ple_gate(a, D, rms_eps, gate_scale, s_params);
        gates[blockIdx.x] = s_params[0];
    }
    __syncthreads();

    const float gate = s_params[0];
    const float rmf = s_params[1];
    for (int col = tid; col < columns; col += PLE_DEC_THREADS)
    {
        float4 v, wc;
        ple_read_half4<false>(v, v_row + col);
        ple_read_weight4(wc, wc_row, col);
        half4 n;
        n.x = __floats2half2_rn((gate * v.x * (wc.x + norm_bias)) * rmf, (gate * v.y * (wc.y + norm_bias)) * rmf);
        n.y = __floats2half2_rn((gate * v.z * (wc.z + norm_bias)) * rmf, (gate * v.w * (wc.w + norm_bias)) * rmf);
        WRITE64((n_row + col), n);
    }
}

__global__ __launch_bounds__(PLE_DEC_THREADS)
void ple_prefill_conv_kernel
(
    float* __restrict__ streams,                // (S, H, D) fp32, updated in place
    const half* __restrict__ value,             // (S, D) fp16
    const float* __restrict__ gates,            // (S, H)
    const half* __restrict__ rows,              // (window + S, H, D) fp16, normed gated values behind those of the state
    const half* __restrict__ conv_w,            // (H * D, taps) fp16
    const float* __restrict__ keep,             // (S) or null
    const int S,
    const int H,
    const int D,
    const int taps,
    const int dilation
)
{
    const size_t e = ((size_t) blockIdx.x * PLE_DEC_THREADS + threadIdx.x) * 4;
    const size_t hc = (size_t) H * D;
    const size_t t = e / hc;
    if (t >= (size_t) S) return;
    const size_t c = e - t * hc;
    const int h = (int) (c / D);

    float y[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int i = 0; i < taps; ++i)
    {
        float4 x;
        ple_read_half4<false>(x, (const half4*) (rows + e + (size_t) i * dilation * hc));
        y[0] = fmaf(x.x, __half2float(conv_w[(c + 0) * taps + i]), y[0]);
        y[1] = fmaf(x.y, __half2float(conv_w[(c + 1) * taps + i]), y[1]);
        y[2] = fmaf(x.z, __half2float(conv_w[(c + 2) * taps + i]), y[2]);
        y[3] = fmaf(x.w, __half2float(conv_w[(c + 3) * taps + i]), y[3]);
    }
    const float gate = gates[t * H + h];
    const float k = keep ? keep[t] : 1.0f;
    float4 v, q;
    ple_read_half4<false>(v, (const half4*) (value + t * D + (c - (size_t) h * D)));
    READ128(q, streams + e);
    q.x += (gate * v.x + y[0] * __fdividef(1.0f, 1.0f + __expf(-y[0]))) * k;
    q.y += (gate * v.y + y[1] * __fdividef(1.0f, 1.0f + __expf(-y[1]))) * k;
    q.z += (gate * v.z + y[2] * __fdividef(1.0f, 1.0f + __expf(-y[2]))) * k;
    q.w += (gate * v.w + y[3] * __fdividef(1.0f, 1.0f + __expf(-y[3]))) * k;
    WRITE128((streams + e), q);
}

void ple_forward_streams_prefill
(
    at::Tensor streams,                          // (S, H, D) fp32 contiguous, updated in place
    const at::Tensor& emb,                       // (S, ple_dim) half contiguous
    const at::Tensor& key_w,                     // (ple_dim, H * D) half
    const at::Tensor& value_w,                   // (ple_dim, D) half
    const at::Tensor& norm_key_w,                // (H * D) half/bf16 contiguous
    const at::Tensor& norm_query_w,
    const at::Tensor& norm_conv_w,
    const at::Tensor& conv_w,                    // (H * D, 1, taps) half contiguous
    const c10::optional<at::Tensor>& conv_state, // (H * D, window) half, or none for zeros
    const c10::optional<at::Tensor>& keep,       // (S) fp32 contiguous, factor of each token's update, or none
    double rms_eps,
    double norm_bias,
    double gate_scale,
    int64_t conv_dilation,
    at::Tensor tail                              // (H * D, n <= window + S) half out: the last columns of [state | new tokens]
)
{
    py::gil_scoped_release release;
    const at::cuda::OptionalCUDAGuard device_guard(streams.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(streams, kFloat);
    TORCH_CHECK_DTYPE(emb, kHalf);
    TORCH_CHECK_DTYPE(conv_w, kHalf);
    TORCH_CHECK_DTYPE(tail, kHalf);
    TORCH_CHECK(streams.dim() == 3 && streams.is_contiguous(), "ple_forward_streams_prefill: streams must be contiguous (S, H, D)");
    const int64_t S = streams.size(0);
    const int64_t H = streams.size(1);
    const int64_t D = streams.size(2);
    const int64_t hc = H * D;
    TORCH_CHECK(D > 0 && D % 4 == 0, "ple_forward_streams_prefill: D must be a positive multiple of 4");
    TORCH_CHECK(emb.dim() == 2 && emb.size(0) == S, "ple_forward_streams_prefill: emb must be (S, ple_dim)");
    TORCH_CHECK(conv_w.dim() == 3 && conv_w.size(0) == hc && conv_w.size(1) == 1 && conv_w.size(2) >= 1 && conv_w.is_contiguous(),
                "ple_forward_streams_prefill: conv_w must be contiguous (H * D, 1, taps)");
    const int64_t window = (conv_w.size(2) - 1) * conv_dilation;
    const auto w_dtype = norm_key_w.dtype();
    TORCH_CHECK(w_dtype == at::kHalf || w_dtype == at::kBFloat16, "ple_forward_streams_prefill: norm weights must be half or bfloat16");
    for (const at::Tensor* w : { &norm_key_w, &norm_query_w, &norm_conv_w })
        TORCH_CHECK(w->is_contiguous() && w->numel() == hc && w->dtype() == w_dtype,
                    "ple_forward_streams_prefill: norm weights must be contiguous (H * D) with matching dtype");
    TORCH_CHECK(!conv_state || (conv_state->sizes() == at::IntArrayRef({hc, window}) && conv_state->dtype() == at::kHalf),
                "ple_forward_streams_prefill: conv_state must be (H * D, window) half");
    TORCH_CHECK(!keep || (keep->dim() == 1 && keep->size(0) == S && keep->is_contiguous() && keep->dtype() == at::kFloat),
                "ple_forward_streams_prefill: keep must be contiguous (S) float32");
    TORCH_CHECK(tail.dim() == 2 && tail.size(0) == hc && tail.size(1) <= window + S,
                "ple_forward_streams_prefill: tail must be (H * D, n) with n up to the window plus S");
    if (!H) return;

    at::Tensor rows = at::empty({window + S, hc}, emb.options());
    if (window)
    {
        at::Tensor head = rows.narrow(0, 0, window);
        if (conv_state) head.copy_(conv_state->t());
        else            head.zero_();
    }
    if (S)
    {
        at::Tensor key = at::matmul(emb, key_w).contiguous();
        at::Tensor value = at::matmul(emb, value_w).contiguous();
        at::Tensor gates = at::empty({S, H}, streams.options());
        half* new_rows = (half*) rows.data_ptr() + window * hc;

        const auto launch_gate = [&] (auto tag_w)
        {
            using wt = decltype(tag_w);
            ple_prefill_gate_kernel<wt><<<(unsigned int) (S * H), PLE_DEC_THREADS, 0, stream>>>
            (
                (const float*) streams.data_ptr(),
                (const half*) key.data_ptr(),
                (const half*) value.data_ptr(),
                (const wt*) norm_key_w.data_ptr(),
                (const wt*) norm_query_w.data_ptr(),
                (const wt*) norm_conv_w.data_ptr(),
                (float*) gates.data_ptr(),
                new_rows,
                (int) H,
                (int) D,
                (float) rms_eps,
                (float) norm_bias,
                (float) gate_scale
            );
        };
        if (w_dtype == at::kHalf) launch_gate(half{});
        else                      launch_gate(ple_bfloat16{});

        ple_prefill_conv_kernel<<<(unsigned int) CEIL_DIVIDE(S * hc, 4 * PLE_DEC_THREADS), PLE_DEC_THREADS, 0, stream>>>
        (
            (float*) streams.data_ptr(),
            (const half*) value.data_ptr(),
            (const float*) gates.data_ptr(),
            (const half*) rows.data_ptr(),
            (const half*) conv_w.data_ptr(),
            keep ? (const float*) keep->data_ptr() : nullptr,
            (int) S,
            (int) H,
            (int) D,
            (int) conv_w.size(2),
            (int) conv_dilation
        );
        cuda_check(cudaPeekAtLastError());
    }
    if (tail.size(1)) tail.copy_(rows.narrow(0, window + S - tail.size(1), tail.size(1)).t());
}
