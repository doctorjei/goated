#include <cuda_fp16.h>
#include <ATen/ATen.h>
#include "ple.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <pybind11/pybind11.h>
#include "util.h"
#include "util.cuh"
#include "graph.cuh"
#include "norm.cuh"

namespace py = pybind11;

#define NUM_THREADS 256

// PLE stream gate (Qwen3.8-Flash-Next): out = sigmoid(signed_sqrt(gate * gate_scale)) * value,
// the shared value row broadcast over the hyper-connection streams:
//
//     out[b, s, h, :] = sigmoid(ss(gate[b, s, h] * gate_scale)) * value[b, s, :]
//     ss(g) = sign(g) * sqrt(max(|g|, 1e-6)), with sign(0) = 0 (matching torch.sign)
//
// gate (B, S, H) fp32 raw dot products, value (B, S, D) fp16, out (B, S, H, D) fp32.

__global__ __launch_bounds__(NUM_THREADS)
void ple_gate_kernel
(
    const float* __restrict__ gate,
    const half* __restrict__ value,
    float* __restrict__ out,
    const size_t numel,          // B * S * H * D
    const int h_streams,
    const int dim,
    const float gate_scale
)
{
    size_t idx = ((size_t) blockIdx.x * NUM_THREADS + threadIdx.x);
    if (idx >= numel / 4) return;
    size_t e = idx * 4;
    size_t rh = e / dim;
    size_t d = e - rh * dim;
    size_t r = rh / h_streams;

    float g = gate[rh] * gate_scale;
    float a = sqrtf(fmaxf(fabsf(g), 1e-6f));
    float ss = g > 0.0f ? a : (g < 0.0f ? -a : 0.0f);
    float s = __fdividef(1.0f, 1.0f + __expf(-ss));

    half4 v4 = *(const half4*) (value + r * dim + d);
    float4 o4;
    o4.x = s * LOW_TO_FLOAT(v4.x);
    o4.y = s * HIGH_TO_FLOAT(v4.x);
    o4.z = s * LOW_TO_FLOAT(v4.y);
    o4.w = s * HIGH_TO_FLOAT(v4.y);
    *(float4*) (out + e) = o4;
}

void ple_gate_gr
(
    const at::Tensor& gate,
    const at::Tensor& value,
    at::Tensor& out,
    float gate_scale,
    Graph* graph
)
{
    const at::cuda::OptionalCUDAGuard device_guard(out.device());
    cudaStream_t stream = graph ? graph->capture_stream : at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK_DTYPE(gate, kFloat);
    TORCH_CHECK_DTYPE(value, kHalf);
    TORCH_CHECK_DTYPE(out, kFloat);
    TORCH_CHECK(out.dim() == 4, "out must be [B, S, H, D]");
    TORCH_CHECK(gate.dim() == 3, "gate must be [B, S, H]");
    TORCH_CHECK(value.dim() == 3, "value must be [B, S, D]");
    TORCH_CHECK(out.size(0) == gate.size(0) && out.size(1) == gate.size(1) &&
                out.size(2) == gate.size(2), "out and gate have incompatible shapes");
    TORCH_CHECK(out.size(0) == value.size(0) && out.size(1) == value.size(1) &&
                out.size(3) == value.size(2), "out and value have incompatible shapes");
    TORCH_CHECK(gate.is_contiguous() && value.is_contiguous() && out.is_contiguous(),
                "ple_gate: tensors must be contiguous");
    TORCH_CHECK(out.size(3) % 4 == 0, "out.size(3) must be a multiple of 4");

    size_t numel = out.numel();
    if (!numel) return;
    size_t blocks = CEIL_DIVIDE(numel, 4 * NUM_THREADS);
    ple_gate_kernel<<<blocks, NUM_THREADS, 0, stream>>>
    (
        (const float*) gate.data_ptr(),
        (const half*) value.data_ptr(),
        (float*) out.data_ptr(),
        numel,
        (int) out.size(2),
        (int) out.size(3),
        gate_scale
    );

    cuda_check(cudaPeekAtLastError());
}

void ple_gate
(
    const at::Tensor& gate,
    const at::Tensor& value,
    at::Tensor& out,
    float gate_scale
)
{
    ple_gate_gr(gate, value, out, gate_scale, nullptr);
}

// Whole PLE forward_streams as one C++ call: the layer sits at the very front of the forward
// pass and its many tiny ops made it host-bound (~250us/token mostly GPU idle) when issued
// from python. No graph capture -- just the same op sequence (ATen + the ext kernels) without
// the python/C++ transitions. Mirrors PLELayer.forward_streams (the retained python
// reference) exactly:
//
//   key    = norm_key(emb @ key_w.T)          grouped RMS (streams of D), fp32 out
//   query  = norm_query(streams)              fp32 out
//   gate   = per-stream key . query dots      batched (1, D) x (D, 1) bmm
//   gated  = sigmoid(ss(gate * scale)) * (emb @ value_w.T)     (ple_gate kernel)
//   normed = norm_conv(gated)                 half out
//   conv_stream = [conv_state | normed^T]; out = silu(depthwise dilated conv1d)
//   delta  = gated + out^T

// DeepSeek-V4.1 Engram form of ple_forward_streams: one projection of the n-gram rows gives the keys and the
// value together, there is no conv, and the norms carry their own constant bias. delta receives the gated
// value broadcast over the streams directly
void ple_forward_streams_fused
(
    const at::Tensor& streams,       // (bsz, seq, H, D) fp32 contiguous
    const at::Tensor& emb,           // (bsz, seq, ple_dim) half
    const at::Tensor& kv_w,          // (ple_dim, H * D + D) half (the fp16 Linear's matmul layout)
    const at::Tensor& norm_key_w,    // (H * D) half/bf16 raw weight
    const at::Tensor& norm_query_w,
    double rms_eps,
    double norm_bias,
    double gate_scale,
    at::Tensor delta                 // (bsz, seq, H, D) fp32 out
)
{
    py::gil_scoped_release release;
    const at::cuda::OptionalCUDAGuard device_guard(streams.device());
    int64_t bsz = streams.size(0);
    int64_t seq = streams.size(1);
    int64_t H = streams.size(2);
    int64_t D = streams.size(3);
    int64_t R = bsz * seq;
    int64_t hc = H * D;
    float eps = (float) rms_eps;
    float bias = (float) norm_bias;
    TORCH_CHECK(streams.is_contiguous() && emb.is_contiguous() && delta.is_contiguous(), "ple_forward_streams_fused: contiguous tensors");
    TORCH_CHECK(kv_w.dim() == 2 && kv_w.size(1) == hc + D, "ple_forward_streams_fused: kv_w must be (ple_dim, H * D + D)");
    TORCH_CHECK(D > 0, "ple_forward_streams_fused: norm over an empty stream dimension");
    if (!R || !H) return;
    auto opts_f = streams.options();
    at::Tensor emb2 = emb.view({R, emb.size(2)});
    at::Tensor key = at::matmul(emb2, kv_w.narrow(1, 0, hc));                 // (R, hc) half
    at::Tensor key_n = at::empty({R * H, D}, opts_f);
    rms_norm(key.view({R * H, D}), norm_key_w, key_n, eps, bias, 1.0f, false, false, (int) H);
    at::Tensor query_n = at::empty({R * H, D}, opts_f);
    at::Tensor s2 = streams.view({R * H, D});
    rms_norm(s2, norm_query_w, query_n, eps, bias, 1.0f, false, false, (int) H);
    at::Tensor gate = at::bmm(query_n.view({R * H, 1, D}), key_n.view({R * H, D, 1}))
        .view({bsz, seq, H});
    at::Tensor value = at::matmul(emb2, kv_w.narrow(1, hc, D)).view({bsz, seq, D}).contiguous();
    ple_gate(gate.contiguous(), value, delta, (float) gate_scale);
}

void ple_forward_streams
(
    const at::Tensor& streams,       // (bsz, seq, H, D) fp32 contiguous
    const at::Tensor& emb,           // (bsz, seq, ple_dim) half
    const at::Tensor& key_w,         // (ple_dim, H * D) half (the fp16 Linear's matmul layout)
    const at::Tensor& value_w,       // (ple_dim, D) half
    const at::Tensor& norm_key_w,    // (H * D) half/bf16 raw weight (+1 constant bias)
    const at::Tensor& norm_query_w,
    const at::Tensor& norm_conv_w,
    const at::Tensor& conv_w,        // (H * D, 1, ksize) half
    const c10::optional<at::Tensor>& conv_state,   // (bsz, H * D, state_len) half, or none
    double rms_eps,
    double gate_scale,
    int64_t conv_dilation,
    at::Tensor delta,                // (bsz, seq, H, D) fp32 out
    at::Tensor conv_stream           // (bsz, H * D, state_len + seq) half out
)
{
    py::gil_scoped_release release;
    const at::cuda::OptionalCUDAGuard device_guard(streams.device());

    int64_t bsz = streams.size(0);
    int64_t seq = streams.size(1);
    int64_t H = streams.size(2);
    int64_t D = streams.size(3);
    int64_t R = bsz * seq;
    int64_t hc = H * D;
    int64_t state_len = conv_stream.size(2) - seq;
    float eps = (float) rms_eps;
    TORCH_CHECK(streams.is_contiguous() && emb.is_contiguous(), "ple_forward_streams: contiguous inputs");
    TORCH_CHECK(delta.is_contiguous() && conv_stream.is_contiguous(), "ple_forward_streams: contiguous outputs");
    TORCH_CHECK(D > 0, "ple_forward_streams: norm over an empty stream dimension");
    // The causal conv over [state | new columns] must yield exactly seq outputs
    TORCH_CHECK(conv_w.dim() == 3 && state_len == (conv_w.size(2) - 1) * conv_dilation,
                "ple_forward_streams: conv_stream must hold (ksize - 1) * dilation state columns before seq");
    TORCH_CHECK(!conv_state || conv_state->sizes() == at::IntArrayRef({bsz, hc, state_len}),
                "ple_forward_streams: conv_state must be (bsz, H * D, state_len)");

    // conv column stream: [state | new columns]. With no tokens (or no streams) there is no delta
    // and the conv stream is just the carried state
    if (state_len > 0)
    {
        if (conv_state)
            conv_stream.narrow(2, 0, state_len).copy_(conv_state.value());
        else
            conv_stream.narrow(2, 0, state_len).zero_();
    }
    if (!R || !H) return;

    auto opts_f = streams.options();
    auto opts_h = emb.options();

    at::Tensor emb2 = emb.view({R, emb.size(2)});
    at::Tensor key = at::matmul(emb2, key_w);                                // (R, hc) half
    at::Tensor key_n = at::empty({R * H, D}, opts_f);
    rms_norm(key.view({R * H, D}), norm_key_w, key_n, eps, 1.0f, 1.0f, false, false, (int) H);

    at::Tensor query_n = at::empty({R * H, D}, opts_f);
    at::Tensor s2 = streams.view({R * H, D});
    rms_norm(s2, norm_query_w, query_n, eps, 1.0f, 1.0f, false, false, (int) H);

    at::Tensor gate = at::bmm(query_n.view({R * H, 1, D}), key_n.view({R * H, D, 1}))
        .view({bsz, seq, H});
    at::Tensor value = at::matmul(emb2, value_w).view({bsz, seq, D}).contiguous();

    at::Tensor gated = at::empty({bsz, seq, H, D}, opts_f);
    ple_gate(gate.contiguous(), value, gated, (float) gate_scale);

    at::Tensor normed = at::empty({R * H, D}, opts_h);
    rms_norm(gated.view({R * H, D}), norm_conv_w, normed, eps, 1.0f, 1.0f, false, false, (int) H);

    // new conv columns, then the dilated depthwise conv
    conv_stream.narrow(2, state_len, seq)
        .copy_(normed.view({bsz, seq, hc}).transpose(1, 2));
    at::Tensor y = at::conv1d(conv_stream, conv_w, c10::nullopt,
                              at::IntArrayRef {1}, at::IntArrayRef {0},
                              at::IntArrayRef {conv_dilation}, hc);
    at::Tensor conv_out = at::silu(y).transpose(1, 2);                        // (bsz, seq, hc)

    at::Tensor d2 = delta.view({bsz, seq, hc});
    at::add_out(d2, gated.view({bsz, seq, hc}), conv_out);
}

// Single-token (bsz == 1, seq == 1) fused PLE decode kernel: collapses all post-projection ops
// (norm_key, norm_query, per-stream dot product, signed-sqrt sigmoid gate, norm_conv, dilated
// causal depthwise conv1d + SiLU, in-place conv_state shift, and in-place streams residual add)
// into a single kernel launch of H blocks (one block per residual stream).
//
// Exploits two algebraic identities to eliminate intermediate buffers and extra passes:
//   1. dot(rms(k) * wk, rms(q) * wq) = (rmf_k * rmf_q) * dot(k * wk, q * wq)
//   2. rms(s * v)                    = sqrt(s^2 * mean(v^2) + eps)
// so all four reductions complete in a single pass + one block reduction.

#define PLE_DEC_THREADS 256
using ple_bfloat16 = __nv_bfloat16;

template <bool clamp>
__device__ __forceinline__ void ple_read_half4(float4& f4, const half4* addr)
{
    half4 h4;
    READ64(h4, addr);
    f4.x = LOW_TO_FLOAT(h4.x);
    f4.y = HIGH_TO_FLOAT(h4.x);
    f4.z = LOW_TO_FLOAT(h4.y);
    f4.w = HIGH_TO_FLOAT(h4.y);
    if constexpr (clamp)
    {
        f4.x = CLAMP_FP16(f4.x);
        f4.y = CLAMP_FP16(f4.y);
        f4.z = CLAMP_FP16(f4.z);
        f4.w = CLAMP_FP16(f4.w);
    }
}

template <typename weight_t>
__device__ __forceinline__ void ple_read_weight4(float4& f4, const weight_t* base, int col)
{
    if constexpr (std::is_same_v<weight_t, ple_bfloat16>)
    {
        bfloat164 h4;
        READ64(h4, ((const bfloat164*) base) + col);
        f4.x = __bfloat162float(__low2bfloat16(h4.x));
        f4.y = __bfloat162float(__high2bfloat16(h4.x));
        f4.z = __bfloat162float(__low2bfloat16(h4.y));
        f4.w = __bfloat162float(__high2bfloat16(h4.y));
    }
    else
    {
        ple_read_half4<false>(f4, ((const half4*) base) + col);
    }
}

template <typename weight_t>
__device__ __forceinline__ float ple_read_weight_scalar(const weight_t* addr)
{
    if constexpr (std::is_same_v<weight_t, ple_bfloat16>)
        return __bfloat162float(*addr);
    else
        return __half2float(*addr);
}

// Prompt passes of one sequence with a conv, in two launches per slab and without the transposed copies the conv takes from ATen
// (rows of a power of two of columns, read across: the add behind it alone took longer than everything else together).
// By the same identities as in decode the first one leaves a gate per token and stream, and the normed gated values as rows below
// those of the conv state. The second runs the conv along the rows and adds the update into the streams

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
        const float g = a[2] * (rsqrtf(a[0] / (float) D + rms_eps) * rsqrtf(a[1] / (float) D + rms_eps)) * gate_scale;
        const float r = sqrtf(fmaxf(fabsf(g), 1e-6f));
        const float ss = g > 0.0f ? r : (g < 0.0f ? -r : 0.0f);
        const float gate = __fdividef(1.0f, 1.0f + __expf(-ss));
        s_params[0] = gate;
        s_params[1] = rsqrtf((gate * gate * a[3]) / (float) D + rms_eps);
        gates[blockIdx.x] = gate;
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

template <typename weight_t, bool HAS_CONV>
__global__ __launch_bounds__(PLE_DEC_THREADS)
void ple_decode_fused_kernel
(
    float* __restrict__ streams,              // (S, H, D) fp32, updated in place
    const half* __restrict__ key,             // (S, H, D) fp16
    const half* __restrict__ value,           // (S, D) fp16
    const weight_t* __restrict__ norm_key_w,  // (H, D)
    const weight_t* __restrict__ norm_query_w,// (H, D)
    const weight_t* __restrict__ norm_conv_w, // (H, D) or null
    const half* __restrict__ conv_w,          // (H * D, conv_k) fp16 or null
    half* __restrict__ conv_state,            // (H * D, state_stride) fp16 or null, updated in place
    const int S,
    const int H,
    const int D,
    const int conv_k,
    const int conv_dil,
    const int state_stride,
    const float rms_eps,
    const float norm_bias,
    const float gate_scale,
    const float keep_scale
)
{
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid / warpSize;
    const int lane_id = tid % warpSize;
    const int num_warps = PLE_DEC_THREADS / warpSize;
    const int columns = D >> 2;
    const size_t h_off = (size_t) h * (size_t) D;
    const size_t hc = (size_t) H * (size_t) D;

    const weight_t* wk_ptr = norm_key_w + h_off;
    const weight_t* wq_ptr = norm_query_w + h_off;

    __shared__ float s_k2[32];
    __shared__ float s_q2[32];
    __shared__ float s_dot[32];
    __shared__ float s_v2[32];
    __shared__ float s_params[2];

    for (int t = 0; t < S; ++t)
    {
        const size_t s_off = (size_t) t * hc + h_off;
        const size_t v_off = (size_t) t * (size_t) D;
        const half4* key_h4 = (const half4*) (key + s_off);
        const float4* q_f4 = (const float4*) (streams + s_off);
        const half4* val_h4 = (const half4*) (value + v_off);

        float sum_k2 = 0.0f;
        float sum_q2 = 0.0f;
        float sum_dot = 0.0f;
        float sum_v2 = 0.0f;

        for (int col = tid; col < columns; col += PLE_DEC_THREADS)
        {
            float4 k4, q4, wk4, wq4;
            ple_read_half4<true>(k4, key_h4 + col);
            READ128(q4, q_f4 + col);
            ple_read_weight4(wk4, wk_ptr, col);
            ple_read_weight4(wq4, wq_ptr, col);

            sum_k2 = fmaf(k4.x, k4.x, sum_k2);
            sum_k2 = fmaf(k4.y, k4.y, sum_k2);
            sum_k2 = fmaf(k4.z, k4.z, sum_k2);
            sum_k2 = fmaf(k4.w, k4.w, sum_k2);

            sum_q2 = fmaf(q4.x, q4.x, sum_q2);
            sum_q2 = fmaf(q4.y, q4.y, sum_q2);
            sum_q2 = fmaf(q4.z, q4.z, sum_q2);
            sum_q2 = fmaf(q4.w, q4.w, sum_q2);

            sum_dot = fmaf(k4.x * (wk4.x + norm_bias), q4.x * (wq4.x + norm_bias), sum_dot);
            sum_dot = fmaf(k4.y * (wk4.y + norm_bias), q4.y * (wq4.y + norm_bias), sum_dot);
            sum_dot = fmaf(k4.z * (wk4.z + norm_bias), q4.z * (wq4.z + norm_bias), sum_dot);
            sum_dot = fmaf(k4.w * (wk4.w + norm_bias), q4.w * (wq4.w + norm_bias), sum_dot);

            if constexpr (HAS_CONV)
            {
                float4 v4;
                ple_read_half4<false>(v4, val_h4 + col);
                sum_v2 = fmaf(v4.x, v4.x, sum_v2);
                sum_v2 = fmaf(v4.y, v4.y, sum_v2);
                sum_v2 = fmaf(v4.z, v4.z, sum_v2);
                sum_v2 = fmaf(v4.w, v4.w, sum_v2);
            }
        }

        for (int off = warpSize / 2; off > 0; off >>= 1)
        {
            sum_k2  += __shfl_xor_sync(0xffffffff, sum_k2, off);
            sum_q2  += __shfl_xor_sync(0xffffffff, sum_q2, off);
            sum_dot += __shfl_xor_sync(0xffffffff, sum_dot, off);
            if constexpr (HAS_CONV)
                sum_v2 += __shfl_xor_sync(0xffffffff, sum_v2, off);
        }
        if (lane_id == 0)
        {
            s_k2[warp_id] = sum_k2;
            s_q2[warp_id] = sum_q2;
            s_dot[warp_id] = sum_dot;
            if constexpr (HAS_CONV) s_v2[warp_id] = sum_v2;
        }
        __syncthreads();

        if (warp_id == 0)
        {
            sum_k2  = lane_id < num_warps ? s_k2[lane_id]  : 0.0f;
            sum_q2  = lane_id < num_warps ? s_q2[lane_id]  : 0.0f;
            sum_dot = lane_id < num_warps ? s_dot[lane_id] : 0.0f;
            if constexpr (HAS_CONV)
                sum_v2 = lane_id < num_warps ? s_v2[lane_id] : 0.0f;
            for (int off = warpSize / 2; off > 0; off >>= 1)
            {
                sum_k2  += __shfl_xor_sync(0xffffffff, sum_k2, off);
                sum_q2  += __shfl_xor_sync(0xffffffff, sum_q2, off);
                sum_dot += __shfl_xor_sync(0xffffffff, sum_dot, off);
                if constexpr (HAS_CONV)
                    sum_v2 += __shfl_xor_sync(0xffffffff, sum_v2, off);
            }
            if (lane_id == 0)
            {
                float rmf_k = rsqrtf(sum_k2 / (float) D + rms_eps);
                float rmf_q = rsqrtf(sum_q2 / (float) D + rms_eps);
                float gate = sum_dot * (rmf_k * rmf_q);
                float g = gate * gate_scale;
                float a = sqrtf(fmaxf(fabsf(g), 1e-6f));
                float ss = g > 0.0f ? a : (g < 0.0f ? -a : 0.0f);
                float s = __fdividef(1.0f, 1.0f + __expf(-ss));
                s_params[0] = s;
                if constexpr (HAS_CONV)
                    s_params[1] = rsqrtf((s * s * sum_v2) / (float) D + rms_eps);
            }
        }
        __syncthreads();

        const float s = s_params[0];

        if constexpr (HAS_CONV)
        {
            const float rmf_g = s_params[1];
            const int win = (conv_k - 1) * conv_dil;
            const half* val_t = value + v_off;
            float* streams_t = streams + (size_t) t * hc;
            for (int d = tid; d < D; d += PLE_DEC_THREADS)
            {
                const size_t c = h_off + (size_t) d;
                float v_f = __half2float(val_t[d]);
                float g_f = s * v_f;
                float wc = ple_read_weight_scalar(norm_conv_w + c) + norm_bias;
                half normed_h = __float2half_rn((g_f * wc) * rmf_g);

                const half* cw = conv_w + c * (size_t) conv_k;
                float acc = 0.0f;
                if (conv_state && win > 0)
                {
                    half* row = conv_state + c * (size_t) state_stride;
                    for (int k = 0; k < conv_k - 1; ++k)
                        acc = fmaf(__half2float(row[k * conv_dil]), __half2float(cw[k]), acc);
                    for (int j = 0; j < win - 1; ++j)
                        row[j] = row[j + 1];
                    row[win - 1] = normed_h;
                }
                acc = fmaf(__half2float(normed_h), __half2float(cw[conv_k - 1]), acc);
                float conv_out = acc * __fdividef(1.0f, 1.0f + __expf(-acc));
                streams_t[c] += (g_f + conv_out) * keep_scale;
            }
        }
        else
        {
            const float sk = s * keep_scale;
            float4* s_f4 = (float4*) (streams + s_off);
            for (int col = tid; col < columns; col += PLE_DEC_THREADS)
            {
                float4 v4, q4;
                ple_read_half4<false>(v4, val_h4 + col);
                READ128(q4, s_f4 + col);
                q4.x = fmaf(sk, v4.x, q4.x);
                q4.y = fmaf(sk, v4.y, q4.y);
                q4.z = fmaf(sk, v4.z, q4.z);
                q4.w = fmaf(sk, v4.w, q4.w);
                WRITE128(s_f4 + col, q4);
            }
        }
        if (t + 1 < S) __syncthreads();
    }
}

// The same for a step of up to PLE_STEP_MAX tokens at once, for the conv of the models that carry one (four taps, three tokens apart).
// A thread owns four neighboring columns of one stream and reads everything it needs of them up front. The sums of all tokens,
// reduced over the block, leave two scalars per token; from those follow the normed gated values of the new tokens, so the conv runs
// over a column's [state | new tokens] without a pass per token.
// The state starts at column state_at of its rows. With history, [state | new tokens] is written back right-aligned, for a rewind to
// pick the window of the accepted tokens; otherwise the last window goes to the leading columns

#define PLE_STEP_MAX 8
#define PLE_TAPS 4
#define PLE_TAP_STEP 3
#define PLE_WINDOW ((PLE_TAPS - 1) * PLE_TAP_STEP)

template <typename weight_t, int S>
__global__ __launch_bounds__(1024)
void ple_decode_step_kernel
(
    float* __restrict__ streams,                // (S, H, D) fp32, updated in place
    const half* __restrict__ key,               // (S, H, D) fp16
    const half* __restrict__ value,             // (S, D) fp16
    const weight_t* __restrict__ norm_key_w,    // (H, D)
    const weight_t* __restrict__ norm_query_w,  // (H, D)
    const weight_t* __restrict__ norm_conv_w,   // (H, D)
    const half* __restrict__ conv_w,            // (H * D, PLE_TAPS) fp16
    half* __restrict__ conv_state,              // (H * D, state_stride) fp16, updated in place
    const int H,
    const int D,
    const int state_stride,
    const int state_at,
    const bool history,
    const float rms_eps,
    const float norm_bias,
    const float gate_scale,
    const float keep_scale
)
{
    __shared__ float s_sums[32][S][4];
    __shared__ float s_token[S][2];

    const int tid = threadIdx.x;
    const int lane = tid % warpSize;
    const int warp = tid / warpSize;
    const int num_warps = blockDim.x / warpSize;
    const size_t col = (size_t) blockIdx.x * D + tid * 4;
    const size_t token = (size_t) H * D;

    half4 k[S], v[S];
    float4 q[S];
    #pragma unroll
    for (int t = 0; t < S; ++t)
    {
        READ64(k[t], key + t * token + col);
        READ128(q[t], streams + t * token + col);
        READ64(v[t], value + (size_t) t * D + tid * 4);
    }
    float4 wk, wq, wc;
    ple_read_weight4(wk, norm_key_w + col, 0);
    ple_read_weight4(wq, norm_query_w + col, 0);
    ple_read_weight4(wc, norm_conv_w + col, 0);
    float taps[4][PLE_TAPS];
    float x[4][PLE_WINDOW + S];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        float4 w;
        ple_read_half4<false>(w, (const half4*) (conv_w + (col + j) * PLE_TAPS));
        taps[j][0] = w.x;
        taps[j][1] = w.y;
        taps[j][2] = w.z;
        taps[j][3] = w.w;
        const half* row = conv_state + (col + j) * state_stride + state_at;
        #pragma unroll
        for (int i = 0; i < PLE_WINDOW; ++i)
            x[j][i] = __half2float(row[i]);
    }

    float sums[S][4];
    #pragma unroll
    for (int t = 0; t < S; ++t)
    {
        const float kv[4] = { CLAMP_FP16(LOW_TO_FLOAT(k[t].x)), CLAMP_FP16(HIGH_TO_FLOAT(k[t].x)), CLAMP_FP16(LOW_TO_FLOAT(k[t].y)), CLAMP_FP16(HIGH_TO_FLOAT(k[t].y)) };
        const float qv[4] = { q[t].x, q[t].y, q[t].z, q[t].w };
        const float vv[4] = { LOW_TO_FLOAT(v[t].x), HIGH_TO_FLOAT(v[t].x), LOW_TO_FLOAT(v[t].y), HIGH_TO_FLOAT(v[t].y) };
        const float ww[4] = { (wk.x + norm_bias) * (wq.x + norm_bias), (wk.y + norm_bias) * (wq.y + norm_bias),
                              (wk.z + norm_bias) * (wq.z + norm_bias), (wk.w + norm_bias) * (wq.w + norm_bias) };
        float k2 = 0.0f, q2 = 0.0f, dot = 0.0f, v2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            k2 = fmaf(kv[j], kv[j], k2);
            q2 = fmaf(qv[j], qv[j], q2);
            dot = fmaf(kv[j] * qv[j], ww[j], dot);
            v2 = fmaf(vv[j], vv[j], v2);
        }
        sums[t][0] = k2;
        sums[t][1] = q2;
        sums[t][2] = dot;
        sums[t][3] = v2;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                sums[t][i] += __shfl_xor_sync(0xffffffff, sums[t][i], off);
            if (lane == 0) s_sums[warp][t][i] = sums[t][i];
        }
    }
    __syncthreads();

    // A warp to a token
    if (warp < S)
    {
        float a[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            a[i] = lane < num_warps ? s_sums[lane][warp][i] : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                a[i] += __shfl_xor_sync(0xffffffff, a[i], off);
        }
        if (lane == 0)
        {
            const float g = a[2] * (rsqrtf(a[0] / (float) D + rms_eps) * rsqrtf(a[1] / (float) D + rms_eps)) * gate_scale;
            const float r = sqrtf(fmaxf(fabsf(g), 1e-6f));
            const float ss = g > 0.0f ? r : (g < 0.0f ? -r : 0.0f);
            const float gate = __fdividef(1.0f, 1.0f + __expf(-ss));
            s_token[warp][0] = gate;
            s_token[warp][1] = rsqrtf((gate * gate * a[3]) / (float) D + rms_eps);
        }
    }
    __syncthreads();

    const float cw[4] = { wc.x + norm_bias, wc.y + norm_bias, wc.z + norm_bias, wc.w + norm_bias };
    #pragma unroll
    for (int t = 0; t < S; ++t)
    {
        const float gate = s_token[t][0];
        const float rmf = s_token[t][1];
        const float g[4] = { gate * LOW_TO_FLOAT(v[t].x), gate * HIGH_TO_FLOAT(v[t].x), gate * LOW_TO_FLOAT(v[t].y), gate * HIGH_TO_FLOAT(v[t].y) };
        float d[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            x[j][PLE_WINDOW + t] = __half2float(__float2half_rn((g[j] * cw[j]) * rmf));
            float y = 0.0f;
            #pragma unroll
            for (int i = 0; i < PLE_TAPS; ++i)
                y = fmaf(x[j][t + i * PLE_TAP_STEP], taps[j][i], y);
            d[j] = (g[j] + y * __fdividef(1.0f, 1.0f + __expf(-y))) * keep_scale;
        }
        q[t].x += d[0];
        q[t].y += d[1];
        q[t].z += d[2];
        q[t].w += d[3];
        WRITE128((streams + t * token + col), q[t]);
    }

    // The passes that keep history may be a column short of room for the oldest one: no rewind reaches it
    const int first = history ? MAX(0, PLE_WINDOW + S - state_stride) : S;
    const int shift = history ? state_stride - (PLE_WINDOW + S) : -S;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        half* row = conv_state + (col + j) * state_stride;
        #pragma unroll
        for (int i = 0; i < PLE_WINDOW + S; ++i)
            if (i >= first) row[i + shift] = __float2half_rn(x[j][i]);
    }
}

bool ple_decode_step_ok(int64_t D, int64_t taps, int64_t dilation)
{
    // One thread to four columns, and at least as many warps as tokens
    return taps == PLE_TAPS && dilation == PLE_TAP_STEP && D % 128 == 0 && D >= 128 * PLE_STEP_MAX && D <= 4096;
}

void ple_forward_streams_decode
(
    at::Tensor streams,                          // (1, S, H, D) fp32 contiguous, updated in place
    const at::Tensor& emb,                       // (1, S, ple_dim) half contiguous
    const at::Tensor& key_w,                     // (ple_dim, H * D) half
    const at::Tensor& value_w,                   // (ple_dim, D) half
    const at::Tensor& norm_key_w,                // (H * D) half/bf16 contiguous
    const at::Tensor& norm_query_w,              // (H * D) half/bf16 contiguous
    const c10::optional<at::Tensor>& norm_conv_w,// (H * D) half/bf16 contiguous, or none
    const c10::optional<at::Tensor>& conv_w,     // (H * D, 1, ksize) half contiguous, or none
    c10::optional<at::Tensor> conv_state,        // (H * D, state_stride) half, stride(1)==1, updated in place, or none
    at::Tensor key_buf,                          // (S, H * D) half contiguous scratch
    at::Tensor val_buf,                          // (S, D) half contiguous scratch
    double rms_eps,
    double norm_bias,
    double gate_scale,
    int64_t conv_dilation,
    double keep_scale,
    int64_t state_at,                            // first column of the state in conv_state
    bool history                                 // keep the state and the new columns, right-aligned in conv_state
)
{
    py::gil_scoped_release release;
    const at::cuda::OptionalCUDAGuard device_guard(streams.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    TORCH_CHECK(streams.dim() == 4 && streams.size(0) == 1 && streams.size(1) >= 1 &&
                streams.is_contiguous() && streams.dtype() == at::kFloat,
                "ple_forward_streams_decode: streams must be contiguous (1, S, H, D) float32");
    const int64_t S = streams.size(1);
    TORCH_CHECK(emb.dim() == 3 && emb.size(0) == 1 && emb.size(1) == S &&
                emb.is_contiguous() && emb.dtype() == at::kHalf,
                "ple_forward_streams_decode: emb must be contiguous (1, S, ple_dim) half");

    const int64_t H = streams.size(2);
    const int64_t D = streams.size(3);
    const int64_t hc = H * D;
    TORCH_CHECK(D > 0 && D % 4 == 0, "ple_forward_streams_decode: D must be a positive multiple of 4");
    if (!H) return;

    TORCH_CHECK(key_buf.is_contiguous() && key_buf.dtype() == at::kHalf &&
                key_buf.dim() == 2 && key_buf.size(0) == S && key_buf.size(1) == hc,
                "ple_forward_streams_decode: key_buf must be contiguous (S, H * D) half");
    TORCH_CHECK(val_buf.is_contiguous() && val_buf.dtype() == at::kHalf &&
                val_buf.dim() == 2 && val_buf.size(0) == S && val_buf.size(1) == D,
                "ple_forward_streams_decode: val_buf must be contiguous (S, D) half");
    TORCH_CHECK(norm_key_w.is_contiguous() && norm_key_w.numel() == hc &&
                norm_query_w.is_contiguous() && norm_query_w.numel() == hc &&
                norm_key_w.dtype() == norm_query_w.dtype(),
                "ple_forward_streams_decode: norm weights must be contiguous (H * D) with matching dtype");
    const auto w_dtype = norm_key_w.dtype();
    TORCH_CHECK(w_dtype == at::kHalf || w_dtype == at::kBFloat16,
                "ple_forward_streams_decode: norm weights must be half or bfloat16");

    const bool has_conv = conv_w.has_value();
    int conv_k = 0;
    int state_stride = 0;
    half* conv_state_ptr = nullptr;
    const half* conv_w_ptr = nullptr;
    const void* norm_conv_ptr = nullptr;

    if (has_conv)
    {
        TORCH_CHECK(norm_conv_w.has_value() && norm_conv_w->is_contiguous() &&
                    norm_conv_w->numel() == hc && norm_conv_w->dtype() == w_dtype,
                    "ple_forward_streams_decode: norm_conv_w must match norm_key_w");
        TORCH_CHECK(conv_w->dim() == 3 && conv_w->size(0) == hc && conv_w->size(1) == 1 &&
                    conv_w->size(2) >= 1 && conv_w->is_contiguous() && conv_w->dtype() == at::kHalf,
                    "ple_forward_streams_decode: conv_w must be contiguous (H * D, 1, ksize) half");
        conv_k = (int) conv_w->size(2);
        const int64_t win = (conv_k - 1) * conv_dilation;
        TORCH_CHECK(S == 1 || win == 0 || conv_state.has_value(),
                    "ple_forward_streams_decode: multi-step conv decode requires conv_state");
        if (conv_state.has_value())
        {
            TORCH_CHECK(conv_state->dim() == 2 && conv_state->size(0) == hc &&
                        conv_state->size(1) >= win && conv_state->stride(1) == 1 &&
                        conv_state->dtype() == at::kHalf,
                        "ple_forward_streams_decode: conv_state must be (H * D, >=win) half with unit inner stride");
            state_stride = (int) conv_state->stride(0);
            conv_state_ptr = (half*) conv_state->data_ptr();
        }
        conv_w_ptr = (const half*) conv_w->data_ptr();
        norm_conv_ptr = norm_conv_w->data_ptr();
    }

    const bool step = has_conv && conv_state_ptr && S <= PLE_STEP_MAX && ple_decode_step_ok(D, conv_k, conv_dilation);
    TORCH_CHECK(step ? 0 <= state_at && state_at + PLE_WINDOW <= conv_state->size(1) &&
                       (!history || PLE_WINDOW + S <= conv_state->size(1) + 1) : !state_at && (!history || !has_conv),
                "ple_forward_streams_decode: bad state window, or no history for this conv");

    at::Tensor emb2 = emb.view({S, emb.size(2)});
    at::mm_out(key_buf, emb2, key_w);
    at::mm_out(val_buf, emb2, value_w);

    if (step)
    {
        const auto launch_step = [&] (auto tag_w, auto tag_s)
        {
            using wt = decltype(tag_w);
            ple_decode_step_kernel<wt, decltype(tag_s)::value><<<(unsigned int) H, (unsigned int) (D / 4), 0, stream>>>
            (
                (float*) streams.data_ptr(),
                (const half*) key_buf.data_ptr(),
                (const half*) val_buf.data_ptr(),
                (const wt*) norm_key_w.data_ptr(),
                (const wt*) norm_query_w.data_ptr(),
                (const wt*) norm_conv_ptr,
                conv_w_ptr,
                conv_state_ptr,
                (int) H,
                (int) D,
                state_stride,
                (int) state_at,
                history,
                (float) rms_eps,
                (float) norm_bias,
                (float) gate_scale,
                (float) keep_scale
            );
        };
        const auto by_tokens = [&] (auto tag_w)
        {
            switch (S)
            {
                case 1: launch_step(tag_w, std::integral_constant<int, 1>{}); break;
                case 2: launch_step(tag_w, std::integral_constant<int, 2>{}); break;
                case 3: launch_step(tag_w, std::integral_constant<int, 3>{}); break;
                case 4: launch_step(tag_w, std::integral_constant<int, 4>{}); break;
                case 5: launch_step(tag_w, std::integral_constant<int, 5>{}); break;
                case 6: launch_step(tag_w, std::integral_constant<int, 6>{}); break;
                case 7: launch_step(tag_w, std::integral_constant<int, 7>{}); break;
                default: launch_step(tag_w, std::integral_constant<int, 8>{});
            }
        };
        if (w_dtype == at::kHalf) by_tokens(half{});
        else                      by_tokens(ple_bfloat16{});
        cuda_check(cudaPeekAtLastError());
        return;
    }

    auto launch = [&] (auto tag_w, auto tag_conv)
    {
        using wt = decltype(tag_w);
        constexpr bool hc_flag = decltype(tag_conv)::value;
        ple_decode_fused_kernel<wt, hc_flag><<<(unsigned int) H, PLE_DEC_THREADS, 0, stream>>>
        (
            (float*) streams.data_ptr(),
            (const half*) key_buf.data_ptr(),
            (const half*) val_buf.data_ptr(),
            (const wt*) norm_key_w.data_ptr(),
            (const wt*) norm_query_w.data_ptr(),
            (const wt*) norm_conv_ptr,
            conv_w_ptr,
            conv_state_ptr,
            (int) S,
            (int) H,
            (int) D,
            conv_k,
            (int) conv_dilation,
            state_stride,
            (float) rms_eps,
            (float) norm_bias,
            (float) gate_scale,
            (float) keep_scale
        );
    };

    if (w_dtype == at::kHalf)
    {
        if (has_conv) launch(half{}, std::true_type{});
        else          launch(half{}, std::false_type{});
    }
    else
    {
        if (has_conv) launch(ple_bfloat16{}, std::true_type{});
        else          launch(ple_bfloat16{}, std::false_type{});
    }
    cuda_check(cudaPeekAtLastError());
}
