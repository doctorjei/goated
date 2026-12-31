// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

// Included by dflash2.cu.

// Context rows of every layer into the window rings, in one launch. kv holds the projections of n rows, the keys of all
// layers and then the values: (2 * layers, n, heads * head_dim). Keys get their head norm and their position in the steps of
// rope_kernel (rope.cu, NeoX layout, half precision in between), values are copied. A block of threads owns one head of one
// row of one layer

struct RingTable
{
    half* k[DFLASH2_MAX_LAYERS];
    half* v[DFLASH2_MAX_LAYERS];
    const void* norm[DFLASH2_MAX_LAYERS];
};

template <typename TN, int THREADS>
__global__ __launch_bounds__(THREADS)
void dflash2_ring_write_kernel
(
    const half* __restrict__ kv,
    const RingTable ring,
    const float* __restrict__ inv_freq,
    const int layers,
    const int n,
    const int heads,
    const int head_dim,
    const int64_t row,
    const int position,
    const float attn_factor,
    const float eps
)
{
    __shared__ half head[THREADS * 2];
    __shared__ float sums[THREADS / 32];
    const int l = blockIdx.x, r = blockIdx.y, h = blockIdx.z, t = threadIdx.x;
    const int pairs = head_dim / 2;
    const bool on = t < pairs;
    const int64_t size = (int64_t) n * heads * head_dim;
    const int64_t from = ((int64_t) r * heads + h) * head_dim;
    const int64_t to = ((row + r) * heads + h) * head_dim;

    half2 p = {};
    if (on)
    {
        ((half2*) (ring.v[l] + to))[t] = ((const half2*) (kv + (layers + l) * size + from))[t];
        p = ((const half2*) (kv + l * size + from))[t];
    }
    const float a = __low2float(p), b = __high2float(p);
    float sum = warp_reduce_sum_f(a * a + b * b);
    if (t % 32 == 0) sums[t / 32] = sum;
    __syncthreads();

    sum = 0.0f;
    for (int i = 0; i < THREADS / 32; ++i) sum += sums[i];
    const float s = rsqrtf(sum / (float) head_dim + eps);
    if (on)
    {
        const TN* w = (const TN*) ring.norm[l] + t * 2;
        head[t * 2] = __float2half_rn(a * s * to_f(w[0]));
        head[t * 2 + 1] = __float2half_rn(b * s * to_f(w[1]));
    }
    __syncthreads();

    if (on)
    {
        float sn, cs;
        sincos_accurate(inv_freq[t] * __int2float_rn(position + r), &sn, &cs);
        sn *= attn_factor;
        cs *= attn_factor;
        const float x = __half2float(head[t]), y = __half2float(head[t + pairs]);
        half* out = ring.k[l] + to;
        out[t] = __float2half_rn(x * cs - y * sn);
        out[t + pairs] = __float2half_rn(y * cs + x * sn);
    }
}

/*
kv:         (2 * layers, n, heads * head_dim) fp16, contiguous
k_rings, v_rings: per layer (.., heads, head_dim) fp16, contiguous; row: where the first context row goes, in rows
k_norms:    per layer (head_dim) fp16 or bf16
inv_freq:   (head_dim / 2) fp32
position:   absolute position of the first context row
*/

void dflash2_ring_write
(
    const at::Tensor& kv,
    const std::vector<at::Tensor>& k_rings,
    const std::vector<at::Tensor>& v_rings,
    const std::vector<at::Tensor>& k_norms,
    const at::Tensor& inv_freq,
    int64_t row,
    int64_t position,
    float attn_factor,
    float eps
)
{
    const at::cuda::OptionalCUDAGuard device_guard(kv.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const int layers = (int) k_rings.size();
    TORCH_CHECK(layers > 0 && layers <= DFLASH2_MAX_LAYERS && (int) v_rings.size() == layers && (int) k_norms.size() == layers,
                "dflash2_ring_write: one key ring, value ring and key norm per layer, at most ", DFLASH2_MAX_LAYERS);
    const int heads = (int) k_rings[0].size(-2), head_dim = (int) k_rings[0].size(-1);
    TORCH_CHECK_DTYPE(kv, kHalf);
    TORCH_CHECK_DTYPE(inv_freq, kFloat);
    TORCH_CHECK(kv.dim() == 3 && kv.is_contiguous() && kv.size(0) == 2 * layers && kv.size(2) == heads * head_dim, "dflash2_ring_write: bad kv shape");
    TORCH_CHECK(inv_freq.dim() == 1 && inv_freq.is_contiguous() && inv_freq.size(0) * 2 == head_dim, "dflash2_ring_write: inv_freq must cover the whole head");
    TORCH_CHECK(head_dim == 64 || head_dim == 128 || head_dim == 256, "dflash2_ring_write: head_dim must be 64, 128 or 256");
    const int n = (int) kv.size(1);
    const at::ScalarType tn = k_norms[0].scalar_type();
    TORCH_CHECK(tn == at::kHalf || tn == at::kBFloat16, "dflash2_ring_write: key norms must be fp16 or bf16");
    RingTable ring = {};
    for (int l = 0; l < layers; ++l)
    {
        for (const at::Tensor* t : {&k_rings[l], &v_rings[l]})
            TORCH_CHECK(t->scalar_type() == at::kHalf && t->is_contiguous() && t->size(-2) == heads && t->size(-1) == head_dim &&
                        row >= 0 && (row + n) * heads * head_dim <= t->numel(), "dflash2_ring_write: rows outside a ring, or rings of unequal form");
        TORCH_CHECK(k_norms[l].scalar_type() == tn && k_norms[l].numel() == head_dim && k_norms[l].is_contiguous(), "dflash2_ring_write: bad key norm");
        ring.k[l] = (half*) k_rings[l].data_ptr();
        ring.v[l] = (half*) v_rings[l].data_ptr();
        ring.norm[l] = k_norms[l].data_ptr();
    }
    if (!n) return;

    #define LAUNCH(TN, THREADS) \
        dflash2_ring_write_kernel<TN, THREADS><<<dim3(layers, n, heads), THREADS, 0, stream>>> \
        ((const half*) kv.data_ptr(), ring, (const float*) inv_freq.data_ptr(), layers, n, heads, head_dim, row, (int) position, attn_factor, eps);
    #define LAUNCH_TN(TN) if (head_dim <= 128) { LAUNCH(TN, 64) } else { LAUNCH(TN, 128) }
    if (tn == at::kHalf) { LAUNCH_TN(half) } else { LAUNCH_TN(__nv_bfloat16) }
    #undef LAUNCH_TN
    #undef LAUNCH
    cuda_check(cudaPeekAtLastError());
}
