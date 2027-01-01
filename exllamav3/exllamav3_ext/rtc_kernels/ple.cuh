// Self-contained NVRTC / hipRTC kernels for PLE (Per-Layer Embeddings / Engram):
//   KERNEL_KIND == 0: ple_gate_rtc
//   KERNEL_KIND == 1: ple_decode_fused_rtc (K_W_BF16, K_HAS_CONV)
//   KERNEL_KIND == 2: ple_prefill_gate_rtc (K_W_BF16)
//   KERNEL_KIND == 3: ple_prefill_conv_rtc
//   KERNEL_KIND == 4: ple_decode_step_rtc (K_W_BF16, K_S)

#include "rtc_types.cuh"
#include "rtc_fp16.cuh"
#include "rtc_ptx.cuh"

#ifndef KERNEL_KIND
#define KERNEL_KIND 0
#endif

#define PLE_THREADS 256

// ---------------------------------------------------------------------------
// KERNEL_KIND == 0: ple_gate_rtc
// ---------------------------------------------------------------------------
#if KERNEL_KIND == 0

extern "C" __global__ __launch_bounds__(PLE_THREADS)
void ple_gate_rtc
(
    const float* __restrict__ gate,
    const rtc_half* __restrict__ value,
    float* __restrict__ out,
    const u64 numel,             // B * S * H * D
    const int h_streams,
    const int dim,
    const float gate_scale
)
{
    u64 idx = (u64) blockIdx.x * PLE_THREADS + (u64) threadIdx.x;
    if (idx >= numel / 4ull) return;
    u64 e = idx * 4ull;
    u64 rh = e / (u64) dim;
    u64 d = e - rh * (u64) dim;
    u64 r = rh / (u64) h_streams;

    float g = gate[rh] * gate_scale;
    float a = rtc_sqrtf(rtc_fmaxf(rtc_fabsf(g), 1e-6f));
    float ss = g > 0.0f ? a : (g < 0.0f ? -a : 0.0f);
    float s = rtc_fdiv(1.0f, 1.0f + __expf(-ss));

    rtc_half4 v4 = *(const rtc_half4*) (value + r * (u64) dim + d);
    float2 v01 = rtc_h2_to_f2(v4.x);
    float2 v23 = rtc_h2_to_f2(v4.y);
    float4 o4;
    o4.x = s * v01.x;
    o4.y = s * v01.y;
    o4.z = s * v23.x;
    o4.w = s * v23.y;
    *(float4*) (out + e) = o4;
}

#else

#ifndef K_W_BF16
#define K_W_BF16 0
#endif
#ifndef K_HAS_CONV
#define K_HAS_CONV 0
#endif

RTC_INLINE float ple_clamp_fp16(float x)
{
    return rtc_fmaxf(-65504.0f, rtc_fminf(x, 65504.0f));
}

template <bool CLAMP>
RTC_INLINE void ple_read_half4(float4& f4, const rtc_half4* addr)
{
    rtc_half4 h4 = *addr;
    float2 v01 = rtc_h2_to_f2(h4.x);
    float2 v23 = rtc_h2_to_f2(h4.y);
    f4.x = v01.x;
    f4.y = v01.y;
    f4.z = v23.x;
    f4.w = v23.y;
    if constexpr (CLAMP)
    {
        f4.x = ple_clamp_fp16(f4.x);
        f4.y = ple_clamp_fp16(f4.y);
        f4.z = ple_clamp_fp16(f4.z);
        f4.w = ple_clamp_fp16(f4.w);
    }
}

RTC_INLINE void ple_read_weight4(float4& f4, const void* base, int col)
{
#if K_W_BF16
    uint2 raw = ((const uint2*) base)[col];
    f4.x = rtc_bf16_to_f((u16) (raw.x & 0xffffu));
    f4.y = rtc_bf16_to_f((u16) (raw.x >> 16));
    f4.z = rtc_bf16_to_f((u16) (raw.y & 0xffffu));
    f4.w = rtc_bf16_to_f((u16) (raw.y >> 16));
#else
    ple_read_half4<false>(f4, ((const rtc_half4*) base) + col);
#endif
}

RTC_INLINE float ple_read_weight_scalar(const void* base, u64 idx)
{
#if K_W_BF16
    return rtc_bf16_to_f(((const u16*) base)[idx]);
#else
    return rtc_h_to_f(((const rtc_half*) base)[idx]);
#endif
}

// The gate of a token and stream and the reciprocal norm of its gated values, from the sums of key^2, query^2, their weighted
// product and value^2
RTC_INLINE void ple_gate(const float (&sums)[4], const int D, const float rms_eps, const float gate_scale, float (&out)[2])
{
    const float g = sums[2] * (rsqrtf(sums[0] / (float) D + rms_eps) * rsqrtf(sums[1] / (float) D + rms_eps)) * gate_scale;
    const float r = rtc_sqrtf(rtc_fmaxf(rtc_fabsf(g), 1e-6f));
    const float ss = g > 0.0f ? r : (g < 0.0f ? -r : 0.0f);
    const float gate = rtc_fdiv(1.0f, 1.0f + __expf(-ss));
    out[0] = gate;
    out[1] = rsqrtf((gate * gate * sums[3]) / (float) D + rms_eps);
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 1: ple_decode_fused_rtc
// ---------------------------------------------------------------------------
#if KERNEL_KIND == 1

extern "C" __global__ __launch_bounds__(PLE_THREADS)
void ple_decode_fused_rtc
(
    float* __restrict__ streams,              // (S, H, D) fp32, updated in place
    const rtc_half* __restrict__ key,         // (S, H, D) fp16
    const rtc_half* __restrict__ value,       // (S, D) fp16
    const void* __restrict__ norm_key_w,      // (H, D) fp16 or bf16
    const void* __restrict__ norm_query_w,    // (H, D) fp16 or bf16
    const void* __restrict__ norm_conv_w,     // (H, D) fp16 or bf16, or null
    const rtc_half* __restrict__ conv_w,      // (H * D, conv_k) fp16 or null
    rtc_half* __restrict__ conv_state,        // (H * D, state_stride) fp16 or null, updated in place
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
    const int h = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int num_warps = PLE_THREADS >> 5;
    const int columns = D >> 2;
    const u64 h_off = (u64) h * (u64) D;
    const u64 hc = (u64) H * (u64) D;

    const void* wk_ptr = (const u16*) norm_key_w + h_off;
    const void* wq_ptr = (const u16*) norm_query_w + h_off;

    __shared__ float s_k2[32];
    __shared__ float s_q2[32];
    __shared__ float s_dot[32];
    __shared__ float s_v2[32];
    __shared__ float s_params[2];

    for (int t = 0; t < S; ++t)
    {
        const u64 s_off = (u64) t * hc + h_off;
        const u64 v_off = (u64) t * (u64) D;
        const rtc_half4* key_h4 = (const rtc_half4*) (key + s_off);
        const float4* q_f4 = (const float4*) (streams + s_off);
        const rtc_half4* val_h4 = (const rtc_half4*) (value + v_off);

        float sum_k2 = 0.0f;
        float sum_q2 = 0.0f;
        float sum_dot = 0.0f;
        float sum_v2 = 0.0f;

        for (int col = tid; col < columns; col += PLE_THREADS)
        {
            float4 k4, q4, wk4, wq4;
            ple_read_half4<true>(k4, key_h4 + col);
            q4 = q_f4[col];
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

#if K_HAS_CONV
            float4 v4;
            ple_read_half4<false>(v4, val_h4 + col);
            sum_v2 = fmaf(v4.x, v4.x, sum_v2);
            sum_v2 = fmaf(v4.y, v4.y, sum_v2);
            sum_v2 = fmaf(v4.z, v4.z, sum_v2);
            sum_v2 = fmaf(v4.w, v4.w, sum_v2);
#endif
        }

        RTC_UNROLL
        for (int off = 16; off > 0; off >>= 1)
        {
            sum_k2  += rtc_shfl_xor(sum_k2, off);
            sum_q2  += rtc_shfl_xor(sum_q2, off);
            sum_dot += rtc_shfl_xor(sum_dot, off);
#if K_HAS_CONV
            sum_v2  += rtc_shfl_xor(sum_v2, off);
#endif
        }
        if (lane_id == 0)
        {
            s_k2[warp_id] = sum_k2;
            s_q2[warp_id] = sum_q2;
            s_dot[warp_id] = sum_dot;
#if K_HAS_CONV
            s_v2[warp_id] = sum_v2;
#endif
        }
        __syncthreads();

        if (warp_id == 0)
        {
            sum_k2  = lane_id < num_warps ? s_k2[lane_id]  : 0.0f;
            sum_q2  = lane_id < num_warps ? s_q2[lane_id]  : 0.0f;
            sum_dot = lane_id < num_warps ? s_dot[lane_id] : 0.0f;
#if K_HAS_CONV
            sum_v2  = lane_id < num_warps ? s_v2[lane_id]  : 0.0f;
#endif
            RTC_UNROLL
            for (int off = 16; off > 0; off >>= 1)
            {
                sum_k2  += rtc_shfl_xor(sum_k2, off);
                sum_q2  += rtc_shfl_xor(sum_q2, off);
                sum_dot += rtc_shfl_xor(sum_dot, off);
#if K_HAS_CONV
                sum_v2  += rtc_shfl_xor(sum_v2, off);
#endif
            }
            if (lane_id == 0)
            {
                float rmf_k = rsqrtf(sum_k2 / (float) D + rms_eps);
                float rmf_q = rsqrtf(sum_q2 / (float) D + rms_eps);
                float gate = sum_dot * (rmf_k * rmf_q);
                float g = gate * gate_scale;
                float a = rtc_sqrtf(rtc_fmaxf(rtc_fabsf(g), 1e-6f));
                float ss = g > 0.0f ? a : (g < 0.0f ? -a : 0.0f);
                float s = rtc_fdiv(1.0f, 1.0f + __expf(-ss));
                s_params[0] = s;
#if K_HAS_CONV
                s_params[1] = rsqrtf((s * s * sum_v2) / (float) D + rms_eps);
#endif
            }
        }
        __syncthreads();

        const float s = s_params[0];

#if K_HAS_CONV
        const float rmf_g = s_params[1];
        const int win = (conv_k - 1) * conv_dil;
        const rtc_half* val_t = value + v_off;
        float* streams_t = streams + (u64) t * hc;
        for (int d = tid; d < D; d += PLE_THREADS)
        {
            const u64 c = h_off + (u64) d;
            float v_f = rtc_h_to_f(val_t[d]);
            float g_f = s * v_f;
            float wc = ple_read_weight_scalar(norm_conv_w, c) + norm_bias;
            rtc_half normed_h = rtc_f_to_h((g_f * wc) * rmf_g);

            const rtc_half* cw = conv_w + c * (u64) conv_k;
            float acc = 0.0f;
            if (conv_state && win > 0)
            {
                rtc_half* row = conv_state + c * (u64) state_stride;
                for (int k = 0; k < conv_k - 1; ++k)
                    acc = fmaf(rtc_h_to_f(row[k * conv_dil]), rtc_h_to_f(cw[k]), acc);
                for (int j = 0; j < win - 1; ++j)
                    row[j] = row[j + 1];
                row[win - 1] = normed_h;
            }
            acc = fmaf(rtc_h_to_f(normed_h), rtc_h_to_f(cw[conv_k - 1]), acc);
            float conv_out = acc * rtc_fdiv(1.0f, 1.0f + __expf(-acc));
            streams_t[c] += (g_f + conv_out) * keep_scale;
        }
#else
        const float sk = s * keep_scale;
        float4* s_f4 = (float4*) (streams + s_off);
        for (int col = tid; col < columns; col += PLE_THREADS)
        {
            float4 v4, q4;
            ple_read_half4<false>(v4, val_h4 + col);
            q4 = s_f4[col];
            q4.x = fmaf(sk, v4.x, q4.x);
            q4.y = fmaf(sk, v4.y, q4.y);
            q4.z = fmaf(sk, v4.z, q4.z);
            q4.w = fmaf(sk, v4.w, q4.w);
            s_f4[col] = q4;
        }
#endif
        if (t + 1 < S) __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 2, 3: a prompt pass of one sequence with a conv. The first leaves a gate per token and stream, and the normed
// gated values as rows below those of the conv state. The second runs the conv along the rows and adds the update into the streams
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 2

extern "C" __global__ __launch_bounds__(PLE_THREADS)
void ple_prefill_gate_rtc
(
    const float* __restrict__ streams,          // (S, H, D) fp32
    const rtc_half* __restrict__ key,           // (S, H, D) fp16
    const rtc_half* __restrict__ value,         // (S, D) fp16
    const u16* __restrict__ norm_key_w,         // (H, D)
    const u16* __restrict__ norm_query_w,       // (H, D)
    const u16* __restrict__ norm_conv_w,        // (H, D)
    float* __restrict__ gates,                  // (S, H) out
    rtc_half* __restrict__ normed,              // (S, H, D) fp16 out
    const int H,
    const int D,
    const float rms_eps,
    const float norm_bias,
    const float gate_scale
)
{
    __shared__ float s_sums[4][PLE_THREADS / 32];
    __shared__ float s_params[2];

    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int warp = tid / 32;
    const int num_warps = PLE_THREADS / 32;
    const int columns = D >> 2;
    const int row = blockIdx.x / H;
    const int h = blockIdx.x % H;
    const rtc_half4* k_row = (const rtc_half4*) (key + (u64) blockIdx.x * D);
    const float4* q_row = (const float4*) (streams + (u64) blockIdx.x * D);
    const rtc_half4* v_row = (const rtc_half4*) (value + (u64) row * D);
    rtc_half4* n_row = (rtc_half4*) (normed + (u64) blockIdx.x * D);
    const u16* wk_row = norm_key_w + (u64) h * D;
    const u16* wq_row = norm_query_w + (u64) h * D;
    const u16* wc_row = norm_conv_w + (u64) h * D;

    float a[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int col = tid; col < columns; col += PLE_THREADS)
    {
        float4 k, q, v, wk, wq;
        ple_read_half4<true>(k, k_row + col);
        q = *(const float4*) (q_row + col);
        ple_read_half4<false>(v, v_row + col);
        ple_read_weight4(wk, wk_row, col);
        ple_read_weight4(wq, wq_row, col);
        a[0] += k.x * k.x + k.y * k.y + k.z * k.z + k.w * k.w;
        a[1] += q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
        a[2] += (k.x * (wk.x + norm_bias)) * (q.x * (wq.x + norm_bias)) + (k.y * (wk.y + norm_bias)) * (q.y * (wq.y + norm_bias))
              + (k.z * (wk.z + norm_bias)) * (q.z * (wq.z + norm_bias)) + (k.w * (wk.w + norm_bias)) * (q.w * (wq.w + norm_bias));
        a[3] += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    RTC_UNROLL
    for (int i = 0; i < 4; ++i)
    {
        RTC_UNROLL
        for (int off = 16; off > 0; off >>= 1)
            a[i] += rtc_shfl_xor(a[i], off);
        if (lane == 0) s_sums[i][warp] = a[i];
    }
    __syncthreads();
    if (tid == 0)
    {
        RTC_UNROLL
        for (int i = 0; i < 4; ++i)
        {
            a[i] = 0.0f;
            RTC_UNROLL
            for (int w = 0; w < num_warps; ++w)
                a[i] += s_sums[i][w];
        }
        ple_gate(a, D, rms_eps, gate_scale, s_params);
        gates[blockIdx.x] = s_params[0];
    }
    __syncthreads();

    const float gate = s_params[0];
    const float rmf = s_params[1];
    for (int col = tid; col < columns; col += PLE_THREADS)
    {
        float4 v, wc;
        ple_read_half4<false>(v, v_row + col);
        ple_read_weight4(wc, wc_row, col);
        rtc_half4 n;
        n.x = rtc_f2_to_h2((gate * v.x * (wc.x + norm_bias)) * rmf, (gate * v.y * (wc.y + norm_bias)) * rmf);
        n.y = rtc_f2_to_h2((gate * v.z * (wc.z + norm_bias)) * rmf, (gate * v.w * (wc.w + norm_bias)) * rmf);
        *(rtc_half4*) (n_row + col) = n;
    }
}

#elif KERNEL_KIND == 3

extern "C" __global__ __launch_bounds__(PLE_THREADS)
void ple_prefill_conv_rtc
(
    float* __restrict__ streams,                // (S, H, D) fp32, updated in place
    const rtc_half* __restrict__ value,         // (S, D) fp16
    const float* __restrict__ gates,            // (S, H)
    const rtc_half* __restrict__ rows,          // (window + S, H, D) fp16, normed gated values behind those of the state
    const rtc_half* __restrict__ conv_w,        // (H * D, taps) fp16
    const float* __restrict__ keep,             // (S) or null
    const int S,
    const int H,
    const int D,
    const int taps,
    const int dilation
)
{
    const u64 e = ((u64) blockIdx.x * PLE_THREADS + threadIdx.x) * 4;
    const u64 hc = (u64) H * D;
    const u64 t = e / hc;
    if (t >= (u64) S) return;
    const u64 c = e - t * hc;
    const int h = (int) (c / D);

    float y[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int i = 0; i < taps; ++i)
    {
        float4 x;
        ple_read_half4<false>(x, (const rtc_half4*) (rows + e + (u64) i * dilation * hc));
        y[0] = fmaf(x.x, rtc_h_to_f(conv_w[(c + 0) * taps + i]), y[0]);
        y[1] = fmaf(x.y, rtc_h_to_f(conv_w[(c + 1) * taps + i]), y[1]);
        y[2] = fmaf(x.z, rtc_h_to_f(conv_w[(c + 2) * taps + i]), y[2]);
        y[3] = fmaf(x.w, rtc_h_to_f(conv_w[(c + 3) * taps + i]), y[3]);
    }
    const float gate = gates[t * H + h];
    const float k = keep ? keep[t] : 1.0f;
    float4 v, q;
    ple_read_half4<false>(v, (const rtc_half4*) (value + t * D + (c - (u64) h * D)));
    q = *(const float4*) (streams + e);
    q.x += (gate * v.x + y[0] * rtc_fdiv(1.0f, 1.0f + __expf(-y[0]))) * k;
    q.y += (gate * v.y + y[1] * rtc_fdiv(1.0f, 1.0f + __expf(-y[1]))) * k;
    q.z += (gate * v.z + y[2] * rtc_fdiv(1.0f, 1.0f + __expf(-y[2]))) * k;
    q.w += (gate * v.w + y[3] * rtc_fdiv(1.0f, 1.0f + __expf(-y[3]))) * k;
    *(float4*) (streams + e) = q;
}

// ---------------------------------------------------------------------------
// KERNEL_KIND == 4: ple_decode_fused_rtc for a step of up to PLE_STEP_MAX tokens at once, for the conv of the models that carry one (four taps, three tokens apart).
// A thread owns four neighboring columns of one stream and reads everything it needs of them up front. The sums of all tokens,
// reduced over the block, leave two scalars per token; from those follow the normed gated values of the new tokens, so the conv runs
// over a column's [state | new tokens] without a pass per token.
// The state starts at column state_at of its rows. With history, [state | new tokens] is written back right-aligned, for a rewind to
// pick the window of the accepted tokens; otherwise the last window goes to the leading columns
// ---------------------------------------------------------------------------
#elif KERNEL_KIND == 4

#define S K_S
#define PLE_TAPS 4
#define PLE_TAP_STEP 3
#define PLE_WINDOW ((PLE_TAPS - 1) * PLE_TAP_STEP)

extern "C" __global__ __launch_bounds__(1024)
void ple_decode_step_rtc
(
    float* __restrict__ streams,                // (S, H, D) fp32, updated in place
    const rtc_half* __restrict__ key,           // (S, H, D) fp16
    const rtc_half* __restrict__ value,         // (S, D) fp16
    const u16* __restrict__ norm_key_w,         // (H, D)
    const u16* __restrict__ norm_query_w,       // (H, D)
    const u16* __restrict__ norm_conv_w,        // (H, D)
    const rtc_half* __restrict__ conv_w,        // (H * D, PLE_TAPS) fp16
    rtc_half* __restrict__ conv_state,          // (H * D, state_stride) fp16, updated in place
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
    const int lane = tid % RTC_WARP_SIZE;
    const int warp = tid / RTC_WARP_SIZE;
    const int num_warps = blockDim.x / RTC_WARP_SIZE;
    const u64 col = (u64) blockIdx.x * D + tid * 4;
    const u64 token = (u64) H * D;

    rtc_half4 k[S], v[S];
    float4 q[S];
    RTC_UNROLL
    for (int t = 0; t < S; ++t)
    {
        k[t] = *(const rtc_half4*) (key + t * token + col);
        q[t] = *(const float4*) (streams + t * token + col);
        v[t] = *(const rtc_half4*) (value + (u64) t * D + tid * 4);
    }
    float4 wk, wq, wc;
    ple_read_weight4(wk, norm_key_w + col, 0);
    ple_read_weight4(wq, norm_query_w + col, 0);
    ple_read_weight4(wc, norm_conv_w + col, 0);
    float taps[4][PLE_TAPS];
    float x[4][PLE_WINDOW + S];
    RTC_UNROLL
    for (int j = 0; j < 4; ++j)
    {
        float4 w;
        ple_read_half4<false>(w, (const rtc_half4*) (conv_w + (col + j) * PLE_TAPS));
        taps[j][0] = w.x;
        taps[j][1] = w.y;
        taps[j][2] = w.z;
        taps[j][3] = w.w;
        const rtc_half* row = conv_state + (col + j) * state_stride + state_at;
        RTC_UNROLL
        for (int i = 0; i < PLE_WINDOW; ++i)
            x[j][i] = rtc_h_to_f(row[i]);
    }

    float sums[S][4];
    RTC_UNROLL
    for (int t = 0; t < S; ++t)
    {
        const float kv[4] = { ple_clamp_fp16(rtc_h2_lo_f(k[t].x)), ple_clamp_fp16(rtc_h2_hi_f(k[t].x)), ple_clamp_fp16(rtc_h2_lo_f(k[t].y)), ple_clamp_fp16(rtc_h2_hi_f(k[t].y)) };
        const float qv[4] = { q[t].x, q[t].y, q[t].z, q[t].w };
        const float vv[4] = { rtc_h2_lo_f(v[t].x), rtc_h2_hi_f(v[t].x), rtc_h2_lo_f(v[t].y), rtc_h2_hi_f(v[t].y) };
        const float ww[4] = { (wk.x + norm_bias) * (wq.x + norm_bias), (wk.y + norm_bias) * (wq.y + norm_bias),
                              (wk.z + norm_bias) * (wq.z + norm_bias), (wk.w + norm_bias) * (wq.w + norm_bias) };
        float k2 = 0.0f, q2 = 0.0f, dot = 0.0f, v2 = 0.0f;
        RTC_UNROLL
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
        RTC_UNROLL
        for (int i = 0; i < 4; ++i)
        {
            RTC_UNROLL
            for (int off = 16; off > 0; off >>= 1)
                sums[t][i] += rtc_shfl_xor(sums[t][i], off);
            if (lane == 0) s_sums[warp][t][i] = sums[t][i];
        }
    }
    __syncthreads();

    // A warp to a token
    if (warp < S)
    {
        float a[4];
        RTC_UNROLL
        for (int i = 0; i < 4; ++i)
        {
            a[i] = lane < num_warps ? s_sums[lane][warp][i] : 0.0f;
            RTC_UNROLL
            for (int off = 16; off > 0; off >>= 1)
                a[i] += rtc_shfl_xor(a[i], off);
        }
        if (lane == 0) ple_gate(a, D, rms_eps, gate_scale, s_token[warp]);
    }
    __syncthreads();

    const float cw[4] = { wc.x + norm_bias, wc.y + norm_bias, wc.z + norm_bias, wc.w + norm_bias };
    RTC_UNROLL
    for (int t = 0; t < S; ++t)
    {
        const float gate = s_token[t][0];
        const float rmf = s_token[t][1];
        const float g[4] = { gate * rtc_h2_lo_f(v[t].x), gate * rtc_h2_hi_f(v[t].x), gate * rtc_h2_lo_f(v[t].y), gate * rtc_h2_hi_f(v[t].y) };
        float d[4];
        RTC_UNROLL
        for (int j = 0; j < 4; ++j)
        {
            x[j][PLE_WINDOW + t] = rtc_h_to_f(rtc_f_to_h((g[j] * cw[j]) * rmf));
            float y = 0.0f;
            RTC_UNROLL
            for (int i = 0; i < PLE_TAPS; ++i)
                y = fmaf(x[j][t + i * PLE_TAP_STEP], taps[j][i], y);
            d[j] = (g[j] + y * rtc_fdiv(1.0f, 1.0f + __expf(-y))) * keep_scale;
        }
        q[t].x += d[0];
        q[t].y += d[1];
        q[t].z += d[2];
        q[t].w += d[3];
        *(float4*) (streams + t * token + col) = q[t];
    }

    // The passes that keep history may be a column short of room for the oldest one: no rewind reaches it
    const int first = history ? RTC_MAX(0, PLE_WINDOW + S - state_stride) : S;
    const int shift = history ? state_stride - (PLE_WINDOW + S) : -S;
    RTC_UNROLL
    for (int j = 0; j < 4; ++j)
    {
        rtc_half* row = conv_state + (col + j) * state_stride;
        RTC_UNROLL
        for (int i = 0; i < PLE_WINDOW + S; ++i)
            if (i >= first) row[i + shift] = rtc_f_to_h(x[j][i]);
    }
}

#endif

#endif
