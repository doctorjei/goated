// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

// Included by ple.cu, after ple_decode_fused_kernel, the kernel for one token that this one extends.

// ple_decode_fused_kernel for a step of up to PLE_STEP_MAX tokens at once, for the conv of the models that carry one (four taps, three tokens apart).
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
        if (lane == 0) ple_gate(a, D, rms_eps, gate_scale, s_token[warp]);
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

template <typename weight_t, int S, typename... Args>
void ple_decode_step_launch(const int s, cudaStream_t stream, float* streams, const half* key, const half* value, const weight_t* norm_key_w,
                            const weight_t* norm_query_w, const weight_t* norm_conv_w, const half* conv_w, half* conv_state, const int H, const int D, Args... args)
{
    if constexpr (S > 1)
        if (s < S) return ple_decode_step_launch<weight_t, S - 1>(s, stream, streams, key, value, norm_key_w, norm_query_w, norm_conv_w, conv_w, conv_state, H, D, args...);
    ple_decode_step_kernel<weight_t, S><<<(unsigned int) H, (unsigned int) (D / 4), 0, stream>>>
        (streams, key, value, norm_key_w, norm_query_w, norm_conv_w, conv_w, conv_state, H, D, args...);
}

bool ple_decode_step_ok(int64_t D, int64_t taps, int64_t dilation)
{
    // One thread to four columns, and at least as many warps as tokens
    return taps == PLE_TAPS && dilation == PLE_TAP_STEP && D % 128 == 0 && D >= 128 * PLE_STEP_MAX && D <= 4096;
}
