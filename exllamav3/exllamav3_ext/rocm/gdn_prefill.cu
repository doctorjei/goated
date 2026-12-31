// Copyright (c) 2026 Jei Blanchard and, for what comes from Gufo as described below, the gufo contributors. MIT License

#include "gdn_prefill.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cstring>
#include "../util.h"
#include "../util.cuh"
#include "../hc_lanes.cuh"

// Gated DeltaNet (modules/gated_delta_net.py) on RDNA3 in one launch: decays and betas, q and k norms, the recurrence and the
// gated output norm, one value head to a block. Ported from Gufo (license below),
// src/families/qwen/qwen4exp_engine/rocm/kernels_gdn.hip.cpp: GdnPrefillKernel and what it uses.
//
// Four lanes own the slices of 32 keys of a state row, eight row groups share a wave and each lane carries two rows, so eight
// waves cover the 128 rows of a head and the state never leaves the registers. The tokens are computed one after the other.
//
// In a prompt pass q, k, v and z go through LDS in windows of four tokens, loaded two windows ahead (the convolved rows are far
// larger than the caches). Every thread issues the same loads per window, so waiting for the registers of one window does not drain the
// loads of the later ones: waves 0-3 load a token's q and k, whose norms and q.k they reduce, waves 4-7 a token's v and z.
// The finished rows of a window wait in LDS for the output norm, which waves 0-3 run after even windows and 4-7 after odd ones.
//
// Unlike Gufo's, the kernel reads q, k and v in bf16 and z in half, takes the state of ExLlamaV3 (value head, key, value; half
// or float), whose value heads share the key heads in groups, and has no checkpoints within the pass.
//
// A decode step has few rows, and how many of them are kept is known only after it. So it leaves the state as it was before
// them, and the next step begins with those that were: their inputs and gates are still there. Writing the state takes as long
// as about ten tokens, so the tokens kept of several steps pile up before a step writes it after them. The products behind the
// gates are part of this kernel.

// MIT License
//
// Copyright (c) 2026 gufo contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

namespace
{

constexpr int DIM = 128;                        // keys and values of a head
constexpr int WAVES = 8;
constexpr int THREADS = 32 * WAVES;
constexpr int KEYS = 32;                        // keys of a lane
constexpr int ROWS = 2;                         // and its state rows
constexpr int SEGMENTS = DIM / KEYS;            // lanes to a row
constexpr int GROUPS = 32 / SEGMENTS;           // row groups of a wave
constexpr int ROWS_PER_WAVE = GROUPS * ROWS;
constexpr int WINDOW = 4;                       // tokens to an LDS slot
constexpr int AHEAD = 2;                        // windows of loads in flight
constexpr int GATE_ROWS = 32;                   // tokens whose gates one wave computes together
constexpr int STEP_ROWS = GDN_STEP_ROWS;
constexpr int STEP_TOKENS = GDN_STEP_KEPT + GDN_STEP_ROWS;
constexpr int STEP_CHUNKS = 10;                 // times 256: the widest input of a decode step
static_assert(ROWS_PER_WAVE * WAVES == DIM, "the waves cover the rows of a head");
static_assert(2 * WINDOW == WAVES, "one wave per token for q and k, one for v and z");
static_assert(STEP_ROWS == WAVES && GDN_STEP_KEPT == 2 * WAVES, "one wave per row of a decode step, and per two tokens kept");

struct Args
{
    const uint16_t* qkv;        // (T, (2 * KH + VH) * DIM) bf16, convolved
    const float* a;             // (T, VH)
    const float* b;             // (T, VH)
    const half* z;              // (T, VH * DIM)
    const float* consts;        // dt_bias (VH), a_log (VH), weight of the output norm (DIM)
    const void* state_in;       // (VH, DIM, DIM): value head, key, value
    void* state_out;
    half* out;                  // (T, VH * DIM)
    int tokens;
    int k_heads;
    int v_heads;
    float beta_scale;
    float norm_eps;
    bool gate_silu;             // z gates through SiLU instead of sigmoid
};

typedef uint32_t uint2_v __attribute__((ext_vector_type(2)));
typedef uint32_t uint4_v __attribute__((ext_vector_type(4)));
typedef _Float16 half2_v __attribute__((ext_vector_type(2)));
typedef float float4_v __attribute__((ext_vector_type(4)));

__device__ __forceinline__ half2_v as_half2(uint32_t v) { return __builtin_bit_cast(half2_v, v); }

// Neighboring values of a state, which is not needed again before the next step
template <typename T> using Global = __attribute__((address_space(1))) T;
__device__ __forceinline__ void load(const half* p, float& a, float& b)
{
    const half2_v v = as_half2(__builtin_nontemporal_load((const Global<uint32_t>*) p));
    a = v.x;
    b = v.y;
}
__device__ __forceinline__ void load(const float* p, float& a, float& b)
{
    const uint2_v v = __builtin_nontemporal_load((const Global<uint2_v>*) p);
    a = __uint_as_float(v.x);
    b = __uint_as_float(v.y);
}
__device__ __forceinline__ void store(half* p, float a, float b)
{
    __builtin_nontemporal_store(__builtin_bit_cast(uint32_t, half2_v{(_Float16) a, (_Float16) b}), (Global<uint32_t>*) p);
}
__device__ __forceinline__ void store(float* p, float a, float b)
{
    __builtin_nontemporal_store(uint2_v{__float_as_uint(a), __float_as_uint(b)}, (Global<uint2_v>*) p);
}

__device__ __forceinline__ float sigmoid(float x) { return __builtin_amdgcn_rcpf(1.0f + __expf(-x)); }
__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1pf(__expf(x)); }

// Every lane receives the sum over the wave
__device__ __forceinline__ float wave_sum(float v)
{
    v += hc_xor<16>(v);
    v += hc_xor<8>(v);
    v += hc_xor<4>(v);
    v += hc_xor<2>(v);
    v += hc_xor<1>(v);
    return v;
}

__device__ __forceinline__ float4_v bf16x4(uint2_v v)
{
    return float4_v{__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u),
                    __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u)};
}

__device__ __forceinline__ float dot4(const float4_v& x, const float4_v& y)
{
    return __fmaf_rn(x.w, y.w, __fmaf_rn(x.z, y.z, __fmaf_rn(x.y, y.y, x.x * y.x)));
}

// Half of a lane's 32 keys: of a state row, of q or of k
using Keys = __attribute__((__vector_size__(64))) float;

// The compiler pairs only a third of the recurrence's FMAs: a dual issue needs its operands in different register banks
// (number mod 4), which register allocation ignores. These blocks fix the registers instead, with the four operands of a pair in
// four banks (two in one bank cost 4%). They are volatile so that the loads of the next token's registers stay behind their last
// use. Key j of the lane's 32 is v[.Ls0+j] and v[.Ls1+j] in the two rows of s, v[.Lk+j] in k and v[.Lq+j] in q; u and p, then
// the updates, take v60-v63.
#define GDN_REGISTERS \
    ".set .Ls0, 100\n" \
    ".set .Ls1, 133\n" \
    ".set .Lk, 66\n" \
    ".set .Lq, 167\n"

// Per key and row: s *= decay, then u += s * k and p += s * q, one fused chain per sum in key order from a plain product. The
// decays run one key ahead of the sums.
#define GDN_DOT(FIRST) \
    GDN_REGISTERS \
    ".set .Lj, " FIRST "\n" \
    "v_dual_mul_f32 v[.Ls0+.Lj], %[d], v[.Ls0+.Lj] :: v_dual_mul_f32 v[.Ls1+.Lj], %[d], v[.Ls1+.Lj]\n" \
    ".rept 16\n" \
    ".if (.Lj & 15) != 15\n" \
    "v_dual_mul_f32 v[.Ls0+1+.Lj], %[d], v[.Ls0+1+.Lj] :: v_dual_mul_f32 v[.Ls1+1+.Lj], %[d], v[.Ls1+1+.Lj]\n" \
    ".endif\n" \
    ".if .Lj == 0\n" \
    "v_dual_mul_f32 v60, v[.Ls0+.Lj], v[.Lk+.Lj] :: v_dual_mul_f32 v61, v[.Ls1+.Lj], v[.Lq+.Lj]\n" \
    "v_dual_mul_f32 v62, v[.Ls1+.Lj], v[.Lk+.Lj] :: v_dual_mul_f32 v63, v[.Ls0+.Lj], v[.Lq+.Lj]\n" \
    ".else\n" \
    "v_dual_fmac_f32 v60, v[.Ls0+.Lj], v[.Lk+.Lj] :: v_dual_fmac_f32 v61, v[.Ls1+.Lj], v[.Lq+.Lj]\n" \
    "v_dual_fmac_f32 v62, v[.Ls1+.Lj], v[.Lk+.Lj] :: v_dual_fmac_f32 v63, v[.Ls0+.Lj], v[.Lq+.Lj]\n" \
    ".endif\n" \
    ".set .Lj, .Lj+1\n" \
    ".endr\n"

// s[r] += update[r] * k. The second row runs two keys apart from the first so that their registers differ in bank and parity.
#define GDN_UPDATE(FIRST) \
    GDN_REGISTERS \
    ".set .Lj, " FIRST "\n" \
    ".rept 16\n" \
    "v_dual_fmac_f32 v[.Ls0+.Lj], v60, v[.Lk+.Lj] :: v_dual_fmac_f32 v[.Ls1+(.Lj^2)], v61, v[.Lk+(.Lj^2)]\n" \
    ".set .Lj, .Lj+1\n" \
    ".endr\n"

// Keys 0-15 (PART 0) start u and p, keys 16-31 continue them
template <int PART>
__device__ __forceinline__ void decay_and_dot(Keys (&s)[ROWS][2], const Keys& k, const Keys& q, float decay,
                                              float (&u)[ROWS], float (&p)[ROWS])
{
#if defined(__GFX11__)
    if constexpr (PART == 0)
        asm volatile(GDN_DOT("0")
            : "+{v[100:115]}"(s[0][0]), "+{v[133:148]}"(s[1][0]),
              "=&{v60}"(u[0]), "=&{v61}"(p[1]), "=&{v62}"(u[1]), "=&{v63}"(p[0])
            : "{v[66:81]}"(k), "{v[167:182]}"(q), [d] "s"(decay));
    else
        asm volatile(GDN_DOT("16")
            : "+{v[116:131]}"(s[0][1]), "+{v[149:164]}"(s[1][1]),
              "+{v60}"(u[0]), "+{v61}"(p[1]), "+{v62}"(u[1]), "+{v63}"(p[0])
            : "{v[82:97]}"(k), "{v[183:198]}"(q), [d] "s"(decay));
#endif
}

template <int PART>
__device__ __forceinline__ void update_state(Keys (&s)[ROWS][2], const Keys& k, const float (&update)[ROWS])
{
#if defined(__GFX11__)
    if constexpr (PART == 0)
        asm volatile(GDN_UPDATE("0")
            : "+{v[100:115]}"(s[0][0]), "+{v[133:148]}"(s[1][0])
            : "{v[66:81]}"(k), "{v60}"(update[0]), "{v61}"(update[1]));
    else
        asm volatile(GDN_UPDATE("16")
            : "+{v[116:131]}"(s[0][1]), "+{v[149:164]}"(s[1][1])
            : "{v[82:97]}"(k), "{v60}"(update[0]), "{v61}"(update[1]));
#endif
}
#undef GDN_DOT
#undef GDN_UPDATE
#undef GDN_REGISTERS

// Sum over the four lanes of a row
__device__ __forceinline__ float row_sum(float v)
{
    v += hc_xor<1>(v);
    v += hc_xor<2>(v);
    return v;
}

// Orders LDS alone: __syncthreads would also drain the loads in flight for later windows
__device__ __forceinline__ void lds_barrier()
{
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
}

// What the step of a token needs besides its q and k
struct Token
{
    float inv_k;                // 1 / |k|
    float q_scale;              // 1 / (|q| sqrt(DIM))
    float kq;                   // k . q
    float decay;
    float beta;
    float v[ROWS];              // its values at the lane's rows
};

// q and k are kept in LDS as [i][segment], so that the four lanes of a row read adjacent values
__device__ __forceinline__ int keys_slot(int lane) { return (lane % (KEYS / 4)) * SEGMENTS + lane / (KEYS / 4); }

__device__ __forceinline__ void read_keys(const float4_v* row, int part, int segment, Keys& keys)
{
    const float4_v* src = row + part * 4 * SEGMENTS + segment;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        const float4_v x = src[i * SEGMENTS];
        keys[4 * i] = x.x;
        keys[4 * i + 1] = x.y;
        keys[4 * i + 2] = x.z;
        keys[4 * i + 3] = x.w;
    }
}

// q and k of a token, four values to a lane, to LDS, and to the first lane 1 / |k|, 1 / (|q| sqrt(DIM)) and k . q
__device__ __forceinline__ void write_keys(uint2_v q2, uint2_v k2, int lane, float4_v* q, float4_v* k, float* norm)
{
    const float4_v q4 = bf16x4(q2), k4 = bf16x4(k2);
    q[keys_slot(lane)] = q4;
    k[keys_slot(lane)] = k4;
    const float qq = wave_sum(dot4(q4, q4));
    const float kk = wave_sum(dot4(k4, k4));
    const float kq = wave_sum(dot4(k4, q4));
    if (lane == 0)
    {
        norm[0] = __builtin_amdgcn_rsqf(kk + 1e-6f);
        norm[1] = __builtin_amdgcn_rsqf((qq + 1e-6f) * (float) DIM);
        norm[2] = kq;
    }
}

// The step of a token: the lane's part of the state after it, and of its output o, which the four lanes of a row all hold. The
// operands of the next token load while this one still computes, each block of registers as soon as its last use has passed:
// fetch_keys(which, part, keys) one half of q (which 0) or k, fetch_token(token) the rest
template <typename FetchKeys, typename FetchToken>
__device__ __forceinline__ void advance(Keys (&s)[ROWS][2], Keys (&qv)[2], Keys (&kv)[2], Token& token, float (&o)[ROWS],
                                        const FetchKeys& fetch_keys, const FetchToken& fetch_token)
{
    float u[ROWS], p[ROWS], update[ROWS];
    const float decay = __uint_as_float(__builtin_amdgcn_readfirstlane(__float_as_uint(token.decay)));
    decay_and_dot<0>(s, kv[0], qv[0], decay, u, p);
    fetch_keys(0, 0, qv[0]);
    decay_and_dot<1>(s, kv[1], qv[1], decay, u, p);
    fetch_keys(0, 1, qv[1]);
    #pragma unroll
    for (int r = 0; r < ROWS; ++r)
    {
        u[r] = row_sum(u[r]);
        p[r] = row_sum(p[r]);
        update[r] = __fmaf_rn(-u[r], token.inv_k, token.v[r]) * token.beta * token.inv_k;
        o[r] = __fmaf_rn(token.kq, update[r], p[r]) * token.q_scale;
    }
    fetch_token(token);
    update_state<0>(s, kv[0], update);
    fetch_keys(1, 0, kv[0]);
    update_state<1>(s, kv[1], update);
    fetch_keys(1, 1, kv[1]);
}

// Norm and gate of a finished row of values, four to a lane; z in half
__device__ __forceinline__ uint2_v finish(const float4_v& x, const uint2_v& z, const float4_v& weight, float eps, bool gate_silu)
{
    const float scale = __builtin_amdgcn_rsqf(__fmaf_rn(wave_sum(dot4(x, x)), 1.0f / (float) DIM, eps));
    uint2_v y;
    #pragma unroll
    for (int i = 0; i < 2; ++i)
    {
        const half2_v zs = as_half2(z[i]);
        half2_v v;
        #pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            const float at = (float) zs[j];
            float gate = sigmoid(at);
            if (gate_silu) gate *= at;
            v[j] = (_Float16) (x[2 * i + j] * scale * weight[2 * i + j] * gate);
        }
        y[i] = __builtin_bit_cast(uint32_t, v);
    }
    return y;
}

// A value head's state in the registers of its lanes
template <typename TS>
__device__ __forceinline__ void load_state(const void* state, int h, int segment, int row, Keys (&s)[ROWS][2])
{
    #pragma unroll
    for (int i = 0; i < KEYS; ++i)
    {
        float a, b;
        load((const TS*) state + ((size_t) h * DIM + segment * KEYS + i) * DIM + row, a, b);
        s[0][i / 16][i % 16] = a;
        s[1][i / 16][i % 16] = b;
    }
}

template <typename TS>
__device__ __forceinline__ void store_state(void* state, int h, int segment, int row, const Keys (&s)[ROWS][2])
{
    #pragma unroll
    for (int i = 0; i < KEYS; ++i)
        store((TS*) state + ((size_t) h * DIM + segment * KEYS + i) * DIM + row, s[0][i / 16][i % 16], s[1][i / 16][i % 16]);
}

template <typename TS>
__global__ __launch_bounds__(THREADS) void gdn_prefill_kernel(Args g)
{
    const int h = blockIdx.x;
    const int lane = threadIdx.x % 32;
    const int wave = threadIdx.x / 32;
    const int segment = lane % SEGMENTS;
    const int row = wave * ROWS_PER_WAVE + lane / SEGMENTS * ROWS;      // the lane's first, the other follows
    const int kh = h / (g.v_heads / g.k_heads);
    const size_t channels = (size_t) (2 * g.k_heads + g.v_heads) * DIM;
    const size_t z_stride = (size_t) g.v_heads * DIM;
    const int last = g.tokens - 1;
    const int windows = (g.tokens + WINDOW - 1) / WINDOW;

    __shared__ float4_v s_qk[2][2][WINDOW][DIM / 4];
    __shared__ float4_v s_v[2][WINDOW][DIM / 4];
    __shared__ float s_norm[2][WINDOW][3];
    __shared__ float2 s_gate[2 * GATE_ROWS];
    __shared__ float4_v s_out[4][WINDOW][DIM / 4];
    __shared__ uint2_v s_z[4][WINDOW][DIM / 4];

    Keys s[ROWS][2];
    load_state<TS>(g.state_in, h, segment, row, s);

    // Loads of a window: q and k of a token, or v and z, four values to a lane
    struct Loads { uint2_v x0, x1; };
    const bool qk_wave = wave < WINDOW;
    const int token = wave % WINDOW;
    const uint16_t* src0 = g.qkv + (qk_wave ? kh : 2 * g.k_heads + h) * DIM + lane * 4;
    const uint16_t* src1 = qk_wave ? src0 + g.k_heads * DIM : (const uint16_t*) g.z + h * DIM + lane * 4;
    const size_t stride1 = qk_wave ? channels : z_stride;

    // Past the last token the rows are clamped to it and never used
    const auto load_window = [&] (int w, Loads& l)
    {
        const size_t t = MIN(w * WINDOW + token, last);
        l.x0 = *(const uint2_v*) (src0 + t * channels);
        l.x1 = *(const uint2_v*) (src1 + t * stride1);
    };
    const auto commit_window = [&] (const Loads& l, int w)
    {
        const int slot = w & 1;
        if (qk_wave) write_keys(l.x0, l.x1, lane, s_qk[slot][0][token], s_qk[slot][1][token], s_norm[slot][token]);
        else
        {
            s_v[slot][token][lane] = bf16x4(l.x0);
            s_z[w & 3][token][lane] = l.x1;
        }
    };

    // Decays and betas of 32 tokens at once in the last wave, one to a lane: a softplus is a long dependent chain however few of
    // the lanes need it, and every wave would wait for it at each window's barrier
    const bool gate_wave = wave == WAVES - 1;
    const float dt_bias = g.consts[h];
    const float a_scale = -__expf(g.consts[g.v_heads + h]);
    float2 gate_row = make_float2(0.0f, 0.0f);
    const auto load_gates = [&] (int block)
    {
        const size_t i = (size_t) MIN(block * GATE_ROWS + lane, last) * g.v_heads + h;
        gate_row = make_float2(g.a[i], g.b[i]);
    };
    const auto commit_gates = [&] (int block)
    {
        float2 v = gate_row;
        asm volatile("" : "+v"(v.x), "+v"(v.y));        // or every wave computes the gates
        s_gate[(block & 1) * GATE_ROWS + lane] =
            make_float2(__expf(a_scale * softplus(v.x + dt_bias)), sigmoid(v.y) * g.beta_scale);
    };

    const float4_v weight = ((const float4_v*) (g.consts + 2 * g.v_heads))[lane];
    const auto finish_row = [&] (int w)
    {
        const int t = w * WINDOW + token;
        if (t > last) return;
        ((uint2_v*) (g.out + (size_t) t * z_stride + h * DIM))[lane] =
            finish(s_out[w & 3][token][lane], s_z[w & 3][token][lane], weight, g.norm_eps, g.gate_silu);
    };

    Loads l0, l1;
    load_window(0, l0);
    load_window(1, l1);
    commit_window(l0, 0);
    if (gate_wave)
    {
        load_gates(0);
        commit_gates(0);
        load_gates(1);
    }
    lds_barrier();

    Keys kv[2], qv[2];
    Token now;
    const auto keys_of = [&] (int t)
    {
        return [&, t] (int which, int part, Keys& keys) { read_keys(s_qk[(t / WINDOW) & 1][which][t % WINDOW], part, segment, keys); };
    };
    const auto token_of = [&] (int t)
    {
        return [&, t] (Token& c)
        {
            const int slot = (t / WINDOW) & 1;
            const float* norm = s_norm[slot][t % WINDOW];
            c.inv_k = norm[0];
            c.q_scale = norm[1];
            c.kq = norm[2];
            const float2 gates = s_gate[t % (2 * GATE_ROWS)];
            c.decay = gates.x;
            c.beta = gates.y;
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) c.v[r] = ((const float*) s_v[slot][t % WINDOW])[row + r];
        };
    };
    const auto step = [&] (int t)
    {
        if (t > last) return;
        float o[ROWS];
        advance(s, qv, kv, now, o, keys_of(t + 1), token_of(t + 1));
        // The four lanes of a row store it together
        #pragma unroll
        for (int r = 0; r < ROWS; ++r) ((float*) s_out[(t / WINDOW) & 3][t % WINDOW])[row + r] = o[r];
    };

    // `cur` held window w, committed already, and takes window w + 2; `next` holds window w + 1, committed before the last token of
    // this window, which fetches its first one. The slot it takes was last read by the previous window's last fetch, before that
    // window's barrier. The rows of a window are complete at the next window's barrier; the output norm then reads them and
    // their z, two of the four slots ahead of the writers.
    const auto window = [&] (int w, Loads& cur, const Loads& next)
    {
        if (w >= windows) return;
        load_window(w + AHEAD, cur);
        #pragma nounroll
        for (int i = 0; i < WINDOW; ++i)
        {
            if (i == WINDOW - 1)
            {
                if (w + 1 < windows)
                {
                    commit_window(next, w + 1);
                    if (gate_wave && (w + 1) % (GATE_ROWS / WINDOW) == 0)
                    {
                        commit_gates((w + 1) / (GATE_ROWS / WINDOW));
                        load_gates((w + 1) / (GATE_ROWS / WINDOW) + 1);
                    }
                }
                lds_barrier();
                if (w > 0 && wave / WINDOW == ((w - 1) & 1)) finish_row(w - 1);
            }
            step(w * WINDOW + i);
        }
    };
    token_of(0)(now);
    #pragma unroll
    for (int part = 0; part < 2; ++part)
    {
        keys_of(0)(0, part, qv[part]);
        keys_of(0)(1, part, kv[part]);
    }
    #pragma nounroll
    for (int w = 0; w < windows; w += AHEAD)
    {
        window(w, l0, l1);
        window(w + 1, l1, l0);
    }
    lds_barrier();
    if (wave / WINDOW == ((windows - 1) & 1)) finish_row(windows - 1);
    store_state<TS>(g.state_out, h, segment, row, s);
}

template <typename TS>
__global__ __launch_bounds__(THREADS) void gdn_step_kernel(GdnStep g)
{
    const int h = blockIdx.x;
    const int lane = threadIdx.x % 32;
    const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x) / 32;
    const int segment = lane % SEGMENTS;
    const int row = wave * ROWS_PER_WAVE + lane / SEGMENTS * ROWS;
    const int kh = h / (g.v_heads / g.k_heads);
    const int tokens = g.kept + g.rows;

    __shared__ float4_v s_qk[STEP_TOKENS][2][DIM / 4];
    __shared__ float4_v s_v[STEP_TOKENS][DIM / 4];
    __shared__ float s_token[STEP_TOKENS][5];
    __shared__ float4_v s_out[STEP_ROWS][DIM / 4];

    // A wave prepares two of the tokens kept and one of the new rows, which it finishes as well. Everything is on its way before
    // any of it is used, the state last: what waits for a load waits for those before it, too
    const bool fresh = wave < g.rows;
    struct Inputs { uint2_v q, k, v; float log_decay; uint32_t beta; };
    const auto load_inputs = [&] (const uint16_t* qkv, int t, Inputs& i)
    {
        const uint16_t* p = qkv + ((size_t) t * (2 * g.k_heads + g.v_heads)) * DIM + lane * 4;
        i.q = *(const uint2_v*) (p + kh * DIM);
        i.k = *(const uint2_v*) (p + (g.k_heads + kh) * DIM);
        i.v = *(const uint2_v*) (p + (2 * g.k_heads + h) * DIM);
    };
    const int chunks = g.hidden / 256;
    uint4_v x[STEP_CHUNKS], to_a[STEP_CHUNKS], to_b[STEP_CHUNKS];
    Inputs kept[2], row_in;
    uint2_v z;
    float4_v weight;
    float bias_a = 0.0f, bias_b = 0.0f;
    if (fresh)
    {
        #pragma unroll
        for (int i = 0; i < STEP_CHUNKS; ++i)
            if (i < chunks)
            {
                const size_t at = i * 256 + lane * 8;
                x[i] = *(const uint4_v*) (g.x + (size_t) wave * g.hidden + at);
                to_b[i] = *(const uint4_v*) (g.ba + (size_t) h * g.hidden + at);
                to_a[i] = *(const uint4_v*) (g.ba + (size_t) (g.v_heads + h) * g.hidden + at);
            }
        if (g.ba_bias)
        {
            bias_b = __half2float(g.ba_bias[h]);
            bias_a = __half2float(g.ba_bias[g.v_heads + h]);
        }
        load_inputs(g.qkv, wave, row_in);
        z = ((const uint2_v*) (g.z + (size_t) (wave * g.v_heads + h) * DIM))[lane];
        weight = ((const float4_v*) (g.consts + 2 * g.v_heads))[lane];
    }
    #pragma unroll
    for (int i = 0; i < 2; ++i)
    {
        const int t = i * WAVES + wave;
        if (t < g.kept)
        {
            load_inputs(g.kept_qkv, t, kept[i]);
            kept[i].log_decay = g.kept_g[t * g.v_heads + h];
            kept[i].beta = g.kept_beta[t * g.v_heads + h];
        }
    }
    const float dt_bias = g.consts[h], a_log = g.consts[g.v_heads + h];
    Keys s[ROWS][2];
    load_state<TS>(g.state_in, h, segment, row, s);

    const auto commit = [&] (int t, Inputs& i)
    {
        asm volatile("" : "+v"(i.log_decay), "+v"(i.beta));     // or their first use moves up to where the state is loaded, and waits
        write_keys(i.q, i.k, lane, s_qk[t][0], s_qk[t][1], s_token[t]);
        s_v[t][lane] = bf16x4(i.v);
        if (lane == 0)
        {
            s_token[t][3] = __expf(i.log_decay);
            s_token[t][4] = __uint_as_float(i.beta << 16);
        }
    };
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        if (i * WAVES + wave < g.kept) commit(i * WAVES + wave, kept[i]);
    if (fresh)
    {
        float a = 0.0f, b = 0.0f;
        #pragma unroll
        for (int i = 0; i < STEP_CHUNKS; ++i)
            if (i < chunks)
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    b = __builtin_amdgcn_fdot2(as_half2(to_b[i][j]), as_half2(x[i][j]), b, false);
                    a = __builtin_amdgcn_fdot2(as_half2(to_a[i][j]), as_half2(x[i][j]), a, false);
                }
        row_in.log_decay = -softplus(wave_sum(a) + bias_a + dt_bias) * __expf(a_log);
        row_in.beta = __builtin_bit_cast(uint16_t, __float2bfloat16_rn(sigmoid(wave_sum(b) + bias_b) * g.beta_scale));
        if (lane == 0)
        {
            g.g[wave * g.v_heads + h] = row_in.log_decay;
            g.beta[wave * g.v_heads + h] = (uint16_t) row_in.beta;
        }
        commit(g.kept + wave, row_in);
    }
    lds_barrier();

    Keys kv[2], qv[2];
    Token now;
    const auto keys_of = [&] (int t)
    {
        return [&, t] (int which, int part, Keys& keys) { read_keys(s_qk[t][which], part, segment, keys); };
    };
    const auto token_of = [&] (int t)
    {
        return [&, t] (Token& c)
        {
            const float* v = s_token[t];
            c.inv_k = v[0];
            c.q_scale = v[1];
            c.kq = v[2];
            c.decay = v[3];
            c.beta = v[4];
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) c.v[r] = ((const float*) s_v[t])[row + r];
        };
    };
    token_of(0)(now);
    #pragma unroll
    for (int part = 0; part < 2; ++part)
    {
        keys_of(0)(0, part, qv[part]);
        keys_of(0)(1, part, kv[part]);
    }
    #pragma nounroll
    for (int t = 0; t < tokens; ++t)
    {
        float o[ROWS];
        const int next = MIN(t + 1, tokens - 1);
        advance(s, qv, kv, now, o, keys_of(next), token_of(next));
        if (t >= g.kept)
            #pragma unroll
            for (int r = 0; r < ROWS; ++r) ((float*) s_out[t - g.kept])[row + r] = o[r];
        if (t + 1 == g.kept && g.state_out) store_state<TS>(g.state_out, h, segment, row, s);
    }
    lds_barrier();
    if (fresh)
        ((uint2_v*) (g.out + (size_t) (wave * g.v_heads + h) * DIM))[lane] = finish(s_out[wave][lane], z, weight, g.norm_eps, g.gate_silu);
}

}

bool gdn_prefill_supported(int device, int64_t k_head_dim, int64_t v_head_dim)
{
    return k_head_dim == DIM && v_head_dim == DIM && !strncmp(at::cuda::getDeviceProperties(device)->gcnArchName, "gfx11", 5);
}

void gdn_prefill
(
    const at::Tensor& qkv,          // (T, (2 * KH + VH) * 128) bf16: convolved q, k and v
    const at::Tensor& a,            // (T, VH) float
    const at::Tensor& b,            // (T, VH) float
    const at::Tensor& z,            // (T, VH * 128) half: output gate
    const at::Tensor& consts,       // (2 * VH + 128) float: dt_bias, a_log, weight of the output norm
    const at::Tensor& state_in,     // (VH, 128, 128) half or float: value head, key, value
    at::Tensor state_out,           // the same, may be state_in
    at::Tensor out,                 // (T, VH * 128) half out
    int64_t num_k_heads,
    double beta_scale,
    double norm_eps,
    int64_t gate_act                // 0: SiLU, 1: sigmoid
)
{
    const int64_t T = qkv.size(0), VH = a.size(-1), KH = num_k_heads;
    const auto dense = [] (const at::Tensor& t, int64_t n) { return t.numel() == n && t.is_contiguous(); };
    TORCH_CHECK_DTYPE(qkv, kBFloat16);
    TORCH_CHECK_DTYPE(a, kFloat);
    TORCH_CHECK_DTYPE(b, kFloat);
    TORCH_CHECK_DTYPE(z, kHalf);
    TORCH_CHECK_DTYPE(consts, kFloat);
    TORCH_CHECK_DTYPE(out, kHalf);
    TORCH_CHECK(state_in.dtype() == state_out.dtype() && (state_in.dtype() == at::kHalf || state_in.dtype() == at::kFloat),
                "gdn_prefill: the states must both be half or both float");
    TORCH_CHECK(gdn_prefill_supported(qkv.device().index(), DIM, DIM), "gdn_prefill: unsupported device");
    TORCH_CHECK(KH > 0 && VH % KH == 0 && dense(qkv, T * (2 * KH + VH) * DIM) && dense(a, T * VH) && dense(b, T * VH) &&
                dense(z, T * VH * DIM) && dense(consts, 2 * VH + DIM) && dense(state_in, VH * DIM * DIM) &&
                dense(state_out, VH * DIM * DIM) && dense(out, T * VH * DIM), "gdn_prefill: bad operands");
    if (!T) return;

    const at::cuda::OptionalCUDAGuard device_guard(qkv.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    Args g = {};
    g.qkv = (const uint16_t*) qkv.data_ptr();
    g.a = (const float*) a.data_ptr();
    g.b = (const float*) b.data_ptr();
    g.z = (const half*) z.data_ptr();
    g.consts = (const float*) consts.data_ptr();
    g.state_in = state_in.data_ptr();
    g.state_out = state_out.data_ptr();
    g.out = (half*) out.data_ptr();
    g.tokens = (int) T;
    g.k_heads = (int) KH;
    g.v_heads = (int) VH;
    g.beta_scale = (float) beta_scale;
    g.norm_eps = (float) norm_eps;
    g.gate_silu = gate_act == 0;
    if (state_in.dtype() == at::kHalf)
    {
        gdn_prefill_kernel<half><<<(int) VH, THREADS, 0, stream>>>(g);
    }
    else
    {
        gdn_prefill_kernel<float><<<(int) VH, THREADS, 0, stream>>>(g);
    }
    cuda_check(cudaPeekAtLastError());
}

bool gdn_step_supported(int64_t hidden, int64_t k_heads, int64_t v_heads)
{
    return hidden > 0 && hidden % 256 == 0 && hidden <= 256 * STEP_CHUNKS && k_heads > 0 && v_heads % k_heads == 0;
}

void gdn_step(const GdnStep& s, bool state_half, cudaStream_t stream)
{
    TORCH_CHECK(s.rows > 0 && s.rows <= GDN_STEP_ROWS && s.kept >= 0 && s.kept <= GDN_STEP_KEPT &&
                gdn_step_supported(s.hidden, s.k_heads, s.v_heads), "gdn_step: unsupported shape");
    if (state_half)
    {
        gdn_step_kernel<half><<<s.v_heads, THREADS, 0, stream>>>(s);
    }
    else
    {
        gdn_step_kernel<float><<<s.v_heads, THREADS, 0, stream>>>(s);
    }
    cuda_check(cudaPeekAtLastError());
}
