// Copyright (c) 2026 Jei Blanchard and, for what comes from Gufo as described below, the gufo contributors. MIT License

#include "gr_mix_q8.cuh"
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cstring>
#include <mutex>
#include "../util.h"
#include "../util.cuh"
#include "../hc_lanes.cuh"
#include "phases_rdna.cuh"
#include "weights_ahead.cuh"

// Decode mix of GatedResidual (modules/hyperconnections.py) in one launch, on the integer dot products of RDNA3, from the
// Q8_0 blocks of GGUF files. Ported from Gufo (license below), src/families/qwen/qwen4exp_kernels/hc_mix_fused.hip.hpp:
// HcMixQ8FusedKernel and what it uses.
//
// The phases of the mix (deferred residual update and norm, down projection, SiLU and up projection with the gates) are
// lists of items that the running blocks take from a counter; a phase starts once the items of the one before it are counted
// done. Only a running block ever holds an item, so the launch neither needs all its blocks to be resident nor can it
// deadlock, and the last block to leave zeroes the counters for the next launch. Weights are loaded as soon as an item is
// taken, before the results of the phase before are there.
//
// Unlike Gufo's, the kernel takes half or float sublayer outputs, writes the collapsed state in half and the residual
// update's gates (2 * sigmoid) instead of partial sums, and has no expert or steering phases.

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

constexpr unsigned THREADS = 256;
constexpr unsigned WAVES = THREADS / 32;
constexpr unsigned H = 4;                       // streams
constexpr int MAX_R = 8;
constexpr unsigned MAX_D = 2560;
constexpr unsigned MAX_LR = 320;

struct Q8Weights { __half d; int8_t q[32]; };   // block_q8_0
struct Q8Values { float d; int8_t q[32]; };
static_assert(sizeof(Q8Weights) == 34 && sizeof(Q8Values) == 36);

struct Args
{
    const Q8Weights* down;          // (LR, H * D)
    const Q8Weights* up;            // (H * D, LR)
    const float* norm_w;            // (H, D), includes the + 1
    const float* inject_w;          // (H, H * D) or null
    float* streams;                 // (R, H, D)
    const void* y_prev;             // (R, D) or null: output of the sublayer before, not added yet
    const float* post_prev;         // (R, H): its gates
    bool y_half;
    float* xn;                      // (R, H, D) normalized streams
    Q8Values* xq;                   // the same in int8
    half* mixed;                    // (R, D)
    float* post;                    // (R, H)
    float eps;
    const void* next;               // weights the next kernel reads first
    size_t next_bytes;
    WeightsMark mark;
};

struct State
{
    unsigned taken[4];              // items taken: norm rows, down tiles, units of the up projection, chunks of next
    unsigned done[3];               // norm rows, down tiles and units finished
    unsigned loading;               // down tiles whose weight loads are issued
    unsigned exited;                // blocks finished
    float down[MAX_R * MAX_LR];
    float dots[MAX_R * H * (MAX_D / 32)];       // inject sums of the waves
};

__device__ __forceinline__ float sigmoid(float x) { return __builtin_amdgcn_rcpf(1.0f + __expf(-x)); }

__device__ __forceinline__ int dot8(const int (&w)[2], const int (&x)[2])
{
#if defined(__GFX11__) || defined(__GFX12__)
    const int d = __builtin_amdgcn_sudot4(true, w[0], true, x[0], 0, false);
    return __builtin_amdgcn_sudot4(true, w[1], true, x[1], d, false);
#else
    return 0;                       // not launched (gr_mix_q8_supported)
#endif
}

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

// int8 codes of 32 consecutive values, one to a lane
__device__ __forceinline__ void quantize(float v, Q8Values* y)
{
    float mx = fabsf(v);
    mx = fmaxf(mx, hc_xor<16>(mx));
    mx = fmaxf(mx, hc_xor<8>(mx));
    mx = fmaxf(mx, hc_xor<4>(mx));
    mx = fmaxf(mx, hc_xor<2>(mx));
    mx = fmaxf(mx, hc_xor<1>(mx));
    const float inv = mx > 0.0f ? 127.0f * __builtin_amdgcn_rcpf(mx) : 0.0f;
    const int lane = threadIdx.x % 32;
    y->q[lane] = (int8_t) __float2int_rn(v * inv);
    if (lane == 0) y->d = mx * (1.0f / 127.0f);
}

// Two consecutive ints of a block's codes
__device__ __forceinline__ void codes(const int8_t* q, int i, int (&v)[2]) { __builtin_memcpy(v, q + 4 * i, sizeof(v)); }

// Sums of N values over the wave, N a power of two up to 8: lane l ends with sum l / (32 / N)
template <int OFFSET, int COUNT>
__device__ __forceinline__ void scatter_level(float* s, int lane)
{
    const bool upper = (lane & OFFSET) != 0;
    #pragma unroll
    for (int i = 0; i < COUNT / 2; ++i)
    {
        const float mine = upper ? s[COUNT / 2 + i] : s[i];
        const float theirs = upper ? s[i] : s[COUNT / 2 + i];
        s[i] = mine + hc_xor<OFFSET>(theirs);
    }
}

template <int N>
__device__ __forceinline__ float scatter_sum(float (&s)[N], int lane)
{
    static_assert(N == 2 || N == 4 || N == 8);
    if constexpr (N == 8)
    {
        scatter_level<16, 8>(s, lane);
        scatter_level<8, 4>(s, lane);
        scatter_level<4, 2>(s, lane);
    }
    else if constexpr (N == 4)
    {
        scatter_level<16, 4>(s, lane);
        scatter_level<8, 2>(s, lane);
        s[0] += hc_xor<4>(s[0]);
    }
    else
    {
        scatter_level<16, 2>(s, lane);
        s[0] += hc_xor<8>(s[0]);
        s[0] += hc_xor<4>(s[0]);
    }
    s[0] += hc_xor<2>(s[0]);
    s[0] += hc_xor<1>(s[0]);
    return s[0];
}

template <int R, unsigned D, unsigned LR>
__global__ __launch_bounds__(THREADS) void gr_mix_q8_kernel(Args a, State* st)
{
    constexpr unsigned DIM_BLOCKS = H * D / 32;     // blocks of a down row
    constexpr unsigned LR_BLOCKS = LR / 32;         // and of an up row
    constexpr unsigned TILES = LR / WAVES;          // a down row to a wave
    constexpr unsigned UNITS = D / 32;              // 32 columns of all streams
    constexpr unsigned ROWS = R * H;
    constexpr unsigned HELD = D / THREADS;
    constexpr int NS = R <= 2 ? 2 : R <= 4 ? 4 : 8;
    static_assert(D % THREADS == 0 && DIM_BLOCKS % 32 == 0 && LR % 32 == 0 && LR_BLOCKS >= 8 && LR_BLOCKS <= 16);
    static_assert(D <= MAX_D && LR <= MAX_LR && R <= MAX_R && ROWS <= THREADS);

    weights_mark(a.mark, blockIdx.x);
    __shared__ float shared[MAX(ROWS * HELD, WAVES)];
    __shared__ unsigned item;
    __shared__ bool last;
    __shared__ Q8Values lo_s[R * LR_BLOCKS];
    __shared__ Q8Values xn_s[R == 1 ? DIM_BLOCKS : 1];  // one row's down input, staged by each block that takes a down tile
    __shared__ float gate_s[R][H][32];
    const int lane = (int) (threadIdx.x % 32);
    const unsigned wave = threadIdx.x / 32;
    bool xn_ready = false;

    // Residual update of the sublayer before, and norm
    for (unsigned u; (u = take(&st->taken[0], &item)) < ROWS;)
    {
        const unsigned t = u / H, s = u % H;
        float* dst = a.streams + (size_t) u * D + threadIdx.x;
        float r[HELD], y[HELD], g[HELD];
        #pragma unroll
        for (unsigned c = 0; c < HELD; ++c)
        {
            r[c] = dst[c * THREADS];
            g[c] = a.norm_w[s * D + c * THREADS + threadIdx.x];
        }
        if (a.y_prev)
        {
            const size_t y0 = (size_t) t * D + threadIdx.x;
            if (a.y_half)
            {
                #pragma unroll
                for (unsigned c = 0; c < HELD; ++c) y[c] = __half2float(((const half*) a.y_prev)[y0 + c * THREADS]);
            }
            else
            {
                #pragma unroll
                for (unsigned c = 0; c < HELD; ++c) y[c] = ((const float*) a.y_prev)[y0 + c * THREADS];
            }
            const float w = a.post_prev[u];
            #pragma unroll
            for (unsigned c = 0; c < HELD; ++c)
            {
                r[c] = fmaf(w, y[c], r[c]);
                dst[c * THREADS] = r[c];
            }
        }
        float ss = 0.0f;
        #pragma unroll
        for (unsigned c = 0; c < HELD; ++c) ss = fmaf(r[c], r[c], ss);
        ss = wave_sum(ss);
        __syncthreads();
        if (lane == 0) shared[wave] = ss;
        __syncthreads();
        ss = 0.0f;
        #pragma unroll
        for (unsigned w = 0; w < WAVES; ++w) ss += shared[w];
        const float scale = rsqrtf(ss / (float) D + a.eps);
        #pragma unroll
        for (unsigned c = 0; c < HELD; ++c)
        {
            const unsigned i = threadIdx.x + c * THREADS;
            const float v = r[c] * scale * g[c];
            a.xn[(size_t) u * D + i] = v;
            quantize(v, a.xq + (u * D + i) / 32);
        }
        finish(&st->done[0], ROWS);
    }

    // Down projection: one row to a wave
    for (unsigned tile; (tile = take(&st->taken[1], &item)) < TILES;)
    {
        const unsigned row = tile * WAVES + wave;
        const Q8Weights* weights = a.down + (size_t) row * DIM_BLOCKS + lane / 4;
        const int part = (lane & 3) * 2;
        if constexpr (R == 1)
        {
            // The weights (up to 32 steps) load before the norm is done, ahead of the up projection's, and the input comes
            // from shared memory: any read, cached or not, waits some 10 us behind the weights
            constexpr int STEPS = (int) DIM_BLOCKS / 8;
            constexpr int AHEAD = STEPS < 32 ? STEPS : 32;
            int w[AHEAD][2];
            half dw[AHEAD];
            const auto load = [&](int j)
            {
                dw[j % AHEAD] = weights[8 * j].d;
                codes(weights[8 * j].q, part, w[j % AHEAD]);
            };
            #pragma unroll
            for (int j = 0; j < AHEAD; ++j) load(j);
            if (threadIdx.x == 0) __hip_atomic_fetch_add(&st->loading, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            wait_for(&st->done[0], ROWS);
            if (!xn_ready)
            {
                for (unsigned k = threadIdx.x; k < DIM_BLOCKS; k += THREADS) xn_s[k] = a.xq[k];
                __syncthreads();
                xn_ready = true;
            }
            float sum = 0.0f;
            #pragma unroll
            for (int first = 0; first < STEPS; first += 4)
            {
                #pragma unroll
                for (int j = first; j < first + 4; ++j)
                {
                    const Q8Values& x = xn_s[8 * j + lane / 4];
                    int v[2];
                    codes(x.q, part, v);
                    sum = keep(fmaf(__half2float(dw[j % AHEAD]) * (float) dot8(w[j % AHEAD], v), x.d, sum));
                }
                #pragma unroll
                for (int j = first; j < first + 4; ++j)
                    if (j + AHEAD < STEPS) load(j + AHEAD);
            }
            sum = wave_sum(sum);
            if (lane == 0) st->down[row] = sum;
        }
        else
        {
            // The first weights do not depend on the norm: they load while it runs
            constexpr int AHEAD = 2;
            int w[AHEAD][2];
            half dw[AHEAD];
            const auto load = [&](int first)
            {
                #pragma unroll
                for (int j = 0; j < AHEAD; ++j)
                {
                    dw[j] = weights[first + 8 * j].d;
                    codes(weights[first + 8 * j].q, part, w[j]);
                }
            };
            load(0);
            wait_for(&st->done[0], ROWS);
            float sum[R] = {};
            #pragma nounroll    // the loads of all iterations at once do not fit the registers
            for (int first = 0; first < (int) DIM_BLOCKS; first += 8 * AHEAD)
            {
                int v[AHEAD][R][2];
                float dx[AHEAD][R];
                if (first != 0) load(first);
                #pragma unroll
                for (int j = 0; j < AHEAD; ++j)
                {
                    #pragma unroll
                    for (int t = 0; t < R; ++t)
                    {
                        const Q8Values& x = a.xq[t * DIM_BLOCKS + first + 8 * j + lane / 4];
                        dx[j][t] = x.d;
                        codes(x.q, part, v[j][t]);
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (int j = 0; j < AHEAD; ++j)
                {
                    const float d = __half2float(dw[j]);
                    #pragma unroll
                    for (int t = 0; t < R; ++t) sum[t] = fmaf(dx[j][t], d * (float) dot8(w[j], v[j][t]), sum[t]);
                }
            }
            #pragma unroll
            for (int t = 0; t < R; ++t)
            {
                sum[t] = wave_sum(sum[t]);
                if (lane == 0) st->down[t * LR + row] = sum[t];
            }
        }
        finish(&st->done[1], TILES);
    }

    // SiLU into shared memory, then 32 rows of the up projection for each stream (16 to a wave) and, a row of x to a wave,
    // the gated mean of the streams and the inject sums. A unit loads its weights as soon as it is taken
    constexpr int AHEAD = R <= 4 ? 16 : 8;
    bool lo_ready = false, took_unit = false;
    for (unsigned unit; (unit = take(&st->taken[2], &item)) < UNITS;)
    {
        took_unit = true;
        // Four lanes to a block; past eight blocks (rank 320: two more) the first lanes take the remaining ones too
        constexpr bool SECOND = LR_BLOCKS > 8;
        const int kb0 = lane / 4, kq = (lane % 4) * 2;
        const bool second = SECOND && lane < (int) (LR_BLOCKS - 8) * 4;
        const int kb1 = second ? kb0 + 8 : kb0;
        const unsigned s = wave / 2, e0 = (wave % 2) * 16;
        const Q8Weights* rows = a.up + ((size_t) s * D + unit * 32 + e0) * LR_BLOCKS;
        int w0[AHEAD][2], w1[SECOND ? AHEAD : 1][2];
        half dw0[AHEAD], dw1[SECOND ? AHEAD : 1];
        const auto load = [&](int r0)
        {
            #pragma unroll
            for (int r = 0; r < AHEAD; ++r)
            {
                const Q8Weights* wr = rows + (r0 + r) * LR_BLOCKS;
                codes(wr[kb0].q, kq, w0[r]);
                dw0[r] = wr[kb0].d;
                if constexpr (SECOND)
                {
                    codes(wr[kb1].q, kq, w1[r]);
                    dw1[r] = wr[kb1].d;
                }
            }
        };
        if (R == 1) wait_for(&st->loading, TILES);      // the weights of the down rows are needed first
        load(0);
        wait_for(&st->done[0], ROWS);
        const unsigned i = unit * 32 + lane;
        float x[H], wi[H][H];
        if (wave < R)
        {
            #pragma unroll
            for (unsigned q = 0; q < H; ++q) x[q] = a.xn[((size_t) wave * H + q) * D + i];
            if (a.inject_w)
            {
                #pragma unroll
                for (unsigned o = 0; o < H; ++o)
                    #pragma unroll
                    for (unsigned q = 0; q < H; ++q) wi[o][q] = a.inject_w[((size_t) o * H + q) * D + i];
            }
        }
        if (!lo_ready)
        {
            wait_for(&st->done[1], TILES);
            for (unsigned k = threadIdx.x; k < R * LR; k += THREADS)
            {
                const float v = st->down[k] * (1.0f / H);
                quantize(v * sigmoid(v), lo_s + k / 32);
            }
            __syncthreads();
            lo_ready = true;
        }
        int v0[R][2], v1[SECOND ? R : 1][2];
        float dx0[R], dx1[SECOND ? R : 1];
        #pragma unroll
        for (int t = 0; t < R; ++t)
        {
            const Q8Values& x0 = lo_s[t * LR_BLOCKS + kb0];
            codes(x0.q, kq, v0[t]);
            dx0[t] = x0.d;
            if constexpr (SECOND)
            {
                const Q8Values& x1 = lo_s[t * LR_BLOCKS + kb1];
                codes(x1.q, kq, v1[t]);
                dx1[t] = x1.d;
            }
        }
        #pragma unroll
        for (int r0 = 0; r0 < 16; r0 += AHEAD)
        {
            if (r0 != 0) load(r0);
            #pragma unroll
            for (int r = 0; r < AHEAD; ++r)
            {
                float sum[NS];
                #pragma unroll
                for (int t = 0; t < NS; ++t)
                {
                    sum[t] = 0.0f;
                    if (t >= R) continue;
                    sum[t] = __half2float(dw0[r]) * (float) dot8(w0[r], v0[t]) * dx0[t];
                    if constexpr (SECOND)
                        if (second) sum[t] = fmaf(__half2float(dw1[r]) * (float) dot8(w1[r], v1[t]), dx1[t], sum[t]);
                }
                if constexpr (R == 1)
                {
                    const float v = wave_sum(sum[0]);
                    if (lane == 0) gate_s[0][s][e0 + r0 + r] = v;
                }
                else
                {
                    const float v = scatter_sum(sum, lane);
                    const int t = lane / (32 / NS);
                    if (lane % (32 / NS) == 0 && t < R) gate_s[t][s][e0 + r0 + r] = v;
                }
            }
        }
        __syncthreads();
        if (wave < R)
        {
            float m = 0.0f;
            #pragma unroll
            for (unsigned q = 0; q < H; ++q) m = fmaf(x[q], sigmoid(gate_s[wave][q][lane]), m);
            a.mixed[(size_t) wave * D + i] = __float2half_rn(m * (1.0f / H));
            if (a.inject_w)
            {
                #pragma unroll
                for (unsigned o = 0; o < H; ++o)
                {
                    float d = 0.0f;
                    #pragma unroll
                    for (unsigned q = 0; q < H; ++q) d = fmaf(wi[o][q], x[q], d);
                    d = wave_sum(d);
                    if (lane == 0) st->dots[(wave * H + o) * UNITS + unit] = d;
                }
            }
        }
        if (!a.inject_w) continue;

        // The last unit adds up the inject sums: eight waves' to a thread, then a row's
        const bool l = finish(&st->done[2], UNITS);
        if (threadIdx.x == 0) last = l;
        __syncthreads();
        if (!last) continue;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        for (unsigned k = threadIdx.x; k < ROWS * HELD; k += THREADS)
        {
            const float* d = st->dots + (k / HELD) * UNITS + (k % HELD) * WAVES;
            float v = 0.0f;
            #pragma unroll
            for (unsigned w = 0; w < WAVES; ++w) v += d[w];
            shared[k] = v;
        }
        __syncthreads();
        if (threadIdx.x < ROWS)
        {
            float v = 0.0f;
            #pragma unroll
            for (unsigned p = 0; p < HELD; ++p) v += shared[threadIdx.x * HELD + p];
            a.post[threadIdx.x] = 2.0f * sigmoid(v * (1.0f / H));
        }
    }

    // Blocks without a unit would idle through the up projection, which reads nothing from DRAM any more: once the down
    // projection is done they bring the head of the next kernel's weights into the cache
    if (!took_unit && a.next_bytes)
    {
        wait_for(&st->done[1], TILES);
        constexpr unsigned CHUNK = THREADS * 16 * 4;
        const uint4* next = (const uint4*) a.next;
        unsigned acc = 0;
        for (unsigned chunk; (chunk = take(&st->taken[3], &item)) * CHUNK < a.next_bytes;)
        {
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j)
            {
                const size_t i = (size_t) chunk * (CHUNK / 16) + j * THREADS + threadIdx.x;
                if (i * 16 >= a.next_bytes) continue;
                const uint4 v = next[i];
                acc ^= v.x ^ v.y ^ v.z ^ v.w;
            }
        }
        asm volatile("" : : "v"(acc));
    }

    if (finish(&st->exited, gridDim.x))
    {
        for (unsigned& c : st->taken) clear(&c);
        for (unsigned& c : st->done) clear(&c);
        clear(&st->loading);
        clear(&st->exited);
    }
}

template <int R, unsigned D, unsigned LR>
void launch(int rows, const Args& a, State* st, cudaStream_t stream)
{
    if constexpr (R > 1)
        if (rows < R) return launch<R - 1, D, LR>(rows, a, st, stream);
    // A block to each down tile and unit, so that every unit can load its weights early
    gr_mix_q8_kernel<R, D, LR><<<LR / WAVES + D / 32, THREADS, 0, stream>>>(a, st);
}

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
        && !strncmp(at::cuda::getDeviceProperties(device)->gcnArchName, "gfx11", 5);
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
    const c10::optional<at::Tensor>& post_prev, // (R, H) float: its gates
    const c10::optional<at::Tensor>& next       // weights the next kernel reads first
)
{
    TORCH_CHECK_DTYPE(streams, kFloat);
    TORCH_CHECK_DTYPE(down, kByte);
    TORCH_CHECK_DTYPE(up, kByte);
    TORCH_CHECK_DTYPE(norm_w, kFloat);
    TORCH_CHECK_DTYPE(mixed, kHalf);
    TORCH_CHECK(streams.dim() == 3 && streams.size(1) == H, "gr_mix_q8: streams shape");
    const int64_t R = streams.size(0), D = streams.size(2), LR = down.size(0);
    const auto dense = [](const at::Tensor& t, int64_t numel) { return t.is_cuda() && t.is_contiguous() && t.numel() == numel; };
    TORCH_CHECK(R <= MAX_R && gr_mix_q8_supported(streams.device().index(), D, LR), "gr_mix_q8: unsupported shape or device");
    TORCH_CHECK(dense(streams, R * H * D) && dense(down, LR * H * D / 32 * 34) && dense(up, LR * H * D / 32 * 34) &&
                dense(norm_w, H * D) && dense(mixed, R * D), "gr_mix_q8: bad operands");
    TORCH_CHECK(inject.has_value() == post.has_value() && y_prev.has_value() == post_prev.has_value(), "gr_mix_q8: pass both or none");
    if (!R) return;

    const at::cuda::OptionalCUDAGuard device_guard(streams.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const Scratch s = scratch(streams.device().index());
    Args a = {};
    a.down = (const Q8Weights*) down.data_ptr();
    a.up = (const Q8Weights*) up.data_ptr();
    a.norm_w = (const float*) norm_w.data_ptr();
    a.streams = (float*) streams.data_ptr();
    a.xn = s.xn;
    a.xq = s.xq;
    a.mixed = (half*) mixed.data_ptr();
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
    if (next)
    {
        a.next = next->data_ptr();
        a.next_bytes = std::min((size_t) next->nbytes(), (size_t) 1 << 20) / 16 * 16;
    }
    const WeightsRange read[] = {{down.data_ptr(), down.nbytes()}, {up.data_ptr(), up.nbytes()}, {inject ? inject->data_ptr() : nullptr, inject ? inject->nbytes() : 0}};
    a.mark = weights_ahead_read(streams.device().index(), read, inject ? 3 : 2);
    if (D == 2048) launch<MAX_R, 2048, 256>((int) R, a, s.st, stream);
    else           launch<MAX_R, 2560, 320>((int) R, a, s.st, stream);
    cuda_check(cudaPeekAtLastError());
}
