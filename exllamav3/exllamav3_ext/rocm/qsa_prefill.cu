#include "qsa_prefill.cuh"
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>
#include "../util.h"
#include "../util.cuh"
#include "../hc_lanes.cuh"
#include "rdna_wmma.cuh"

// Sparse attention of Qwen4 (modules/qsa_indexer.py) for prompt passes on the matrix cores of RDNA3, in two launches.
//
// select_kernel compares the indexer queries of a token with the pooled keys of all complete blocks of four tokens and keeps
// the best 512. A warp takes four tokens through the keys, 64 at a time, and notes the blocks that are among the best so far;
// whenever a token's notes are full it drops those that fell behind and raises the bar for the rest of the sweep. Neighboring
// tokens then share a list of the blocks that any of them attends to, with a bit for each one that does. The incomplete block
// at a token's own position is always on the list.
//
// attend_kernel is ported from Gufo (license below), src/families/qwen/qwen4exp_engine/rocm/kernels_attention.hip.cpp:
// WmmaCausalAttentionKernel in its layout for sparse windows. A block computes the heads of a few tokens that share a head of
// keys and values, 16 keys at a time: scores, an online softmax and the sums of the values, each behind the loads of the
// next keys. Unlike Gufo's it takes its keys from the lists, which hold their places in the paged cache, reads and writes
// fp16, and leaves out rows of tokens that attend to none of the 16 keys. In a decode step every token has a list to itself,
// so that its result does not depend on the others, and a number of blocks share its keys: the last of them to finish adds up.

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

constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int RATIO = 4;                        // tokens of a selection block
constexpr int PAGE_BLOCKS = 256 / RATIO;        // selection blocks of a cache page
constexpr int TOP = 512;                        // blocks that a token attends to, not counting its own incomplete one
constexpr int INDEX_HEADS = 4;
constexpr int INDEX_DIM = 128;
constexpr int KV_HEADS = 2;
constexpr int DIM = 256;                        // of a head

template <int QUERIES> constexpr int LIST = QUERIES * TOP + 4;      // blocks of a list; the last tokens' own come on top

// Orders LDS alone: __syncthreads would also drain the loads in flight for the next step
__device__ __forceinline__ __attribute__((convergent)) void lds_barrier()
{
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
}

// 16 bytes on their way through registers. uint4 is a struct: the compiler leaves one in memory that is only copied
typedef uint32_t quad __attribute__((ext_vector_type(4)));
typedef float float4_v __attribute__((ext_vector_type(4)));

// Product of 16x16x16: element i of lane l is row 2 * i + l / 16 of x, which has a row to a lane, times the lane's own y
__device__ __forceinline__ float8_t wmma(half16_t x, half16_t y, float8_t sum)
{
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(x, y, sum);
}

__device__ __forceinline__ half16_t fragment(quad a, quad b)
{
    const quad v[2] = { a, b };
    half16_t r;
    __builtin_memcpy(&r, v, sizeof(r));
    return r;
}

__device__ __forceinline__ half16_t lds_fragment(const half* p)
{
    return fragment(((const quad*) p)[0], ((const quad*) p)[1]);
}

__device__ __forceinline__ uint32_t ballot(bool v) { return __builtin_amdgcn_ballot_w32(v); }
__device__ __forceinline__ int lanes_before(uint32_t mask) { return __builtin_amdgcn_mbcnt_lo(mask, 0); }
__device__ __forceinline__ float relu(float v) { return __builtin_fmaxf(v, 0.0f); }
__device__ __forceinline__ float exp_fast(float v) { return __builtin_amdgcn_exp2f(v * 1.44269504f); }

__device__ __forceinline__ uint32_t narrow(float x, float y)
{
    typedef _Float16 half2_v __attribute__((ext_vector_type(2)));
    half2_v v;
    v.x = (_Float16) x;
    v.y = (_Float16) y;
    return __builtin_bit_cast(uint32_t, v);
}

// Four values with an index that is not a constant, by selects: an array would end up in memory
typedef int int4_v __attribute__((ext_vector_type(4)));
__device__ __forceinline__ int pick(int4_v a, int i) { return i == 0 ? a.x : i == 1 ? a.y : i == 2 ? a.z : a.w; }
__device__ __forceinline__ int4_v put(int4_v a, int i, int v)
{
    return (int4_v) { i == 0 ? v : a.x, i == 1 ? v : a.y, i == 2 ? v : a.z, i == 3 ? v : a.w };
}

// ---- Selection ----

constexpr int WARP_TOKENS = 4;
constexpr int BLOCK_TOKENS = WARPS * WARP_TOKENS;
constexpr int NOTES = 1024;                     // blocks a token has room for
constexpr int SLACK = 128;                      // blocks beyond TOP that may stay when room is made
constexpr int KEY_STRIDE = INDEX_DIM + 8;       // keeps the lanes of a fragment read on different LDS banks
constexpr int SPAN = 4096;                      // blocks to a pass over the marks
constexpr int NO_SCORE = -1;                    // as the bits of a score, below all of them

struct Selection
{
    const half* q;                  // (tokens, INDEX_HEADS, INDEX_DIM)
    const half* keys;               // (pages, PAGE_BLOCKS, INDEX_DIM)
    const int* table;               // pages of the sequence
    int* scores;                    // (tokens, NOTES) bits of floats: scratch
    int* blocks;                    // (tokens, NOTES): scratch
    uint32_t* lists;                // (groups, LIST): place of a block in the cache, in the top bits the tokens that want it
    int* counts;                    // (groups)
    int pages;
    int pos0;
    int tokens;
};

template <int QUERIES>
__global__ __launch_bounds__(THREADS) void select_kernel(const Selection a)
{
    constexpr int GROUPS = BLOCK_TOKENS / QUERIES;
    constexpr int GROUP_WARPS = QUERIES / WARP_TOKENS;
    constexpr int PER_WORD = 32 / QUERIES;      // blocks to a word of marks
    constexpr int WORDS = SPAN / PER_WORD;      // of a group
    constexpr int OWN = WORDS / (GROUP_WARPS * 32);
    __shared__ __attribute__((aligned(16))) union
    {
        half keys[PAGE_BLOCKS][KEY_STRIDE];
        uint32_t marks[GROUPS * WORDS];
    } sh;
    __shared__ int warp_total[WARPS];

    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const bool upper = lane >= 16;
    const int first = blockIdx.x * BLOCK_TOKENS + warp * WARP_TOKENS;
    const int end = min((int) blockIdx.x * BLOCK_TOKENS + BLOCK_TOKENS, a.tokens);      // of the block's tokens
    const int steps = ((a.pos0 + end) / RATIO + PAGE_BLOCKS - 1) / PAGE_BLOCKS;

    // Row r of a fragment is head r % 4 of token r / 4
    half16_t q[INDEX_DIM / 16];
    {
        const int token = min(first + lane % 16 / INDEX_HEADS, a.tokens - 1);
        const quad* p = (const quad*) (a.q + ((size_t) token * INDEX_HEADS + lane % INDEX_HEADS) * INDEX_DIM);
        quad v[INDEX_DIM / 8];
        #pragma unroll
        for (int i = 0; i < INDEX_DIM / 8; ++i) v[i] = p[i];
        #pragma unroll
        for (int i = 0; i < INDEX_DIM / 16; ++i) q[i] = fragment(v[2 * i], v[2 * i + 1]);
    }

    // Of the four tokens, the same in all lanes: blocks to choose from, notes, and the bits of the score to beat
    const auto to_choose = [&] (int t) { return first + t < a.tokens ? (a.pos0 + first + t + 1) / RATIO : 0; };
    const int4_v complete = { to_choose(0), to_choose(1), to_choose(2), to_choose(3) };
    int4_v count = { 0, 0, 0, 0 }, bar = { NO_SCORE, NO_SCORE, NO_SCORE, NO_SCORE };
    int* const scores = a.scores + (size_t) first * NOTES;
    int* const blocks = a.blocks + (size_t) first * NOTES;

    quad ahead[4];
    int next_page = a.table[0];
    const auto fetch = [&] (int page)
    {
        const quad* p = (const quad*) (a.keys + (size_t) page * (PAGE_BLOCKS * INDEX_DIM)) + tid;
        #pragma unroll
        for (int i = 0; i < 4; ++i) ahead[i] = p[i * THREADS];
    };
    const auto stage = [&]
    {
        #pragma unroll
        for (int i = 0; i < 4; ++i) *(quad*) &sh.keys[tid / 16 + i * (THREADS / 16)][tid % 16 * 8] = ahead[i];
    };
    if (steps > 0)
    {
        fetch(next_page);
        if (steps > 1) next_page = a.table[1];
    }

    // 32 keys at a time; the last round only cuts the notes to size
    #pragma nounroll
    for (int round = 0; round <= 2 * steps; ++round)
    {
        const bool done = round == 2 * steps;
        if (!done)
        {
            if (round % 2 == 0)
            {
                const int step = round / 2;
                if (step) lds_barrier();
                stage();
                if (step + 1 < steps)
                {
                    fetch(next_page);
                    if (step + 2 < steps) next_page = a.table[step + 2];
                }
                lds_barrier();
            }
            float8_t z[2];
            #pragma unroll
            for (int u = 0; u < 2; ++u)
            {
                const half* k = sh.keys[(round % 2 * 2 + u) * 16 + lane % 16];
                z[u] = float8_t{};
                #pragma unroll
                for (int i = 0; i < INDEX_DIM / 16; ++i) z[u] = wmma(q[i], lds_fragment(k + i * 16), z[u]);
            }
            const int block = round * 32 + lane;
            #pragma unroll
            for (int t = 0; t < WARP_TOKENS; ++t)
            {
                // Each half of the warp has two of the four heads: the lower one adds up keys 0-15, the upper one 16-31
                const float low = relu(z[0][2 * t]) + relu(z[0][2 * t + 1]), high = relu(z[1][2 * t]) + relu(z[1][2 * t + 1]);
                const float sum = (upper ? high : low) + hc_xor<16>(upper ? low : high);
                const int score = __float_as_int(sum);
                const bool good = score > bar[t] && block < complete[t];
                const uint32_t m = ballot(good);
                if (m)
                {
                    if (good)
                    {
                        const int at = t * NOTES + count[t] + lanes_before(m);
                        scores[at] = score;
                        blocks[at] = block;
                    }
                    count[t] += __popc(m);
                }
            }
        }
        uint32_t full = 0;
        #pragma unroll
        for (int t = 0; t < WARP_TOKENS; ++t) full |= (count[t] > (done ? TOP : NOTES - 32) ? 1u : 0u) << t;
        while (full)
        {
            const int t = __builtin_ctz(full);
            full &= full - 1;
            const int n = pick(count, t);
            int v[NOTES / 32];
            #pragma unroll
            for (int i = 0; i < NOTES / 32; ++i) v[i] = scores[t * NOTES + i * 32 + lane];
            float top = 0.0f;
            #pragma unroll
            for (int i = 0; i < NOTES / 32; ++i)
            {
                if (i * 32 + lane >= n) v[i] = NO_SCORE;
                top = __builtin_fmaxf(top, __int_as_float(max(v[i], 0)));
            }
            // At least TOP of the scores are lo or better, and fewer are hi or better
            int lo = max(pick(bar, t), 0);
            int hi = __builtin_amdgcn_readfirstlane(__float_as_int(hc_xor_max<1, 32>(top, 0xffffffffu))) + 1;
            int left = n, over = 0;
            #pragma nounroll
            while (left > (done ? TOP : TOP + SLACK) && hi - lo > 1)
            {
                const int mid = lo + (hi - lo) / 2;
                int c = 0;
                #pragma unroll
                for (int i = 0; i < NOTES / 32; ++i) c += __popc(ballot(v[i] >= mid));
                if (c >= TOP)
                {
                    lo = mid;
                    left = c;
                }
                else
                {
                    hi = mid;
                    over = c;
                }
            }
            if (left > TOP && hi - lo == 1)
            {
                // Too many equal ones: the first blocks win
                #pragma unroll
                for (int i = 0; i < NOTES / 32; ++i)
                {
                    const bool tie = v[i] == lo;
                    const uint32_t m = ballot(tie);
                    if (tie && over + lanes_before(m) >= TOP) v[i] = NO_SCORE;
                    over += __popc(m);
                }
                left = TOP;
            }
            int b[NOTES / 32];
            #pragma unroll
            for (int i = 0; i < NOTES / 32; ++i) b[i] = blocks[t * NOTES + i * 32 + lane];
            int at = 0;
            #pragma unroll
            for (int i = 0; i < NOTES / 32; ++i)
            {
                const bool stays = v[i] >= lo;
                const uint32_t m = ballot(stays);
                if (stays)
                {
                    const int to = t * NOTES + at + lanes_before(m);
                    scores[to] = v[i];
                    blocks[to] = b[i];
                }
                at += __popc(m);
            }
            count = put(count, t, left);
            bar = put(bar, t, lo);
        }
    }

    // The lists: a bit for each token and block, then the blocks with any
    int mine[WARP_TOKENS][TOP / 32];
    #pragma unroll
    for (int t = 0; t < WARP_TOKENS; ++t)
        #pragma unroll
        for (int i = 0; i < TOP / 32; ++i)
        {
            const bool some = i * 32 + lane < count[t];
            const int b = blocks[t * NOTES + i * 32 + lane];
            mine[t][i] = some ? b : -1;
        }
    const int group = warp / GROUP_WARPS, member = warp % GROUP_WARPS * WARP_TOKENS;
    const int slot = warp % GROUP_WARPS * 32 + lane;            // of the group's lanes
    const int index = blockIdx.x * GROUPS + group;
    uint32_t* const list = a.lists + (size_t) index * LIST<QUERIES>;
    const int spans = (a.pos0 + end - 1) / RATIO / SPAN + 1;
    int total = 0;
    #pragma nounroll
    for (int span = 0; span < spans; ++span)
    {
        lds_barrier();
        #pragma unroll
        for (int i = 0; i < GROUPS * WORDS / THREADS; ++i) sh.marks[i * THREADS + tid] = 0;
        lds_barrier();
        const auto mark = [&] (int block, int token)
        {
            const uint32_t b = (uint32_t) block - span * SPAN;
            if (b < SPAN) atomicOr(&sh.marks[group * WORDS + b / PER_WORD], 1u << (b % PER_WORD * QUERIES + member + token));
        };
        #pragma unroll
        for (int t = 0; t < WARP_TOKENS; ++t)
            #pragma unroll
            for (int i = 0; i < TOP / 32; ++i) mark(mine[t][i], t);
        if (lane < WARP_TOKENS)
        {
            const int seen = a.pos0 + first + lane + 1;         // tokens up to its own
            if (first + lane < a.tokens && seen % RATIO) mark(seen / RATIO, lane);
        }
        lds_barrier();
        const int base = span * SPAN + slot * (OWN * PER_WORD);         // first block of the lane's words
        static_assert(OWN * PER_WORD <= 2 * PAGE_BLOCKS);
        const int p0 = base / PAGE_BLOCKS, p1 = (base + OWN * PER_WORD - 1) / PAGE_BLOCKS;
        const int page0 = p0 < a.pages ? a.table[p0] : 0, page1 = p1 < a.pages ? a.table[p1] : 0;
        uint32_t w[OWN], any[OWN];
        int n = 0;
        #pragma unroll
        for (int i = 0; i < OWN; ++i)
        {
            w[i] = sh.marks[group * WORDS + slot * OWN + i];
            any[i] = w[i];
            #pragma unroll
            for (int s = QUERIES / 2; s > 0; s /= 2) any[i] |= any[i] >> s;
            any[i] &= QUERIES == 4 ? 0x11111111u : 0x01010101u;
            n += __popc(any[i]);
        }
        int at = n;
        #pragma unroll
        for (int o = 1; o < 32; o *= 2)
        {
            const int before = __shfl_up(at, o);
            if (lane >= o) at += before;
        }
        if (lane == 31) warp_total[warp] = at;
        lds_barrier();
        at += total - n;
        #pragma unroll
        for (int i = 0; i < GROUP_WARPS; ++i)
        {
            const int c = warp_total[group * GROUP_WARPS + i];
            if (i < warp % GROUP_WARPS) at += c;
            total += c;
        }
        #pragma unroll
        for (int i = 0; i < OWN; ++i)
        {
            const uint32_t place = (i * PER_WORD < PAGE_BLOCKS ? page0 : page1) * PAGE_BLOCKS + i * PER_WORD % PAGE_BLOCKS;
            uint32_t left = any[i];
            while (left)
            {
                const int bit = __builtin_ctz(left);
                left &= left - 1;
                list[at++] = (place + bit / QUERIES) | (w[i] >> bit) << (32 - QUERIES);
            }
        }
    }
    if (slot == 0) a.counts[index] = total;
}

// ---- Attention ----

constexpr int KEYS = 16;                        // keys of a tile: four selection blocks
constexpr int TILE_BLOCKS = KEYS / RATIO;
constexpr int K_STRIDE = DIM + 8;               // keeps the lanes of a fragment read on different LDS banks
constexpr float NOTHING = -1.0e30f;             // maximum of a row before its first key
constexpr int SPLITS = 16;                      // blocks that share the keys of a token in a decode step
constexpr int SPLIT_TILES = TOP / TILE_BLOCKS / SPLITS;     // tiles of each, not counting the token's own incomplete block
constexpr int PART = 2 * THREADS + 4;           // float4s that one of them leaves: two for each lane, four for the rows

// Values are in LDS by dimension, a row of 16 keys to each: eight halves of padding after every fourth row put any eight
// neighboring rows on 32 different banks
constexpr __host__ __device__ int v_row(int dim) { return dim * KEYS + dim / 4 * 8; }

struct Attention
{
    const half* q;                  // (tokens, heads, DIM)
    const half* k;                  // (tokens of the cache, KV_HEADS, DIM)
    const half* v;
    // Of a prompt
    const uint32_t* lists;          // (groups, LIST)
    const int* counts;              // (groups)
    // Of a decode step
    const int* chosen;              // (tokens, per): complete blocks in ascending order, then negative numbers
    const int* table;               // cache pages of the sequence
    float* partials;                // (tokens, KV_HEADS, SPLITS, PART) float4: scratch
    unsigned* arrivals;             // (tokens, KV_HEADS): zeros between launches
    int per;
    const half* gate;               // (tokens, heads, DIM) or null: before the sigmoid
    half* out;                      // (tokens, heads, DIM)
    int pos0;
    int tokens;
    float scale;
};

struct Tile
{
    int4_v e;                       // entries of the list, the same in all lanes; 0 past its end
    int first;                      // index of the first one
};

// True in all lanes of the last of `expected` blocks to get here, which sees what the others stored before; resets the counter
__device__ __forceinline__ bool last_block(unsigned* counter, int expected, int* shared)
{
    __threadfence();
    lds_barrier();
    if (threadIdx.x == 0)
    {
        const unsigned before = atomicAdd(counter, 1u);
        *shared = before == (unsigned) expected - 1;
        if (*shared) atomicExch(counter, 0u);
    }
    lds_barrier();
    const bool last = __builtin_amdgcn_readfirstlane(*shared) != 0;
    if (last) __threadfence();
    return last;
}

// ALONE: a decode step, with a token to a block and its tiles dealt out
template <int QUERIES, int GQA, bool ALONE>
__global__ __launch_bounds__(THREADS) void attend_kernel(const Attention a)
{
    constexpr int HEADS = KV_HEADS * GQA;
    constexpr int LIVE = QUERIES * GQA;         // a row is a head of a token
    constexpr int ROW_BLOCKS = (LIVE + 15) / 16;    // rows of a fragment. Nobody reads what those without a head hold
    constexpr int ROWS = 16 * ROW_BLOCKS;
    static_assert(2 * ROW_BLOCKS <= WARPS && 4 * LIVE <= THREADS && (!ALONE || (QUERIES == 1 && GQA == 8)));
    __shared__ __attribute__((aligned(16))) half k_lds[KEYS * K_STRIDE];
    __shared__ __attribute__((aligned(16))) half v_lds[v_row(DIM)];
    __shared__ __attribute__((aligned(16))) float s_lds[2][ROW_BLOCKS][16][KEYS + 1];
    __shared__ __attribute__((aligned(16))) half p_lds[ROWS][KEYS + 8];
    __shared__ float row_sum[ROWS];
    __shared__ float row_scale[ROWS];
    __shared__ int rescaled_at[ROW_BLOCKS];     // last tile in which a row got a new maximum

    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, sub = lane % 16;
    const int upper = lane / 16;
    // Blocks that read the same keys are neighbors in the launch order, for the caches' sake
    const int kv_head = blockIdx.x % KV_HEADS, place_in_order = blockIdx.x / KV_HEADS;
    const int group = ALONE ? place_in_order % a.tokens : place_in_order, split = ALONE ? place_in_order / a.tokens : 0;
    const int first = group * QUERIES, pos = a.pos0 + first;
    // The list ends with the blocks from the first token's own one on, in which keys can be ahead of a query
    const int own_block = (pos + 1) / RATIO;
    const int last = pos + min(QUERIES, a.tokens - first) - 1;
    const int own_blocks = last / RATIO - own_block + 1;
    const uint32_t* const list = a.lists + (size_t) group * LIST<QUERIES>;
    uint32_t held = 0, own = 0;                 // ALONE: the lane's entry of the list, and that of the token's own block
    if constexpr (ALONE)
    {
        const auto entry = [&] (int block)
        {
            return 1u << 31 | (uint32_t) (a.table[block / PAGE_BLOCKS] * PAGE_BLOCKS + block % PAGE_BLOCKS);
        };
        const int block = a.chosen[(size_t) group * a.per + (split + lane / TILE_BLOCKS * SPLITS) * TILE_BLOCKS + lane % TILE_BLOCKS];
        if (own_blocks && split == 0) own = entry(own_block);
        if (block >= 0) held = entry(block);
    }
    const int count = ALONE ? TOP + own_blocks : __builtin_amdgcn_readfirstlane(a.counts[group]);
    const int tiles = ALONE ? SPLIT_TILES + (split == 0 ? own_blocks : 0) : (count + TILE_BLOCKS - 1) / TILE_BLOCKS;
    const int tail = count - own_blocks;

    // Scores: two warps to a row block, each with half of the dimensions
    const int s_block = warp % ROW_BLOCKS, s_half = warp / ROW_BLOCKS;
    half16_t q[DIM / 32];
    if (warp < 2 * ROW_BLOCKS)
    {
        const int row = s_block * 16 + sub, token = first + row / GQA;
        const bool live = row < LIVE && token < a.tokens;
        const size_t head = (size_t) (live ? token : 0) * HEADS + kv_head * GQA + row % GQA;
        const quad* p = (const quad*) (a.q + head * DIM + s_half * (DIM / 2));
        quad v[DIM / 16];
        #pragma unroll
        for (int i = 0; i < DIM / 16; ++i) v[i] = p[i];
        #pragma unroll
        for (int i = 0; i < DIM / 32; ++i) q[i] = fragment(v[2 * i], v[2 * i + 1]) * (_Float16) (live ? a.scale : 0.0f);
    }

    float8_t o[ROW_BLOCKS][2] = {};             // the sums of dimensions 16 * warp and 16 * (warp + 8) on, a lane each
    float running_max = NOTHING, running_sum = 0.0f;    // of the row whose softmax the lane works on

    const auto entries = [&] (int tile) -> quad
    {
        if (tile >= tiles) return quad{};
        if constexpr (!ALONE) return ((const quad*) list)[tile];
        if (tile == SPLIT_TILES) return quad{ own, 0, 0, 0 };
        const auto of_lane = [&] (int i) { return (uint32_t) __builtin_amdgcn_readlane((int) held, tile * TILE_BLOCKS + i); };
        return quad{ of_lane(0), of_lane(1), of_lane(2), of_lane(3) };
    };
    const auto settle = [&] (quad v, int tile)
    {
        const int at = (ALONE ? split + tile * SPLITS : tile) * TILE_BLOCKS;
        const auto entry = [&] (uint32_t e, int i) { return at + i < count ? __builtin_amdgcn_readfirstlane((int) e) : 0; };
        return Tile { { entry(v.x, 0), entry(v.y, 1), entry(v.z, 2), entry(v.w, 3) }, at };
    };
    // Row blocks with a token that attends to any of the tile's keys
    const auto active = [&] (const Tile& t, int rb)
    {
        const uint32_t any = (uint32_t) (t.e.x | t.e.y | t.e.z | t.e.w) >> (32 - QUERIES);
        return ((any >> (rb * 16 / GQA)) & ((2u << ((rb * 16 + 15) / GQA - rb * 16 / GQA)) - 1u)) != 0;
    };
    // First value of a key of the tile, or -1 past the end of the list
    const auto place = [&] (const Tile& t, int key)
    {
        const uint32_t e = pick(t.e, key / RATIO);
        const int64_t token = (int64_t) (e & (0xffffffffu >> QUERIES)) * RATIO + key % RATIO;
        return e ? (token * KV_HEADS + kv_head) * DIM : -1;
    };

    quad k_regs[2] = {}, v_regs[2] = {};
    // A warp reads a key at a time, 512 bytes in a row
    const auto load_k = [&] (const Tile& t)
    {
        #pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            const int64_t at = place(t, warp + i * WARPS);
            k_regs[i] = at >= 0 ? *(const quad*) (a.k + at + lane * 8) : quad{};
        }
    };
    const auto stage_k = [&]
    {
        #pragma unroll
        for (int i = 0; i < 2; ++i) *(quad*) &k_lds[(warp + i * WARPS) * K_STRIDE + lane * 8] = k_regs[i];
    };
    // A lane reads 16 dimensions of one key: the transposed rows are then written without bank conflicts
    const auto load_v = [&] (const Tile& t)
    {
        // Values past the last token's own count as zeros. No token attends to them, but the matrix instruction lines up its
        // products by their exponents: even with a weight of zero, what the cache held there before would change the rounding
        const int index = t.first + sub / RATIO;
        const bool ahead = index >= tail && (own_block + index - tail) * RATIO + sub % RATIO > last;
        const int64_t at = ahead ? -1 : place(t, sub);
        const quad* p = (const quad*) (a.v + (at >= 0 ? at : 0) + tid / 16 * 16);
        #pragma unroll
        for (int i = 0; i < 2; ++i) v_regs[i] = at >= 0 ? p[i] : quad{};
    };
    const auto stage_v = [&]
    {
        // Neighboring lanes hold neighboring keys. They swap halves, so that each stores two keys of a dimension as a word:
        // the even lane those of the even dimensions, the odd lane those of the odd ones
        const bool odd = sub % 2;
        half* const to = v_lds + v_row(tid / 16 * 16) + (odd ? KEYS : 0) + (sub & ~1);
        #pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            const uint32_t words[4] = { v_regs[i].x, v_regs[i].y, v_regs[i].z, v_regs[i].w };
            #pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                const uint32_t own = words[j];
                const uint32_t mate = (uint32_t) __builtin_amdgcn_mov_dpp((int) own, 0xB1, 0xF, 0xF, false);
                *(uint32_t*) (to + v_row(i * 8 + 2 * j)) = odd ? __builtin_amdgcn_perm(mate, own, 0x03020706u)
                                                               : __builtin_amdgcn_perm(mate, own, 0x05040100u);
            }
        }
    };

    const auto scores = [&] (const Tile& t)
    {
        if (warp >= 2 * ROW_BLOCKS || !active(t, s_block)) return;
        float8_t s = {};
        #pragma unroll
        for (int i = 0; i < DIM / 32; ++i)
        {
            s = wmma(q[i], lds_fragment(&k_lds[sub * K_STRIDE + s_half * (DIM / 2) + i * 16]), s);
            if (i % 2) __builtin_amdgcn_sched_barrier(0);       // all fragments at once would cost registers
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) s_lds[s_half][s_block][2 * i + upper][sub] = s[i];
    };

    // Four lanes to a row, each with the keys of one selection block
    const auto softmax = [&] (const Tile& t, int tile)
    {
        const int row = tid / TILE_BLOCKS, seg = tid % TILE_BLOCKS;
        if (row >= LIVE || !active(t, min(warp / 2, ROW_BLOCKS - 1))) return;
        const int query = row / GQA;
        const bool wanted = ((uint32_t) pick(t.e, seg) >> (32 - QUERIES + query)) & 1u;
        const int index = t.first + seg;
        // Keys up to the token's own
        const int seen = index >= tail ? pos + query + 1 - (own_block + index - tail) * RATIO : RATIO;
        float s[RATIO];
        #pragma unroll
        for (int i = 0; i < RATIO; ++i) s[i] = 2.0f * NOTHING;
        if (wanted)
        {
            const float* s0 = &s_lds[0][row / 16][row % 16][seg * RATIO];
            const float* s1 = &s_lds[1][row / 16][row % 16][seg * RATIO];
            float a0[RATIO], a1[RATIO];
            #pragma unroll
            for (int i = 0; i < RATIO; ++i)
            {
                a0[i] = s0[i];
                a1[i] = s1[i];
            }
            #pragma unroll
            for (int i = 0; i < RATIO; ++i)
                if (i < seen) s[i] = a0[i] + a1[i];
        }
        float top = __builtin_fmaxf(__builtin_fmaxf(s[0], s[1]), __builtin_fmaxf(s[2], s[3]));
        top = hc_xor_max<1, TILE_BLOCKS>(top, 0xffffffffu);
        const float before = running_max;
        running_max = __builtin_fmaxf(before, top);
        const float fade = exp_fast(before - running_max);
        float w[RATIO], sum = 0.0f;
        #pragma unroll
        for (int i = 0; i < RATIO; ++i)
        {
            w[i] = exp_fast(s[i] - running_max);
            sum += w[i];
        }
        *(uint2*) &p_lds[row][seg * RATIO] = make_uint2(narrow(w[0], w[1]), narrow(w[2], w[3]));
        sum = hc_xor_sum<1, TILE_BLOCKS>(sum, 0xffffffffu);
        running_sum = __builtin_fmaf(fade, running_sum, sum);
        if (seg == 0)
        {
            row_scale[row] = fade;
            if (fade != 1.0f) rescaled_at[row / 16] = tile;
        }
    };

    const auto accumulate = [&] (const Tile& t, int tile)
    {
        #pragma unroll
        for (int rb = 0; rb < ROW_BLOCKS; ++rb)
        {
            if (__builtin_amdgcn_readfirstlane(rescaled_at[rb]) != tile) continue;
            float f[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) f[i] = row_scale[rb * 16 + 2 * i + upper];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                o[rb][0][i] *= f[i];
                o[rb][1][i] *= f[i];
            }
        }
        half16_t v[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) v[i] = lds_fragment(&v_lds[v_row((warp + i * WARPS) * 16 + sub)]);
        #pragma unroll
        for (int rb = 0; rb < ROW_BLOCKS; ++rb)
        {
            if (active(t, rb))
            {
                const half16_t p = lds_fragment(p_lds[rb * 16 + sub]);
                #pragma unroll
                for (int i = 0; i < 2; ++i) o[rb][i] = wmma(p, v[i], o[rb][i]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
    };

    // The sweep is pipelined: while a tile's values are added up, the next one is scored; while that one goes through the
    // softmax, its values and the keys after it are staged and the ones behind them load
    if (tid < ROW_BLOCKS) rescaled_at[tid] = -1;
    const quad e0 = entries(0), e1 = entries(1), e2 = entries(2);
    quad e_ahead = entries(3);
    Tile cur = settle(e0, 0), next = settle(e1, 1), after = settle(e2, 2);
    if (tiles > 0)
    {
        load_k(cur);
        load_v(cur);
    }
    stage_k();
    stage_v();
    if (tiles > 1)
    {
        load_k(next);
        load_v(next);
    }
    lds_barrier();
    if (tiles > 0) scores(cur);
    lds_barrier();
    if (tiles > 0) softmax(cur, 0);
    stage_k();
    if (tiles > 2) load_k(after);
    lds_barrier();
    #pragma nounroll
    for (int tile = 0; tile < tiles; ++tile)
    {
        // LDS holds the keys of the next tile and the values and probabilities of this one
        if (tile + 1 < tiles) scores(next);
        accumulate(cur, tile);
        #pragma unroll
        for (int rb = 0; rb < ROW_BLOCKS; ++rb)
            #pragma unroll
            for (int i = 0; i < 2; ++i) asm volatile("" : "+v"(o[rb][i]));      // before the barrier, not behind the softmax
        lds_barrier();
        if (tile + 1 < tiles) softmax(next, tile + 1);
        stage_v();
        stage_k();
        cur = next;
        next = after;
        after = settle(e_ahead, tile + 3);
        e_ahead = entries(tile + 4);
        if (tile + 3 < tiles) load_k(after);
        if (tile + 2 < tiles) load_v(next);
        lds_barrier();
    }
    if constexpr (ALONE)
    {
        // Lanes hold the even or the odd rows, and so do the float4s for the rows: maxima, then weights
        float4_v* const parts = (float4_v*) a.partials + (size_t) (group * KV_HEADS + kv_head) * SPLITS * PART;
        float4_v* const mine = parts + split * PART;
        #pragma unroll
        for (int i = 0; i < 2; ++i) mine[i * THREADS + tid] = float4_v{ o[0][i][0], o[0][i][1], o[0][i][2], o[0][i][3] };
        if (tid < TILE_BLOCKS * LIVE && tid % TILE_BLOCKS == 0)
        {
            const int row = tid / TILE_BLOCKS;
            float* const to = (float*) (mine + 2 * THREADS) + row % 2 * 4 + row / 2;
            to[0] = running_max;
            to[8] = running_sum;
        }
        if (!last_block(a.arrivals + group * KV_HEADS + kv_head, SPLITS, rescaled_at)) return;

        const auto place_of = [&] (int i, int row)
        {
            return ((size_t) group * HEADS + kv_head * GQA + row) * DIM + (warp + i * WARPS) * 16 + sub;
        };
        half gate[2][4];
        if (a.gate)
            #pragma unroll
            for (int i = 0; i < 2; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) gate[i][j] = a.gate[place_of(i, 2 * j + upper)];
        float4_v fade[SPLITS];
        #pragma unroll
        for (int s = 0; s < SPLITS; ++s) fade[s] = parts[s * PART + 2 * THREADS + upper];
        float4_v top = fade[0];
        #pragma unroll
        for (int s = 1; s < SPLITS; ++s)
            #pragma unroll
            for (int j = 0; j < 4; ++j) top[j] = __builtin_fmaxf(top[j], fade[s][j]);
        #pragma unroll
        for (int s = 0; s < SPLITS; ++s)
            #pragma unroll
            for (int j = 0; j < 4; ++j) fade[s][j] = exp_fast(fade[s][j] - top[j]);
        float4_v weight = {}, y[2] = {};
        #pragma unroll
        for (int s0 = 0; s0 < SPLITS; s0 += 4)
        {
            float4_v w[4], p[4][2];
            #pragma unroll
            for (int s = 0; s < 4; ++s)
            {
                w[s] = parts[(s0 + s) * PART + 2 * THREADS + 2 + upper];
                p[s][0] = parts[(s0 + s) * PART + tid];
                p[s][1] = parts[(s0 + s) * PART + THREADS + tid];
            }
            #pragma unroll
            for (int s = 0; s < 4; ++s)
            {
                weight += w[s] * fade[s0 + s];
                y[0] += p[s][0] * fade[s0 + s];
                y[1] += p[s][1] * fade[s0 + s];
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
            {
                float r = weight[j] > 0.0f ? y[i][j] / weight[j] : 0.0f;
                if (a.gate) r *= __builtin_amdgcn_rcpf(1.0f + exp_fast(-__half2float(gate[i][j])));
                a.out[place_of(i, 2 * j + upper)] = __float2half_rn(r);
            }
        return;
    }
    if (tid < TILE_BLOCKS * ROWS && tid % TILE_BLOCKS == 0) row_sum[tid / TILE_BLOCKS] = running_sum;
    lds_barrier();

    #pragma unroll
    for (int rb = 0; rb < ROW_BLOCKS; ++rb)
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                const int row = rb * 16 + 2 * j + upper, token = first + row / GQA;
                if (token >= a.tokens) continue;
                const float sum = row_sum[row];
                const size_t at = ((size_t) token * HEADS + kv_head * GQA + row % GQA) * DIM + (warp + i * WARPS) * 16 + sub;
                float y = sum > 0.0f ? o[rb][i][j] / sum : 0.0f;
                if (a.gate) y *= __builtin_amdgcn_rcpf(1.0f + exp_fast(-__half2float(a.gate[at])));
                a.out[at] = __float2half_rn(y);
            }
}

template <int QUERIES>
void launch_select(const Selection& a, cudaStream_t stream)
{
    select_kernel<QUERIES><<<(a.tokens + BLOCK_TOKENS - 1) / BLOCK_TOKENS, THREADS, 0, stream>>>(a);
}

template <int QUERIES, int GQA>
void launch_attend(const Attention& a, cudaStream_t stream)
{
    attend_kernel<QUERIES, GQA, false><<<(a.tokens + QUERIES - 1) / QUERIES * KV_HEADS, THREADS, 0, stream>>>(a);
}

// Of attend_kernel in decode steps. A stream runs one launch after the other
struct Scratch { float* partials; unsigned* arrivals; };

Scratch scratch(int device, cudaStream_t stream)
{
    static std::mutex mutex;
    static auto* const all = new std::map<std::pair<int, cudaStream_t>, Scratch>();     // never freed: CUDA is gone at exit
    const std::lock_guard<std::mutex> lock(mutex);
    const auto found = all->find({ device, stream });
    if (found != all->end()) return found->second;
    Scratch s;
    cuda_check(cudaMalloc((void**) &s.partials, (size_t) QSA_ATTEND_MAX_ROWS * KV_HEADS * SPLITS * PART * sizeof(float4)));
    cuda_check(cudaMalloc((void**) &s.arrivals, QSA_ATTEND_MAX_ROWS * KV_HEADS * sizeof(unsigned)));
    cuda_check(cudaMemsetAsync(s.arrivals, 0, QSA_ATTEND_MAX_ROWS * KV_HEADS * sizeof(unsigned), stream));
    return (*all)[{ device, stream }] = s;
}

bool dense(const at::Tensor& t, int64_t numel) { return t.is_cuda() && t.is_contiguous() && t.numel() == numel; }

}  // namespace

bool qsa_prefill_supported
(
    int device,
    int64_t heads,
    int64_t kv_heads,
    int64_t head_dim,
    int64_t index_heads,
    int64_t index_dim,
    int64_t top_blocks,
    int64_t ratio,
    int64_t page
)
{
    return heads == 16 && kv_heads == KV_HEADS && head_dim == DIM && index_heads == INDEX_HEADS && index_dim == INDEX_DIM
        && top_blocks == TOP && ratio == RATIO && page == PAGE_BLOCKS * RATIO
        && !strncmp(at::cuda::getDeviceProperties(device)->gcnArchName, "gfx11", 5);
}

void qsa_select
(
    const at::Tensor& q_idx,                    // (tokens, 4, 128) half: indexer queries
    const at::Tensor& pooled,                   // (pages, 64, 128) half: indexer keys of the blocks
    const at::Tensor& table,                    // int: cache pages of the sequence
    int64_t pos0,                               // position of the first token
    at::Tensor lists,                           // (tokens / group, 512 * group + 4) int: see Selection
    at::Tensor counts                           // (tokens / group) int
)
{
    TORCH_CHECK_DTYPE(q_idx, kHalf);
    TORCH_CHECK_DTYPE(pooled, kHalf);
    TORCH_CHECK_DTYPE(table, kInt);
    TORCH_CHECK_DTYPE(lists, kInt);
    TORCH_CHECK_DTYPE(counts, kInt);
    const int64_t n = q_idx.size(0), group = (lists.size(-1) - 4) / TOP, groups = (n + group - 1) / group;
    TORCH_CHECK(group == 4 || group == 8, "qsa_select: unsupported group");
    TORCH_CHECK(n > 0 && dense(q_idx, n * INDEX_HEADS * INDEX_DIM) && dense(lists, groups * (group * TOP + 4)) &&
                dense(counts, groups) && table.is_cuda() && table.is_contiguous() && pooled.is_cuda() && pooled.is_contiguous() &&
                pos0 >= 0 && table.numel() * (PAGE_BLOCKS * RATIO) >= pos0 + n, "qsa_select: bad operands");
    const at::cuda::OptionalCUDAGuard device_guard(q_idx.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const at::Tensor scratch = at::empty({ 2, (n + BLOCK_TOKENS - 1) / BLOCK_TOKENS * BLOCK_TOKENS, NOTES }, table.options());
    Selection a;
    a.q = (const half*) q_idx.data_ptr();
    a.keys = (const half*) pooled.data_ptr();
    a.table = (const int*) table.data_ptr();
    a.scores = (int*) scratch.data_ptr();
    a.blocks = a.scores + scratch.numel() / 2;
    a.lists = (uint32_t*) lists.data_ptr();
    a.counts = (int*) counts.data_ptr();
    a.pages = (int) table.numel();
    a.pos0 = (int) pos0;
    a.tokens = (int) n;
    if (group == 4) launch_select<4>(a, stream);
    else launch_select<8>(a, stream);
    cuda_check(cudaPeekAtLastError());
}

void qsa_attend
(
    const at::Tensor& q,                        // (tokens, heads, 256) half
    const at::Tensor& k,                        // (tokens of the cache, 2, 256) half
    const at::Tensor& v,
    const at::Tensor& lists,                    // from qsa_select
    const at::Tensor& counts,
    int64_t pos0,
    double scale,                               // of the scores
    const c10::optional<at::Tensor>& gate,      // (tokens, heads * 256) half: before the sigmoid
    at::Tensor out                              // (tokens, heads, 256) half
)
{
    TORCH_CHECK_DTYPE(q, kHalf);
    TORCH_CHECK_DTYPE(k, kHalf);
    TORCH_CHECK_DTYPE(v, kHalf);
    TORCH_CHECK_DTYPE(lists, kInt);
    TORCH_CHECK_DTYPE(counts, kInt);
    TORCH_CHECK_DTYPE(out, kHalf);
    const int64_t n = q.size(0), heads = q.size(1), group = (lists.size(-1) - 4) / TOP, groups = (n + group - 1) / group;
    TORCH_CHECK(heads == 16 && (group == 4 || group == 8), "qsa_attend: unsupported shape");
    TORCH_CHECK(n > 0 && dense(q, n * heads * DIM) && dense(out, n * heads * DIM) && dense(lists, groups * (group * TOP + 4)) &&
                dense(counts, groups) && k.is_cuda() && k.is_contiguous() && v.is_cuda() && v.is_contiguous(), "qsa_attend: bad operands");
    if (gate) TORCH_CHECK(gate->scalar_type() == at::kHalf && dense(*gate, n * heads * DIM), "qsa_attend: bad gate");
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    Attention a = {};
    a.q = (const half*) q.data_ptr();
    a.k = (const half*) k.data_ptr();
    a.v = (const half*) v.data_ptr();
    a.lists = (const uint32_t*) lists.data_ptr();
    a.counts = (const int*) counts.data_ptr();
    a.gate = gate ? (const half*) gate->data_ptr() : nullptr;
    a.out = (half*) out.data_ptr();
    a.pos0 = (int) pos0;
    a.tokens = (int) n;
    a.scale = (float) scale;
    if (group == 4) launch_attend<4, 8>(a, stream);
    else launch_attend<8, 8>(a, stream);
    cuda_check(cudaPeekAtLastError());
}

static bool rows_enabled = [] { const char* e = std::getenv("EXL3_QSA_ROWS"); return !e || std::strcmp(e, "0"); }();

bool qsa_rows_enabled() { return rows_enabled; }
bool qsa_rows_enable(bool on) { return std::exchange(rows_enabled, on); }

void qsa_attend_rows
(
    const at::Tensor& q,                        // (tokens, heads, 256) half
    const at::Tensor& k,                        // (tokens of the cache, 2, 256) half
    const at::Tensor& v,
    const at::Tensor& chosen,                   // (tokens, 512) int: complete blocks in ascending order, then negative numbers
    const at::Tensor& table,                    // int: cache pages of the sequence
    int64_t pos0,                               // position of the first token
    double scale,                               // of the scores
    const c10::optional<at::Tensor>& gate,      // (tokens, heads * 256) half: before the sigmoid
    at::Tensor out                              // (tokens, heads, 256) half
)
{
    TORCH_CHECK_DTYPE(q, kHalf);
    TORCH_CHECK_DTYPE(k, kHalf);
    TORCH_CHECK_DTYPE(v, kHalf);
    TORCH_CHECK_DTYPE(chosen, kInt);
    TORCH_CHECK_DTYPE(table, kInt);
    TORCH_CHECK_DTYPE(out, kHalf);
    const int64_t n = q.size(0), heads = q.size(1);
    TORCH_CHECK(heads == 16 && n > 0 && n <= QSA_ATTEND_MAX_ROWS, "qsa_attend_rows: unsupported shape");
    TORCH_CHECK(dense(q, n * heads * DIM) && dense(out, n * heads * DIM) && dense(chosen, n * TOP) && table.is_cuda() &&
                table.is_contiguous() && k.is_cuda() && k.is_contiguous() && v.is_cuda() && v.is_contiguous() && pos0 >= 0 &&
                table.numel() * (PAGE_BLOCKS * RATIO) >= pos0 + n, "qsa_attend_rows: bad operands");
    if (gate) TORCH_CHECK(gate->scalar_type() == at::kHalf && dense(*gate, n * heads * DIM), "qsa_attend_rows: bad gate");
    const at::cuda::OptionalCUDAGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const Scratch w = scratch(q.device().index(), stream);
    Attention a = {};
    a.q = (const half*) q.data_ptr();
    a.k = (const half*) k.data_ptr();
    a.v = (const half*) v.data_ptr();
    a.chosen = (const int*) chosen.data_ptr();
    a.table = (const int*) table.data_ptr();
    a.partials = w.partials;
    a.arrivals = w.arrivals;
    a.per = TOP;
    a.gate = gate ? (const half*) gate->data_ptr() : nullptr;
    a.out = (half*) out.data_ptr();
    a.pos0 = (int) pos0;
    a.tokens = (int) n;
    a.scale = (float) scale;
    attend_kernel<1, 8, true><<<(int) n * KV_HEADS * SPLITS, THREADS, 0, stream>>>(a);
    cuda_check(cudaPeekAtLastError());
}
