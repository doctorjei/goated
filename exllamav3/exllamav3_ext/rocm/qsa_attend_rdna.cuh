// Copyright (c) 2026 Jei Blanchard and, for what comes from Gufo as described below, the gufo contributors. MIT License

#pragma once

// Included by qsa_prefill.cu, whose helpers and dimensions it uses.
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

}  // namespace
