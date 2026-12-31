// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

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
// The attention is in qsa_attend_rdna.cuh.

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

}  // namespace

#include "qsa_attend_rdna.cuh"

namespace
{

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
