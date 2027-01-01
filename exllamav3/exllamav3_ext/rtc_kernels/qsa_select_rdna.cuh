// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

// hipRTC kernel qsa_select_rtc
//
// Sparse attention of Qwen4 (modules/qsa_indexer.py) for prompt passes on the matrix cores of RDNA3, in two launches.
//
// qsa_select_rtc compares the indexer queries of a token with the pooled keys of all complete blocks of four tokens and keeps
// the best 512. A warp takes four tokens through the keys, 64 at a time, and notes the blocks that are among the best so far;
// whenever a token's notes are full it drops those that fell behind and raises the bar for the rest of the sweep. Neighboring
// tokens then share a list of the blocks that any of them attends to, with a bit for each one that does. The incomplete block
// at a token's own position is always on the list.
//
// The attention is in rtc_kernels/qsa_attend_rdna.cuh.

#include "rtc_rdna3.cuh"
#include "rocm/qsa_prefill_args.cuh"

using namespace qsa;

RTC_INLINE u32 ballot(bool v) { return __builtin_amdgcn_ballot_w32(v); }
RTC_INLINE int lanes_before(u32 mask) { return __builtin_amdgcn_mbcnt_lo(mask, 0); }
RTC_INLINE float relu(float v) { return __builtin_fmaxf(v, 0.0f); }

RTC_INLINE int4_v put(int4_v a, int i, int v)
{
    return (int4_v) { i == 0 ? v : a.x, i == 1 ? v : a.y, i == 2 ? v : a.z, i == 3 ? v : a.w };
}

// ---- Selection ----

constexpr int SLACK = 128;                      // blocks beyond TOP that may stay when room is made
constexpr int KEY_STRIDE = INDEX_DIM + 8;       // keeps the lanes of a fragment read on different LDS banks
constexpr int SPAN = 4096;                      // blocks to a pass over the marks
constexpr int NO_SCORE = -1;                    // as the bits of a score, below all of them

extern "C" __global__ __launch_bounds__(THREADS) void qsa_select_rtc(const Selection a)
{
    constexpr int QUERIES = GROUP;
    constexpr int GROUPS = BLOCK_TOKENS / QUERIES;
    constexpr int GROUP_WARPS = QUERIES / WARP_TOKENS;
    constexpr int PER_WORD = 32 / QUERIES;      // blocks to a word of marks
    constexpr int WORDS = SPAN / PER_WORD;      // of a group
    constexpr int OWN = WORDS / (GROUP_WARPS * 32);
    __shared__ __attribute__((aligned(16))) union
    {
        rtc_half keys[PAGE_BLOCKS][KEY_STRIDE];
        u32 marks[GROUPS * WORDS];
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
        const uint4_v* p = (const uint4_v*) (a.q + ((u64) token * INDEX_HEADS + lane % INDEX_HEADS) * INDEX_DIM);
        uint4_v v[INDEX_DIM / 8];
        RTC_UNROLL
        for (int i = 0; i < INDEX_DIM / 8; ++i) v[i] = p[i];
        RTC_UNROLL
        for (int i = 0; i < INDEX_DIM / 16; ++i) q[i] = fragment(v[2 * i], v[2 * i + 1]);
    }

    // Of the four tokens, the same in all lanes: blocks to choose from, notes, and the bits of the score to beat
    const auto to_choose = [&] (int t) { return first + t < a.tokens ? (a.pos0 + first + t + 1) / RATIO : 0; };
    const int4_v complete = { to_choose(0), to_choose(1), to_choose(2), to_choose(3) };
    int4_v count = { 0, 0, 0, 0 }, bar = { NO_SCORE, NO_SCORE, NO_SCORE, NO_SCORE };
    int* const scores = a.scores + (u64) first * NOTES;
    int* const blocks = a.blocks + (u64) first * NOTES;

    uint4_v ahead[4];
    int next_page = a.table[0];
    const auto fetch = [&] (int page)
    {
        const uint4_v* p = (const uint4_v*) (a.keys + (u64) page * (PAGE_BLOCKS * INDEX_DIM)) + tid;
        RTC_UNROLL
        for (int i = 0; i < 4; ++i) ahead[i] = p[i * THREADS];
    };
    const auto stage = [&]
    {
        RTC_UNROLL
        for (int i = 0; i < 4; ++i) *(uint4_v*) &sh.keys[tid / 16 + i * (THREADS / 16)][tid % 16 * 8] = ahead[i];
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
            RTC_UNROLL
            for (int u = 0; u < 2; ++u)
            {
                const rtc_half* k = sh.keys[(round % 2 * 2 + u) * 16 + lane % 16];
                z[u] = float8_t{};
                RTC_UNROLL
                for (int i = 0; i < INDEX_DIM / 16; ++i) z[u] = wmma(q[i], lds_fragment(k + i * 16), z[u]);
            }
            const int block = round * 32 + lane;
            RTC_UNROLL
            for (int t = 0; t < WARP_TOKENS; ++t)
            {
                // Each half of the warp has two of the four heads: the lower one adds up keys 0-15, the upper one 16-31
                const float low = relu(z[0][2 * t]) + relu(z[0][2 * t + 1]), high = relu(z[1][2 * t]) + relu(z[1][2 * t + 1]);
                const float sum = (upper ? high : low) + rtc_permlanex16(upper ? low : high);
                const int score = __float_as_int(sum);
                const bool good = score > bar[t] && block < complete[t];
                const u32 m = ballot(good);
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
        u32 full = 0;
        RTC_UNROLL
        for (int t = 0; t < WARP_TOKENS; ++t) full |= (count[t] > (done ? TOP : NOTES - 32) ? 1u : 0u) << t;
        while (full)
        {
            const int t = __builtin_ctz(full);
            full &= full - 1;
            const int n = pick(count, t);
            int v[NOTES / 32];
            RTC_UNROLL
            for (int i = 0; i < NOTES / 32; ++i) v[i] = scores[t * NOTES + i * 32 + lane];
            float top = 0.0f;
            RTC_UNROLL
            for (int i = 0; i < NOTES / 32; ++i)
            {
                if (i * 32 + lane >= n) v[i] = NO_SCORE;
                top = __builtin_fmaxf(top, __int_as_float(max(v[i], 0)));
            }
            // At least TOP of the scores are lo or better, and fewer are hi or better
            int lo = max(pick(bar, t), 0);
            int hi = __builtin_amdgcn_readfirstlane(__float_as_int(xor_max<1, 32>(top))) + 1;
            int left = n, over = 0;
            #pragma nounroll
            while (left > (done ? TOP : TOP + SLACK) && hi - lo > 1)
            {
                const int mid = lo + (hi - lo) / 2;
                int c = 0;
                RTC_UNROLL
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
                RTC_UNROLL
                for (int i = 0; i < NOTES / 32; ++i)
                {
                    const bool tie = v[i] == lo;
                    const u32 m = ballot(tie);
                    if (tie && over + lanes_before(m) >= TOP) v[i] = NO_SCORE;
                    over += __popc(m);
                }
                left = TOP;
            }
            int b[NOTES / 32];
            RTC_UNROLL
            for (int i = 0; i < NOTES / 32; ++i) b[i] = blocks[t * NOTES + i * 32 + lane];
            int at = 0;
            RTC_UNROLL
            for (int i = 0; i < NOTES / 32; ++i)
            {
                const bool stays = v[i] >= lo;
                const u32 m = ballot(stays);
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
    RTC_UNROLL
    for (int t = 0; t < WARP_TOKENS; ++t)
        RTC_UNROLL
        for (int i = 0; i < TOP / 32; ++i)
        {
            const bool some = i * 32 + lane < count[t];
            const int b = blocks[t * NOTES + i * 32 + lane];
            mine[t][i] = some ? b : -1;
        }
    const int group = warp / GROUP_WARPS, member = warp % GROUP_WARPS * WARP_TOKENS;
    const int slot = warp % GROUP_WARPS * 32 + lane;            // of the group's lanes
    const int index = blockIdx.x * GROUPS + group;
    u32* const list = a.lists + (u64) index * LIST<QUERIES>;
    const int spans = (a.pos0 + end - 1) / RATIO / SPAN + 1;
    int total = 0;
    #pragma nounroll
    for (int span = 0; span < spans; ++span)
    {
        lds_barrier();
        RTC_UNROLL
        for (int i = 0; i < GROUPS * WORDS / THREADS; ++i) sh.marks[i * THREADS + tid] = 0;
        lds_barrier();
        const auto mark = [&] (int block, int token)
        {
            const u32 b = (u32) block - span * SPAN;
            if (b < SPAN) atomicOr(&sh.marks[group * WORDS + b / PER_WORD], 1u << (b % PER_WORD * QUERIES + member + token));
        };
        RTC_UNROLL
        for (int t = 0; t < WARP_TOKENS; ++t)
            RTC_UNROLL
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
        u32 w[OWN], any[OWN];
        int n = 0;
        RTC_UNROLL
        for (int i = 0; i < OWN; ++i)
        {
            w[i] = sh.marks[group * WORDS + slot * OWN + i];
            any[i] = w[i];
            RTC_UNROLL
            for (int s = QUERIES / 2; s > 0; s /= 2) any[i] |= any[i] >> s;
            any[i] &= QUERIES == 4 ? 0x11111111u : 0x01010101u;
            n += __popc(any[i]);
        }
        int at = n;
        RTC_UNROLL
        for (int o = 1; o < 32; o *= 2)
        {
            const int before = __shfl_up(at, o);
            if (lane >= o) at += before;
        }
        if (lane == 31) warp_total[warp] = at;
        lds_barrier();
        at += total - n;
        RTC_UNROLL
        for (int i = 0; i < GROUP_WARPS; ++i)
        {
            const int c = warp_total[group * GROUP_WARPS + i];
            if (i < warp % GROUP_WARPS) at += c;
            total += c;
        }
        RTC_UNROLL
        for (int i = 0; i < OWN; ++i)
        {
            const u32 place = (i * PER_WORD < PAGE_BLOCKS ? page0 : page1) * PAGE_BLOCKS + i * PER_WORD % PAGE_BLOCKS;
            u32 left = any[i];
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
