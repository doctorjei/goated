// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

// Reading weights takes most of a decode step, and yet the memory idles for a good part of it: in kernels that compute more than
// they read, in the first and last microseconds of every launch, and between launches. A pass reads the same weights in the same
// order every time (but for routed experts). So its launches report what they read, and from the second pass on a kernel in a queue
// of its own goes through that list some megabytes ahead of them. What it reads stays in the last-level cache, from which a
// projection runs two to three times as fast as from DRAM.
//
// It follows the pass by the marks its launches leave as they start, passes over weights whose launch has started, and gives up
// once no mark has come for a while. The large kernels read their weights with streaming loads, which do not displace others from
// that cache.

#include "rtc_rdna3.cuh"
#include "rocm/weights_ahead_args.cuh"

constexpr int DEPTH = 4;                        // loads of 2 KB it has on their way: 16 warps with more slow the launches down
constexpr unsigned long long PATIENCE = 500000; // ticks of 10 ns

// One value of every 64 bytes of a chunk, by loads that leave L2 alone (slc) but stay in the cache behind it. Up to DEPTH of a warp
// are on their way at a time, across chunks. Returns the pass's position as of the start of the chunk.
// Nothing uses the values, and the compiler does not know that they are still to come: the register they go to is one that this small
// kernel has no other use for
RTC_INLINE unsigned read_chunk(u64 base, const unsigned* position)
{
    static_assert(WEIGHTS_AHEAD_CHUNK == 8 * WEIGHTS_AHEAD_THREADS * 64 && DEPTH <= 8);     // the position is there once 8 younger loads are all that is left
    u32 offset = threadIdx.x * 64, at;
    const u32 step = __builtin_amdgcn_readfirstlane(WEIGHTS_AHEAD_THREADS * 64);
    asm volatile(
        "v_mov_b32_e32 v21, 0\n\t"
        "global_load_b32 v21, v21, %[position] glc\n\t"
        ".rept 8\n\t"
        "s_waitcnt vmcnt(%[before])\n\t"
        "global_load_b32 v20, %[offset], %[base] slc\n\t"
        "v_add_nc_u32 %[offset], %[step], %[offset]\n\t"
        ".endr\n\t"
        "v_readfirstlane_b32 %[at], v21"
        : [at] "=&s"(at), [offset] "+&v"(offset)
        : [base] "s"(base), [position] "s"(position), [step] "s"(step), [before] "i"(DEPTH - 1)
        : "v20", "v21", "memory");
    return at;
}

// Warp w of W reads the chunks w, w + W, w + 2 W, ...
extern "C" __global__ __launch_bounds__(WEIGHTS_AHEAD_THREADS) void weights_ahead_rtc(WeightsAhead a)
{
    const int W = gridDim.x;
    const auto* chunks = (const __attribute__((address_space(4))) u64*) a.chunks;
    int next_chunk = -1;
    u64 next_base = 0;
    bool gave_up = false;
    const auto position = [&]
    {
        return __builtin_amdgcn_readfirstlane((int) (__hip_atomic_load(&a.shared->position, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - a.base));
    };
    int at = position();
    for (int chunk = a.first + (int) blockIdx.x; chunk < a.end;)
    {
        if (chunk >= RTC_MAX(at, 0) + WEIGHTS_AHEAD_WINDOW)
        {
            unsigned long long since = __builtin_readsteadycounter();
            do
            {
                __builtin_amdgcn_s_sleep(8);
                const int now = position();
                if (now != at)
                {
                    at = now;
                    since = __builtin_readsteadycounter();
                }
                else if (__builtin_readsteadycounter() - since > PATIENCE) gave_up = true;
            }
            while (!gave_up && chunk >= RTC_MAX(at, 0) + WEIGHTS_AHEAD_WINDOW);
            if (gave_up) break;
        }
        if (at > chunk)
        {
            // Its launch is under way: on to what comes after that
            const int behind = (at - chunk + W - 1) / W;
            chunk += behind * W;
            continue;
        }
        // Scalar loads do not wait for the others on their way. The next address comes while this chunk does
        const u64 base = chunk == next_chunk ? next_base : chunks[chunk];
        next_chunk = RTC_MIN(chunk + W, a.end - 1);
        next_base = chunks[next_chunk];
        at = (int) (read_chunk(base, &a.shared->position) - a.base);
        chunk += W;
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
}
