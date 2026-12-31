// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#include "weights_ahead.cuh"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/cuda/CUDAContext.h>
#include "../util.h"
#include "../util.cuh"

// Reading weights takes most of a decode step, and yet the memory idles for a good part of it: in kernels that compute more than
// they read, in the first and last microseconds of every launch, and between launches. A pass reads the same weights in the same
// order every time (but for routed experts). So its launches report what they read, and from the second pass on a kernel in a queue
// of its own goes through that list some megabytes ahead of them. What it reads stays in the last-level cache, from which a
// projection runs two to three times as fast as from DRAM.
//
// It follows the pass by the marks its launches leave as they start, passes over weights whose launch has started, and gives up
// once no mark has come for a while. The large kernels read their weights with streaming loads, which do not displace others from
// that cache.

namespace
{

constexpr int THREADS = 32;
constexpr size_t CHUNK = 16 << 10;              // what a warp reads at a time
constexpr int DEPTH = 4;                        // loads of 2 KB it has on their way: 16 warps with more slow the launches down
constexpr unsigned STRIDE = 1u << 20;           // marks of a pass, more than it has chunks
constexpr unsigned long long PATIENCE = 500000; // ticks of 10 ns

struct Shared
{
    unsigned position;                          // the last mark
    unsigned pad[31];
    unsigned stats[3];                          // chunks read and skipped, warps that gave up
};

struct Args
{
    const uint64_t* chunks;                     // their addresses, in the order of the pass
    Shared* shared;
    unsigned base;                              // of the pass's marks
    int first, end;                             // chunks to read
    int window;                                 // and how many of them ahead of the pass
};

// One value of every 64 bytes of a chunk, by loads that leave L2 alone (slc) but stay in the cache behind it. Up to DEPTH of a warp
// are on their way at a time, across chunks. Returns the pass's position as of the start of the chunk.
// Nothing uses the values, and the compiler does not know that they are still to come: the register they go to is one that this small
// kernel has no other use for
__device__ __forceinline__ unsigned read_chunk(uint64_t base, const unsigned* position)
{
    static_assert(CHUNK == 8 * THREADS * 64 && DEPTH <= 8);     // the position is there once 8 younger loads are all that is left
    uint32_t offset = threadIdx.x * 64, at;
    const uint32_t step = __builtin_amdgcn_readfirstlane(THREADS * 64);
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
__global__ __launch_bounds__(THREADS) void weights_ahead_kernel(Args a)
{
    const int W = gridDim.x;
    const auto* chunks = (const __attribute__((address_space(4))) uint64_t*) a.chunks;
    int next_chunk = -1;
    uint64_t next_base = 0;
    unsigned read = 0, skipped = 0, gave_up = 0;
    const auto position = [&]
    {
        return __builtin_amdgcn_readfirstlane((int) (__hip_atomic_load(&a.shared->position, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - a.base));
    };
    int at = position();
    for (int chunk = a.first + (int) blockIdx.x; chunk < a.end;)
    {
        if (chunk >= MAX(at, 0) + a.window)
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
                else if (__builtin_readsteadycounter() - since > PATIENCE) gave_up = 1;
            }
            while (!gave_up && chunk >= MAX(at, 0) + a.window);
            if (gave_up) break;
        }
        if (at > chunk)
        {
            // Its launch is under way: on to what comes after that
            const int behind = (at - chunk + W - 1) / W;
            chunk += behind * W;
            skipped += behind;
            continue;
        }
        // Scalar loads do not wait for the others on their way. The next address comes while this chunk does
        const uint64_t base = chunk == next_chunk ? next_base : chunks[chunk];
        next_chunk = MIN(chunk + W, a.end - 1);
        next_base = chunks[next_chunk];
        at = (int) (read_chunk(base, &a.shared->position) - a.base);
        ++read;
        chunk += W;
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if (threadIdx.x == 0)
    {
        atomicAdd(&a.shared->stats[0], read);
        atomicAdd(&a.shared->stats[1], skipped);
        atomicAdd(&a.shared->stats[2], gave_up);
    }
}

struct Pass
{
    std::vector<WeightsRange> ranges, seen;             // what the table has, and what the pass under way has read so far
    std::vector<uint64_t> chunks;                       // of the ranges
    std::unordered_map<const void*, unsigned> ends;     // chunks up to the end of a range
    int64_t next = 0;                                   // the pass that came after it
    unsigned version = 0;                               // of the ranges
    uint64_t* table = nullptr;                          // on the device: the chunks, then the first ones of the next pass
    size_t room = 0;
    int tail = 0;
    std::pair<int64_t, unsigned> tail_of = {0, 0};      // pass and version
    unsigned table_version = 0;
    int table_window = 0;
};

struct Device
{
    std::map<int64_t, Pass> passes;
    int64_t current = 0;
    unsigned base = 0;
    int reads = 0;                                      // of the pass under way
    cudaStream_t stream = nullptr;
    Shared* shared = nullptr;
    std::pair<int64_t, unsigned> covered = {0, 0};      // the pass whose start the last launch has read, too
    int covered_chunks = 0;
    int64_t launches = 0, tables = 0;
    int suits = -1;                                     // whether the reads are on by default, -1: not known yet
};

std::mutex mu;
Device devices[32];
int setting = [] { const char* e = std::getenv("EXL3_WEIGHTS_AHEAD"); return e && *e ? (int) (std::strcmp(e, "0") != 0) : -1; }();
int window_chunks = (12 << 20) / CHUNK, warps = 16;

void set_ranges(Pass& p)
{
    p.ranges.swap(p.seen);
    p.chunks.clear();
    p.ends.clear();
    for (const WeightsRange& r : p.ranges)
    {
        // Whole chunks, the last one aligned to the end; what is smaller than one is left to its launch
        const uint64_t first = (uint64_t) r.data, end = first + r.bytes;
        if (r.bytes >= CHUNK)
        {
            for (uint64_t at = first; at + CHUNK <= end; at += CHUNK) p.chunks.push_back(at);
            if (r.bytes % CHUNK >= 4096) p.chunks.push_back((end - CHUNK) / 64 * 64);
        }
        p.ends[r.data] = (unsigned) p.chunks.size();
    }
    ++p.version;
}

// The table of a pass, which only passes that change need again
void build_table(Device& d, Pass& p)
{
    const auto it = d.passes.find(p.next);
    const std::pair<int64_t, unsigned> tail_of = it == d.passes.end() ? std::make_pair((int64_t) 0, 0u) : std::make_pair(p.next, it->second.version);
    if (p.table && p.table_version == p.version && p.tail_of == tail_of && p.table_window == window_chunks) return;
    std::vector<uint64_t> all = p.chunks;
    p.tail = tail_of.first ? (int) std::min(it->second.chunks.size(), (size_t) window_chunks) : 0;
    if (p.tail) all.insert(all.end(), it->second.chunks.begin(), it->second.chunks.begin() + p.tail);
    cuda_check(cudaStreamSynchronize(d.stream));
    if (p.room < all.size())
    {
        if (p.table) cuda_check(cudaFree(p.table));
        p.room = all.size() + 1024;
        cuda_check(cudaMalloc(&p.table, p.room * sizeof(uint64_t)));
    }
    cuda_check(cudaMemcpy(p.table, all.data(), all.size() * sizeof(uint64_t), cudaMemcpyHostToDevice));
    p.tail_of = tail_of;
    p.table_version = p.version;
    p.table_window = window_chunks;
    ++d.tables;
}

void launch(Device& d, int64_t id, Pass& p)
{
    if (p.chunks.empty() || p.chunks.size() + window_chunks >= STRIDE) return;
    if (!d.shared)
    {
        cuda_check(cudaMalloc(&d.shared, sizeof(Shared)));
        cuda_check(cudaMemset(d.shared, 0, sizeof(Shared)));
        cuda_check(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking));
    }
    build_table(d, p);
    Args a;
    a.chunks = p.table;
    a.shared = d.shared;
    a.base = d.base;
    a.first = d.covered == std::make_pair(id, p.version) ? d.covered_chunks : 0;
    a.end = (int) p.chunks.size() + p.tail;
    a.window = window_chunks;
    weights_ahead_kernel<<<warps, THREADS, 0, d.stream>>>(a);
    cuda_check(cudaPeekAtLastError());
    d.covered = p.tail_of;
    d.covered_chunks = p.tail;
    ++d.launches;
}

// By default for Strix Halo, whose last-level cache of 32 MB holds the window: where they were measured to help
bool enabled(int device)
{
    if (setting >= 0) return setting;
    int& suits = devices[device].suits;
    if (suits < 0)
    {
        const char* arch = at::cuda::getDeviceProperties(device)->gcnArchName;
        suits = !std::strncmp(arch, "gfx1151", 7) && (arch[7] == 0 || arch[7] == ':');
    }
    return suits;
}

bool same(const std::vector<WeightsRange>& a, const std::vector<WeightsRange>& b)
{
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](const WeightsRange& x, const WeightsRange& y) { return x.data == y.data && x.bytes == y.bytes; });
}

}  // namespace

int weights_ahead_enable(int on)
{
    std::lock_guard<std::mutex> lock(mu);
    return std::exchange(setting, on < 0 ? -1 : on != 0);
}

void weights_ahead_begin(int device, int64_t pass)
{
    if (device < 0 || device >= 32) return;
    std::lock_guard<std::mutex> lock(mu);
    Device& d = devices[device];
    const bool on = enabled(device);
    if (d.current)
    {
        Pass& last = d.passes[d.current];
        if (on && !last.seen.empty() && !same(last.seen, last.ranges)) set_ranges(last);
        last.seen.clear();
        if (pass) last.next = pass;
    }
    d.current = on ? pass : 0;
    d.reads = 0;
    d.base += STRIDE;
}

bool weights_ahead_active(int device)
{
    std::lock_guard<std::mutex> lock(mu);
    return device >= 0 && device < 32 && devices[device].current;
}

WeightsMark weights_ahead_read(int device, const WeightsRange* r, int count)
{
    if (device < 0 || device >= 32 || count < 1) return {};
    std::lock_guard<std::mutex> lock(mu);
    Device& d = devices[device];
    if (!d.current) return {};
    Pass& p = d.passes[d.current];
    p.seen.insert(p.seen.end(), r, r + count);
    // The last launch has read the first of these weights already: the pass itself comes first
    if (++d.reads == 3)
    {
        const c10::cuda::CUDAGuard guard(device);
        launch(d, d.current, p);
    }
    const auto at = p.ends.find(r[count - 1].data);
    if (at == p.ends.end() || !d.shared) return {};
    return {&d.shared->position, d.base + at->second};
}

void weights_ahead_drop(int64_t pass)
{
    std::lock_guard<std::mutex> lock(mu);
    for (int i = 0; i < 32; ++i)
    {
        Device& d = devices[i];
        const auto it = d.passes.find(pass);
        if (it == d.passes.end()) continue;
        if (d.stream)
        {
            const c10::cuda::CUDAGuard guard(i);
            cudaStreamSynchronize(d.stream);
            if (it->second.table) cudaFree(it->second.table);
        }
        d.passes.erase(it);
        if (d.current == pass) d.current = 0;
        // Tables with this pass's first weights behind their own
        for (auto& other : d.passes)
            if (other.second.next == pass) other.second.next = 0;
    }
}

void weights_ahead_config(int megabytes, int _warps)
{
    std::lock_guard<std::mutex> lock(mu);
    window_chunks = (int) (((size_t) megabytes << 20) / CHUNK);
    warps = _warps;
    for (Device& d : devices) d.covered = {0, 0};
}

void weights_ahead_stats(int device, int64_t (&s)[5])
{
    std::lock_guard<std::mutex> lock(mu);
    Device& d = devices[device];
    for (int64_t& v : s) v = 0;
    if (!d.shared) return;
    const c10::cuda::CUDAGuard guard(device);
    cuda_check(cudaStreamSynchronize(d.stream));
    unsigned v[3];
    cuda_check(cudaMemcpy(v, d.shared->stats, sizeof(v), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 3; ++i) s[i] = v[i];
    s[3] = d.launches;
    s[4] = d.tables;
    cuda_check(cudaMemset(d.shared->stats, 0, sizeof(v)));
}
