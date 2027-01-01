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
#include <ATen/cuda/CUDAContext.h>
#include "../gpu_guard.h"
#include "../util.h"
#include "../rtc_kernel.h"

namespace
{

constexpr int WARPS = 16;
constexpr unsigned STRIDE = 1u << 20;           // marks of a pass, more than it has chunks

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
};

struct Device
{
    std::map<int64_t, Pass> passes;
    int64_t current = 0;
    unsigned base = 0;
    int reads = 0;                                      // of the pass under way
    cudaStream_t stream = nullptr;
    WeightsShared* shared = nullptr;
    std::pair<int64_t, unsigned> covered = {0, 0};      // the pass whose start the last launch has read, too
    int covered_chunks = 0;
    int suits = -1;                                     // whether the reads are on by default, -1: not known yet
};

std::mutex mu;
Device devices[32];
int setting = [] { const char* e = std::getenv("EXL3_WEIGHTS_AHEAD"); return e && *e ? (int) (std::strcmp(e, "0") != 0) : -1; }();

void set_ranges(Pass& p)
{
    p.ranges.swap(p.seen);
    p.chunks.clear();
    p.ends.clear();
    for (const WeightsRange& r : p.ranges)
    {
        // Whole chunks, the last one aligned to the end; what is smaller than one is left to its launch
        const uint64_t first = (uint64_t) r.data, end = first + r.bytes;
        if (r.bytes >= WEIGHTS_AHEAD_CHUNK)
        {
            for (uint64_t at = first; at + WEIGHTS_AHEAD_CHUNK <= end; at += WEIGHTS_AHEAD_CHUNK) p.chunks.push_back(at);
            if (r.bytes % WEIGHTS_AHEAD_CHUNK >= 4096) p.chunks.push_back((end - WEIGHTS_AHEAD_CHUNK) / 64 * 64);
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
    if (p.table && p.table_version == p.version && p.tail_of == tail_of) return;
    std::vector<uint64_t> all = p.chunks;
    p.tail = tail_of.first ? (int) std::min(it->second.chunks.size(), (size_t) WEIGHTS_AHEAD_WINDOW) : 0;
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
}

void launch(int device, Device& d, int64_t id, Pass& p)
{
    if (p.chunks.empty() || p.chunks.size() + WEIGHTS_AHEAD_WINDOW >= STRIDE) return;
    if (!d.shared)
    {
        cuda_check(cudaMalloc(&d.shared, sizeof(WeightsShared)));
        cuda_check(cudaMemset(d.shared, 0, sizeof(WeightsShared)));
        cuda_check(cudaStreamCreateWithFlags(&d.stream, cudaStreamNonBlocking));
    }
    build_table(d, p);
    WeightsAhead a;
    a.chunks = p.table;
    a.shared = d.shared;
    a.base = d.base;
    a.first = d.covered == std::make_pair(id, p.version) ? d.covered_chunks : 0;
    a.end = (int) p.chunks.size() + p.tail;
    static const char* name = "weights_ahead_rtc";
    void* args[] = { &a };
    rtc_get_or_compile(device, name, {"rtc_kernels/weights_ahead_rdna.cuh"}, name, {}, {}, WEIGHTS_AHEAD_THREADS, 1, 1)->launch(WARPS, 1, 1, args, d.stream);
    d.covered = p.tail_of;
    d.covered_chunks = p.tail;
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
        const Exl3DeviceGuard guard(device);
        launch(device, d, d.current, p);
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
            const Exl3DeviceGuard guard(i);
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
