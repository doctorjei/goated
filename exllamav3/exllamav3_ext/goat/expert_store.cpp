// Copyright (c) 2026 Jei Blanchard and, for what comes from Gufo as described in expert_store.hpp, the gufo contributors. MIT
// License

#include <torch/extension.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include "expert_store.hpp"

namespace
{

// Uses decay with this half-life, in tokens of the layer's clock. A pass counts at most USE_CAP uses of an expert and advances the
// clock by at most CLOCK_ROWS. An expert may stay unused for longer the more often it was used: the slot with the largest age /
// 2^floor(log2(uses)) goes first.
constexpr double HALF_LIFE = 2048.0, MAX_CLASS = 7.0;
constexpr uint32_t USE_CAP = 4;
constexpr int64_t CLOCK_ROWS = 16;
// Longer passes than this only bring experts into a full cache if their last RECENT_ROWS tokens route to them, or many tokens do
constexpr int64_t RECENT_ROWS = 16, NARROW_ROWS = 2048;
// From this many tokens on a pass is expected to route to every expert of the next layer
constexpr int64_t SWEEP_ROWS = 1024;
constexpr size_t VICTIMS = 128;
constexpr uint64_t VICTIMS_TICKS = 512;
constexpr int LANE_BUFFERS = 3;
constexpr size_t SPARES = 32;

void ok(cudaError_t e, const char* what)
{
    TORCH_CHECK(e == cudaSuccess, "goat expert store: ", what, " failed: ", cudaGetErrorString(e));
}

double seconds_since(std::chrono::steady_clock::time_point t)
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

double protect_of(double uses)
{
    return uses < 1.0 ? 1.0 : std::exp2(std::min(MAX_CLASS, std::floor(std::log2(uses))));
}

std::intptr_t open_file(const std::string& path)
{
#if defined(_WIN32)
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    return h == INVALID_HANDLE_VALUE ? -1 : (std::intptr_t) h;
#else
    return open(path.c_str(), O_RDONLY | O_CLOEXEC);
#endif
}

void close_file(std::intptr_t file)
{
#if defined(_WIN32)
    CloseHandle((HANDLE) file);
#else
    close((int) file);
#endif
}

// Start reading a range, so that the drive has more to do at a time than there are threads
void read_soon(std::intptr_t file, int64_t bytes, int64_t offset)
{
#if defined(__linux__)
    posix_fadvise((int) file, (off_t) offset, (off_t) bytes, POSIX_FADV_WILLNEED);
#endif
}

bool read_file(std::intptr_t file, uint8_t* dst, int64_t bytes, int64_t offset)
{
    while (bytes > 0)
    {
#if defined(_WIN32)
        OVERLAPPED o{};
        o.Offset = (DWORD) offset;
        o.OffsetHigh = (DWORD) (offset >> 32);
        DWORD n = 0;
        if (!ReadFile((HANDLE) file, dst, (DWORD) std::min<int64_t>(bytes, 1 << 30), &n, &o) || n == 0) return false;
#else
        const ssize_t n = pread((int) file, dst, (size_t) bytes, (off_t) offset);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
#endif
        dst += n;
        bytes -= n;
        offset += n;
    }
    return true;
}

} // namespace

struct GoatExpertStore::Lane
{
    at::Tensor buffers;
    cudaStream_t stream = nullptr;
    cudaEvent_t events[LANE_BUFFERS] = {}, last = nullptr;
    cudaEvent_t host_events[2] = {}, last_host = nullptr;   // of copies from host_, which need no buffer
    int next = 0, next_host = 0;
};

GoatExpertStore::GoatExpertStore(
    int device, int64_t experts, int64_t experts_per_token, std::vector<std::vector<int64_t>> slab_bytes, int64_t cache_bytes,
    at::Tensor host, int threads)
    : device_(device), experts_(experts), used_(experts_per_token), layers_((int64_t) slab_bytes.size()), slab_bytes_(std::move(slab_bytes))
{
    TORCH_CHECK(experts_ > 0 && used_ > 0 && used_ <= experts_ && layers_ > 0, "goat expert store: bad shape");
    for (const auto& s : slab_bytes_)
    {
        TORCH_CHECK(s.size() == 3, "goat expert store: three slabs per expert expected");
        expert_bytes_.push_back(s[0] + s[1] + s[2]);
        slot_bytes_ = std::max(slot_bytes_, expert_bytes_.back());
    }
    const c10::cuda::CUDAGuard guard(at::Device(at::kCUDA, device_));
    const auto on_device = at::TensorOptions().device(at::Device(at::kCUDA, device_));
    const int64_t slots = std::min(cache_bytes / slot_bytes_, layers_ * experts_);
    // A layer's hits are never evicted for its misses, so that a decode step needs no stage
    TORCH_CHECK(slots >= std::min(experts_, RECENT_ROWS * used_), "goat expert store: the cache is too small");
    cache_ = at::empty({slots, slot_bytes_}, on_device.dtype(at::kByte));
    table_ = at::zeros({layers_, 3, experts_}, on_device.dtype(at::kLong));
    table_host_ = at::zeros({layers_, 3, experts_}, at::TensorOptions().dtype(at::kLong)).pin_memory();
    entries_.resize(layers_ * experts_);
    slots_.resize(slots);
    for (int64_t i = 0; i < slots; ++i) free_.push_back((int32_t) i);
    slot_swap_.resize(slots);
    if (host.defined() && host.numel())
    {
        TORCH_CHECK(host.device().is_cpu() && host.is_pinned() && host.is_contiguous() && host.dtype() == at::kByte && host.dim() == 2
                    && host.size(1) == slot_bytes_, "goat expert store: bad host memory");
        host_ = std::move(host);
        const int64_t n = host_.size(0);
        host_owner_.assign(n, NONE);
        host_swap_.resize(n);
        in_doubles_.resize(n);
        for (int64_t i = n; i-- > 0;) free_host_.push_back((int32_t) i);
        // With all of them in either place nothing ever goes out
        if (std::max(n, slots) < layers_ * experts_) spares_ = std::min<size_t>(SPARES, slots / 8);
    }
    clock_.resize(layers_);
    sources_.resize(layers_);
    counts_.resize(experts_);
    recent_.resize(experts_);
    resident_.resize(experts_);
    ahead_row_.resize(experts_);
    ok(cudaEventCreateWithFlags(&routes_ready_, cudaEventDisableTiming), "cudaEventCreate");
    for (auto& e : out_done_) ok(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate");
    ok(cudaStreamCreateWithFlags(&out_, cudaStreamNonBlocking), "cudaStreamCreate");
    for (int i = 0; i <= std::max(threads, 0); ++i)
    {
        auto lane = std::make_unique<Lane>();
        ok(cudaStreamCreateWithFlags(&lane->stream, cudaStreamNonBlocking), "cudaStreamCreate");
        for (auto& e : lane->events) ok(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate");
        for (auto& e : lane->host_events) ok(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate");
        lane->buffers = at::empty({LANE_BUFFERS, slot_bytes_}, at::TensorOptions().dtype(at::kByte).pinned_memory(true));
        lanes_.push_back(std::move(lane));
    }
    for (size_t i = 1; i < lanes_.size(); ++i) readers_.emplace_back([this, i] { reader(*lanes_[i]); });
}

GoatExpertStore::~GoatExpertStore()
{
    if (ahead_) ahead_->next = ahead_->copies.size();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    work_.notify_all();
    for (auto& t : readers_) t.join();
    // No exceptions from here, and none of the tensors may go while the device still uses them
    int previous = 0;
    cudaGetDevice(&previous);
    cudaSetDevice(device_);
    cudaDeviceSynchronize();
    for (auto& lane : lanes_)
    {
        for (auto& e : lane->events) cudaEventDestroy(e);
        for (auto& e : lane->host_events) cudaEventDestroy(e);
        cudaStreamDestroy(lane->stream);
    }
    cudaEventDestroy(routes_ready_);
    for (auto& e : out_done_) cudaEventDestroy(e);
    cudaStreamDestroy(out_);
    cudaSetDevice(previous);
    for (auto& f : files_) close_file(f.second);
}

void GoatExpertStore::load(int64_t layer, const std::string& path, std::vector<int64_t> offsets)
{
    TORCH_CHECK(layer >= 0 && layer < layers_ && offsets.size() == 3, "goat expert store: bad layer or offsets");
    unload(layer);
    const c10::cuda::CUDAGuard guard(at::Device(at::kCUDA, device_));
    if (!files_.count(path))
    {
        const auto f = open_file(path);
        TORCH_CHECK(f != -1, "goat expert store: cannot open ", path);
        files_[path] = f;
    }
    sources_[layer] = Source{files_[path], std::move(offsets)};
    const auto share = [&](int64_t total) { return total * (layer + 1) / layers_ - total * layer / layers_; };
    const int64_t host = std::min({experts_, host_.defined() ? share(host_.size(0)) : 0, (int64_t) free_host_.size()});
    const int64_t room = std::max<int64_t>(0, (int64_t) free_.size() - (int64_t) spares_);
    const int64_t slots = std::min({experts_ - host, share((int64_t) (slots_.size() - spares_)), room});
    auto job = std::make_shared<Job>();
    job->layer = layer;
    for (int64_t e = 0; e < host + slots; ++e)
    {
        Entry& x = entry(layer, e);
        if (e < host)
        {
            x.host = free_host_.back();
            free_host_.pop_back();
            host_owner_[x.host] = layer * experts_ + e;
            for (int p = 0; p < 3; ++p) job->copies.push_back({(int32_t) e, host_data(x.host), true, p});
        }
        else
        {
            x.slot = free_.front();
            free_.pop_front();
            slots_[x.slot] = Slot{(int32_t) layer, (int32_t) e};
            for (int p = 0; p < 3; ++p) job->copies.push_back({(int32_t) e, slot_data(x.slot), false, p});
        }
    }
    if (job->copies.empty()) return;
    publish(job);
    wait(job);
}

void GoatExpertStore::unload(int64_t layer)
{
    if (sources_.at(layer).file == -1) return;
    const c10::cuda::CUDAGuard guard(at::Device(at::kCUDA, device_));
    if (ahead_) wait(ahead_);
    ahead_ = nullptr;
    ok(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
    for (int64_t e = 0; e < experts_; ++e)
    {
        Entry& x = entry(layer, e);
        if (x.slot != NONE)
        {
            slots_[x.slot] = Slot{};
            free_.push_back(x.slot);
        }
        if (x.host != NONE)
        {
            host_owner_[x.host] = NONE;
            free_host_.push_back(x.host);
        }
        x = Entry{};
    }
    victims_.clear();
    host_victims_.clear();
    next_victim_ = next_host_victim_ = 0;
    clock_[layer] = 0;
    sources_[layer] = Source{};
}

// An expert leaves its slot, which nothing reads any more. If it is not in host memory it goes there, in place of one with a slot
void GoatExpertStore::drop(int64_t layer, int64_t e)
{
    Entry& x = entry(layer, e);
    const int32_t slot = x.slot;
    const double score = keep(layer, e);
    x.slot = NONE;
    slots_[slot] = Slot{};
    if (x.host != NONE || !host_.defined()) return;
    int32_t h = NONE;
    if (!free_host_.empty())
    {
        h = free_host_.back();
        free_host_.pop_back();
    }
    while (h == NONE && !doubles_.empty())
    {
        const int32_t d = doubles_.front();
        doubles_.pop_front();
        in_doubles_[d] = false;
        if (host_owner_[d] == NONE) continue;
        Entry& owner = entries_[host_owner_[d]];
        if (owner.host != d || owner.slot == NONE) continue;
        owner.host = NONE;
        h = d;
    }
    if (h == NONE) h = evict_host(score);
    if (h == NONE) return;      // it has to be read again
    // Copies out of h may be on their way. The one into the slot is over: experts of this pass are not dropped
    if (lanes_[0]->last_host) ok(cudaStreamWaitEvent(out_, lanes_[0]->last_host, 0), "cudaStreamWaitEvent");
    ok(cudaMemcpyAsync(host_data(h), slot_data(slot), expert_bytes_[layer], cudaMemcpyDeviceToHost, out_), "cudaMemcpyAsync");
    out_open_ = true;
    x.host = h;
    host_owner_[h] = layer * experts_ + e;
    slot_swap_[slot] = host_swap_[h] = swaps_;
    bytes_out_ += (double) expert_bytes_[layer];
}

// With no room for all experts: the host memory of the one that deserves it least, if that is less than `score`. It has to be read again
int32_t GoatExpertStore::evict_host(double score)
{
    const auto lower = [](const Victim& a, const Victim& b) { return a.score < b.score; };
    for (bool rebuilt = false;; rebuilt = true)
    {
        if (rebuilt || host_victims_built_ == 0 || tick_ - host_victims_built_ >= VICTIMS_TICKS)
        {
            host_victims_.clear();
            next_host_victim_ = 0;
            host_victims_built_ = tick_;
            for (size_t h = 0; h < host_owner_.size(); ++h)
            {
                if (host_owner_[h] == NONE) continue;
                const Entry& o = entries_[host_owner_[h]];
                const int32_t l = (int32_t) (host_owner_[h] / experts_), e = (int32_t) (host_owner_[h] % experts_);
                // Those of this pass may be waiting for their copy
                if (o.host == (int32_t) h && o.slot == NONE && o.last != tick_) host_victims_.push_back({keep(l, e), (int32_t) h, l, e, o.last});
            }
            const size_t n = std::min(VICTIMS, host_victims_.size());
            std::partial_sort(host_victims_.begin(), host_victims_.begin() + n, host_victims_.end(), lower);
            host_victims_.resize(n);
            rebuilt = true;
        }
        while (next_host_victim_ < host_victims_.size())
        {
            const Victim& v = host_victims_[next_host_victim_];
            Entry& o = entry(v.layer, v.expert);
            if (o.host != v.slot || o.slot != NONE || o.last != v.last)
            {
                ++next_host_victim_;
                continue;
            }
            if (v.score >= score) return NONE;
            ++next_host_victim_;
            o.host = NONE;
            return v.slot;
        }
        if (rebuilt) return NONE;
    }
}

void GoatExpertStore::add_double(int32_t host)
{
    if (host == NONE || !spares_ || in_doubles_[host]) return;
    in_doubles_[host] = true;
    doubles_.push_back(host);
}

void GoatExpertStore::close_swaps()
{
    if (!out_open_) return;
    ok(cudaEventRecord(out_done_[swaps_++ % OUT_EVENTS], out_), "cudaEventRecord");
    out_open_ = false;
}

// Have a stream wait for the experts on their way out before it uses a slot or host memory that batch `swap` was the last to touch
void GoatExpertStore::order_after_swaps(cudaStream_t stream, uint64_t swap, uint64_t& seen)
{
    if (swap <= seen) return;
    if (swap == swaps_) close_swaps();
    // The event of an old batch may be that of a later one by now, which comes after it
    ok(cudaStreamWaitEvent(stream, out_done_[swap % OUT_EVENTS], 0), "cudaStreamWaitEvent");
    seen = swap;
}

uint8_t* GoatExpertStore::host_data(int32_t host) const { return host_.data_ptr<uint8_t>() + host * slot_bytes_; }

uint8_t* GoatExpertStore::slot_data(int32_t slot) const { return cache_.data_ptr<uint8_t>() + slot * slot_bytes_; }

// How much an expert deserves its slot. While a pass is at one layer, the later layers' are its next work, so they count as used
// one clock step later.
double GoatExpertStore::keep(int64_t layer, int64_t e)
{
    const Entry& x = entry(layer, e);
    uint64_t age = clock_[layer] - x.used_at;
    if (layer > pending_layer_) age -= std::min<uint64_t>(age, (uint64_t) std::min(rows_, CLOCK_ROWS));
    return -(double) age / x.protect;
}

void GoatExpertStore::rebuild_victims(int64_t skip_layer)
{
    victims_.clear();
    next_victim_ = 0;
    victims_built_ = tick_;
    victims_layer_ = pending_layer_;
    const auto lower = [](const Victim& a, const Victim& b) { return a.score < b.score; };
    for (size_t i = 0; i < slots_.size(); ++i)
    {
        const Slot& s = slots_[i];
        if (s.layer == NONE || (s.layer == skip_layer && resident_[s.expert])) continue;
        const Victim v{keep(s.layer, s.expert), (int32_t) i, s.layer, s.expert, entry(s.layer, s.expert).last};
        if (victims_.size() == VICTIMS)
        {
            if (!(v.score < victims_.front().score)) continue;
            std::pop_heap(victims_.begin(), victims_.end(), lower);
            victims_.back() = v;
        }
        else victims_.push_back(v);
        std::push_heap(victims_.begin(), victims_.end(), lower);
    }
    std::sort(victims_.begin(), victims_.end(), lower);
}

int32_t GoatExpertStore::evict(int64_t layer)
{
    for (int rebuilt = 0;;)
    {
        if (!rebuilt && (victims_built_ == 0 || tick_ - victims_built_ >= VICTIMS_TICKS || next_victim_ >= victims_.size()
                         || (rows_ > RECENT_ROWS && victims_layer_ != layer)))
        {
            rebuild_victims(NONE);
            rebuilt = 1;
        }
        while (next_victim_ < victims_.size())
        {
            const Victim& v = victims_[next_victim_++];
            const Slot s = slots_[v.slot];
            // Taken over or used since the list was made, or read by this pass
            if (s.layer != v.layer || s.expert != v.expert || entry(s.layer, s.expert).last != v.last
                || (s.layer == layer && resident_[s.expert])) continue;
            const int32_t slot = v.slot;
            drop(s.layer, s.expert);
            return slot;
        }
        if (rebuilt == 2) return NONE;
        if (rebuilt == 1)
        {
            // The whole list may have been experts this pass reads
            rebuild_victims(layer);
            rebuilt = 2;
        }
    }
}

int32_t GoatExpertStore::acquire(int64_t layer, bool allow_evict)
{
    if (free_.size() > (allow_evict ? 0 : spares_))
    {
        const int32_t s = free_.front();
        free_.pop_front();
        return s;
    }
    return allow_evict ? evict(layer) : NONE;
}

// Rows of a stage half that no queued work uses
uint8_t* GoatExpertStore::stage_rows(int half, int64_t rows)
{
    auto& t = stage_[half];
    if (!t.defined() || t.size(0) < rows)
    {
        t = at::Tensor();
        rows = std::min((rows + 31) / 32 * 32, experts_);
        t = at::empty({rows, slot_bytes_}, at::TensorOptions().dtype(at::kByte).device(at::Device(at::kCUDA, device_)));
        // The allocator hands out memory that work queued on the stream may still use. Other streams write to this
        ok(cudaStreamSynchronize(c10::cuda::getCurrentCUDAStream(device_).stream()), "cudaStreamSynchronize");
    }
    return t.data_ptr<uint8_t>();
}

void GoatExpertStore::drain(Job& job, Lane& lane)
{
    const Source& source = sources_[job.layer];
    const auto& slabs = slab_bytes_[job.layer];
    for (;;)
    {
        const size_t i = job.next.fetch_add(1);
        if (i >= job.copies.size()) return;
        const Copy& c = job.copies[i];
        const int b = lane.next;
        const int64_t bytes = slabs[c.slab], at = std::accumulate(slabs.begin(), slabs.begin() + c.slab, (int64_t) 0);
        uint8_t* buffer = c.to_host ? c.dst + at : lane.buffers.data_ptr<uint8_t>() + b * slot_bytes_;
        bool good = !job.failed && (c.to_host || cudaEventSynchronize(lane.events[b]) == cudaSuccess);
        good = good && read_file(source.file, buffer, bytes, source.offsets[c.slab] + c.expert * bytes);
        if (!c.to_host)
            good = good && cudaMemcpyAsync(c.dst + at, buffer, bytes, cudaMemcpyHostToDevice, lane.stream) == cudaSuccess
                && cudaEventRecord(lane.events[b], lane.stream) == cudaSuccess;
        if (good && !c.to_host)
        {
            lane.last = lane.events[b];
            lane.next = (b + 1) % LANE_BUFFERS;
        }
        if (!good) job.failed = true;
        if (job.done.fetch_add(1) + 1 == job.copies.size())
        {
            std::lock_guard<std::mutex> lock(mutex_);
            finished_.notify_all();
        }
    }
}

void GoatExpertStore::reader(Lane& lane)
{
    cudaSetDevice(device_);
    std::shared_ptr<Job> seen;
    for (;;)
    {
        std::shared_ptr<Job> job;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            work_.wait(lock, [&] { return stop_ || (current_ && current_ != seen); });
            if (stop_) return;
            job = current_;
        }
        drain(*job, lane);
        seen = std::move(job);
    }
}

void GoatExpertStore::publish(const std::shared_ptr<Job>& job)
{
    const Source& source = sources_[job->layer];
    for (const Copy& c : job->copies)
    {
        const int64_t n = slab_bytes_[job->layer][c.slab];
        read_soon(source.file, n, source.offsets[c.slab] + c.expert * n);
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        current_ = job;
    }
    work_.notify_all();
}

// Copies of a layer's experts to the device: queues those from host memory, and leaves the others to the readers
std::shared_ptr<GoatExpertStore::Job> GoatExpertStore::start(int64_t layer, const std::vector<Copy>& copies)
{
    auto job = std::make_shared<Job>();
    job->layer = layer;
    const int64_t n = expert_bytes_[layer];
    uint64_t swap = 0;
    for (const Copy& c : copies)
    {
        const Entry& x = entry(layer, c.expert);
        if (x.slot != NONE) swap = std::max(swap, slot_swap_[x.slot]);
        if (x.host != NONE) swap = std::max(swap, host_swap_[x.host]);
        else for (int p = 0; p < 3; ++p) job->copies.push_back({c.expert, c.dst, false, p});
    }
    uint64_t seen = lanes_seen_;
    for (auto& lane : lanes_)
    {
        seen = lanes_seen_;
        order_after_swaps(lane->stream, swap, seen);
    }
    lanes_seen_ = seen;
    if (job->copies.size() < 3 * copies.size())
    {
        Lane& lane = *lanes_[0];
        for (const Copy& c : copies)
        {
            const int32_t h = entry(layer, c.expert).host;
            if (h != NONE) ok(cudaMemcpyAsync(c.dst, host_data(h), n, cudaMemcpyHostToDevice, lane.stream), "cudaMemcpyAsync");
        }
        lane.last = lane.last_host = lane.host_events[lane.next_host ^= 1];
        ok(cudaEventRecord(lane.last, lane.stream), "cudaEventRecord");
    }
    bytes_ += (double) copies.size() * n;
    bytes_read_ += (double) job->copies.size() / 3 * n;
    if (!job->copies.empty()) publish(job);
    return job;
}

// Until the copies are queued, then have the stream wait for them. Readers only get new work from the thread that calls this, so
// each lane's last event is of this job or older.
void GoatExpertStore::wait(const std::shared_ptr<Job>& job)
{
    if (!job->copies.empty())
    {
        drain(*job, *lanes_[0]);
        std::unique_lock<std::mutex> lock(mutex_);
        finished_.wait(lock, [&] { return job->done >= job->copies.size(); });
        TORCH_CHECK(!job->failed, "goat expert store: reading experts of layer ", job->layer, " failed");
    }
    const auto stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    for (auto& lane : lanes_)
        if (lane->last)
        {
            ok(cudaStreamWaitEvent(stream, lane->last, 0), "cudaStreamWaitEvent");
            lane->last = nullptr;
        }
}

void GoatExpertStore::prefetch(int64_t layer)
{
    if (layer >= layers_ || sources_[layer].file == -1) return;
    std::vector<Copy> copies;
    ahead_rows_ = 0;
    for (int64_t e = 0; e < experts_; ++e) ahead_row_[e] = entry(layer, e).slot == NONE ? (int32_t) ahead_rows_++ : NONE;
    if (!ahead_rows_) return;
    uint8_t* stage = stage_rows(layer & 1, ahead_rows_);
    for (int64_t e = 0; e < experts_; ++e)
        if (ahead_row_[e] != NONE) copies.push_back({(int32_t) e, stage + ahead_row_[e] * slot_bytes_});
    bytes_ahead_ += (double) copies.size() * expert_bytes_[layer];
    ahead_ = start(layer, copies);
}

void GoatExpertStore::routes(int64_t layer, const at::Tensor& ids, const c10::optional<at::Tensor>& logits)
{
    TORCH_CHECK(layer >= 0 && layer < layers_ && sources_[layer].file != -1, "goat expert store: no such layer");
    TORCH_CHECK(ids.is_cuda() && ids.device().index() == device_ && ids.dtype() == at::kInt && ids.is_contiguous() && ids.dim() == 2
                && ids.size(1) == used_, "goat expert store: bad routes");
    const c10::cuda::CUDAGuard guard(ids.device());
    const auto stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    const auto fetch = [&](at::Tensor& host, const at::Tensor& t)
    {
        if (!host.defined() || host.numel() < t.numel())
            host = at::empty({t.numel()}, at::TensorOptions().dtype(t.dtype()).pinned_memory(true));
        ok(cudaMemcpyAsync(host.data_ptr(), t.data_ptr(), t.nbytes(), cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync");
    };
    rows_ = ids.size(0);
    pending_layer_ = layer;
    fetch(ids_host_, ids);
    ranked_ = logits.has_value() && rows_ <= RECENT_ROWS;
    if (ranked_)
    {
        TORCH_CHECK(logits->is_cuda() && logits->dtype() == at::kFloat && logits->is_contiguous() && logits->dim() == 2
                    && logits->size(0) == rows_ && logits->size(1) >= experts_, "goat expert store: bad logits");
        logits_width_ = logits->size(1);
        fetch(logits_host_, *logits);
    }
    ok(cudaEventRecord(routes_ready_, stream), "cudaEventRecord");
}

at::Tensor GoatExpertStore::tables(int64_t layer)
{
    TORCH_CHECK(layer == pending_layer_ && rows_ > 0, "goat expert store: routes() of the layer comes first");
    const c10::cuda::CUDAGuard guard(at::Device(at::kCUDA, device_));
    const auto stream = c10::cuda::getCurrentCUDAStream(device_).stream();
    const int64_t n = rows_;
    auto t0 = std::chrono::steady_clock::now();
    // From here on no kernel reads an expert: those of the layers before have run, and this layer's come after this call
    for (cudaError_t e; (e = cudaEventQuery(routes_ready_)) != cudaSuccess;)
        if (e != cudaErrorNotReady) ok(e, "waiting for the routes");
    route_s_ += seconds_since(t0);
    t0 = std::chrono::steady_clock::now();

    std::fill(counts_.begin(), counts_.end(), 0u);
    std::fill(recent_.begin(), recent_.end(), 0u);
    const int32_t* ids = ids_host_.data_ptr<int32_t>();
    for (int64_t i = 0; i < n * used_; ++i)
    {
        if (ids[i] == NONE) continue;
        TORCH_CHECK(ids[i] >= 0 && ids[i] < experts_, "goat expert store: invalid expert ", ids[i]);
        ++counts_[ids[i]];
        if (i >= (n - std::min(n, RECENT_ROWS)) * used_) ++recent_[ids[i]];
    }
    ++tick_;
    if (layer == 0) ++passes_;

    const uint64_t now = clock_[layer];
    std::vector<uint8_t> missing(experts_), admit(experts_);
    const auto touch = [&](int64_t e, uint32_t uses)
    {
        Entry& x = entry(layer, e);
        x.uses = x.uses * std::exp2(-(double) (now - x.used_at) / HALF_LIFE) + std::min(uses, USE_CAP);
        x.protect = protect_of(x.uses);
        x.used_at = now;
        x.last = tick_;
    };
    for (int64_t e = 0; e < experts_; ++e)
    {
        resident_[e] = false;
        if (!counts_[e]) continue;
        missing[e] = entry(layer, e).slot == NONE;
        resident_[e] = !missing[e];
        uses_ += counts_[e];
        if (!missing[e]) hits_ += counts_[e];
        touch(e, counts_[e]);
        admit[e] = n <= RECENT_ROWS || recent_[e] || counts_[e] >= std::max(4u, (uint32_t) (std::min(n, NARROW_ROWS) / 32));
    }
    // Experts the router ranked just below those it took are likely to come next
    if (ranked_)
    {
        const int64_t k = std::min(2 * used_, experts_);
        std::vector<int32_t> order(experts_);
        for (int64_t t = 0; t < n; ++t)
        {
            const float* l = logits_host_.data_ptr<float>() + t * logits_width_;
            for (int64_t e = 0; e < experts_; ++e) order[e] = (int32_t) e;
            std::nth_element(order.begin(), order.begin() + (k - 1), order.end(), [&](int32_t a, int32_t b) { return l[a] > l[b]; });
            for (int64_t j = 0; j < k; ++j)
                if (!counts_[order[j]]) touch(order[j], 0);
        }
    }

    // What was copied ahead for this layer
    std::shared_ptr<Job> ahead = std::move(ahead_);
    ahead_ = nullptr;
    const bool adopted = ahead && ahead->layer == layer;
    if (ahead)
    {
        if (!adopted)
        {
            // A pass that ended early: skip the reads that have not been started
            const size_t total = ahead->copies.size(), next = std::min(ahead->next.exchange(total), total);
            ahead->done += total - next;
        }
        wait(ahead);
    }

    std::vector<uint8_t*> address(experts_, nullptr);
    std::vector<Copy> demand;
    const auto bring = [&]
    {
        if (demand.empty()) return;
        std::sort(demand.begin(), demand.end(), [](const Copy& a, const Copy& b) { return a.expert < b.expert; });
        try { wait(start(layer, demand)); }
        catch (...)
        {
            for (const Copy& c : demand)
            {
                Entry& x = entry(layer, c.expert);
                if (x.slot == NONE) continue;
                slots_[x.slot] = Slot{};
                free_.push_back(x.slot);
                x.slot = NONE;
            }
            throw;
        }
        for (const Copy& c : demand)
            if (entry(layer, c.expert).slot != NONE) add_double(entry(layer, c.expert).host);
        demand.clear();
    };
    const auto refill = [&]
    {
        while (free_.size() < spares_)
        {
            const int32_t s = evict(layer);
            if (s == NONE) break;
            free_.push_back(s);
        }
        close_swaps();
    };
    int64_t rows = adopted ? ahead_rows_ : 0;
    std::vector<int64_t> staged;
    const auto take = [&](int64_t e, bool evict)
    {
        const int32_t s = acquire(layer, evict);
        if (s == NONE) return s;
        slots_[s] = Slot{(int32_t) layer, (int32_t) e};
        entry(layer, e).slot = s;
        resident_[e] = true;
        return s;
    };
    for (const bool wanted : {true, false})     // first those that may evict
        for (int64_t e = 0; e < experts_; ++e)
        {
            if (!missing[e] || (bool) admit[e] != wanted || (adopted && ahead_row_[e] != NONE)) continue;
            // What goes out takes the host memory of what came in, so that has to be on its way first
            if (wanted && spares_ && free_.empty())
            {
                bring();
                refill();
            }
            const int32_t s = take(e, wanted);
            if (s != NONE) demand.push_back({(int32_t) e, slot_data(s)});
            else staged.push_back(e);
        }
    if (adopted || !staged.empty())
    {
        // Growing the half would lose what was copied ahead into it
        const int half = layer & 1;
        const int64_t need = rows + (int64_t) staged.size();
        if (adopted && stage_[half].size(0) < need)
        {
            const at::Tensor old = stage_[half];
            uint8_t* fresh = stage_rows(half, need);
            ok(cudaMemcpyAsync(fresh, old.data_ptr(), rows * slot_bytes_, cudaMemcpyDeviceToDevice, stream), "cudaMemcpyAsync");
            ok(cudaStreamSynchronize(stream), "cudaStreamSynchronize");
        }
        uint8_t* stage = stage_rows(half, need);
        for (const int64_t e : staged)
        {
            address[e] = stage + rows++ * slot_bytes_;
            demand.push_back({(int32_t) e, address[e]});
        }
        for (int64_t e = 0; e < experts_ && adopted; ++e)
            if (missing[e] && ahead_row_[e] != NONE) address[e] = stage + ahead_row_[e] * slot_bytes_;
    }
    bring();
    // Keep those copied ahead that belong in the cache. This pass reads their stage rows
    for (const bool wanted : {true, false})
        for (int64_t e = 0; e < experts_ && adopted; ++e)
        {
            if (!missing[e] || (bool) admit[e] != wanted || ahead_row_[e] == NONE) continue;
            const int32_t s = take(e, wanted);
            if (s == NONE) continue;
            order_after_swaps(stream, slot_swap_[s], caller_seen_);
            ok(cudaMemcpyAsync(slot_data(s), address[e], expert_bytes_[layer], cudaMemcpyDeviceToDevice, stream), "cudaMemcpyAsync");
            add_double(entry(layer, e).host);
        }

    refill();

    int64_t* mirror = table_host_.data_ptr<int64_t>() + layer * 3 * experts_;
    bool changed = false;
    for (int64_t e = 0; e < experts_; ++e)
    {
        if (!counts_[e]) continue;
        const uint8_t* a = address[e] ? address[e] : slot_data(entry(layer, e).slot);
        for (int p = 0; p < 3; a += slab_bytes_[layer][p++])
        {
            changed |= mirror[p * experts_ + e] != (int64_t) a;
            mirror[p * experts_ + e] = (int64_t) a;
        }
    }
    const at::Tensor table = table_.select(0, layer);
    if (changed) ok(cudaMemcpyAsync(table.data_ptr(), mirror, table.nbytes(), cudaMemcpyHostToDevice, stream), "cudaMemcpyAsync");

    clock_[layer] += (uint64_t) std::min(n, CLOCK_ROWS);
    if (n >= SWEEP_ROWS) prefetch(layer + 1);
    else if (stage_[0].defined() || stage_[1].defined())
    {
        // Decode steps need none; kernels of this pass that read it are queued on the stream the allocator reuses it on
        if (n <= RECENT_ROWS && staged.empty() && !adopted) stage_[0] = stage_[1] = at::Tensor();
    }
    rows_ = 0;
    copy_s_ += seconds_since(t0);
    return table;
}

std::map<std::string, double> GoatExpertStore::stats() const
{
    return {
        {"slots", (double) slots_.size()}, {"slots_free", (double) free_.size()}, {"passes", passes_}, {"uses", uses_}, {"hits", hits_},
        {"bytes", bytes_}, {"bytes_ahead", bytes_ahead_}, {"bytes_read", bytes_read_}, {"bytes_out", bytes_out_},
        {"route_s", route_s_}, {"copy_s", copy_s_},
    };
}

void GoatExpertStore::reset_stats() { uses_ = hits_ = bytes_ = bytes_ahead_ = bytes_read_ = bytes_out_ = route_s_ = copy_s_ = passes_ = 0; }
