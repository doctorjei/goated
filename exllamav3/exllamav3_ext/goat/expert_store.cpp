// See expert_store.hpp for the origin and license of the caching rules

#include <torch/extension.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <algorithm>
#include <chrono>
#include <cmath>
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
    int next = 0;
};

GoatExpertStore::GoatExpertStore(
    int device, int64_t experts, int64_t experts_per_token, std::vector<std::vector<int64_t>> slab_bytes, int64_t cache_bytes,
    int threads)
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
    for (int64_t i = slots; i-- > 0;) free_.push_back((int32_t) i);
    clock_.resize(layers_);
    sources_.resize(layers_);
    counts_.resize(experts_);
    recent_.resize(experts_);
    resident_.resize(experts_);
    ahead_row_.resize(experts_);
    ok(cudaEventCreateWithFlags(&routes_ready_, cudaEventDisableTiming), "cudaEventCreate");
    for (int i = 0; i <= std::max(threads, 0); ++i)
    {
        auto lane = std::make_unique<Lane>();
        ok(cudaStreamCreateWithFlags(&lane->stream, cudaStreamNonBlocking), "cudaStreamCreate");
        for (auto& e : lane->events) ok(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreate");
        lanes_.push_back(std::move(lane));
    }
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
        cudaStreamDestroy(lane->stream);
    }
    cudaEventDestroy(routes_ready_);
    cudaSetDevice(previous);
    for (auto& f : files_) close_file(f.second);
}

void GoatExpertStore::set_pinned(int64_t layer, at::Tensor source)
{
    TORCH_CHECK(source.device().is_cpu() && source.is_pinned() && source.is_contiguous() && source.dtype() == at::kByte
                && source.numel() == experts_ * expert_bytes_.at(layer), "goat expert store: bad source");
    sources_.at(layer) = Source{std::move(source)};
}

void GoatExpertStore::set_file(int64_t layer, const std::string& path, std::vector<int64_t> offsets)
{
    TORCH_CHECK(offsets.size() == 3, "goat expert store: three offsets expected");
    const c10::cuda::CUDAGuard guard(at::Device(at::kCUDA, device_));
    if (!files_.count(path))
    {
        const auto f = open_file(path);
        TORCH_CHECK(f != -1, "goat expert store: cannot open ", path);
        files_[path] = f;
    }
    sources_.at(layer) = Source{{}, files_[path], std::move(offsets)};
    if (!lanes_[0]->buffers.defined())
        for (size_t i = 0; i < lanes_.size(); ++i)
        {
            lanes_[i]->buffers = at::empty({LANE_BUFFERS, slot_bytes_}, at::TensorOptions().dtype(at::kByte).pinned_memory(true));
            if (i) readers_.emplace_back([this, i] { reader(*lanes_[i]); });
        }
}

void GoatExpertStore::clear_source(int64_t layer)
{
    if (ahead_ && ahead_->layer == layer)
    {
        const c10::cuda::CUDAGuard guard(at::Device(at::kCUDA, device_));
        wait(ahead_);
        ahead_ = nullptr;
    }
    ok(cudaStreamSynchronize(lanes_[0]->stream), "cudaStreamSynchronize");
    sources_.at(layer) = Source{};
}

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
            Slot& s = slots_[v.slot];
            // Taken over or used since the list was made, or read by this pass
            if (s.layer != v.layer || s.expert != v.expert || entry(s.layer, s.expert).last != v.last
                || (s.layer == layer && resident_[s.expert])) continue;
            entry(s.layer, s.expert).slot = NONE;
            s = Slot{};
            return v.slot;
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
    if (!free_.empty())
    {
        const int32_t s = free_.back();
        free_.pop_back();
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
        uint8_t* buffer = lane.buffers.data_ptr<uint8_t>() + b * slot_bytes_;
        bool good = !job.failed && cudaEventSynchronize(lane.events[b]) == cudaSuccess;
        int64_t at = 0;
        for (int p = 0; p < 3 && good; at += slabs[p++])
            good = read_file(source.file, buffer + at, slabs[p], source.offsets[p] + c.expert * slabs[p]);
        good = good && cudaMemcpyAsync(c.dst, buffer, at, cudaMemcpyHostToDevice, lane.stream) == cudaSuccess
            && cudaEventRecord(lane.events[b], lane.stream) == cudaSuccess;
        if (good)
        {
            lane.last = lane.events[b];
            lane.next = (b + 1) % LANE_BUFFERS;
        }
        else job.failed = true;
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

std::shared_ptr<GoatExpertStore::Job> GoatExpertStore::start(int64_t layer, std::vector<Copy> copies)
{
    auto job = std::make_shared<Job>();
    job->layer = layer;
    job->copies = std::move(copies);
    bytes_ += (double) job->copies.size() * expert_bytes_[layer];
    const Source& source = sources_[layer];
    if (source.pinned.defined())
    {
        // Neighbours on both sides go in one copy
        Lane& lane = *lanes_[0];
        const int64_t n = expert_bytes_[layer];
        const uint8_t* base = source.pinned.data_ptr<uint8_t>();
        const auto& c = job->copies;
        for (size_t i = 0, j; i < c.size(); i = j)
        {
            for (j = i + 1; j < c.size() && n == slot_bytes_ && c[j].expert == c[j - 1].expert + 1 && c[j].dst == c[j - 1].dst + n;) ++j;
            ok(cudaMemcpyAsync(c[i].dst, base + c[i].expert * n, (j - i) * n, cudaMemcpyHostToDevice, lane.stream), "cudaMemcpyAsync");
        }
        lane.next = (lane.next + 1) % LANE_BUFFERS;
        lane.last = lane.events[lane.next];
        ok(cudaEventRecord(lane.last, lane.stream), "cudaEventRecord");
        job->done = job->next = c.size();
        return job;
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        current_ = job;
    }
    work_.notify_all();
    return job;
}

// Until the copies are queued, then have the stream wait for them. Readers only get new work from the thread that calls this, so
// each lane's last event is of this job or older.
void GoatExpertStore::wait(const std::shared_ptr<Job>& job)
{
    if (!sources_[job->layer].pinned.defined())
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
    if (layer >= layers_ || !sources_[layer].set()) return;
    std::vector<Copy> copies;
    ahead_rows_ = 0;
    for (int64_t e = 0; e < experts_; ++e) ahead_row_[e] = entry(layer, e).slot == NONE ? (int32_t) ahead_rows_++ : NONE;
    if (!ahead_rows_) return;
    uint8_t* stage = stage_rows(layer & 1, ahead_rows_);
    for (int64_t e = 0; e < experts_; ++e)
        if (ahead_row_[e] != NONE) copies.push_back({(int32_t) e, stage + ahead_row_[e] * slot_bytes_});
    bytes_ahead_ += (double) copies.size() * expert_bytes_[layer];
    ahead_ = start(layer, std::move(copies));
}

void GoatExpertStore::routes(int64_t layer, const at::Tensor& ids, const c10::optional<at::Tensor>& logits)
{
    TORCH_CHECK(layer >= 0 && layer < layers_ && sources_[layer].set(), "goat expert store: no such layer");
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
        if (!adopted && !sources_[ahead->layer].pinned.defined())
        {
            // A pass that ended early: skip what has not been started
            const size_t total = ahead->copies.size(), next = std::min(ahead->next.exchange(total), total);
            ahead->done += total - next;
        }
        wait(ahead);
    }

    std::vector<uint8_t*> address(experts_, nullptr);
    std::vector<Copy> demand;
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
    if (!demand.empty())
    {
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
    }
    // Keep those copied ahead that belong in the cache. This pass reads their stage rows
    for (const bool wanted : {true, false})
        for (int64_t e = 0; e < experts_ && adopted; ++e)
        {
            if (!missing[e] || (bool) admit[e] != wanted || ahead_row_[e] == NONE) continue;
            const int32_t s = take(e, wanted);
            if (s != NONE)
                ok(cudaMemcpyAsync(slot_data(s), address[e], expert_bytes_[layer], cudaMemcpyDeviceToDevice, stream), "cudaMemcpyAsync");
        }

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
        {"bytes", bytes_}, {"bytes_ahead", bytes_ahead_}, {"route_s", route_s_}, {"copy_s", copy_s_},
    };
}

void GoatExpertStore::reset_stats() { uses_ = hits_ = bytes_ = bytes_ahead_ = route_s_ = copy_s_ = passes_ = 0; }
