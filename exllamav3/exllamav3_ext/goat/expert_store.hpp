#pragma once

// The caching rules (Entry, keep, admission, victims) are ported from Gufo's src/runtime/hip/expert_stream/store.cpp:
// MIT License
// Copyright (c) 2026 gufo contributors
// The full license text is in the LICENSE file of that project.

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>
#include <cuda_runtime.h>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// Routed experts of a device's layers that do not all fit its memory. All of them are in host memory (pinned, or in files that
// the OS caches) and a part is in slots on the device. For every pass a layer says which experts it routes to, and gets a table
// with the address of each: its slot, or a row of a stage that only this pass reads.
//
// Layers are called in order. Long prompt passes route to nearly every expert, so theirs are copied one layer ahead.
class GoatExpertStore
{
public:
    // slab_bytes: [layers][gate, up, down] of one expert
    GoatExpertStore(int device, int64_t experts, int64_t experts_per_token, std::vector<std::vector<int64_t>> slab_bytes,
                    int64_t cache_bytes, int threads);
    ~GoatExpertStore();
    GoatExpertStore(const GoatExpertStore&) = delete;
    GoatExpertStore& operator=(const GoatExpertStore&) = delete;

    // Where a layer's experts are: a pinned tensor [experts, bytes of an expert] with the three slabs back to back ...
    void set_pinned(int64_t layer, at::Tensor source);
    // ... or a file, with the offset of the first expert for each of the three
    void set_file(int64_t layer, const std::string& path, std::vector<int64_t> offsets);

    void clear_source(int64_t layer);

    // Queue the read of a pass's routes: ids [tokens, experts per token] int, and for decode steps the router's logits
    // [tokens, at least experts] float. Work queued on the stream after this must not touch the last tables or their experts.
    void routes(int64_t layer, const at::Tensor& ids, const c10::optional<at::Tensor>& logits);
    // Wait for them and bring in what is missing: [3, experts] device addresses, for work queued on the stream after this call
    at::Tensor tables(int64_t layer);

    std::map<std::string, double> stats() const;
    void reset_stats();
    int64_t slot_bytes() const { return slot_bytes_; }
    int64_t num_slots() const { return (int64_t) slots_.size(); }
    int64_t experts() const { return experts_; }

private:
    static constexpr int32_t NONE = -1;

    struct Entry { int32_t slot = NONE; uint64_t last = 0, used_at = 0; double uses = 0, protect = 1; };
    struct Slot { int32_t layer = NONE, expert = NONE; };
    struct Victim { double score; int32_t slot, layer, expert; uint64_t last; };
    struct Source { at::Tensor pinned; std::intptr_t file = -1; std::vector<int64_t> offsets; bool set() const { return pinned.defined() || file != -1; } };
    struct Copy { int32_t expert; uint8_t* dst; };
    struct Job { int64_t layer = NONE; std::vector<Copy> copies; std::atomic<size_t> next{0}, done{0}; std::atomic<bool> failed{false}; };
    struct Lane;                                // staging buffers and a stream of one reader

    Entry& entry(int64_t layer, int64_t e) { return entries_[layer * experts_ + e]; }
    double keep(int64_t layer, int64_t e);
    void rebuild_victims(int64_t skip_layer);
    int32_t acquire(int64_t layer, bool evict);
    int32_t evict(int64_t layer);
    uint8_t* slot_data(int32_t slot) const;
    uint8_t* stage_rows(int half, int64_t rows);
    std::shared_ptr<Job> start(int64_t layer, std::vector<Copy> copies);
    void wait(const std::shared_ptr<Job>& job);
    void drain(Job& job, Lane& lane);
    void reader(Lane& lane);
    void prefetch(int64_t layer);

    int device_;
    int64_t experts_, used_, layers_, slot_bytes_ = 0;
    std::vector<std::vector<int64_t>> slab_bytes_;
    std::vector<int64_t> expert_bytes_;
    std::vector<Source> sources_;
    std::map<std::string, std::intptr_t> files_;

    at::Tensor cache_, table_, table_host_;     // slots; [layers, 3, experts] addresses and what was last uploaded of them
    at::Tensor ids_host_, logits_host_;
    at::Tensor stage_[2];                       // of even and odd layers
    cudaEvent_t routes_ready_ = nullptr;
    int64_t rows_ = 0, logits_width_ = 0, pending_layer_ = NONE;
    bool ranked_ = false;

    std::vector<Entry> entries_;
    std::vector<Slot> slots_;
    std::vector<int32_t> free_;
    std::vector<uint64_t> clock_;
    std::vector<Victim> victims_;
    size_t next_victim_ = 0;
    uint64_t victims_built_ = 0, tick_ = 0;
    int64_t victims_layer_ = 0;
    std::vector<uint32_t> counts_, recent_;
    std::vector<uint8_t> resident_;             // experts of the layer whose slot this pass reads

    std::shared_ptr<Job> ahead_;                // the prefetch of layer ahead_->layer
    std::vector<int32_t> ahead_row_;
    int64_t ahead_rows_ = 0;

    std::vector<std::unique_ptr<Lane>> lanes_;  // the first belongs to the caller, and to all copies from pinned memory
    std::vector<std::thread> readers_;
    std::mutex mutex_;
    std::condition_variable work_, finished_;
    std::shared_ptr<Job> current_;
    bool stop_ = false;

    double uses_ = 0, hits_ = 0, bytes_ = 0, bytes_ahead_ = 0, route_s_ = 0, copy_s_ = 0, passes_ = 0;
};
