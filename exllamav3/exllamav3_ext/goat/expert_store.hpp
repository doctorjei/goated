// Copyright (c) 2026 Jei Blanchard and, for what comes from Gufo as described below, the gufo contributors. MIT License

#pragma once

// The caching rules (Entry, keep, the admission of long passes and the lists of victims, here and in expert_store.cpp) are ported
// from Gufo, src/runtime/hip/expert_stream/store.cpp, under this license:
//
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

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>
#include <cuda_runtime.h>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

// Routed experts of a device's layers that do not all fit its memory. A part of them is in slots on the device and as many as fit
// in pinned host memory. If the two have room for all, no file is read once they are loaded: an expert that has to leave its slot
// takes the host memory of one that has got a slot. If they have not, those used least are read again. For every pass a layer says
// which experts it routes to, and gets a table with the address of each: its slot, or a row of a stage that only this pass reads.
//
// Layers are called in order. Long prompt passes route to nearly every expert, so theirs are copied one layer ahead.
class GoatExpertStore
{
public:
    // slab_bytes: [layers][gate, up, down] of one expert; host: pinned [experts, bytes of the largest expert], may be empty
    GoatExpertStore(int device, int64_t experts, int64_t experts_per_token, std::vector<std::vector<int64_t>> slab_bytes,
                    int64_t cache_bytes, at::Tensor host, int threads);
    ~GoatExpertStore();
    GoatExpertStore(const GoatExpertStore&) = delete;
    GoatExpertStore& operator=(const GoatExpertStore&) = delete;

    // A layer's experts, from a file with the offset of the first one for each of the three slabs. Reads the layer's share of the host
    // memory and then of the slots; what remains is read when a pass needs it
    void load(int64_t layer, const std::string& path, std::vector<int64_t> offsets);
    void unload(int64_t layer);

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

    struct Entry { int32_t slot = NONE, host = NONE; uint64_t last = 0, used_at = 0; double uses = 0, protect = 1; };
    struct Slot { int32_t layer = NONE, expert = NONE; };
    struct Victim { double score; int32_t slot, layer, expert; uint64_t last; };
    struct Source { std::intptr_t file = -1; std::vector<int64_t> offsets; };
    struct Copy { int32_t expert; uint8_t* dst; bool to_host = false; int slab = 0; };   // the slab is for readers
    struct Job { int64_t layer = NONE; std::vector<Copy> copies; std::atomic<size_t> next{0}, done{0}; std::atomic<bool> failed{false}; };
    struct Lane;                                // staging buffers and a stream of one reader

    Entry& entry(int64_t layer, int64_t e) { return entries_[layer * experts_ + e]; }
    double keep(int64_t layer, int64_t e);
    void rebuild_victims(int64_t skip_layer);
    int32_t acquire(int64_t layer, bool evict);
    int32_t evict(int64_t layer);
    int32_t evict_host(double score);
    void drop(int64_t layer, int64_t e);
    void add_double(int32_t host);
    void close_swaps();
    void order_after_swaps(cudaStream_t stream, uint64_t swap, uint64_t& seen);
    uint8_t* slot_data(int32_t slot) const;
    uint8_t* host_data(int32_t host) const;
    uint8_t* stage_rows(int half, int64_t rows);
    void publish(const std::shared_ptr<Job>& job);
    std::shared_ptr<Job> start(int64_t layer, const std::vector<Copy>& copies);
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

    at::Tensor cache_, host_;                   // slots, and host memory of experts
    at::Tensor table_, table_host_;             // [layers, 3, experts] addresses and what was last uploaded of them
    at::Tensor ids_host_, logits_host_;
    at::Tensor stage_[2];                       // of even and odd layers
    cudaEvent_t routes_ready_ = nullptr;
    int64_t rows_ = 0, logits_width_ = 0, pending_layer_ = NONE;
    bool ranked_ = false;

    std::vector<Entry> entries_;
    std::vector<Slot> slots_;
    std::deque<int32_t> free_;                  // slots; the front has been free for longest
    size_t spares_ = 0;                         // slots kept free, so that what comes in need not wait for what goes out
    std::vector<int64_t> host_owner_;           // layer * experts + expert
    std::vector<int32_t> free_host_;
    std::deque<int32_t> doubles_;               // host memory of experts that got a slot, which they may have lost again
    std::vector<uint8_t> in_doubles_;
    std::vector<Victim> host_victims_;          // the least deserving of the experts that are in host memory only
    size_t next_host_victim_ = 0;
    uint64_t host_victims_built_ = 0;
    cudaStream_t out_ = nullptr;                // experts on their way to host memory
    static constexpr uint64_t OUT_EVENTS = 64;
    cudaEvent_t out_done_[OUT_EVENTS] = {};     // of the last batches of them
    uint64_t swaps_ = 1;                        // the open batch. The last one to touch each slot and host memory, ...
    bool out_open_ = false;                     // it has copies
    std::vector<uint64_t> slot_swap_, host_swap_;
    uint64_t lanes_seen_ = 0, caller_seen_ = 0; // ... and the last that the lanes' streams and the caller's wait for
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

    std::vector<std::unique_ptr<Lane>> lanes_;  // the first belongs to the caller, and to all copies from host_
    std::vector<std::thread> readers_;
    std::mutex mutex_;
    std::condition_variable work_, finished_;
    std::shared_ptr<Job> current_;
    bool stop_ = false;

    double uses_ = 0, hits_ = 0, bytes_ = 0, bytes_ahead_ = 0, bytes_read_ = 0, bytes_out_ = 0, route_s_ = 0, copy_s_ = 0, passes_ = 0;
};
