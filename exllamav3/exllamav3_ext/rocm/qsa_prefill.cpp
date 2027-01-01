// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#include "qsa_prefill.cuh"
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <pybind11/pybind11.h>
#include <string>
#include "../gpu_guard.h"
#include "../util.h"
#include "../rtc_kernel.h"
#include "rdna3.h"
#include "quant/exl3_group_rdna.cuh"
#include "qsa_prefill_args.cuh"

namespace
{

using namespace qsa;

// alone: K_ALONE of the kernel, or null where it has none
void launch(int device, const std::string& name, const char* alone, int blocks, const void* arguments, cudaStream_t stream)
{
    std::vector<std::pair<std::string, std::string>> defines;
    if (alone) defines.emplace_back("K_ALONE", alone);
    auto kernel = rtc_get_or_compile(
        device, name + "_rtc" + (alone ? alone : ""), {"rtc_kernels/" + name + "_rdna.cuh"}, name + "_rtc", defines, {}, THREADS, 1, 1);
    void* args[] = { const_cast<void*>(arguments) };
    kernel->launch(blocks, 1, 1, args, stream);
}

void check_operands(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v, const c10::optional<at::Tensor>& gate, const at::Tensor& out)
{
    const int64_t numel = q.size(0) * HEADS * DIM;
    TORCH_CHECK_DTYPE(q, kHalf);
    TORCH_CHECK_DTYPE(k, kHalf);
    TORCH_CHECK_DTYPE(v, kHalf);
    TORCH_CHECK_DTYPE(out, kHalf);
    TORCH_CHECK(numel && dense(q, numel) && dense(out, numel) && dense(k, k.numel()) && dense(v, v.numel()), "qsa_attend: bad operands");
    if (gate) TORCH_CHECK(gate->scalar_type() == at::kHalf && dense(*gate, numel), "qsa_attend: bad gate");
}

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
    return heads == HEADS && kv_heads == KV_HEADS && head_dim == DIM && index_heads == INDEX_HEADS && index_dim == INDEX_DIM
        && top_blocks == TOP && ratio == RATIO && page == PAGE_BLOCKS * RATIO
        && rdna3_supported(device);
}

void qsa_select
(
    const at::Tensor& q_idx,                    // (tokens, 4, 128) half: indexer queries
    const at::Tensor& pooled,                   // (pages, 64, 128) half: indexer keys of the blocks
    const at::Tensor& table,                    // int: cache pages of the sequence
    int64_t pos0,                               // position of the first token
    at::Tensor lists,                           // (tokens / 4, 512 * 4 + 4) int: see Selection
    at::Tensor counts                           // (tokens / 4) int
)
{
    TORCH_CHECK_DTYPE(q_idx, kHalf);
    TORCH_CHECK_DTYPE(pooled, kHalf);
    TORCH_CHECK_DTYPE(table, kInt);
    TORCH_CHECK_DTYPE(lists, kInt);
    TORCH_CHECK_DTYPE(counts, kInt);
    const int64_t n = q_idx.size(0), groups = (n + GROUP - 1) / GROUP;
    TORCH_CHECK(n > 0 && dense(q_idx, n * INDEX_HEADS * INDEX_DIM) && dense(lists, groups * LIST<GROUP>) &&
                dense(counts, groups) && dense(table, table.numel()) && dense(pooled, pooled.numel()) &&
                pos0 >= 0 && table.numel() * (PAGE_BLOCKS * RATIO) >= pos0 + n, "qsa_select: bad operands");
    const Exl3DeviceGuard device_guard(q_idx.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const at::Tensor scratch = at::empty({ 2, (n + BLOCK_TOKENS - 1) / BLOCK_TOKENS * BLOCK_TOKENS, NOTES }, table.options());
    Selection a;
    a.q = (const rtc_half*) q_idx.data_ptr();
    a.keys = (const rtc_half*) pooled.data_ptr();
    a.table = (const int*) table.data_ptr();
    a.scores = (int*) scratch.data_ptr();
    a.blocks = a.scores + scratch.numel() / 2;
    a.lists = (uint32_t*) lists.data_ptr();
    a.counts = (int*) counts.data_ptr();
    a.pages = (int) table.numel();
    a.pos0 = (int) pos0;
    a.tokens = (int) n;
    launch(q_idx.get_device(), "qsa_select", nullptr, (int) ((n + BLOCK_TOKENS - 1) / BLOCK_TOKENS), &a, stream);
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
    check_operands(q, k, v, gate, out);
    TORCH_CHECK_DTYPE(lists, kInt);
    TORCH_CHECK_DTYPE(counts, kInt);
    const int64_t n = q.size(0), groups = (n + GROUP - 1) / GROUP;
    TORCH_CHECK(dense(lists, groups * LIST<GROUP>) && dense(counts, groups), "qsa_attend: bad lists");
    const Exl3DeviceGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    Attention a = {};
    a.q = (const rtc_half*) q.data_ptr();
    a.k = (const rtc_half*) k.data_ptr();
    a.v = (const rtc_half*) v.data_ptr();
    a.lists = (const uint32_t*) lists.data_ptr();
    a.counts = (const int*) counts.data_ptr();
    a.gate = gate ? (const rtc_half*) gate->data_ptr() : nullptr;
    a.out = (rtc_half*) out.data_ptr();
    a.pos0 = (int) pos0;
    a.tokens = (int) n;
    a.scale = (float) scale;
    launch(q.get_device(), "qsa_attend", "0", (int) groups * KV_HEADS, &a, stream);
}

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
    check_operands(q, k, v, gate, out);
    TORCH_CHECK_DTYPE(chosen, kInt);
    TORCH_CHECK_DTYPE(table, kInt);
    const int64_t n = q.size(0);
    TORCH_CHECK(n <= QSA_ATTEND_MAX_ROWS && dense(chosen, n * TOP) && dense(table, table.numel()) && pos0 >= 0 &&
                table.numel() * (PAGE_BLOCKS * RATIO) >= pos0 + n, "qsa_attend_rows: bad operands");
    const Exl3DeviceGuard device_guard(q.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const exl3_group::Scratch w = exl3_group::scratch(q.device().index(), stream);
    Attention a = {};
    a.q = (const rtc_half*) q.data_ptr();
    a.k = (const rtc_half*) k.data_ptr();
    a.v = (const rtc_half*) v.data_ptr();
    a.chosen = (const int*) chosen.data_ptr();
    a.table = (const int*) table.data_ptr();
    static_assert(QSA_ATTEND_MAX_ROWS * KV_HEADS * SPLITS * PART * 4 <= exl3_group::PARTIALS);
    a.partials = w.partials;
    a.arrivals = w.counters;
    a.gate = gate ? (const rtc_half*) gate->data_ptr() : nullptr;
    a.out = (rtc_half*) out.data_ptr();
    a.pos0 = (int) pos0;
    a.tokens = (int) n;
    a.scale = (float) scale;
    launch(q.get_device(), "qsa_attend", "1", (int) n * KV_HEADS * SPLITS, &a, stream);
}
