// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#include <Python.h>
#include "dflash2_round.h"
#include <cstring>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include "../util.h"
#include "../cuda_host.h"
#include "../norm.cuh"
#include "../gguf_gemm.cuh"
#include "../head_screen.cuh"
#include "../dflash2.cuh"
#include "../quant/exl3_gemm.cuh"
#if defined(USE_ROCM)
#include "../rocm/weights_ahead.cuh"
#endif

namespace
{
    constexpr int Q6_K = 14;                        // gguf_dequant_rows' type
    constexpr uint32_t NO_SCORE = 0x7fc0dead;       // a NaN no kernel computes
    constexpr int64_t NO_TOKEN = -1;
    constexpr int PATIENCE = 50;                    // ms a round may take before the host waits for the stream instead
}

BC_DFlash2Round::BC_DFlash2Round
(
    std::vector<at::Tensor> _norms,
    std::vector<at::Tensor> _conv_projs,
    std::vector<at::Tensor> _conv_bases,
    std::vector<std::shared_ptr<BC_Attention>> _attns,
    std::vector<std::shared_ptr<BC_GatedMLP>> _mlps,
    float _norm_eps,
    int _regime,
    at::Tensor _table,
    int64_t mask_token,
    at::Tensor _final_norm,
    at::Tensor _head,
    bool head_float,
    int64_t _vocab,
    int64_t _head_prefix,
    int64_t _head_tail,
    c10::optional<at::Tensor> _head_sketch,
    c10::optional<at::Tensor> _head_scratch,
    double _scale,
    double _softcap,
    at::Tensor _gate_proj,
    at::Tensor _pred_codebook,
    at::Tensor _succ_codebook,
    int _top_k,
    std::shared_ptr<BC_LinearEXL3> _fc,
    at::Tensor _fc_norm,
    at::Tensor _kv_ptrs_trellis,
    at::Tensor _kv_ptrs_suh,
    at::Tensor _kv_ptrs_svh,
    float _kv_K,
    bool _kv_mcg,
    bool _kv_mul1,
    int _rows,
    int _num_taps,
    int ring_rows
) :
    norms(std::move(_norms)), conv_projs(std::move(_conv_projs)), conv_bases(std::move(_conv_bases)),
    attns(std::move(_attns)), mlps(std::move(_mlps)), norm_eps(_norm_eps), regime(_regime),
    table(std::move(_table)), final_norm(std::move(_final_norm)), head(std::move(_head)), vocab(_vocab),
    head_prefix(_head_prefix), head_tail(_head_tail), head_sketch(std::move(_head_sketch)), head_scratch(std::move(_head_scratch)),
    scale(_scale), softcap(_softcap),
    gate_proj(std::move(_gate_proj)), pred_codebook(std::move(_pred_codebook)), succ_codebook(std::move(_succ_codebook)),
    fc(std::move(_fc)), fc_norm(std::move(_fc_norm)),
    kv_ptrs_trellis(std::move(_kv_ptrs_trellis)), kv_ptrs_suh(std::move(_kv_ptrs_suh)), kv_ptrs_svh(std::move(_kv_ptrs_svh)),
    kv_K(_kv_K), kv_mcg(_kv_mcg), kv_mul1(_kv_mul1), rows(_rows), num_taps(_num_taps), top_k(_top_k)
{
    layers = (int) attns.size();
    TORCH_CHECK(layers > 0 && (int) mlps.size() == layers && (int) norms.size() == 2 * layers && (int) conv_projs.size() == 2 * layers &&
                (int) conv_bases.size() == 2 * layers, "BC_DFlash2Round: one attention, MLP and two convolutions per layer");
    hidden = (int) gate_proj.size(0);
    taps = (int) conv_bases[0].size(1);
    groups = (int) conv_projs[0].size(1) / (2 * taps);
    for (int i = 0; i < 2 * layers; ++i)
        TORCH_CHECK(conv_projs[i].dtype() == at::kHalf && conv_projs[i].size(0) == hidden && conv_projs[i].size(1) == 2 * taps * groups &&
                    conv_bases[i].dim() == 3 && conv_bases[i].size(0) == 2 && conv_bases[i].size(1) == taps && conv_bases[i].size(2) == hidden &&
                    conv_bases[i].is_contiguous(), "BC_DFlash2Round: convolutions of unequal form");
    TORCH_CHECK(rows > 1 && hidden % groups == 0, "BC_DFlash2Round: bad block or group size");
    TORCH_CHECK(table.device().is_cpu() && table.dtype() == at::kShort && table.dim() == 2 && table.is_contiguous() &&
                mask_token >= 0 && mask_token < table.size(0), "BC_DFlash2Round: the table must be int16 rows in host memory");
    TORCH_CHECK(head.dtype() == at::kShort && head.dim() == 2 && head.is_contiguous() && vocab > 0 && vocab <= head.size(0) &&
                (head_prefix == 0 || (head_prefix % 8 == 0 && head_prefix < head_tail && head_tail < vocab)), "BC_DFlash2Round: bad head");
    TORCH_CHECK(gate_proj.dtype() == at::kHalf, "BC_DFlash2Round: the selector's projection must be fp16");
    TORCH_CHECK(kv_ptrs_trellis.numel() == 2 * layers, "BC_DFlash2Round: a key and a value projection per layer");
#if defined(USE_ROCM)
    if (kv_mul1)
    {
        const at::Tensor t = kv_ptrs_trellis.cpu(), u = kv_ptrs_suh.cpu(), v = kv_ptrs_svh.cpu();
        const auto at = [](const at::Tensor& p, int i) { return (void*) ((const int64_t*) p.data_ptr())[i]; };
        const int width = attns[0]->num_kv_heads * attns[0]->head_dim;
        for (int i = 0; i < 2 * layers; ++i) kv_group.push_back({at(t, i), (const half*) at(u, i), (const half*) at(v, i), nullptr, width, width, false});
    }
#endif

    const BC_Attention& a = *attns[0];
    TORCH_CHECK(a.inv_freq && !a.quant_cache, "BC_DFlash2Round: rings must be fp16, keys rotary");
    for (const auto& b : attns)
    {
        TORCH_CHECK(b->k_norm && b->num_kv_heads == a.num_kv_heads && b->head_dim == a.head_dim && b->norm_eps == a.norm_eps &&
                    b->norm_constant_bias == 0.0f && b->attn_factor == a.attn_factor && b->cache_k.sizes() == a.cache_k.sizes(),
                    "BC_DFlash2Round: layers of unequal form");
        k_rings.push_back(b->cache_k);
        v_rings.push_back(b->cache_v);
        k_norms.push_back(b->k_norm.value());
    }

    const auto on = [&](at::ScalarType t) { return at::TensorOptions().dtype(t).device(gate_proj.device()); };
    const int64_t R = rows, H = hidden, D = rows - 1;
    x = at::empty({1, R, H}, on(at::kFloat));
    o = at::empty({1, R, H}, on(at::kFloat));
    y = at::empty({1, R, H}, on(at::kHalf));
    z = at::empty({1, R, H}, on(at::kHalf));
    h = at::empty({R, H}, on(at::kHalf));
    dyn = at::empty({R, 2 * taps * groups}, on(at::kHalf));
    gate = at::empty({D, gate_proj.size(1)}, on(at::kHalf));
    logits = at::empty({D, (head.size(0) + 7) / 8 * 8}, on(head_float ? at::kFloat : at::kHalf));
    unary = at::empty({1, D, top_k}, on(at::kFloat));
    cands = at::empty({1, D, top_k}, on(at::kLong));
    counters = at::zeros({D}, on(at::kInt));
    // The sequence length for each place in the ring, 16 bytes apart as the attention kernels expect their pointers
    seqlens = at::arange(ring_rows + 1, on(at::kInt)).view({-1, 1}).repeat({1, 4});
    taps_in = at::empty({R, H * num_taps}, on(at::kHalf));
    ctx = at::empty({R, H}, on(at::kHalf));
    ctx_n = at::empty({R, H}, on(at::kHalf));
    kv = at::empty({2 * layers * R * a.num_kv_heads * a.head_dim}, on(at::kHalf));
    xh = at::empty({std::max(R * H * num_taps, 2 * layers * R * H)}, on(at::kHalf));

    const int64_t device = gate_proj.device().index();
    const auto pinned = [&](at::IntArrayRef size, at::ScalarType t, at::Tensor& host, at::Tensor& dev)
    {
        host = at::empty(size, at::TensorOptions().dtype(t).pinned_memory(true));
        dev = pinned_cuda_view(host, device);
    };
    const size_t row_bytes = table.size(1) * sizeof(int16_t);
    for (Ticket& t : tickets)
    {
        pinned({R, table.size(1)}, at::kShort, t.rows, t.rows_d);
        pinned({1}, at::kLong, t.anchor, t.anchor_d);
        pinned({1, R}, at::kLong, t.ids, t.ids_d);
        pinned({1, R}, at::kFloat, t.conf, t.conf_d);
        for (int r = 1; r < rows; ++r)
            std::memcpy((char*) t.rows.data_ptr() + r * row_bytes, (const char*) table.data_ptr() + mask_token * row_bytes, row_bytes);
    }
}

BC_DFlash2Round::~BC_DFlash2Round()
{
#if defined(USE_ROCM)
    weights_ahead_drop((int64_t) (intptr_t) this);
#endif
}

void BC_DFlash2Round::take_rows(const std::vector<at::Tensor>& states, int n, int64_t ring_row, int64_t position)
{
    py::gil_scoped_release release;
    c10::cuda::CUDAGuard device_guard(x.device());

    TORCH_CHECK((int) states.size() == num_taps && n >= 0 && n <= rows, "BC_DFlash2Round: one state per tap, at most a block of rows");
    if (!n) return;
    std::vector<at::Tensor> parts;
    parts.reserve(states.size());
    for (const at::Tensor& s : states)
    {
        TORCH_CHECK(s.dim() == 3 && s.size(0) == 1 && s.size(1) >= n && s.size(2) == hidden && s.dtype() == at::kHalf, "BC_DFlash2Round: bad state");
        parts.push_back(s.select(0, 0).narrow(0, 0, n));
    }
    at::Tensor in = taps_in.narrow(0, 0, n), c = ctx.narrow(0, 0, n), cn = ctx_n.narrow(0, 0, n);
    at::cat_out(in, parts, 1);
    exl3_gemm_gr(in, fc->trellis, c, fc->suh, xh.narrow(0, 0, in.numel()).view({n, -1}), fc->svh, -1, fc->mcg, fc->mul1, 0, nullptr);
    rms_norm_gr(c, fc_norm, cn, norm_eps, 0.0f, 1.0f, nullptr);

    const int64_t width = (int64_t) attns[0]->num_kv_heads * attns[0]->head_dim;
    at::Tensor out = kv.narrow(0, 0, 2 * layers * n * width).view({2 * layers, n, width});
    bool grouped = false;
#if defined(USE_ROCM)
    for (size_t i = 0; i < kv_group.size(); ++i) kv_group[i].out = (half*) out.data_ptr() + i * n * width;
    grouped = kv_group.size() && kv_K == (int) kv_K && kv_group.size() <= EXL3_GROUP_MAX_MATRICES &&
              exl3_group_launch(cn.data_ptr(), nullptr, n, hidden, kv_group.data(), (int) kv_group.size(), (int) kv_K, 2, nullptr,
                                cn.device().index(), at::cuda::getCurrentCUDAStream().stream());
#endif
    if (!grouped)
        exl3_mgemm_gr(cn.view({1, n, hidden}), kv_ptrs_trellis, out, kv_ptrs_suh, xh.narrow(0, 0, (int64_t) 2 * layers * n * hidden).view({2 * layers, n, hidden}),
                      kv_ptrs_svh, c10::nullopt, c10::nullopt, kv_K, -1, kv_mcg, kv_mul1, -1, -1, 0, nullptr);
    dflash2_ring_write(out, k_rings, v_rings, k_norms, attns[0]->inv_freq.value(), ring_row, position, attns[0]->attn_factor, attns[0]->norm_eps);
}

int BC_DFlash2Round::launch(int64_t anchor, int64_t cache_pos, int64_t position, const at::Tensor& block_table, bool small_head, double sigmas)
{
    py::gil_scoped_release release;
    c10::cuda::CUDAGuard device_guard(x.device());

    TORCH_CHECK(anchor >= 0 && anchor < table.size(0), "BC_DFlash2Round: anchor outside the table");
    TORCH_CHECK(cache_pos >= 0 && cache_pos + rows < seqlens.size(0), "BC_DFlash2Round: the block does not fit the ring");
    const int id = next_ticket;
    next_ticket = (next_ticket + 1) % TICKETS;
    Ticket& t = tickets[id];
    if (t.pending) wait(t);     // launched ahead and dropped: its kernels may still read the rows
    const size_t row_bytes = table.size(1) * sizeof(int16_t);
    std::memcpy(t.rows.data_ptr(), (const char*) table.data_ptr() + anchor * row_bytes, row_bytes);
    *(int64_t*) t.anchor.data_ptr() = anchor;
    for (int r = 0; r < rows; ++r)
    {
        ((volatile int64_t*) t.ids.data_ptr())[r] = NO_TOKEN;
        ((volatile uint32_t*) t.conf.data_ptr())[r] = NO_SCORE;
    }
    t.pending = true;

#if defined(USE_ROCM)
    weights_ahead_begin(x.get_device(), (int64_t) (intptr_t) this);
#endif
    const int64_t R = rows, D = rows - 1;
    gguf_dequant_rows(t.rows_d, Q6_K, x);
    at::Tensor x2 = x.select(0, 0), y2 = y.select(0, 0);
    at::Tensor seqlen = seqlens.select(0, cache_pos).narrow(0, 0, 1);
    at::Tensor deltas = dyn.view({1, R, 2, taps, groups});
    at::Tensor prepare = deltas.select(2, 0), finish = deltas.select(2, 1);
    for (int i = 0; i < 2 * layers; ++i)
    {
        rms_norm_gr(x2, norms[i], y2, norm_eps, 0.0f, 1.0f, nullptr);
#if defined(USE_ROCM)
        const WeightsRange proj = {conv_projs[i].data_ptr(), conv_projs[i].nbytes()};
        weights_ahead_read(x.get_device(), &proj, 1);
#endif
        at::matmul_out(dyn, y2, conv_projs[i]);
        dflash2_dynconv(y, prepare, conv_bases[i].select(0, 0), z, hidden / groups, false);
        if (i % 2 == 0)
            attns[i / 2]->run_nogil(1, rows, z, o, seqlen, block_table, position, c10::nullopt, c10::nullopt, c10::nullopt, regime, 0,
                                    c10::nullopt, c10::nullopt, c10::nullopt, c10::nullopt, c10::nullopt, false);
        else
            mlps[i / 2]->run_bszN(z, o, false);
        dflash2_dynconv(o, finish, conv_bases[i].select(0, 1), x, hidden / groups, true);
    }
    rms_norm_gr(x2, final_norm, h, norm_eps, 0.0f, 1.0f, nullptr);

    // Row 0 is the anchor itself; every other row predicts its own position
    at::Tensor drafts = h.narrow(0, 1, D);
    small_head = small_head && head_prefix;
    at::matmul_out(gate, drafts, gate_proj);
    if (sigmas > 0.0 && head_sketch && softcap == 0.0)
        head_screen(head, *head_sketch, *head_scratch, drafts, small_head ? head_prefix : vocab, small_head ? head_tail : 0, small_head ? vocab : 0,
                    sigmas, scale, unary.select(0, 0), cands.select(0, 0), 0);
    else
    {
        int64_t width = vocab, tail = vocab, tail_id = vocab;
        if (small_head)
        {
            width = head_prefix + vocab - head_tail;
            tail = head_prefix;
            tail_id = head_tail;
            gguf_q6k_gemm(head.narrow(0, 0, tail), drafts, logits.narrow(1, 0, tail));
            gguf_q6k_gemm(head.narrow(0, tail_id, width - tail), drafts, logits.narrow(1, tail, width - tail));
        }
        else
            gguf_q6k_gemm(head.narrow(0, 0, vocab), drafts, logits.narrow(1, 0, vocab));
        dflash2_topk_tail(logits.unsqueeze(0), width, scale, softcap, unary, cands, tail, tail_id, counters);
    }
    dflash2_selector_walk(unary, cands, gate.unsqueeze(0), pred_codebook, succ_codebook, t.anchor_d, t.ids_d, t.conf_d);
    return id;
}

void BC_DFlash2Round::wait(Ticket& t)
{
    const volatile int64_t* ids = (const volatile int64_t*) t.ids.data_ptr();
    const volatile uint32_t* conf = (const volatile uint32_t*) t.conf.data_ptr();
    slow_waits += host_wait([=, n = rows]
    {
        for (int r = n - 1; r >= 0; --r)
            if (ids[r] == NO_TOKEN || conf[r] == NO_SCORE) return false;
        return true;
    }, PATIENCE);
    t.pending = false;
}

std::tuple<at::Tensor, at::Tensor> BC_DFlash2Round::collect(int ticket)
{
    TORCH_CHECK(ticket >= 0 && ticket < TICKETS && tickets[ticket].pending, "BC_DFlash2Round: no such round");
    Ticket& t = tickets[ticket];
    {
        py::gil_scoped_release release;
        c10::cuda::CUDAGuard device_guard(x.device());
        wait(t);
    }
    return {t.ids.clone(), t.conf.clone()};
}
