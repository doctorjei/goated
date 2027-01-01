// Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

#pragma once

#include <ATen/Tensor.h>
#include <memory>
#include <tuple>
#include <vector>
#include <pybind11/pybind11.h>
namespace py = pybind11;

#include "attention.h"
#include "exl3_group.h"
#include "linear.h"
#include "mlp.h"

// Drafting round of a DFlash2 drafter for one sequence whose layers all keep a window ring (modules/sliding_attn.py):
// the block (DFlash2Block), the target's Q6_K head (whole or screened, head_screen.cuh), the selector's top-k and walk in one call that returns without waiting
// for the device, and the context rows a verification pass leaves for the next round. The Python modules stay the
// reference: same kernels in the same order. DFlash2Round (modules/arch_specific/dflash2_round.py) builds it.
//
// What a round reads and writes on the host lives in pinned memory the kernels access in place: the table rows of the block's
// tokens, the anchor, and the ids and scores of the walk, which the host waits for by looking at them

struct BC_DFlash2Round
{
    // Rounds launched and not collected yet: one in use, one launched ahead that was dropped, and room to spare
    static constexpr int TICKETS = 4;

    struct Ticket
    {
        at::Tensor rows, anchor, ids, conf;         // pinned: (rows, row bytes / 2), (1), (1, rows), (1, rows)
        at::Tensor sampling;                        // pinned: (2), inverse temperature (0: greedy) and logarithm of min-p
        at::Tensor rows_d, anchor_d, ids_d, conf_d, sampling_d; // the same memory for the device
        at::Tensor cands, probs;                    // on the device: (1, rows - 1, top_k) ids and what each was drawn with
        bool pending = false;
    };

    // Per layer attention then feed-forward: norm, kernel projection (hidden, 2 * taps * groups) fp16, base kernels
    std::vector<at::Tensor> norms, conv_projs, conv_bases;
    std::vector<std::shared_ptr<BC_Attention>> attns;
    std::vector<std::shared_ptr<BC_GatedMLP>> mlps;
    float norm_eps;
    int regime;                                     // slots of the attention: 0 causal, 2 not

    at::Tensor table;                               // host, the target's embedding table in Q6_K blocks, a row per token
    at::Tensor final_norm;
    at::Tensor head;                                // the target's head in Q6_K blocks, a row per output
    int64_t vocab;                                  // outputs that are tokens
    int64_t head_prefix, head_tail;                 // small head: outputs below head_prefix and from head_tail on
    c10::optional<at::Tensor> head_sketch, head_scratch;    // of head_screen; none: only the full product
    double scale;
    at::Tensor gate_proj, pred_codebook, succ_codebook;

    std::shared_ptr<BC_LinearEXL3> fc;              // concatenated taps -> hidden
    at::Tensor fc_norm;
    at::Tensor kv_ptrs_trellis, kv_ptrs_suh, kv_ptrs_svh;   // key projections of every layer, then the value projections
    float kv_K;
    bool kv_mcg, kv_mul1;

    int rows, hidden, taps, groups, layers, num_taps, top_k;
    at::Tensor x, y, z, o, dyn, h, gate, logits, unary, counters, seqlens;
    at::Tensor taps_in, ctx, ctx_n, kv, xh;
    std::vector<at::Tensor> k_rings, v_rings, k_norms;
    Ticket tickets[TICKETS];
    int next_ticket = 0;

    BC_DFlash2Round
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
    );

    ~BC_DFlash2Round();

    // Context rows for the drafter from the target's exported states, one (1, >= n, hidden) fp16 tensor per tap in the order
    // of the projection: written to row ring_row on (counted over all slots) of every layer's rings, the first of them at
    // absolute position
    void take_rows(const std::vector<at::Tensor>& states, int n, int64_t ring_row, int64_t position);

    // Drafts after the token anchor, which is at absolute position and at cache_pos of the ring the block table names.
    // sigmas: the candidates come from a screen with this bound (head_screen), 0: from all logits
    // inv_temp > 0: drafts are drawn from the candidates at this temperature, among those within minp_log of the best
    // Returns the ticket to collect the round with
    int launch(int64_t anchor, int64_t cache_pos, int64_t position, const at::Tensor& block_table, bool small_head, double sigmas,
               float inv_temp, float minp_log, uint32_t seed);

    // Waits for a round: (1, rows) ids [anchor, drafts...] and (1, rows) scores [0, score of each draft...]; the
    // candidates and their probabilities stay on the device, until TICKETS more rounds are launched
    std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> collect(int ticket);

private:
    void wait(Ticket& t);
};
