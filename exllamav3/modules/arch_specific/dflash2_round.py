# Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

from __future__ import annotations
import os
import torch

from ...ext import exllamav3_ext as ext
from ...util.rope import RopeStyle
from .. import Embedding, GatedMLP, RMSNorm, SlidingAttention
from ...loader.gguf import Q6_K
from ..embedding import TableEmbedding
from ..linear import has_runtime_lora, runtime_lora_epoch
from ..multilinear import MultiLinear
from ..quant import LinearGGUF

"""
Compiled drafting round of a DFlash2 drafter (ext.BC_DFlash2Round): the block, the target's head and the candidate walk as one
call, and the context rows of a verification pass as another. Neither waits for the device, so the generator can hand over the
rows and launch the next draft as soon as it knows a pass's tokens, ahead of its own bookkeeping.

It serves one sequence at a time and one form of model: window rings on every layer, EXL3 projections, and a target whose
embedding table and head are kept in Q6_K blocks. Anything else runs the modules (DFlash2Model.forward, sample_from_state,
update_kv_from_target), which also run the first round of every sequence slot: they configure the attention kernels.
"""

# Debug/A-B switch
_round_enable = os.environ.get("EXL3_DFLASH2_ROUND", "1") != "0"

# Bound of the screen that finds the candidates (ext.head_screen). With 3 deviations it misses about one
# candidate in 5000, the least likely of its list: no harm to a draft, for a third of the full product's time
DRAFT_SCREEN_SIGMAS = 3.0


class DraftAhead:
    """A draft on its way: launched after the token anchor at position, from the rings as they were expected to end up.
    rows: context rows handed over with it, from position first on"""

    def __init__(self, rnd: DFlash2Round, state, first: int, rows: int, position: int, anchor: int, ticket: int | None, sampled: bool = False):
        self.round = rnd
        self.state = state
        self.first = first
        self.rows = rows
        self.position = position
        self.anchor = anchor
        self.ticket = ticket
        self.sampled = sampled

    def settle(self, accepted: int):
        """The pass is accepted up to this many of the rows handed over"""
        assert 0 < accepted <= self.rows
        SlidingAttention.commit_state_rows([self.state], [(self.state.slot, self.first, self.first - self.state.window_beg, accepted, 0)])

    def holds(self, state, position: int, anchor: int) -> bool:
        return self.ticket is not None and state is self.state and state.position == position == self.position and anchor == self.anchor

    def collect(self) -> tuple[torch.Tensor, torch.Tensor, tuple | None]:
        """(1, block) ids [anchor, drafts...] and their scores, on the CPU; of sampled drafts also the candidates and probabilities"""
        ticket, self.ticket = self.ticket, None
        ids, conf, cands, probs = self.round.bc.collect(ticket)
        return ids, conf, (cands, probs) if self.sampled else None


class Unsupported(Exception):
    pass


class DFlash2Round:

    # Tokens the choice of head looks back over. A draft that can only name the frequent tokens reads a part of the head. That
    # pays while the text keeps to them: from an anchor among them, with at most one other token in this many
    HEAD_WINDOW = 32

    # Drafts are sampled from this temperature on. Below it, greedy ones are accepted as often
    SAMPLE_TEMPERATURE = 0.8

    def __init__(self, model, state, tokenizer):
        """Raises Unsupported (or an AssertionError from the bundles) where the modules have to run"""
        def need(ok):
            if not ok: raise Unsupported()

        config = model.config
        target = model.attached_model()
        need(target is not None and not target.loaded_tp and not getattr(model, "layer_context", None))
        inp, selector, attns = model.input_layer, model.selector, model.attn_modules
        lm, emb = target.modules[target.logit_layer_idx], target.modules[0]
        blocks = model.modules[model.first_block_idx : model.first_block_idx + len(attns)]
        final_norm = model.modules[-2]
        self.device = dev = torch.device(selector.device)
        need(dev.type == "cuda" and ext.HAS_DFLASH2)
        need(all(torch.device(m.device) == dev for m in [inp, lm, emb, final_norm, *blocks]))
        self.rows = config.block_size
        self.causal = config.is_causal is True
        self.regime = 0 if self.causal else 2

        # Input: rows of the target's table as they are
        need(inp.embed_modules == 1 and inp.input_embedding_scale == 1.0 and inp.mask_embedding is None and not inp.aux_norms)
        need(isinstance(emb, Embedding) and isinstance(emb.embedding, TableEmbedding) and emb.multiplier == 1.0 and not emb.normalize)
        table = emb.embedding.table
        need(emb.embedding.gguf_type == Q6_K and len(table.stores) == 1 and not table.on_disk and table.stores[0].device.type == "cpu")

        # Head: every row of it, or the frequent tokens (the target knows how far they go) and the special ones at the end
        need(isinstance(lm.inner, LinearGGUF) and lm.pre_scale == 1.0 and lm.post_scale == 1.0 and not lm.softcap)
        need(not config.final_logit_softcapping and selector.top_k in (8, 16, 32))
        need(selector.pred_codebook.dtype in (torch.half, torch.bfloat16))
        vocab = getattr(target.config, "unpadded_vocab_size", None) or target.config.vocab_size
        self.prefix, self.tail = 0, vocab
        frequent = getattr(target.config, "draft_vocab_size", 0)
        if frequent:
            special = set(tokenizer.extended_id_to_piece) | set(tokenizer.unspecial_id_to_piece)
            vocab = min(vocab, tokenizer.actual_vocab_size)
            self.tail = vocab
            while self.tail - 1 in special: self.tail -= 1
            if frequent < self.tail < vocab: self.prefix = frequent

        def norm(m):
            need(isinstance(m, RMSNorm) and m.weight is not None and m.constant_bias == 0.0 and m.constant_scale == 1.0 and m.groups == 1
                 and not m.span_heads and m.rms_norm_eps == final_norm.rms_norm_eps)
            return m.weight.data

        def plain(l):
            need(l.quant_type == "fp16" and l.inner.bias is None and l.inner._pinned_store is None and l.inner.weight.dtype == torch.half)
            need(l.pre_scale == 1.0 and l.post_scale == 1.0 and not l.softcap and l.out_features_unpadded == l.out_features)
            return l.inner.weight

        def exl3(l):
            need(l.quant_type == "exl3" and l.inner.bias is None and l.pre_scale == 1.0 and l.post_scale == 1.0 and not l.softcap)
            return l.inner.bc

        self.attention = []
        for m in attns:
            need(isinstance(m, SlidingAttention) and not hasattr(m, "k_proj_ctx") and m.rope.rope_settings.rope_style == RopeStyle.NEOX)
            layer = state.cache.get_recurrent_layer((m.layer_idx, 0))
            self.attention.append((m.bc_attn, id(layer), m.bc_attn[id(layer)]))
            exl3(m.k_proj), exl3(m.v_proj)
        need(self.configured())
        self.block_tables = attns[0].bt_cache
        self.ring_rows = attns[0].kv_state_size
        need(all(m.kv_state_size == self.ring_rows for m in attns))
        need(all(isinstance(b.mlp, GatedMLP) and b.mlp.bc is not None for b in blocks))
        need(config.target_layer_ids == sorted(config.target_layer_ids))
        self.taps = len(config.target_layer_ids)
        convs = [c for b in blocks for c in (b.attn_conv, b.mlp_conv)]
        self.linears = [lm, inp.proj, selector.hidden_proj, *(c.proj for c in convs)]
        for b in blocks:
            self.linears += [b.attn.q_proj, b.attn.k_proj, b.attn.v_proj, b.attn.o_proj, *b.mlp.gates, *b.mlp.ups, *b.mlp.downs]
        need(not has_runtime_lora(*self.linears))

        # Keys of every layer, then values: the layout dflash2_ring_write takes
        self.kv = MultiLinear(dev, [m.k_proj for m in attns] + [m.v_proj for m in attns])
        screen = lm.inner.screen() or (None, None)
        self.bc = ext.BC_DFlash2Round(
            norms = [norm(n) for b in blocks for n in (b.attn_norm, b.mlp_norm)],
            conv_projs = [plain(c.proj) for c in convs],
            conv_bases = [c.base_kernel for c in convs],
            attns = [a.bc for _, _, a in self.attention],
            mlps = [b.mlp.bc for b in blocks],
            norm_eps = final_norm.rms_norm_eps,
            regime = self.regime,
            table = table.stores[0],
            mask_token = config.mask_token_id,
            final_norm = norm(final_norm),
            head = lm.inner.blocks,
            head_float = lm.inner.out_dtype == torch.float,
            vocab = vocab,
            head_prefix = self.prefix,
            head_tail = self.tail,
            head_sketch = screen[0],
            head_scratch = screen[1],
            scale = config.output_multiplier,
            gate_proj = plain(selector.hidden_proj),
            pred_codebook = selector.pred_codebook,
            succ_codebook = selector.succ_codebook,
            top_k = selector.top_k,
            fc = exl3(inp.proj),
            fc_norm = norm(inp.norm),
            kv_ptrs_trellis = self.kv.ptrs_trellis,
            kv_ptrs_suh = self.kv.ptrs_suh,
            kv_ptrs_svh = self.kv.ptrs_svh,
            kv_K = self.kv.K,
            kv_mcg = bool(self.kv.mcg),
            kv_mul1 = bool(self.kv.mul1),
            rows = self.rows,
            num_taps = self.taps,
            ring_rows = self.ring_rows,
        )


    def configured(self) -> bool:
        """Whether the attention kernels this round was built over are still the ones in place, and set up for the block"""
        slot, form = (1, self.rows, self.regime), (None, self.causal)
        return all(a and d.get(k) is a and a.slot_widths.get(slot, ...) == form for d, k, a in self.attention)


    def launch(self, state, position: int, recent: list[int], draft_sample: dict | None = None) -> DraftAhead | None:
        """Draft after the last of the recent tokens, at position; greedily without draft_sample or at a low temperature. None when the ring has to move first"""
        cache_pos = position - state.window_beg
        if cache_pos + self.rows > self.ring_rows:
            return None
        sampling = {}
        if draft_sample is not None and draft_sample["inv_temp"].item() <= 1 / self.SAMPLE_TEMPERATURE:
            sampling = dict(inv_temp = draft_sample["inv_temp"].item(), minp_log = draft_sample["minp_log"].item(), seed = draft_sample["seed"])
        ticket = self.bc.launch(recent[-1], cache_pos, position, self.block_tables[(state.slot,)], self.small_head(recent), DRAFT_SCREEN_SIGMAS, **sampling)
        return DraftAhead(self, state, position, 0, position, recent[-1], ticket, bool(sampling))


    def advance(self, state, position: int, states: list, tokens: list[int], recent: list[int], draft_sample: dict | None = None) -> DraftAhead | None:
        """
        Context rows of a verification pass that began at position and whose first len(tokens) positions gave tokens, the
        accepted drafts and the token after them; and the draft after those. None when the rows do not fit as they are
        """
        n, cache_pos = len(tokens), position - state.window_beg
        if n > self.rows or len(states) != self.taps or not 0 <= cache_pos <= self.ring_rows - n or position > state.position:
            return None
        self.bc.take_rows(states, n, state.slot * self.ring_rows + cache_pos, position)
        ahead = self.launch(state, position + n, (recent + tokens)[-self.HEAD_WINDOW:], draft_sample)
        if ahead is None:
            return DraftAhead(self, state, position, n, position + n, tokens[-1], None)
        ahead.first, ahead.rows = position, n
        return ahead


    def small_head(self, recent: list[int]) -> bool:
        if not self.prefix:
            return False
        rare = [self.prefix <= t < self.tail for t in recent[-self.HEAD_WINDOW:]]
        return not rare[-1] and sum(rare) <= 1


def compiled_round(model, state, tokenizer) -> DFlash2Round | None:
    """The round for a drafter's window state, or None where the modules have to run. Built after they ran once"""
    if not _round_enable or not hasattr(ext, "BC_DFlash2Round") or state is None or state.exported:
        return None
    first = model.attn_modules[0]
    if not isinstance(first, SlidingAttention) or (state.slot,) not in first.bt_cache:
        return None
    # Kept with the attention kernels it is built over, which go when the model unloads
    key = ("dflash2_round", id(state.cache.get_recurrent_layer((first.layer_idx, 0))))
    epoch, rnd = first.bc_attn.get(key, (None, None))
    if epoch != runtime_lora_epoch():
        try:
            rnd = DFlash2Round(model, state, tokenizer)
        except (Unsupported, AssertionError):
            rnd = None
        first.bc_attn[key] = runtime_lora_epoch(), rnd
    return rnd if rnd is not None and rnd.configured() else None
