# Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

from __future__ import annotations
from typing_extensions import override
import os
import weakref
import torch
from .block_sparse_mlp import BlockSparseMLP
from .linear import has_runtime_lora, lora_epoch
from ..ext import exllamav3_ext as ext
from ..util.memory import host_memory_available
from ..util.pinned_arena import PinnedArena

"""
Block-sparse MLP whose routed experts are stored in a Goat format (loader/gguf.py, exllamav3_ext/goat). Router and shared
expert are the ordinary modules; the experts of a layer are one tensor per projection, read as the file has them.
"""

# Tokens in one launch: 52 KB of scratch each for 2048 x 512 experts, 8 per token. A launch reads the weights of all experts,
# so few big ones are best
MAX_TOKENS = 8192

# Up to this many, ext.goat_experts gives fp32 instead of fp16
MAX_TOKENS_DECODE = 8

# Layers in one call where there are kernels for it (ext.goat_moe, ext.goat_moe_prompt); 0 runs their parts one by one
_moe_fused_enable = os.environ.get("EXL3_GOAT_MOE_FUSED", "1") != "0"

# Host memory that an expert store leaves available, and its threads that read files
STORE_HOST_RESERVE = 3 << 30
STORE_THREADS = 4


class GoatSparseMLP(BlockSparseMLP):

    def __init__(self, config, key: str, **kwargs):
        for k in ("key_up", "key_gate", "key_down", "key_gate_up_split", "key_down_split"):
            kwargs.pop(k, None)
        super().__init__(config, key, gates = [], ups = [], downs = [], **kwargs)
        assert self.shared_experts is not None and self.shared_gate is not None and self.activation_fn == "silu"
        self.slabs = None
        self.signs = None
        self.store = None           # ext.GoatExpertStore of the device if only a part of the experts is on it
        self.store_layer = 0
        self.store_arena = None     # its host memory, shared by the layers
        self.gates_t = None         # router and shared gate, one row each; made on the first call
        self.types = [config.stc.goat[f"{key}.{k}"] for k in ("gate", "up", "down")]
        assert self.types[0] == self.types[1], f"{key}: gate and up have different formats"

    _names = {
        "slabs": ("gate_proj.goat", "up_proj.goat", "down_proj.goat"),
        "signs": ("gate_up_proj.suh", "gate_proj.svh", "up_proj.svh", "down_proj.suh", "down_proj.svh"),
    }

    @override
    def load_local(self, **kwargs):
        for t in self.types:
            if not ext.goat_experts_supported(t, self.hidden_size, self.intermediate_size, self.num_experts_per_tok):
                raise ValueError(f"{self.key}: no kernels for experts of type {t:#x}")
        get = self.config.stc.get_tensor
        self.signs = [get(f"{self.key}.experts.{n}", self.device) for n in self._names["signs"]]
        if self.config.infer_params.goat_cache_mb:
            self._load_store()
        else:
            self.slabs = [get(f"{self.key}.experts.{n}", self.device) for n in self._names["slabs"]]

    def _load_store(self):
        stc, ip = self.config.stc, self.config.infer_params
        names = [f"{self.key}.experts.{n}" for n in self._names["slabs"]]
        layers = list(dict.fromkeys(k.rsplit(".", 1)[0] for k in stc.goat))
        sizes = [[stc.get_tensor_size(f"{k}.experts.{n}") // self.num_experts for n in self._names["slabs"]] for k in layers]
        stores = self.config.__dict__.setdefault("goat_stores", weakref.WeakValueDictionary())
        arenas = self.config.__dict__.setdefault("goat_arenas", weakref.WeakValueDictionary())
        if self.device not in stores:
            slot = max(map(sum, sizes))
            want = len(layers) * self.num_experts
            if ip.goat_host_mb is not None:
                want = min(want, (ip.goat_host_mb << 20) // slot)
            elif (free := host_memory_available()) is not None:
                want = min(want, max(0, free - STORE_HOST_RESERVE) // slot)
            self.store_arena = PinnedArena(want * slot, "Goat experts", required = True)
            self.store = ext.GoatExpertStore(self.device.index, self.num_experts, self.num_experts_per_tok, sizes, ip.goat_cache_mb << 20,
                                             self.store_arena.tensor[:want * slot].view(want, slot), STORE_THREADS)
            stores[self.device], arenas[self.device] = self.store, self.store_arena
        self.store, self.store_arena = stores[self.device], arenas[self.device]
        self.store_layer = layers.index(self.key)
        path = stc.tensor_file_map[names[0]]
        header = stc.file_headers[path]
        self.store.load(self.store_layer, path, [header["_header_offset"] + header[n]["data_offsets"][0] for n in names])
        self.slabs = []

    @override
    def unload(self):
        self.slabs = self.signs = self.gates_t = None
        if self.store is not None:
            self.store.unload(self.store_layer)
            self.store = self.store_arena = None
        super().unload()

    @override
    def get_tensors(self):
        t = super().get_tensors()
        for attr, names in self._names.items():
            t |= {f"{self.key}.experts.{n}": x for n, x in zip(names, getattr(self, attr) or [])}
        return t

    @override
    def weights_numel(self):
        return super().weights_numel() + 3 * self.num_experts * self.hidden_size * self.intermediate_size

    @override
    def _lora_refresh(self):
        self._lora_epoch = lora_epoch.value
        se = self.shared_experts
        self._fused_lora = has_runtime_lora(self.routing_gate, self.shared_gate, *se.gates, *se.ups, *se.downs)

    def _fused(self, x: torch.Tensor, tokens: int, params: dict) -> str | None:
        """Which call can run the layer: "goat_moe" (router, shared expert and routed experts of a few tokens), "goat_moe_prompt"
        (router and routed experts of many) or none"""
        shape = (tokens, self.hidden_size, self.num_experts, self.num_experts_per_tok)
        if not _moe_fused_enable:
            return None
        if self.shared_experts.bc is not None and ext.goat_moe_fits(*shape):
            name = "goat_moe"
        elif ext.goat_moe_prompt_fits(self.device.index, *shape):
            name = "goat_moe_prompt"
        else:
            return None
        if self._lora_epoch != lora_epoch.value:
            self._lora_refresh()
        cfg = self.routing_cfg
        plain = (
            x.dtype == torch.half and self.router_type == "std" and cfg.logits_dtype == torch.float and cfg.per_expert_scale is None
            and not (self._fused_lora and params.get("use_lora", True))
            and "capture" not in params and not params.get("activate_all_experts")
        )
        return name if plain else None

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        y = x.view(-1, self.hidden_size)
        n = y.shape[0]
        fused = self._fused(x, n, params)
        y = y.half().contiguous()
        types = self.types[0], self.types[2]
        store = self.store, self.store_layer
        if fused and self.gates_t is None:
            gates = [self.routing_cfg.gate_tensor, self.shared_gate.inner.weight]
            self.gates_t = torch.cat(gates, dim = 1).T.contiguous()
        out = torch.empty(y.shape, dtype = torch.float if n <= MAX_TOKENS_DECODE else torch.half, device = y.device)
        if fused == "goat_moe":
            ext.goat_moe(self.slabs, self.signs, *types, self.shared_experts.bc, self.num_experts_per_tok, self.gates_t, y, out, *store)
        else:
            shared = self.shared_experts.forward(x, params, torch.half).contiguous().view(n, -1)
            if not fused:
                experts, weights = self.routing_fn(n, self.routing_cfg, x.view(n, -1), params)
                experts, weights = experts.int().contiguous(), weights.float().contiguous()
                gate = self.shared_gate.forward(x, params).float().contiguous().view(n)
            step = -(-n // -(-n // MAX_TOKENS))
            for a in range(0, n, step):
                s = slice(a, a + step)
                if fused:
                    ext.goat_moe_prompt(self.slabs, self.signs, *types, self.num_experts_per_tok, self.gates_t, y[s], shared[s], out[s], *store)
                else:
                    ext.goat_experts(self.slabs, self.signs, *types, y[s], experts[s], weights[s], shared[s], gate[s], out[s], *store)
        out = out.view(x.shape)
        return out if out_dtype is None else out.to(out_dtype)
