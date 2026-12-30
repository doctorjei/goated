from __future__ import annotations
from typing_extensions import override
import torch
from .block_sparse_mlp import BlockSparseMLP
from ..ext import exllamav3_ext as ext
from ..util.pinned_arena import PinnedArena

"""
Block-sparse MLP whose routed experts are stored in a Goat format (loader/gguf.py, exllamav3_ext/goat). Router and shared
expert are the ordinary modules; the experts of a layer are one tensor per projection, read as the file has them.
"""

# Tokens in one launch; bounds the scratch (296 KB a token for 2048 x 512 experts, 8 per token)
MAX_TOKENS = 2048

# Decode-sized calls share a small scratch of their own, so that a prompt pass's can be dropped
DECODE_TOKENS = 32


class GoatSparseMLP(BlockSparseMLP):

    def __init__(self, config, key: str, **kwargs):
        for k in ("key_up", "key_gate", "key_down", "key_gate_up_split", "key_down_split"):
            kwargs.pop(k, None)
        super().__init__(config, key, gates = [], ups = [], downs = [], **kwargs)
        assert self.shared_experts is not None and self.shared_gate is not None and self.activation_fn == "silu"
        self.slabs = None
        self.signs = None
        self.arena = None           # holds the slabs if they stay in host memory
        self.types = [config.stc.goat[f"{key}.{k}"][0] for k in ("gate", "up", "down")]
        assert self.types[0] == self.types[1], f"{key}: gate and up have different formats"

    _names = {
        "slabs": ("gate_proj.goat", "up_proj.goat", "down_proj.goat"),
        "signs": ("gate_up_proj.suh", "gate_proj.svh", "up_proj.svh", "down_proj.suh", "down_proj.svh"),
    }

    @override
    def load_local(self, **kwargs):
        for t in self.types:
            if not ext.goat_experts_supported(t, self.hidden_size, self.intermediate_size):
                raise ValueError(f"{self.key}: no kernels for experts of type {t:#x}")
        get = self.config.stc.get_tensor
        self.signs = [get(f"{self.key}.experts.{n}", self.device) for n in self._names["signs"]]
        layer = int(self.key.split(".layers.")[1].split(".")[0])
        if layer >= self.config.num_hidden_layers - self.config.infer_params.goat_host_layers:
            names = [f"{self.key}.experts.{n}" for n in self._names["slabs"]]
            shape = (self.num_experts, -1)
            sizes = [self.config.stc.get_tensor_size(n) for n in names]
            self.arena = PinnedArena(sum(sizes), f"Experts of {self.key}", mapped = True, required = True)
            self.slabs = [t.view(shape) for t in self.arena.tensor.split(sizes)]
            for n, t in zip(names, self.slabs):
                t.copy_(get(n, "cpu", no_defer = True))
        else:
            self.slabs = [get(f"{self.key}.experts.{n}", self.device) for n in self._names["slabs"]]

    @override
    def unload(self):
        self.slabs = self.signs = None
        if self.arena is not None:
            self.arena.close()
            self.arena = None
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

    def _scratch(self, tokens: int):
        make = lambda n: ext.goat_experts_scratch(
            self.device.index, n, self.hidden_size, self.intermediate_size, self.num_experts, self.num_experts_per_tok)
        if tokens > DECODE_TOKENS:
            return make(tokens)
        key = (self.device, self.hidden_size, self.intermediate_size, self.num_experts, self.num_experts_per_tok)
        if key not in _decode_scratch:
            _decode_scratch[key] = make(DECODE_TOKENS)
        return _decode_scratch[key]

    @override
    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        y = x.view(-1, self.hidden_size)
        n = y.shape[0]
        experts, weights = self.routing_fn(n, self.routing_cfg, y, params)
        shared = self.shared_experts.forward(x, params).float().contiguous().view(n, -1)
        gate = self.shared_gate.forward(x, params).float().contiguous().view(n)
        y, experts, weights = y.float().contiguous(), experts.int(), weights.float()
        out = torch.empty_like(y)
        scratch = self._scratch(min(n, MAX_TOKENS))
        for a in range(0, n, MAX_TOKENS):
            s = slice(a, min(a + MAX_TOKENS, n))
            ext.goat_experts(self.slabs, self.signs, self.types[0], self.types[2],
                             y[s], experts[s], weights[s], shared[s], gate[s], out[s], scratch)
        out = out.view(x.shape)
        return out if out_dtype is None else out.to(out_dtype)


_decode_scratch = {}
