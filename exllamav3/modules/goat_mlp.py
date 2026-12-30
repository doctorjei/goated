from __future__ import annotations
from typing_extensions import override
import torch
from .block_sparse_mlp import BlockSparseMLP
from ..ext import exllamav3_ext as ext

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
        for attr, names in self._names.items():
            setattr(self, attr, [self.config.stc.get_tensor(f"{self.key}.experts.{n}", self.device) for n in names])

    @override
    def unload(self):
        self.slabs = self.signs = None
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
