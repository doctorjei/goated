# Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

from __future__ import annotations
import math
import os
import struct
import numpy as np
import torch
from .safetensors import SafetensorsCollection, convert_dtype

"""
GGUF files with Goat experts as a tensor collection: the tensors keep the names ExLlamaV3's modules ask for, so nothing past
the loader knows about the container. A subset of GGUF on purpose; anything outside it is refused by name.

- EXL3 tensors are the bytes of ExLlamaV3's own trellis, and Goat experts are one slab each: both are read in place,
  through the regular (deferred, threaded) loader, as are F32/F16/BF16 tensors.
- Token embeddings and a Q6_K output layer keep their blocks; other Q8_0 and Q6_K tensors, and the parts of fused ones,
  are made on demand ("virtual" tensors). The mixers' Q8_0 projections are there in both forms.
"""

F32, F16, Q8_0, Q6_K, BF16 = 0, 1, 8, 14, 30
IQ4_NL = 20
PLAIN = {F32: ("F32", 4), F16: ("F16", 2), BF16: ("BF16", 2)}
BLOCKS = {Q8_0: (32, 34), Q6_K: (256, 210)}
ROW_TABLES = {Q8_0: "q8_0", Q6_K: "q6_k"}      # suffixes of token embeddings kept in their blocks
GOAT, EXL3 = 128, 132


def _packed_head(cols: int) -> bool:
    from ..modules.quant import LinearGGUF
    return LinearGGUF.supports(cols)


def exl3_bits(t: int) -> int | None:
    return t >> 12 if t & 0xff == EXL3 and t >> 8 & 0xf == 0 and 3 <= t >> 12 <= 8 else None


def goat_format(t: int) -> tuple[int, int] | None:
    """(bits, weights per group) of a Goat slab format"""
    bits, group = t >> 12, t >> 8 & 0xf
    return (bits, 1 << group) if t & 0xff == GOAT and bits in (3, 4) and 5 <= group <= 7 else None


def goat_slab_bytes(t: int, rows: int, cols: int) -> int:
    bits, group = goat_format(t)
    return rows * (cols // 8 * bits + (cols // group + 1) // 2 * 3 + (cols + 255) // 256 * 4)


def row_bytes(t: int, cols: int) -> int:
    if t in PLAIN:
        return cols * PLAIN[t][1]
    if t in BLOCKS:
        n, size = BLOCKS[t]
        assert cols % n == 0
        return cols // n * size
    raise ValueError(f"Unsupported GGUF tensor type {t:#x}")


def dequantize(raw: np.ndarray | torch.Tensor, t: int, cols: int) -> torch.Tensor:
    """Rows of a Q8_0, Q6_K or plain tensor as float32"""
    if not torch.is_tensor(raw):
        raw = torch.from_numpy(raw)
    if t == F32:
        return raw.view(torch.float32).view(-1, cols)
    if t in (F16, BF16):
        return raw.view(torch.half if t == F16 else torch.bfloat16).view(-1, cols).float()
    b = raw.view(-1, BLOCKS[t][1])
    if t == Q8_0:
        d = b[:, :2].contiguous().view(torch.half).float()
        return (b[:, 2:].contiguous().view(torch.int8).float() * d).view(-1, cols)
    ql, qh = b[:, :128].view(-1, 2, 2, 32), b[:, 128:192].view(-1, 2, 32)
    s = b[:, 192:208].contiguous().view(torch.int8).float()
    d = b[:, 208:].contiguous().view(torch.half).float()
    q = torch.stack([
        ql[:, :, 0] & 15 | (qh & 3) << 4, ql[:, :, 1] & 15 | (qh >> 2 & 3) << 4,
        ql[:, :, 0] >> 4 | (qh >> 4 & 3) << 4, ql[:, :, 1] >> 4 | (qh >> 6) << 4,
    ], dim = 2).view(-1, 16, 16).float() - 32
    return (q * (s * d).unsqueeze(-1)).view(-1, cols)


class GGUFFile:
    """Header of one GGUF v3 file: .kv and .tensors {name: (ne, type, absolute offset)}"""

    def __init__(self, path: str):
        self.path = path
        self.size = os.path.getsize(path)
        with open(path, "rb") as f:
            self.f = f
            if f.read(4) != b"GGUF" or self._u("I") != 3:
                raise ValueError(f"{path} is not a GGUF v3 file")
            n_tensors, n_kv = self._u("Q"), self._u("Q")
            self.kv = {}
            for _ in range(n_kv):
                k = self._value(8)
                self.kv[k] = self._value(self._u("I"))
            tensors = []
            for _ in range(n_tensors):
                name = self._value(8)
                ne = [self._u("Q") for _ in range(self._u("I"))]
                tensors.append((name, ne, self._u("I"), self._u("Q")))
            align = self.kv.get("general.alignment", 32)
            base = -(-f.tell() // align) * align
        self.f = None
        self.tensors = {}
        for name, ne, t, offset in tensors:
            if offset % align or name in self.tensors:
                raise ValueError(f"Bad entry for tensor {name} in {path}")
            self.tensors[name] = (ne, t, base + offset)

    def _u(self, c: str):
        return struct.unpack("<" + c, self.f.read(struct.calcsize("<" + c)))[0]

    def _value(self, t: int):
        if t == 8:
            return self.f.read(self._u("Q")).decode("utf8", "surrogateescape")
        if t == 9:
            e, n = self._u("I"), self._u("Q")
            if e in (4, 5, 6):
                return list(struct.unpack(f"<{n}{'Iif'[e - 4]}", self.f.read(4 * n)))
            return [self._value(e) for _ in range(n)]
        return self._u({0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[t])


def _mul1():
    from ..modules.quant.exl3_lib.quantize import codebook_mul1_mult    # the modules import this package
    return torch.tensor(codebook_mul1_mult, dtype = torch.uint32).view(torch.int)


def _value_heads(kv: dict, unit: int) -> np.ndarray:
    """
    Where the values of ExLlamaV3's GDN value heads are in the file, `unit` to a head. The file has the first value
    head of every key head, then the second ones; ExLlamaV3 keeps the heads of a key head together.
    """
    keys = kv["qwen4exp.ssm.group_count"]
    heads = np.arange(kv["qwen4exp.ssm.inner_size"] // kv["qwen4exp.ssm.state_size"]).reshape(-1, keys).T.reshape(-1)
    return (heads[:, None] * unit + np.arange(unit)).reshape(-1)


# qwen4exp names. A value is the name in the file or (name, rows, columns), either of which may be None for all;
# rows are outputs
def _qwen4exp_names(kv: dict, tensors: dict) -> dict:
    p = "model.language_model"
    hidden, inner, state = (kv[f"qwen4exp.{k}"] for k in ("embedding_length", "ssm.inner_size", "ssm.state_size"))
    qk = kv["qwen4exp.ssm.group_count"] * state
    v_heads = inner // state
    v, v1 = _value_heads(kv, state), _value_heads(kv, 1)
    qkv = np.concatenate([np.arange(2 * qk), 2 * qk + v])
    names = {
        f"{p}.embed_tokens": "token_embd", "lm_head": "output",
        f"{p}.hyper_connection_mixer.input_mix_weight_down": "output_hc_down",
        f"{p}.hyper_connection_mixer.input_mix_weight_up": "output_hc_up",
        f"{p}.hyper_connection_mixer.hc_norm": "output_hc_norm",
    }
    streams, rank = kv["qwen4exp.hyper_connection.count"], kv["qwen4exp.hyper_connection.low_rank"]
    for i in range(kv["qwen4exp.block_count"]):
        l, b = f"{p}.layers.{i}", f"blk.{i}"
        for ours, site in (("attn", "attn"), ("ffn", "mlp")):
            hc, g = f"{l}.{site}_hyper_connection", f"{b}.hc_{ours}"
            names |= {
                f"{hc}.input_mix_weight_down": (f"{g}_down_inject", np.arange(rank), None),
                f"{hc}.block_inject_weight": (f"{g}_down_inject", rank + np.arange(streams), None),
                f"{hc}.input_mix_weight_up": f"{g}_up", f"{hc}.hc_norm": f"{g}_norm",
            }
        a, s = f"{l}.linear_attn", f"{l}.self_attn"
        names |= {
            f"{a}.in_proj_qkv": (f"{b}.attn_qkv_gate", qkv, None),
            f"{a}.in_proj_z": (f"{b}.attn_qkv_gate", 2 * qk + inner + v, None),
            f"{a}.in_proj_b": (f"{b}.ssm_beta_alpha", v1, None),
            f"{a}.in_proj_a": (f"{b}.ssm_beta_alpha", v_heads + v1, None),
            f"{a}.out_proj": (f"{b}.ssm_out", None, v), f"{a}.conv1d": (f"{b}.ssm_conv1d", qkv, None), f"{a}.norm": f"{b}.ssm_norm",
            f"{s}.q_proj": f"{b}.attn_q", f"{s}.k_proj": f"{b}.attn_k", f"{s}.v_proj": f"{b}.attn_v",
            f"{s}.o_proj": f"{b}.attn_output", f"{s}.q_norm": f"{b}.attn_q_norm", f"{s}.k_norm": f"{b}.attn_k_norm",
            f"{s}.indexer.q_layernorm": f"{b}.indexer.q_norm", f"{s}.indexer.k_layernorm": f"{b}.indexer.k_norm",
            f"{l}.mlp.gate": f"{b}.ffn_gate_inp", f"{l}.mlp.shared_expert_gate": f"{b}.ffn_gate_inp_shexp",
        }
        for k in ("gate", "up", "down"):
            names[f"{l}.mlp.shared_expert.{k}_proj"] = f"{b}.ffn_{k}_shexp"
        for k, o in (("norm_conv", "norm_conv"), ("norm_key", "norm_key"), ("norm_query", "norm_query"),
                     ("conv1d", "conv1d"), ("key_proj", "key"), ("value_proj", "value")):
            names[f"{l}.ple.{k}"] = f"{b}.ple_{o}"
    return names


class GGUFCollection(SafetensorsCollection):

    @staticmethod
    def find(directory: str) -> str | None:
        """The model file of a directory that has a GGUF file with Goat experts and no safetensors weights of the model"""
        files = os.listdir(directory)
        if any(f.startswith("model") and f.endswith(".safetensors") for f in files):
            return None
        for f in sorted(files):
            path = os.path.join(directory, f)
            if f.endswith(".gguf") and "blk.0.ffn_gate_inp.weight" in GGUFFile(path).tensors:
                return path
        return None

    def __init__(self, directory: str, path: str, load_method: str | None = None, tensor_name_fixes: dict | None = None):
        super().__init__(directory, load_method, tensor_name_fixes)
        g = self.gguf = GGUFFile(path)
        arch = g.kv.get("general.architecture")
        if arch != "qwen4exp":
            raise ValueError(f"{path}: architecture {arch} is not supported")
        self.virtual = {}
        self.goat = {}              # expert tensor prefix -> (type, rows, cols)
        self.tensor_files.append(path)
        self.handles[path] = None
        self.header = self.file_headers[path] = {"_header_offset": 0}
        self.used = set()

        for name, src in _qwen4exp_names(g.kv, g.tensors).items():
            src, rows, cols = src if isinstance(src, tuple) else (src, None, None)
            if src + ".weight" in g.tensors:
                self._map(name, src, rows, cols)
        for i in range(g.kv["qwen4exp.block_count"]):
            self._map_layer(f"model.language_model.layers.{i}", f"blk.{i}")

        self._map_ngram_table(os.path.join(os.path.dirname(path), g.kv["qwen4exp.ple.table_file"]))

        missed = [n for n in g.tensors if n not in self.used]
        if missed:
            raise ValueError(f"{path}: {len(missed)} tensors have no place in the model, first {missed[:4]}")

    def _map_ngram_table(self, path: str):
        t = GGUFFile(path)
        (dim, rows), kind, offset = t.tensors["per_layer_token_embd.weight"]
        kv, p = self.gguf.kv, "qwen4exp.ple"
        if kind != IQ4_NL or rows < sum(kv[f"{p}.head_vocab_sizes"]):
            raise ValueError(f"{path}: not the model's n-gram table")
        n = dim // 32 * 18
        if offset + rows * n > t.size:
            raise ValueError(f"{path} is cut short")
        self.tensor_files.append(path)
        self.handles[path] = None
        for i in kv[f"{p}.layers"]:
            key = f"model.language_model.layers.{i}.ple.ple_embedding.ngram_embedding"
            self.file_headers.setdefault(path, {"_header_offset": 0})[f"{key}.iq4_nl"] = {
                "dtype": "I16", "shape": [rows, n // 2], "data_offsets": [offset, offset + rows * n]}
            self.tensor_file_map[f"{key}.iq4_nl"] = path
            for name in ("head_offsets", "head_vocab_sizes", "layer_multipliers"):
                values = kv[f"{p}.{name}"]
                self._add_virtual(f"{key}.{name}", "I64", [len(values)], lambda v = values: torch.tensor(v, dtype = torch.long))

    def _add(self, key: str, dtype: str, shape: list, offset: int):
        n = math.prod(shape) * convert_dtype(dtype)[2]
        if offset + n > self.gguf.size:
            raise ValueError(f"{key} ends past the end of {self.gguf.path}")
        self.header[key] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + n]}
        self.tensor_file_map[key] = self.gguf.path

    def _add_virtual(self, key: str, dtype: str, shape: list, fn):
        n = math.prod(shape) * convert_dtype(dtype)[2]
        self.header[key] = {"dtype": dtype, "shape": shape, "data_offsets": [0, n]}   # sizes only
        self.tensor_file_map[key] = self.gguf.path
        self.virtual[key] = fn

    def _take(self, name: str):
        self.used.add(name)
        return self.gguf.tensors[name]

    def _raw(self, offset: int, n: int) -> np.ndarray:
        return np.fromfile(self.gguf.path, np.uint8, n, offset = offset)

    def _signs(self, src: str, side: str) -> int:
        (_, t, offset) = self._take(f"{src}_rot.{side}")
        assert t == F16
        return offset

    def _map(self, name: str, src: str, rows: np.ndarray | None, cols: np.ndarray | None):
        ne, t, offset = self._take(src + ".weight")
        nc, nr = ne[0], ne[1] if len(ne) > 1 else 1
        pick = rows is not None or cols is not None
        rows, cols = np.arange(nr) if rows is None else rows, np.arange(nc) if cols is None else cols
        if rows.max() >= nr or cols.max() >= nc:
            raise ValueError(f"{src} is too small for {name}")
        if K := exl3_bits(t):
            ci, co = nc // 16, nr // 16
            su, sv = self._signs(src, "su"), self._signs(src, "sv")
            if not pick:
                self._add(name + ".trellis", "I16", [ci, co, 16 * K], offset)
                self._add(name + ".suh", "F16", [nc], su)
                self._add(name + ".svh", "F16", [nr], sv)
            else:
                # Whole blocks of the rotation (128 values, 8 tiles) can be taken out and reordered as stored
                for x in (rows, cols):
                    assert (x.reshape(-1, 128) == x[::128, None] + np.arange(128)).all() and not (x[::128] % 128).any()
                def tiles():
                    raw = torch.from_numpy(self._raw(offset, ci * co * 32 * K)).view(torch.int16).view(ci, co, 16 * K)
                    return raw[torch.from_numpy(cols[::16] // 16)][:, torch.from_numpy(rows[::16] // 16)]
                self._add_virtual(name + ".trellis", "I16", [len(cols) // 16, len(rows) // 16, 16 * K], tiles)
                for key, o, n, x in ((".suh", su, nc, cols), (".svh", sv, nr, rows)):
                    self._add_virtual(name + key, "F16", [len(x)],
                                      lambda o = o, n = n, x = x: torch.from_numpy(self._raw(o, 2 * n)).view(torch.half)[torch.from_numpy(x)])
            self._add_virtual(name + ".mul1", "I32", [], _mul1)
            return
        if t in ROW_TABLES and not pick and name.endswith("embed_tokens"):
            # read by row (modules/embedding.py)
            self._add(f"{name}.{ROW_TABLES[t]}", "I16", [nr, row_bytes(t, nc) // 2], offset)
            return
        if t == Q6_K and not pick and name == "lm_head" and _packed_head(nc):
            self._add(f"{name}.q6_k", "I16", [nr, row_bytes(t, nc) // 2], offset)
            return
        if t == Q8_0 and ".input_mix_weight_" in name:
            # the blocks as well, for the decode kernel of modules/hyperconnections.py; the rows are the first ones
            self._add(f"{name}.q8_0", "U8", [len(rows), row_bytes(t, nc)], offset)
        shape = [len(rows), len(cols)] if len(ne) > 1 else [len(cols)]
        if name.endswith("conv1d"):
            shape = [len(rows), 1, len(cols)]
        elif name.endswith("shared_expert_gate"):
            shape = [1, len(cols)]
        # Norms whose weight the model keeps as the difference from one (constant_bias in the modules); the file has the sum
        shift = name.endswith(("hc_norm", ".q_norm", ".k_norm", "_layernorm", ".norm_conv", ".norm_key", ".norm_query"))
        # The decode path that runs a linear attention layer in one call takes its convolution as the checkpoint has it, in bf16
        conv = name.endswith("linear_attn.conv1d")
        if t in PLAIN and not pick and not shift and not conv:
            self._add(name + ".weight", PLAIN[t][0], shape, offset)
            return
        def values():
            n = row_bytes(t, nc)
            if not pick and not shift and not conv:
                # in slices: the unpacked output layer takes several times its size on the way
                x = torch.empty((nr, nc), dtype = torch.half)
                for i in range(0, nr, 8192):
                    x[i : i + 8192] = dequantize(self._raw(offset + i * n, min(8192, nr - i) * n), t, nc)
                return x.reshape(shape)
            x = dequantize(self._raw(offset, nr * n), t, nc)
            if pick:
                x = x[torch.from_numpy(rows)][:, torch.from_numpy(cols)]
            return (x - 1 if shift else x.bfloat16() if conv else x.half()).reshape(shape)
        self._add_virtual(name + ".weight", "F32" if shift else "BF16" if conv else "F16", shape, values)

    def _map_layer(self, l: str, b: str):
        g = self.gguf.tensors
        if f"{b}.ssm_a" in g:
            heads = torch.from_numpy(_value_heads(self.gguf.kv, 1))
            def per_head(name: str):
                ne, t, offset = self._take(name)
                assert ne == [len(heads)] and t == F32
                return lambda: dequantize(self._raw(offset, 4 * len(heads)), F32, len(heads))[0][heads]
            a, dt = per_head(f"{b}.ssm_a"), per_head(f"{b}.ssm_dt.bias")
            # ssm_a is -exp(A_log)
            self._add_virtual(f"{l}.linear_attn.A_log", "F32", [len(heads)], lambda: torch.log(-a()))
            self._add_virtual(f"{l}.linear_attn.dt_bias", "F32", [len(heads)], dt)
        if f"{b}.indexer.q_proj.weight" in g:
            # one projection in the model: queries, then keys
            parts = [self._take(f"{b}.indexer.{k}_proj.weight") for k in "qk"]
            cols, rows = parts[0][0][0], sum(ne[1] for ne, _, _ in parts)
            def qk(parts = parts, cols = cols):
                return torch.cat([dequantize(self._raw(o, ne[1] * row_bytes(t, cols)), t, cols) for ne, t, o in parts]).half()
            self._add_virtual(f"{l}.self_attn.indexer.index_qk_proj.weight", "F16", [rows, cols], qk)
        for k in ("gate", "up", "down"):
            (cols, rows, n), t, offset = self._take(f"{b}.ffn_{k}_exps.weight")
            if goat_format(t) is None:
                raise ValueError(f"{b}.ffn_{k}_exps: experts of type {t:#x} are not supported")
            slab = goat_slab_bytes(t, rows, cols)
            self._add(f"{l}.mlp.experts.{k}_proj.goat", "U8", [n, slab], offset)
            self.goat[f"{l}.mlp.{k}"] = (t, rows, cols)
            self._add(f"{l}.mlp.experts.{k}_proj.svh", "F16", [rows], self._signs(f"{b}.ffn_{k}_exps", "sv"))
        self._add(f"{l}.mlp.experts.gate_up_proj.suh", "F16", [cols if k != "down" else rows], self._signs(f"{b}.ffn_experts", "su"))
        self._add(f"{l}.mlp.experts.down_proj.suh", "F16", [cols], self._signs(f"{b}.ffn_down_exps", "su"))

    def get_codebook_marker(self, key: str, value: int):
        return self.virtual[key]() if key in self.virtual else super().get_codebook_marker(key, value)

    def get_tensor_handle(self, key: str, optional: bool = False):
        if key in self.virtual:
            if optional:
                return None
            raise ValueError(f"{key} is not stored as such and cannot be streamed")
        return super().get_tensor_handle(key, optional)

    def get_tensor(self, key: str, device = None, optional = False, allow_bf16 = False, float2half = False, no_defer = False,
                   transpose = False, pad_to = None, fidx = None, arena = True):
        if key not in self.virtual or (self.new_tensors and key in self.new_tensors):
            return super().get_tensor(key, device, optional, allow_bf16, float2half, no_defer, transpose, pad_to, fidx, arena)
        t = self.virtual[key]()
        if fidx is not None:
            t = t[fidx]
        if float2half and t.dtype == torch.float:
            t = t.half()
        if transpose:
            t = t.T
        if pad_to is not None:
            padded = torch.zeros(pad_to, dtype = t.dtype)
            padded[tuple(slice(0, s) for s in t.shape)].copy_(t)
            t = padded
        self.metrics.direct_tensors += 1
        self.metrics.bytes_loaded += t.nbytes
        return t.contiguous().to(device if device is not None else "cpu")
