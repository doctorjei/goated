# Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

import pytest
import torch
import torch.nn.functional as F
from exllamav3.ext import exllamav3_ext as ext

# The Goat expert kernels against the layer decoded in float64 as rtc_goat_format.cuh describes it. Up to 8 tokens run the reply
# kernels, more the prompt kernels, in other tiles from 4096 tokens on. A token's output must not depend on which

EXPERTS = 20
FORMATS = [(bits, group) for bits in (4, 3) for group in (32, 64, 128)]
WIDTHS = [(2048, 512, 8), (2560, 640, 10)]
SIZES = [1, 2, 8, 9, 32, 33, 64, 65, 1000, 4095, 4096, 8192]


def _type(bits, group):
    return bits << 12 | (group.bit_length() - 1) << 8 | 128


def _slabs(experts, bits, group, rows, cols, gen):
    """Random codes, gains and offsets, with masters that center the weights and scale them to about unit gain"""
    a = rows * cols // 8 * bits
    b = rows * ((cols // group + 1) // 2 * 3)
    low = torch.randint(0, 256, (experts, a + b), dtype = torch.uint8, generator = gen)
    gain = (1 + torch.rand((experts, rows, (cols + 255) // 256), generator = gen)) * (8e-3 / cols ** 0.5 / 2 ** (bits - 3))
    masters = torch.stack((gain, gain * (2 ** bits - 1) / 2), dim = -1).half()
    return torch.cat((low, masters.view(torch.uint8).view(experts, -1)), dim = 1)


def _decode(slab, bits, group, rows, cols):
    """The matrix M of one expert"""
    a = rows * cols // 8 * bits
    b = rows * ((cols // group + 1) // 2 * 3)
    codes = slab[:a].view(rows, cols // 128, 4, 4 * bits).int()
    codes = torch.stack((codes & 15, codes >> 4), dim = 2)      # low nibbles: weights 0 - 63 of a block, high: 64 - 127
    if bits == 3:
        fours = codes.view(rows, cols // 128, 2, 4, 3, 4)
        last = sum((fours[..., j, :] >> 3) << j for j in range(3))
        codes = torch.cat((fours & 7, last.unsqueeze(-2)), dim = -2)
    codes = codes.reshape(rows, cols)
    pairs = slab[a:a + b].view(rows, -1, 3).int()
    pairs = pairs[..., 0] | pairs[..., 1] << 8 | pairs[..., 2] << 16
    pairs = torch.stack((pairs & 0xfff, pairs >> 12), dim = -1).view(rows, -1)[:, :cols // group].repeat_interleave(group, dim = 1)
    masters = slab[a + b:].view(torch.half).view(rows, -1, 2).double().repeat_interleave(256, dim = 1)[:, :cols]
    return masters[..., 0] * (pairs & 63) * codes - masters[..., 1] * (pairs >> 6)


def _rotate(x):
    h = torch.ones((1, 1), dtype = torch.double, device = x.device)
    for _ in range(7):
        h = torch.cat((torch.cat((h, h), 1), torch.cat((h, -h), 1)), 0)
    return (x.view(-1, 128) @ h / 128 ** 0.5).view(x.shape)


class _Layer:

    def __init__(self, gate, down, width, device, experts = EXPERTS):
        gen = torch.Generator().manual_seed(1)
        self.hidden, self.ff, self.used = width
        self.experts = experts
        self.formats = gate, gate, down
        shapes = [(self.ff, self.hidden), (self.ff, self.hidden), (self.hidden, self.ff)]
        self.slabs = [_slabs(experts, *f, *s, gen).to(device) for f, s in zip(self.formats, shapes)]
        self.signs = [
            (torch.randint(0, 2, (n,), generator = gen) * 2 - 1).half().to(device)
            for n in (self.hidden, self.ff, self.ff, self.ff, self.hidden)
        ]
        self.shapes = shapes
        self.types = _type(*gate), _type(*down)
        assert all(ext.goat_experts_supported(t, self.hidden, self.ff, self.used) for t in self.types)

        n = max(SIZES)
        self.x = torch.randn((n, self.hidden), generator = gen).half().to(device)
        self.shared = torch.randn((n, self.hidden), generator = gen).half().to(device)
        # Some experts are much in demand, some hardly
        demand = torch.randn((n, experts), generator = gen) + torch.linspace(0, 3, experts)
        weights, ids = demand.topk(self.used)
        self.ids, self.weights = ids.int().contiguous().to(device), weights.softmax(-1).contiguous().to(device)
        self.shared_gate = torch.randn((n,), generator = gen).to(device)

    def ref(self, ids, weights, shared_gate):
        su, sv_gate, sv_up, su_down, sv_down = (s.double() for s in self.signs)
        x = _rotate(self.x.double() * su)
        out = shared_gate.double().sigmoid().unsqueeze(1) * self.shared.double()
        for e in range(self.experts):
            row, slot = (ids == e).nonzero(as_tuple = True)
            gate, up, down = (_decode(s[e], *f, *d) for s, f, d in zip(self.slabs, self.formats, self.shapes))
            y = F.silu(_rotate(x[row] @ gate.T) * sv_gate) * (_rotate(x[row] @ up.T) * sv_up)
            y = _rotate(_rotate(y * su_down) @ down.T) * sv_down
            out.index_add_(0, row, y * weights[row, slot].double().unsqueeze(1))
        return out

    def run(self, rows):
        x = self.x[rows]
        out = torch.full(x.shape, torch.nan, dtype = torch.float if len(x) <= 8 else torch.half, device = x.device)
        ext.goat_experts(
            self.slabs, self.signs, *self.types, x, self.ids[rows], self.weights[rows], self.shared[rows], self.shared_gate[rows], out
        )
        return out


def _error(out, ref):
    """Largest relative error of a row"""
    return ((out.double() - ref).norm(dim = 1) / ref.norm(dim = 1)).max().item()


@pytest.mark.parametrize("width", WIDTHS, ids = ["h2048", "h2560"])
@pytest.mark.parametrize("fmt", range(len(FORMATS)), ids = [f"{b}bit_g{g}" for b, g in FORMATS])
@torch.inference_mode()
def test_goat_experts(device, fmt, width):
    layer = _Layer(FORMATS[fmt], FORMATS[fmt - 1], width, device)
    ref = layer.ref(layer.ids, layer.weights, layer.shared_gate)
    for n in SIZES:
        for first in {0, max(SIZES) - n}:
            rows = slice(first, first + n)
            error = _error(layer.run(rows), ref[rows])
            assert error < 5e-3, f"{n} tokens from {first}: {error}"
    reply = torch.cat([layer.run(slice(i, i + 8)) for i in range(0, 1024, 8)])
    error = _error(layer.run(slice(0, 1024)), reply.double())
    assert error < 5e-3, f"reply and prompt kernels: {error}"


@pytest.mark.rocm_only
@torch.inference_mode()
def test_goat_moe_prompt(device):
    hidden, _, used = width = WIDTHS[0]
    experts = 256                                               # the one shape its router takes
    if not ext.goat_moe_prompt_fits(device.index, 9, hidden, experts, used):
        pytest.skip("No fused prompt pass on this device")
    layer = _Layer(FORMATS[0], FORMATS[1], width, device, experts)
    gen = torch.Generator().manual_seed(2)
    gates = (torch.randn((experts + 1, hidden), generator = gen) / hidden ** 0.5).half().to(device)
    logits = layer.x.double() @ gates.T.double()
    top, ids = logits[:, :experts].topk(used + 1)
    clear = top[:, -2] - top[:, -1] > 3e-3                      # elsewhere rounding may choose another last expert
    assert clear.double().mean() > 0.8
    ref = layer.ref(ids[:, :-1], top[:, :-1].softmax(-1), logits[:, -1])
    for n in SIZES:
        if n <= 8:
            continue
        out = torch.full((n, hidden), torch.nan, dtype = torch.half, device = device)
        ext.goat_moe_prompt(layer.slabs, layer.signs, *layer.types, used, gates, layer.x[:n], layer.shared[:n], out)
        error = _error(out[clear[:n]], ref[:n][clear[:n]])
        assert error < 5e-3, f"{n} tokens: {error}"
