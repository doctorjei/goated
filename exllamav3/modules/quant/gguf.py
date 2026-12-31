# Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

from __future__ import annotations
import os
import torch
from ...ext import exllamav3_ext as ext

# Debug/A-B switch
_head_screen_enable = os.environ.get("EXL3_HEAD_SCREEN", "1") != "0"


class LinearGGUF:
    """
    Weights kept in the Q6_K blocks of a GGUF file (<key>.q6_k), one row per output. The products are those of the fp16
    copy at 0.41 of its size; meant for few rows of activations at a time, which is all an output layer sees.
    """

    quant_type: str = "gguf"

    @staticmethod
    def supports(cols: int) -> bool:
        # On AMD GPUs only RDNA3 has a kernel faster than the fp16 product
        if torch.version.hip and not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx11"):
            return False
        return cols == 2048 and hasattr(ext, "gguf_q6k_gemm")

    def __init__(self, in_features: int, out_features: int, blocks: torch.Tensor, out_dtype: torch.dtype | None = None):
        assert blocks.shape == (out_features, in_features // 256 * 105) and blocks.dtype == torch.short
        self.in_features = in_features
        self.out_features = out_features
        self.blocks = blocks
        self.out_dtype = out_dtype
        self._screen = None

    def unload(self):
        self.blocks = None
        self._screen = None

    def storage_bytes(self) -> int:
        return self.blocks.nbytes

    def get_tensors(self, key: str):
        return {f"{key}.q6_k": self.blocks}

    def get_weight_tensor(self) -> torch.Tensor:
        from ...loader.gguf import dequantize, Q6_K
        w = torch.empty((self.in_features, self.out_features), dtype = torch.half, device = self.blocks.device)
        for i in range(0, self.out_features, 8192):
            w[:, i : i + 8192] = dequantize(self.blocks[i : i + 8192].reshape(-1).view(torch.uint8), Q6_K, self.in_features).half().T
        return w

    def get_bias_tensor(self) -> None:
        return None

    def reconstruct_columns(self, cols: torch.Tensor, out: torch.Tensor):
        """Weight columns (in_features, len(cols)) for the given column indices, written into out"""
        from ...loader.gguf import dequantize, Q6_K
        out.copy_(dequantize(self.blocks[cols].reshape(-1).view(torch.uint8), Q6_K, self.in_features).T)

    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        y = torch.empty((x.numel() // self.in_features, self.out_features), dtype = out_dtype or self.out_dtype or torch.half, device = x.device)
        ext.gguf_q6k_gemm(self.blocks, x.reshape(-1, self.in_features).contiguous(), y)
        return y.view(x.shape[:-1] + (self.out_features,))

    def screen(self) -> tuple[torch.Tensor, torch.Tensor] | None:
        """
        What ext.head_screen takes to find the largest logits of a few rows without computing all of them: a sketch of the
        weights, 0.31 of their size, and the scratch for it. Made at first use; None where there is only the full product
        """
        if not _head_screen_enable:
            return None
        if self._screen is None:
            sketch = None
            if hasattr(ext, "head_screen") and ext.head_screen_supported(self.blocks.device.index):
                sketch = ext.head_sketch(self.blocks)
            self._screen = () if sketch is None else (sketch, ext.head_screen_scratch(self.blocks))
        return self._screen or None

    def launch_largest(self, x: torch.Tensor, out: torch.Tensor, limit: int, none: int):
        """The output with the largest logit among the first limit ones for each of the rows x, written to the int64 tensor out
        (rows, 1); none where the full product has to tell (see screen)"""
        ext.head_screen(
            self.blocks, *self._screen, x.reshape(-1, self.in_features).contiguous(), min(limit, self.out_features), 0, 0,
            ext.HEAD_SCREEN_EXACT, 1.0, None, out, none
        )

