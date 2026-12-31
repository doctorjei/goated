# Copyright (c) 2026 Jei Blanchard, MIT License (see LICENSE)

from __future__ import annotations
import torch
from ...ext import exllamav3_ext as ext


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

    def unload(self):
        self.blocks = None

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
