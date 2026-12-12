# SPDX-License-Identifier: Apache-2.0
"""Entropy-driven UTF-8 byte patch boundaries; no BPE/subword vocabulary."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class BytePatchOutput:
    features: Tensor
    patch_starts: Tensor
    patch_ids: Tensor
    local_entropy: Tensor
    byte_ids: Tensor


class EntropyBytePatcher(nn.Module):
    """Map raw byte IDs to features and dynamically mark patch boundaries.

    Entropy is computed from a causal rolling byte histogram. These boundaries
    are a segmentation heuristic, not a learned semantic/concept tokenizer.
    Sequence operations are batched tensor operations, without token-wise loops.
    """
    def __init__(self, d_model: int, *, window: int = 16,
                 entropy_threshold: float = 4.0, jump_threshold: float = 0.75):
        super().__init__()
        if isinstance(d_model, bool) or not isinstance(d_model, int) or d_model <= 0:
            raise ValueError("d_model must be a positive integer")
        if isinstance(window, bool) or not isinstance(window, int) or window <= 0:
            raise ValueError("window must be a positive integer")
        if entropy_threshold < 0 or jump_threshold < 0:
            raise ValueError("entropy thresholds must be non-negative")
        self.window = window
        self.entropy_threshold = float(entropy_threshold)
        self.jump_threshold = float(jump_threshold)
        self.byte_embedding = nn.Embedding(256, d_model)
        self.local_conv = nn.Conv1d(d_model, d_model, kernel_size=3, bias=True)
        self.boundary_embedding = nn.Embedding(2, d_model)
        self.norm = nn.LayerNorm(d_model)

    @staticmethod
    def _validate(byte_ids: Tensor) -> Tensor:
        if not isinstance(byte_ids, Tensor) or byte_ids.ndim != 2:
            raise ValueError("byte_ids must have shape [batch, sequence]")
        if byte_ids.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise TypeError("byte_ids must use an integer dtype")
        ids = byte_ids.to(dtype=torch.long)
        if ids.numel() == 0 or bool(((ids < 0) | (ids > 255)).any()):
            raise ValueError("byte_ids must be non-empty and in [0, 255]")
        return ids

    def _rolling_entropy(self, ids: Tensor) -> Tensor:
        batch, length = ids.shape
        one_hot = F.one_hot(ids, num_classes=256).to(dtype=torch.float32)
        prefix = F.pad(one_hot.cumsum(dim=1), (0, 0, 1, 0))
        ends = torch.arange(1, length + 1, device=ids.device)
        starts = (ends - self.window).clamp_min(0)
        hist = prefix.index_select(1, ends) - prefix.index_select(1, starts)
        counts = ends.sub(starts).to(dtype=torch.float32)[None, :, None]
        probabilities = hist / counts
        return -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=-1)

    def forward(self, byte_ids: Tensor) -> BytePatchOutput:
        ids = self._validate(byte_ids)
        entropy = self._rolling_entropy(ids)
        previous = F.pad(entropy[:, :-1], (1, 0), value=0.0)
        jump = entropy - previous
        starts = (entropy >= self.entropy_threshold) | (jump >= self.jump_threshold)
        starts[:, 0] = True
        patch_ids = starts.to(torch.int64).cumsum(dim=1) - 1
        embedded = self.byte_embedding(ids)
        convolved = self.local_conv(F.pad(embedded.transpose(1, 2), (2, 0))).transpose(1, 2)
        boundary = self.boundary_embedding(starts.to(torch.long))
        features = self.norm(embedded + convolved + boundary)
        return BytePatchOutput(features, starts, patch_ids, entropy, ids)
