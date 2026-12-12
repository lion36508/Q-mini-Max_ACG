"""Memory-efficient five-symbol fake quantization.

Nearest-code thresholds remove the temporary (..., 5) distance tensor used by
argmin. This is vectorized; it is not a packed low-bit inference kernel.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor

CODEBOOK = (-1.5, -0.5, 0.0, 0.5, 1.5)
CODEBOOK_INTEGER_HALVES = (-3, -1, 0, 1, 3)

@dataclass(frozen=True)
class QuantizedTensor:
    weight: Tensor
    codes: Tensor
    scales: Tensor
    attraction_loss: Tensor

def branchless_five_symbol_quantize(weight: Tensor, group_size: int = 64, eps: float = 1e-8) -> QuantizedTensor:
    if not isinstance(weight, Tensor) or not weight.is_floating_point():
        raise TypeError("weight must be a floating point tensor")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
        raise ValueError("group_size must be a positive integer")
    if weight.numel() == 0 or weight.numel() % group_size:
        raise ValueError("weight size must be non-zero and divisible by group_size")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("weight contains NaN or infinity")
    grouped = weight.reshape(-1, group_size).float()
    scales = (grouped.square().mean(-1, keepdim=True) + eps).sqrt().clamp_min(eps)
    z = grouped / scales
    # Midpoints between adjacent codebook values: -1, -0.25, 0.25, 1.
    # Strict comparisons make exact midpoint ties choose the lower symbol,
    # matching torch.argmin over the ordered codebook.
    codes = ((z > -1.0).to(torch.int64)
             + (z > -0.25).to(torch.int64)
             + (z > 0.25).to(torch.int64)
             + (z > 1.0).to(torch.int64))
    levels = torch.tensor(CODEBOOK, device=weight.device, dtype=torch.float32)
    hard = (levels[codes] * scales).to(weight.dtype).reshape_as(weight)
    ste = weight + (hard - weight).detach()
    loss = (weight.float() - hard.float()).square().mean()
    return QuantizedTensor(ste, codes.reshape_as(weight), scales.squeeze(-1), loss)

def decode_codes(codes: Tensor, scales: Tensor, group_size: int = 64) -> Tensor:
    if codes.numel() == 0 or codes.numel() % group_size:
        raise ValueError("code size must be divisible by group_size")
    if codes.min().item() < 0 or codes.max().item() > 4:
        raise ValueError("codes must be in [0,4]")
    flat = codes.reshape(-1, group_size)
    if scales.numel() != flat.shape[0]:
        raise ValueError("one scale is required per group")
    book = torch.tensor(CODEBOOK, device=codes.device, dtype=scales.dtype)
    return (book[flat.long()] * scales.reshape(-1, 1)).reshape_as(codes)
