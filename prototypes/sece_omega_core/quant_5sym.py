# SPDX-License-Identifier: Apache-2.0
"""Five-symbol fake quantization and offline base-5 bit packing."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import Tensor


CODEBOOK = (-1.5, -0.5, 0.0, 0.5, 1.5)
_BASE = 5
_SYMBOLS_PER_BLOCK = 11
_BITS_PER_BLOCK = 26


@dataclass(frozen=True)
class QuantizationResult:
    weight: Tensor
    codes: Tensor
    group_scales: Tensor
    attraction_loss: Tensor


def five_symbol_quantize(weight: Tensor, *, group_size: int = 64, eps: float = 1e-8) -> QuantizationResult:
    """Group-RMS scaled nearest-codebook quantization with STE gradients."""
    if not isinstance(weight, Tensor) or not weight.is_floating_point():
        raise TypeError("weight must be a floating-point torch.Tensor")
    if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
        raise ValueError("group_size must be a positive integer")
    if weight.numel() == 0 or weight.numel() % group_size:
        raise ValueError("weight.numel() must be non-zero and divisible by group_size")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("weight contains non-finite values")
    grouped = weight.reshape(-1, group_size)
    scales = torch.sqrt(grouped.float().square().mean(dim=-1, keepdim=True) + eps)
    normalized = grouped.float() / scales
    codebook = torch.tensor(CODEBOOK, device=weight.device, dtype=torch.float32)
    indices = torch.argmin((normalized.unsqueeze(-1) - codebook).abs(), dim=-1)
    hard = (codebook[indices] * scales).to(dtype=weight.dtype).reshape_as(weight)
    ste = weight + (hard - weight).detach()
    attraction = (weight.float() - hard.float()).square().mean()
    return QuantizationResult(ste, indices.reshape_as(weight), scales.squeeze(-1), attraction)


def pack_base5(codes: Iterable[int]) -> bytes:
    """Pack 11 symbols into each 26-bit block; offline serializer, not forward compute."""
    values = list(codes)
    if any(isinstance(v, bool) or not isinstance(v, int) or not 0 <= v < 5 for v in values):
        raise ValueError("base-5 symbols must be integers in [0, 4]")
    out = bytearray()
    buffer = 0
    available = 0
    for start in range(0, len(values), _SYMBOLS_PER_BLOCK):
        block = values[start:start + _SYMBOLS_PER_BLOCK]
        block += [0] * (_SYMBOLS_PER_BLOCK - len(block))
        packed = sum(symbol * (_BASE ** index) for index, symbol in enumerate(block))
        if packed >= (1 << _BITS_PER_BLOCK):
            raise AssertionError("base-5 block exceeded its 26-bit storage")
        buffer |= packed << available
        available += _BITS_PER_BLOCK
        while available >= 8:
            out.append(buffer & 0xFF)
            buffer >>= 8
            available -= 8
    if available:
        out.append(buffer & 0xFF)
    return bytes(out)


def unpack_base5(payload: bytes, count: int) -> tuple[int, ...]:
    """Reverse pack_base5 using the caller-supplied symbol count."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise TypeError("payload must be bytes-like")
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError("count must be a non-negative integer")
    groups = (count + _SYMBOLS_PER_BLOCK - 1) // _SYMBOLS_PER_BLOCK
    expected_bytes = (groups * _BITS_PER_BLOCK + 7) // 8
    if len(payload) != expected_bytes:
        raise ValueError(f"payload length mismatch: expected {expected_bytes}, got {len(payload)}")
    buffer = int.from_bytes(payload, "little")
    result = []
    for start in range(0, count, _SYMBOLS_PER_BLOCK):
        block_index = start // _SYMBOLS_PER_BLOCK
        packed = (buffer >> (block_index * _BITS_PER_BLOCK)) & ((1 << _BITS_PER_BLOCK) - 1)
        if packed >= 5 ** _SYMBOLS_PER_BLOCK:
            raise ValueError("invalid base-5 block encoding")
        take = min(_SYMBOLS_PER_BLOCK, count - start)
        for _ in range(take):
            result.append(packed % 5)
            packed //= 5
        if take < _SYMBOLS_PER_BLOCK and packed != 0:
            raise ValueError("non-zero padded symbols in final base-5 block")
    used_bits = groups * _BITS_PER_BLOCK
    if (buffer >> used_bits) != 0:
        raise ValueError("non-zero trailing padding bits")
    return tuple(result)
