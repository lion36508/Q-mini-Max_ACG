# SPDX-License-Identifier: Apache-2.0
"""Causal damped-resonance spectral mixing using linear FFT convolution."""
from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from quant_5sym import five_symbol_quantize


class FiveSymbolLinear(nn.Linear):
    """Linear layer with groupwise five-symbol STE fake-quantized weights."""
    def __init__(self, in_features: int, out_features: int, *, group_size: int = 64, bias: bool = True):
        if (in_features * out_features) % group_size:
            raise ValueError("in_features*out_features must be divisible by group_size")
        super().__init__(in_features, out_features, bias=bias)
        self.group_size = group_size

    def forward(self, x: Tensor) -> Tensor:
        quantized = five_symbol_quantize(self.weight, group_size=self.group_size).weight
        return F.linear(x, quantized, self.bias)


class DampedSpectralWaveField(nn.Module):
    """Depthwise causal FIR with a damped oscillatory Green kernel.

    Full sequence: O(N log N) time and O(N) temporary memory. Chunk mode retains
    O(K*d) state for fixed kernel K and width d; it is a truncated-FIR model,
    not exact infinite-context processing.
    """
    def __init__(self, d_model: int, *, kernel_size: int = 128, group_size: int = 64):
        super().__init__()
        if isinstance(d_model, bool) or not isinstance(d_model, int) or d_model <= 0:
            raise ValueError("d_model must be a positive integer")
        if isinstance(kernel_size, bool) or not isinstance(kernel_size, int) or kernel_size < 2:
            raise ValueError("kernel_size must be an integer >= 2")
        if (d_model * d_model) % group_size:
            raise ValueError("d_model squared must be divisible by group_size")
        self.d_model = d_model
        self.kernel_size = kernel_size
        self.input_projection = FiveSymbolLinear(d_model, d_model, group_size=group_size)
        self.output_projection = FiveSymbolLinear(d_model, d_model, group_size=group_size)
        self.raw_damping = nn.Parameter(torch.full((d_model,), -1.0))
        self.raw_frequency = nn.Parameter(torch.zeros(d_model))
        self.channel_gain = nn.Parameter(torch.ones(d_model))

    def kernel(self, *, device: torch.device, dtype: torch.dtype) -> Tensor:
        t = torch.arange(self.kernel_size, device=device, dtype=torch.float32)
        damping = F.softplus(self.raw_damping.float()).clamp(min=1e-4, max=4.0)
        frequency = torch.sigmoid(self.raw_frequency.float()) * torch.pi
        h = torch.exp(-t[None, :] * damping[:, None]) * torch.cos(t[None, :] * frequency[:, None])
        h = h / h.abs().sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return h.to(dtype=dtype)

    def _causal_convolution(self, x: Tensor) -> Tensor:
        batch, length, channels = x.shape
        h = self.kernel(device=x.device, dtype=torch.float32)
        fft_length = 1 << (length + self.kernel_size - 2).bit_length()
        x_freq = torch.fft.rfft(x.float().transpose(1, 2), n=fft_length, dim=-1)
        h_freq = torch.fft.rfft(h, n=fft_length, dim=-1)
        y = torch.fft.irfft(x_freq * h_freq.unsqueeze(0), n=fft_length, dim=-1)
        return y[..., :length].transpose(1, 2).to(dtype=x.dtype)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"x must have shape [batch, time, {self.d_model}]")
        projected = self.input_projection(x)
        mixed = self._causal_convolution(projected)
        return x + self.output_projection(mixed) * self.channel_gain

    def forward_chunk(self, x: Tensor, state: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        """Streaming form; outputs match full forward over the same stream."""
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"x must have shape [batch, time, {self.d_model}]")
        projected = self.input_projection(x)
        keep = self.kernel_size - 1
        if state is None:
            prefix = projected.new_zeros((projected.shape[0], keep, self.d_model))
        else:
            if state.shape != (projected.shape[0], keep, self.d_model):
                raise ValueError("stream state has an incompatible shape")
            prefix = state.to(device=projected.device, dtype=projected.dtype)
        joined = torch.cat((prefix, projected), dim=1)
        mixed_all = self._causal_convolution(joined)
        mixed = mixed_all[:, keep:, :]
        next_state = joined[:, -keep:, :]
        return x + self.output_projection(mixed) * self.channel_gain, next_state.detach()
