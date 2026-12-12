"""Dual-form damped complex-wave mixer.

Training/reference path: causal FFT convolution. Streaming inference path:
constant-size complex recurrent state per mode and channel. Equality is exact
up to floating-point error for the same learned single-pole kernels.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor, nn
import torch.nn.functional as F

@dataclass
class WaveState:
    real: Tensor
    imag: Tensor

class DualFormWaveField(nn.Module):
    def __init__(self, d_model: int, modes: int = 4):
        super().__init__()
        if d_model <= 0 or modes <= 0:
            raise ValueError("d_model and modes must be positive")
        self.d_model, self.modes = d_model, modes
        self.input_projection = nn.Linear(d_model, d_model, bias=False)
        self.output_projection = nn.Linear(d_model, d_model, bias=False)
        self.raw_decay = nn.Parameter(torch.full((modes, d_model), -1.0))
        self.raw_frequency = nn.Parameter(torch.zeros(modes, d_model))
        self.mode_gain = nn.Parameter(torch.full((modes, d_model), 1.0 / modes))

    def poles(self, device, dtype):
        decay = F.softplus(self.raw_decay.float()).clamp(1e-5, 10.0)
        frequency = torch.sigmoid(self.raw_frequency.float()) * torch.pi
        radius = torch.exp(-decay)
        return (radius * torch.cos(frequency)).to(device=device, dtype=dtype), (radius * torch.sin(frequency)).to(device=device, dtype=dtype)

    def forward_fft(self, x: Tensor) -> Tensor:
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"x must be [batch,time,{self.d_model}]")
        b, n, d = x.shape
        u = self.input_projection(x)
        nfft = 1 << (n + n - 2).bit_length() if n > 1 else 1
        uf = torch.fft.rfft(u.float().transpose(1, 2), n=nfft, dim=-1)
        t = torch.arange(n, device=x.device, dtype=torch.float32)
        decay = F.softplus(self.raw_decay.float()).clamp(1e-5, 10.0)
        freq = torch.sigmoid(self.raw_frequency.float()) * torch.pi
        kernels = torch.exp(-decay[:, :, None] * t) * torch.cos(freq[:, :, None] * t)
        hf = torch.fft.rfft(kernels, n=nfft, dim=-1)
        # [B,M,D,Nf] multiply then inverse; causal linear conv.
        mixed = torch.fft.irfft(uf[:, None] * hf[None], n=nfft, dim=-1)[..., :n]
        y = (mixed * self.mode_gain.float()[None, :, :, None]).sum(dim=1).transpose(1, 2)
        return x + self.output_projection(y.to(dtype=x.dtype))

    def forward_recurrent(self, x: Tensor, state: WaveState | None = None):
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"x must be [batch,time,{self.d_model}]")
        b, n, d = x.shape
        u = self.input_projection(x)
        if state is None:
            real = u.new_zeros((b, self.modes, d))
            imag = u.new_zeros((b, self.modes, d))
        else:
            if state.real.shape != (b, self.modes, d) or state.imag.shape != (b, self.modes, d):
                raise ValueError("wave state shape mismatch")
            real = state.real.to(device=x.device, dtype=u.dtype)
            imag = state.imag.to(device=x.device, dtype=u.dtype)
        pr, pi = self.poles(x.device, u.dtype)
        outputs = []
        for t in range(n):
            ur = u[:, t:t+1, :]
            nr = pr[None] * real - pi[None] * imag + ur
            ni = pi[None] * real + pr[None] * imag
            real, imag = nr, ni
            outputs.append((real * self.mode_gain[None].to(real.dtype)).sum(dim=1))
        if n:
            y = torch.stack(outputs, dim=1)
        else:
            y = u.new_zeros((b, 0, d))
        next_state = WaveState(real.detach(), imag.detach())
        return x + self.output_projection(y), next_state

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_fft(x)
