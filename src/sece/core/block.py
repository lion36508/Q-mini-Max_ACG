"""Four-stream Sinkhorn residual macro-block."""
from __future__ import annotations
import math
import torch
from torch import Tensor, nn
from .wave_field import DualFormWaveField, WaveState
from .clifford_mix import CliffordMix
from .emergency_attn import EmergencyAttention

class FourStreamSinkhorn(nn.Module):
    def __init__(self, d_model: int, iterations: int = 6):
        super().__init__()
        if d_model <= 0 or iterations <= 0:
            raise ValueError("d_model and iterations must be positive")
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.iterations = iterations

    def forward(self, streams: Tensor) -> Tensor:
        if streams.ndim != 4 or streams.shape[2] != 4:
            raise ValueError("streams must have shape [batch,time,4,width]")
        q, k = self.q(streams), self.k(streams)
        scores = torch.einsum("btid,btjd->btij", q, k) / math.sqrt(streams.shape[-1])
        p = torch.exp(scores - scores.amax(dim=(-1,-2), keepdim=True)).clamp_min(1e-12)
        for _ in range(self.iterations):
            p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            p = p / p.sum(dim=-2, keepdim=True).clamp_min(1e-12)
        mixed = torch.einsum("btij,btjd->btid", p, streams)
        return mixed.mean(dim=2)

class SECEBlock(nn.Module):
    """One recurrent wave + geometric + four-stream fusion block."""
    def __init__(self, d_model: int, *, modes: int = 4, use_emergency_attention: bool = False):
        super().__init__()
        if d_model % 8:
            raise ValueError("d_model must be divisible by 8 for Cl(3,0)")
        self.wave = DualFormWaveField(d_model, modes=modes)
        self.clifford = CliffordMix(d_model)
        self.fusion = FourStreamSinkhorn(d_model)
        self.norm = nn.LayerNorm(d_model)
        self.emergency_attention = EmergencyAttention(d_model) if use_emergency_attention else None

    def forward(self, x: Tensor, state: WaveState | None = None, *, streaming: bool = False):
        if streaming:
            wave, next_state = self.wave.forward_recurrent(x, state)
        else:
            wave, next_state = self.wave.forward_fft(x), None
        geo = self.clifford(x)
        streams = torch.stack((x, wave, geo, 0.5 * (wave + geo)), dim=2)
        y = self.norm(x + self.fusion(streams))
        if self.emergency_attention is not None:
            y = self.emergency_attention(y)
        return y, next_state
