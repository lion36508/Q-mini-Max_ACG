"""3:1 macro-block building units: recurrent fast layer vs cognitive fusion."""
from __future__ import annotations
import math
import torch
from torch import Tensor,nn
import torch.nn.functional as F
from .wave_field import DualFormWaveField,WaveState
from .clifford_mix import CliffordMix
from .emergency_attn import EmergencyAttention

class FourStreamSinkhorn(nn.Module):
    """Four-stream doubly-stochastic mixing over a fixed four-lane workspace."""
    def __init__(self,d_model:int,iterations:int=6):
        super().__init__()
        if d_model<=0 or iterations<=0: raise ValueError("invalid Sinkhorn settings")
        self.iterations=iterations
    def forward(self,streams:Tensor)->Tensor:
        if streams.ndim!=4 or streams.shape[2]!=4: raise ValueError("streams must be [B,T,4,D]")
        # Similarity is parameter-free; the Sinkhorn matrix is computed over
        # four typed lanes, never over token positions.
        normalized=F.normalize(streams.float(),dim=-1)
        scores=torch.einsum("btid,btjd->btij",normalized,normalized)
        p=torch.exp(scores-scores.amax(dim=(-1,-2),keepdim=True)).clamp_min(1e-12)
        for _ in range(self.iterations):
            p=p/p.sum(dim=-1,keepdim=True).clamp_min(1e-12)
            p=p/p.sum(dim=-2,keepdim=True).clamp_min(1e-12)
        mixed=torch.einsum("btij,btjd->btid",p.to(streams.dtype),streams)
        return mixed.mean(dim=2)

class SECEBlock(nn.Module):
    """One wave layer plus per-layer fast plasticity; fusion runs every 4th layer."""
    def __init__(self,d_model:int,*,modes:int=4,use_emergency_attention:bool=False,
                 use_cognitive_fusion:bool=False):
        super().__init__()
        if d_model%8: raise ValueError("d_model must be divisible by 8 for Cl(3,0)")
        self.d_model=d_model
        self.use_cognitive_fusion=bool(use_cognitive_fusion)
        self.wave=DualFormWaveField(d_model,modes=modes)
        # Two learned projections per layer provide the key/value transforms
        # around the caller-owned, session-local Cholesky fast-weight matrix.
        self.plasticity_key=nn.Linear(d_model,d_model,bias=False)
        self.plasticity_value=nn.Linear(d_model,d_model,bias=False)
        self.plasticity_gate=nn.Parameter(torch.tensor(0.0))
        self.clifford=CliffordMix(d_model) if self.use_cognitive_fusion else None
        self.fusion=FourStreamSinkhorn(d_model) if self.use_cognitive_fusion else None
        self.norm=nn.LayerNorm(d_model)
        self.emergency_attention=EmergencyAttention(d_model) if use_emergency_attention else None

    def forward(self,x:Tensor,state:WaveState|None=None,*,streaming:bool=False,
                fast_weight:Tensor|None=None):
        if streaming:
            wave,next_state=self.wave.forward_recurrent(x,state)
        else:
            wave,next_state=self.wave(x),None
        if self.use_cognitive_fusion:
            geo=self.clifford(x)
            streams=torch.stack((x,wave,geo,0.5*(wave+geo)),dim=2)
            y=self.norm(x+self.fusion(streams))
        else:
            y=self.norm(wave)
        if fast_weight is not None:
            if fast_weight.shape!=(self.d_model,self.d_model):
                raise ValueError("session fast-weight matrix has incompatible shape")
            keys=self.plasticity_key(y)
            retrieved=F.linear(keys,fast_weight.to(device=keys.device,dtype=keys.dtype))
            y=y+torch.tanh(self.plasticity_gate)*self.plasticity_value(retrieved)
        if self.emergency_attention is not None:
            y=self.emergency_attention(y)
        return y,next_state
