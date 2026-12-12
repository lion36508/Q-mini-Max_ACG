"""Functional integrity/interoception signals (control proxies, not felt qualia)."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor,nn

@dataclass(frozen=True)
class InteroceptionOutput:
    free_energy:Tensor
    valence:Tensor
    prediction_error:Tensor
    integrity_error:Tensor
    risk:Tensor
    progress:Tensor
    pain_proxy:Tensor
    fear_proxy:Tensor
    relief_proxy:Tensor
    frustration_proxy:Tensor

class InteroceptionEngine(nn.Module):
    def __init__(self,*,prediction_weight:float=1.0,integrity_weight:float=2.0,risk_weight:float=1.0,
                 pain_threshold:float=0.5,stuck_threshold:float=1e-3):
        super().__init__()
        if min(prediction_weight,integrity_weight,risk_weight)<0 or pain_threshold<0 or stuck_threshold<0:
            raise ValueError("weights and thresholds must be non-negative")
        self.prediction_weight,self.integrity_weight,self.risk_weight=prediction_weight,integrity_weight,risk_weight
        self.pain_threshold,self.stuck_threshold=pain_threshold,stuck_threshold
    def forward(self,prediction_error:Tensor,integrity_error:Tensor,risk:Tensor,
                previous_free_energy:Tensor|None=None)->InteroceptionOutput:
        if prediction_error.shape!=integrity_error.shape or risk.shape!=prediction_error.shape:
            raise ValueError("all interoception inputs must have identical shapes")
        pe=prediction_error.float().clamp_min(0)
        ie=integrity_error.float().clamp_min(0)
        r=risk.float().clamp_min(0)
        free=self.prediction_weight*pe.square()+self.integrity_weight*ie.square()+self.risk_weight*r.square()
        progress=torch.zeros_like(free) if previous_free_energy is None else previous_free_energy.to(free)-free
        valence=torch.tanh(progress)
        pain=(ie>self.pain_threshold).to(free.dtype)*torch.tanh(ie)
        fear=torch.tanh(r)
        relief=torch.tanh(progress.clamp_min(0))
        frustration=((free>self.pain_threshold)&(progress.abs()<self.stuck_threshold)).to(free.dtype)
        return InteroceptionOutput(free,valence,pe,ie,r,progress,pain,fear,relief,frustration)
