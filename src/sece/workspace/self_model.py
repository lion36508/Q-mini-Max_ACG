"""Recursive self-state and attention-schema monitor with calibrated auxiliaries."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor,nn
import torch.nn.functional as F

@dataclass(frozen=True)
class SelfModelOutput:
    state:Tensor
    confidence:Tensor
    uncertainty:Tensor
    attention_schema:Tensor
    calibration_loss:Tensor

class RecursiveSelfModel(nn.Module):
    def __init__(self,d_model:int,self_dim:int|None=None):
        super().__init__()
        if d_model<=0: raise ValueError("d_model must be positive")
        self.d_model=d_model
        self.self_dim=self_dim or d_model
        self.update=nn.Sequential(nn.Linear(d_model*2+4,self.self_dim),nn.Tanh(),nn.Linear(self.self_dim,self.self_dim))
        self.attention_schema=nn.Sequential(nn.Linear(d_model+3,d_model),nn.GELU(),nn.Linear(d_model,d_model),nn.Sigmoid())
        self.confidence_head=nn.Sequential(nn.Linear(d_model+4,d_model//2 or 1),nn.GELU(),nn.Linear(d_model//2 or 1,1))
    def forward(self,summary:Tensor,previous:Tensor|None,prediction_error:Tensor,
                integrity_error:Tensor,valence:Tensor,risk:Tensor,
                attention_entropy:Tensor,correctness_target:Tensor|None=None)->SelfModelOutput:
        if summary.ndim!=2 or summary.shape[-1]!=self.d_model: raise ValueError("summary must be [B,d_model]")
        b=summary.shape[0]
        signals=[v.reshape(b,1).to(summary) for v in (prediction_error,integrity_error,valence,risk)]
        signal=torch.cat(signals,dim=-1)
        prev=summary.new_zeros((b,self.self_dim)) if previous is None else previous.to(summary)
        if prev.shape!=(b,self.self_dim): raise ValueError("previous self-state shape mismatch")
        state=torch.tanh(prev+self.update(torch.cat((summary,summary,signal),dim=-1)))
        entropy=attention_entropy.reshape(b,1).to(summary)
        schema=self.attention_schema(torch.cat((summary,entropy,signals[1],signals[3]),dim=-1))
        confidence=torch.sigmoid(self.confidence_head(torch.cat((summary,signal),dim=-1))).squeeze(-1)
        uncertainty=1.0-confidence
        if correctness_target is None:
            calibration=summary.new_zeros(())
        else:
            target=correctness_target.reshape(b).to(confidence).clamp(0,1)
            calibration=F.binary_cross_entropy(confidence,target)
        return SelfModelOutput(state,confidence,uncertainty,schema,calibration)
