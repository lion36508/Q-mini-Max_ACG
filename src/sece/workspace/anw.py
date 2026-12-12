"""Autonomous Neural Workspace: specialist competition and bounded exit policy."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor,nn
import torch.nn.functional as F

@dataclass(frozen=True)
class ANWOutput:
    workspace:Tensor
    specialist_weights:Tensor
    continue_probability:Tensor
    answer_probability:Tensor
    abstain_probability:Tensor
    attention_schema:Tensor

class AutonomousNeuralWorkspace(nn.Module):
    """Four specialist proposals compete for a bounded shared workspace."""
    def __init__(self,d_model:int,specialists:int=4):
        super().__init__()
        if d_model<=0 or specialists<2: raise ValueError("invalid workspace dimensions")
        self.d_model,self.specialists=d_model,specialists
        self.query=nn.Linear(d_model,d_model,bias=False)
        self.key=nn.Linear(d_model,d_model,bias=False)
        self.value=nn.Linear(d_model,d_model,bias=False)
        self.norm=nn.LayerNorm(d_model)
        self.exit_policy=nn.Sequential(nn.Linear(d_model+3,d_model//2 or 1),nn.GELU(),nn.Linear(d_model//2 or 1,3))
        self.schema=nn.Sequential(nn.Linear(d_model+2,d_model),nn.Tanh())
    def forward(self,proposals:Tensor,previous:Tensor|None,uncertainty:Tensor,
                risk:Tensor,energy:Tensor)->ANWOutput:
        if proposals.ndim!=3 or proposals.shape[1:]!=(self.specialists,self.d_model):
            raise ValueError(f"proposals must be [B,{self.specialists},{self.d_model}]")
        b=proposals.shape[0]
        q=self.query(proposals.mean(dim=1)).unsqueeze(1)
        k=self.key(proposals);v=self.value(proposals)
        scores=(q*k).sum(-1)/(self.d_model**0.5)
        weights=torch.softmax(scores,dim=-1)
        mixed=(weights.unsqueeze(-1)*v).sum(dim=1)
        prev=torch.zeros_like(mixed) if previous is None else previous.to(mixed)
        if prev.shape!=mixed.shape: raise ValueError("previous workspace shape mismatch")
        workspace=self.norm(prev+mixed)
        signals=torch.stack((uncertainty.reshape(b),risk.reshape(b),energy.reshape(b)),dim=-1).to(workspace)
        exits=torch.softmax(self.exit_policy(torch.cat((workspace,signals),dim=-1)),dim=-1)
        schema=self.schema(torch.cat((workspace,signals[:,:2]),dim=-1))
        return ANWOutput(workspace,weights,exits[:,0],exits[:,1],exits[:,2],schema)
