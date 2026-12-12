"""Bounded routed-attractor latent refinement using damped KDK updates."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor, nn
import torch.nn.functional as F

@dataclass(frozen=True)
class HamiltonianResult:
    state: Tensor
    selected_banks: Tensor
    selected_attractors: Tensor
    energy: Tensor
    steps_used: Tensor

class RoutedHamiltonianAttractors(nn.Module):
    def __init__(self, d_model: int, banks: int = 8, slots_per_bank: int = 16, top_k_banks: int = 2, damping: float = 0.2):
        super().__init__()
        if min(d_model,banks,slots_per_bank,top_k_banks) <= 0 or top_k_banks > banks or damping < 0:
            raise ValueError("invalid attractor configuration")
        self.d_model,self.banks,self.slots_per_bank,self.top_k_banks=d_model,banks,slots_per_bank,top_k_banks
        self.damping=float(damping)
        self.attractors=nn.Parameter(torch.randn(banks,slots_per_bank,d_model)*0.02)
        self.log_stiffness=nn.Parameter(torch.zeros(d_model))
        self.router=nn.Linear(d_model,banks,bias=False)

    def forward(self, x: Tensor, *, steps: int = 4, max_steps: int = 8, threshold: float = 1e-4) -> HamiltonianResult:
        if x.ndim != 2 or x.shape[-1] != self.d_model:
            raise ValueError("x must have shape [batch,d_model]")
        if steps < 1 or max_steps < steps or max_steps > 8 or threshold < 0:
            raise ValueError("steps must be 1..max_steps<=8; threshold non-negative")
        bank_scores=self.router(x)
        banks=bank_scores.topk(self.top_k_banks,dim=-1).indices
        selected=self.attractors[banks] # [B,K,S,D]
        flat=selected.flatten(1,2)
        similarity=F.normalize(x,dim=-1).unsqueeze(1)*F.normalize(flat,dim=-1)
        scores=similarity.sum(-1)
        best=scores.topk(min(4,flat.shape[1]),dim=-1).indices
        centers=flat.gather(1,best.unsqueeze(-1).expand(-1,-1,self.d_model))
        weights=torch.softmax(scores.gather(1,best),dim=-1)
        target=(centers*weights.unsqueeze(-1)).sum(1)
        stiffness=F.softplus(self.log_stiffness).clamp(0.05,4.0)
        q=x
        p=torch.zeros_like(x)
        eta=0.5 / float(stiffness.max().sqrt().detach().clamp_min(1e-6))
        active=torch.ones(x.shape[0],device=x.device,dtype=torch.bool)
        used=torch.zeros(x.shape[0],device=x.device,dtype=torch.long)
        for _ in range(max_steps):
            if _ >= steps and not bool(active.any()):
                break
            force=stiffness*(q-target)
            p_half=p-0.5*eta*force
            q_next=q+eta*p_half
            p_next=(p_half-0.5*eta*stiffness*(q_next-target))*torch.exp(torch.tensor(-self.damping*eta,device=x.device))
            energy=0.5*(p_next.square()+stiffness*(q_next-target).square()).sum(-1)
            run=(used < steps) & active
            q=torch.where(run[:,None],q_next,q)
            p=torch.where(run[:,None],p_next,p)
            used=used+run.long()
            active=active & (energy > threshold)
        final_energy=0.5*(p.square()+stiffness*(q-target).square()).sum(-1)
        chosen_banks=banks
        return HamiltonianResult(q,chosen_banks,best,final_energy,used)
