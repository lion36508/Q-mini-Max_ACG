"""FP32 chunked ridge plasticity with explicit session-owned null-space."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor,nn

@dataclass(frozen=True)
class PlasticityReport:
    samples:int
    residual_before:float
    residual_after:float
    protected_drift:float
    cholesky_info:int

class ChunkedOrthogonalPlasticity(nn.Module):
    """Fast-weight operator with functional, caller-owned update state."""
    def __init__(self,in_features:int,out_features:int,*,max_chunk:int=64,ridge:float=1e-3,learning_rate:float=1.0):
        super().__init__()
        if min(in_features,out_features,max_chunk)<=0 or max_chunk>64 or ridge<=0 or learning_rate<=0:
            raise ValueError("invalid plasticity dimensions or hyperparameters")
        self.in_features,self.out_features,self.max_chunk=in_features,out_features,max_chunk
        self.ridge,self.learning_rate=float(ridge),float(learning_rate)
        self.register_buffer("fast_weight",torch.zeros(out_features,in_features,dtype=torch.float32))
        self.register_buffer("protected_basis",torch.empty(in_features,0,dtype=torch.float32))
    @torch.no_grad()
    def set_protected_basis(self,basis:Tensor):
        if basis.ndim!=2 or basis.shape[0]!=self.in_features or basis.shape[1]>self.in_features:
            raise ValueError("basis must have shape [in_features,rank]")
        q,_=torch.linalg.qr(basis.float(),mode="reduced")
        self.protected_basis=q
    def forward(self,keys:Tensor,weight:Tensor|None=None)->Tensor:
        w=self.fast_weight if weight is None else weight
        if w.shape!=(self.out_features,self.in_features): raise ValueError("session fast-weight shape mismatch")
        return keys.to(device=w.device,dtype=w.dtype)@w.t()
    @torch.no_grad()
    def functional_update(self,keys:Tensor,values:Tensor,weight:Tensor|None=None,*,
                           protected_basis:Tensor|None=None,learning_rate:float|None=None)->tuple[PlasticityReport,Tensor]:
        if keys.ndim!=2 or values.ndim!=2 or keys.shape[0]!=values.shape[0]:
            raise ValueError("keys and values must be rank-2 with matching sample count")
        count=keys.shape[0]
        if count<1 or count>self.max_chunk or keys.shape[1]!=self.in_features or values.shape[1]!=self.out_features:
            raise ValueError("sample count or feature dimensions out of range")
        x,y=keys.float(),values.float()
        if not bool(torch.isfinite(x).all() and torch.isfinite(y).all()):
            raise ValueError("non-finite plasticity input")
        base=self.fast_weight if weight is None else weight
        if base.shape!=(self.out_features,self.in_features): raise ValueError("session fast-weight shape mismatch")
        lr=self.learning_rate if learning_rate is None else float(learning_rate)
        if lr<0: raise ValueError("learning_rate must be non-negative")
        w=base.to(device=x.device,dtype=torch.float32)
        basis=self.protected_basis if protected_basis is None else protected_basis
        u=basis.to(device=x.device,dtype=torch.float32)
        if u.ndim!=2 or u.shape[0]!=self.in_features: raise ValueError("protected basis has incompatible shape")
        if u.numel():
            gram_u=u.t()@u
            if not torch.allclose(gram_u,torch.eye(u.shape[1],device=x.device),atol=1e-4,rtol=1e-4):
                raise ValueError("protected basis columns must be orthonormal")
        xp=x-(x@u)@u.t() if u.numel() else x
        residual=y-x@w.t()
        before=float(torch.linalg.vector_norm(residual))
        gram=xp@xp.t()
        trace=torch.trace(gram).clamp_min(1.0)
        ridge=max(self.ridge,0.05*float(trace/count))
        system=gram+ridge*torch.eye(count,device=x.device,dtype=torch.float32)
        chol,info=torch.linalg.cholesky_ex(system)
        if int(info.item())!=0: raise RuntimeError("ridge Gram matrix not positive definite; update not applied")
        solved=torch.cholesky_solve(xp,chol)
        delta=residual.t()@solved
        if u.numel(): delta=delta-(delta@u)@u.t()
        candidate=w+lr*delta
        if not bool(torch.isfinite(candidate).all()): raise FloatingPointError("non-finite update; update not applied")
        after=float(torch.linalg.vector_norm(y-x@candidate.t()))
        drift=float((candidate@u).abs().max()) if u.numel() else 0.0
        return PlasticityReport(count,before,after,drift,int(info.item())),candidate.detach()
    @torch.no_grad()
    def update(self,keys:Tensor,values:Tensor)->PlasticityReport:
        report,candidate=self.functional_update(keys,values,None)
        self.fast_weight.copy_(candidate.to(device=self.fast_weight.device))
        return report
