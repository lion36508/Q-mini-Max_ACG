"""Small Cl(3,0) geometric-product reference over eight basis blades."""
from __future__ import annotations
import torch
from torch import Tensor,nn

def _blade_sign(a:int,b:int)->int:
    sign=1
    for i in range(3):
        if (a>>i)&1 and (b&((1<<i)-1)).bit_count()%2:
            sign=-sign
    return sign

def clifford_product(a:Tensor,b:Tensor)->Tensor:
    if a.shape[-1]!=8 or b.shape[-1]!=8:
        raise ValueError("Cl(3,0) multivectors must have 8 components")
    batch_shape=torch.broadcast_shapes(a.shape[:-1],b.shape[:-1])
    components=[[] for _ in range(8)]
    for i in range(8):
        for j in range(8):
            components[i^j].append(_blade_sign(i,j)*a[...,i]*b[...,j])
    return torch.stack([sum(terms[1:],terms[0]) for terms in components],dim=-1).expand(*batch_shape,8)

class CliffordMix(nn.Module):
    def __init__(self,d_model:int):
        super().__init__()
        if d_model<=0 or d_model%8: raise ValueError("d_model must be a positive multiple of 8")
        self.d_model=d_model
        self.to_mv=nn.Linear(d_model,d_model,bias=False)
        self.from_mv=nn.Linear(d_model,d_model,bias=False)
        self.learned=nn.Parameter(torch.zeros(d_model))
        with torch.no_grad(): self.learned[::8]=1.0
    def forward(self,x:Tensor)->Tensor:
        if x.shape[-1]!=self.d_model: raise ValueError("hidden width mismatch")
        a=self.to_mv(x).reshape(*x.shape[:-1],self.d_model//8,8)
        b=self.learned.reshape(self.d_model//8,8).to(dtype=a.dtype)
        mixed=clifford_product(a,b).reshape_as(x)
        return x+self.from_mv(mixed)
