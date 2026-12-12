"""Detachable causal grouped-query attention bridge.

The bridge uses standard GQA: each KV head is shared by a fixed group of query
heads. Its homotopy alpha is a persistent control buffer, not a trained weight,
so the flagship parameter ledger counts only q/k/v/output matrices.
"""
from __future__ import annotations
import math
import torch
from torch import Tensor,nn
import torch.nn.functional as F

class EmergencyAttention(nn.Module):
    def __init__(self,d_model:int,heads:int=4,window:int=256,initial_gate:float=1.0,
                 kv_heads:int|None=None):
        super().__init__()
        kv_heads=max(1,heads//4) if kv_heads is None else kv_heads
        if (d_model<=0 or heads<=0 or kv_heads<=0 or d_model%heads or
            heads%4 or heads%kv_heads or heads//kv_heads!=4 or
            window<=0 or not math.isfinite(initial_gate)):
            raise ValueError("invalid grouped-query attention dimensions or gate")
        self.d_model,self.heads,self.kv_heads,self.window=d_model,heads,kv_heads,window
        self.head_dim=d_model//heads
        self.q=nn.Linear(d_model,d_model,bias=False)
        self.k=nn.Linear(d_model,kv_heads*self.head_dim,bias=False)
        self.v=nn.Linear(d_model,kv_heads*self.head_dim,bias=False)
        self.o=nn.Linear(d_model,d_model,bias=False)
        self.register_buffer("gate",torch.tensor(float(initial_gate)),persistent=True)
        self.enabled=True

    def set_gate(self,alpha:float)->None:
        if not math.isfinite(alpha) or not 0.0<=alpha<=1.0:
            raise ValueError("homotopy alpha must be finite and in [0,1]")
        self.gate.fill_(float(alpha))

    def forward(self,x:Tensor)->Tensor:
        if x.ndim!=3 or x.shape[-1]!=self.d_model:
            raise ValueError(f"x must have shape [batch,time,{self.d_model}]")
        if not self.enabled or float(self.gate)==0.0:
            return x
        b,n,d=x.shape
        q=self.q(x).view(b,n,self.heads,self.head_dim).transpose(1,2)
        k=self.k(x).view(b,n,self.kv_heads,self.head_dim).transpose(1,2)
        v=self.v(x).view(b,n,self.kv_heads,self.head_dim).transpose(1,2)
        if self.heads!=self.kv_heads:
            repeat=self.heads//self.kv_heads
            k=k.repeat_interleave(repeat,dim=1)
            v=v.repeat_interleave(repeat,dim=1)
        positions=torch.arange(n,device=x.device)
        allowed=(positions[:,None]>=positions[None,:]) & ((positions[:,None]-positions[None,:])<self.window)
        y=F.scaled_dot_product_attention(q,k,v,attn_mask=allowed[None,None],is_causal=False)
        y=y.transpose(1,2).reshape(b,n,d)
        return x+self.gate.to(dtype=x.dtype)*self.o(y)

    def detach_bridge(self)->None:
        self.enabled=False
        self.set_gate(0.0)
