"""Detachable local causal attention bridge; disabled path is identity."""
from __future__ import annotations
import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F

class EmergencyAttention(nn.Module):
    def __init__(self, d_model: int, heads: int = 4, window: int = 256, initial_gate: float = 1.0):
        super().__init__()
        if d_model <= 0 or heads <= 0 or d_model % heads or window <= 0:
            raise ValueError("invalid attention dimensions")
        self.d_model, self.heads, self.window = d_model, heads, window
        self.q = nn.Linear(d_model,d_model,bias=False)
        self.k = nn.Linear(d_model,d_model,bias=False)
        self.v = nn.Linear(d_model,d_model,bias=False)
        self.o = nn.Linear(d_model,d_model,bias=False)
        self.gate = nn.Parameter(torch.tensor(float(initial_gate)))
        self.enabled = True
    def forward(self, x: Tensor) -> Tensor:
        if not self.enabled or float(self.gate.detach()) == 0.0:
            return x
        b,n,d = x.shape
        dh = d // self.heads
        q = self.q(x).view(b,n,self.heads,dh).transpose(1,2)
        k = self.k(x).view(b,n,self.heads,dh).transpose(1,2)
        v = self.v(x).view(b,n,self.heads,dh).transpose(1,2)
        t = torch.arange(n,device=x.device)
        allowed = (t[:,None] >= t[None,:]) & (t[:,None] - t[None,:] < self.window)
        y = F.scaled_dot_product_attention(q,k,v,attn_mask=allowed[None,None],is_causal=False)
        y = y.transpose(1,2).reshape(b,n,d)
        return x + self.gate * self.o(y)
    def detach_bridge(self):
        self.enabled = False
        with torch.no_grad():
            self.gate.zero_()
