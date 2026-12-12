"""Detachable causal grouped-query attention bridge with bounded stream cache."""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch import Tensor,nn
import torch.nn.functional as F

@dataclass
class EmergencyAttentionState:
    keys:Tensor
    values:Tensor

class EmergencyAttention(nn.Module):
    """Causal GQA with a persistent O(window × KV-heads × head_dim) cache."""
    def __init__(self,d_model:int,heads:int=4,window:int=256,initial_gate:float=1.0,
                 kv_heads:int|None=None):
        super().__init__()
        kv_heads=max(1,heads//4) if kv_heads is None else kv_heads
        if (d_model<=0 or heads<=0 or kv_heads<=0 or d_model%heads or
            heads%4 or heads%kv_heads or heads//kv_heads!=4 or
            window<=0 or not math.isfinite(initial_gate)):
            raise ValueError("GQA requires a 4:1 query/KV-head ratio and valid dimensions")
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

    def _project_qkv(self,x:Tensor):
        b,n,_=x.shape
        q=self.q(x).view(b,n,self.heads,self.head_dim).transpose(1,2)
        k=self.k(x).view(b,n,self.kv_heads,self.head_dim).transpose(1,2)
        v=self.v(x).view(b,n,self.kv_heads,self.head_dim).transpose(1,2)
        return q,k,v

    def _causal_attention(self,q:Tensor,k:Tensor,v:Tensor,query_start:int)->Tensor:
        # Keep only KV heads in persistent storage; expand transiently for
        # attention arithmetic to preserve the grouped-query cache reduction.
        if k.shape[1]!=q.shape[1]:
            repeat=self.heads//self.kv_heads
            k=k.repeat_interleave(repeat,dim=1)
            v=v.repeat_interleave(repeat,dim=1)
        q_len=q.shape[-2]
        k_len=k.shape[-2]
        query_positions=query_start+torch.arange(q_len,device=q.device)
        key_positions=torch.arange(k_len,device=q.device)
        allowed=((query_positions[:,None]>=key_positions[None,:]) &
                 ((query_positions[:,None]-key_positions[None,:])<self.window))
        return F.scaled_dot_product_attention(q,k,v,attn_mask=allowed[None,None],is_causal=False)

    def forward(self,x:Tensor)->Tensor:
        if x.ndim!=3 or x.shape[-1]!=self.d_model:
            raise ValueError(f"x must have shape [batch,time,{self.d_model}]")
        if not self.enabled or float(self.gate)==0.0:
            return x
        q,k,v=self._project_qkv(x)
        y=self._causal_attention(q,k,v,query_start=0)
        y=y.transpose(1,2).reshape_as(x)
        return x+self.gate.to(dtype=x.dtype)*self.o(y)

    def forward_streaming(self,x:Tensor,state:EmergencyAttentionState|None=None
                          )->tuple[Tensor,EmergencyAttentionState|None]:
        """Process a chunk and return a detached last-(window-1) K/V state."""
        if x.ndim!=3 or x.shape[-1]!=self.d_model or x.shape[1]==0:
            raise ValueError(f"x must have non-empty shape [batch,time,{self.d_model}]")
        if not self.enabled:
            return x,None
        b,n,_=x.shape
        q,k_new,v_new=self._project_qkv(x)
        if state is None:
            k_past=k_new[:,:,:0,:]
            v_past=v_new[:,:,:0,:]
        else:
            if state.keys.ndim!=4 or state.values.shape!=state.keys.shape:
                raise ValueError("saved GQA cache key/value shapes are invalid")
            if state.keys.shape[:2]!=(b,self.kv_heads) or state.keys.shape[-1]!=self.head_dim:
                raise ValueError("saved GQA cache batch/head dimensions are incompatible")
            if state.keys.shape[-2]>self.window-1:
                raise ValueError("saved GQA cache exceeds the configured sliding window")
            if (not state.keys.is_floating_point() or not state.values.is_floating_point() or
                not bool(torch.isfinite(state.keys).all() and torch.isfinite(state.values).all())):
                raise ValueError("saved GQA cache must contain finite floating-point tensors")
            k_past=state.keys.to(device=x.device,dtype=k_new.dtype)
            v_past=state.values.to(device=x.device,dtype=v_new.dtype)
        cache_length=k_past.shape[-2]
        k_all=torch.cat((k_past,k_new),dim=-2)
        v_all=torch.cat((v_past,v_new),dim=-2)

        if float(self.gate)==0.0:
            result=x
        else:
            y=self._causal_attention(q,k_all,v_all,query_start=cache_length)
            y=y.transpose(1,2).reshape_as(x)
            result=x+self.gate.to(dtype=x.dtype)*self.o(y)

        keep=max(0,self.window-1)
        if keep:
            next_keys=k_all[:,:,-keep:,:].detach()
            next_values=v_all[:,:,-keep:,:].detach()
        else:
            next_keys=k_all[:,:,:0,:].detach()
            next_values=v_all[:,:,:0,:].detach()
        return result,EmergencyAttentionState(next_keys,next_values)

    def detach_bridge(self)->None:
        self.enabled=False
        self.set_gate(0.0)
