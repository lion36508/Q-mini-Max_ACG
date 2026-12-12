"""Dual-form damped complex-wave mixer.

Training path uses chunked causal matrix multiplication (default chunk=64), so
there is no Python loop over individual tokens. Streaming inference keeps an
O(modes * width) complex state. The explicit scalar scan remains a reference.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor,nn
import torch.nn.functional as F

@dataclass
class WaveState:
    real:Tensor
    imag:Tensor

class DualFormWaveField(nn.Module):
    def __init__(self,d_model:int,modes:int=4,chunk_size:int=64):
        super().__init__()
        if min(d_model,modes,chunk_size)<=0: raise ValueError("d_model, modes and chunk_size must be positive")
        self.d_model,self.modes,self.chunk_size=d_model,modes,chunk_size
        self.input_projection=nn.Linear(d_model,d_model,bias=False)
        self.state_projection=nn.Linear(d_model,d_model,bias=False)
        self.output_projection=nn.Linear(d_model,d_model,bias=False)
        self.raw_decay=nn.Parameter(torch.full((modes,d_model),-1.0))
        self.raw_frequency=nn.Parameter(torch.zeros(modes,d_model))
        self.mode_gain=nn.Parameter(torch.full((modes,d_model),1.0/modes))

    def poles(self,device,dtype):
        decay=F.softplus(self.raw_decay.float()).clamp(1e-5,10.0)
        frequency=torch.sigmoid(self.raw_frequency.float())*torch.pi
        radius=torch.exp(-decay)
        return (radius*torch.cos(frequency)).to(device=device,dtype=dtype),(radius*torch.sin(frequency)).to(device=device,dtype=dtype)

    def _chunk_matrices(self,length:int,device,dtype):
        lag=torch.arange(length,device=device)
        lag=(lag[:,None]-lag[None,:]).clamp_min(0).to(torch.float32)
        causal=torch.tril(torch.ones((length,length),device=device,dtype=torch.float32))
        decay=F.softplus(self.raw_decay.float()).clamp(1e-5,10.0)
        freq=torch.sigmoid(self.raw_frequency.float())*torch.pi
        envelope=torch.exp(-decay[...,None,None]*lag)
        angle=freq[...,None,None]*lag
        return (envelope*torch.cos(angle)*causal).to(dtype),(envelope*torch.sin(angle)*causal).to(dtype)

    def forward_chunked_gemm(self,x:Tensor,state:WaveState|None=None,*,detach_state:bool=False):
        if x.ndim!=3 or x.shape[-1]!=self.d_model:
            raise ValueError(f"x must be [batch,time,{self.d_model}]")
        b,n,d=x.shape
        u=self.input_projection(x)
        if state is None:
            real=u.new_zeros((b,self.modes,d));imag=u.new_zeros((b,self.modes,d))
        else:
            if state.real.shape!=(b,self.modes,d) or state.imag.shape!=(b,self.modes,d):
                raise ValueError("wave state shape mismatch")
            real=state.real.to(device=x.device,dtype=u.dtype)
            imag=state.imag.to(device=x.device,dtype=u.dtype)
        outputs=[]
        c=self.chunk_size
        h_real,h_imag=self._chunk_matrices(c,x.device,u.dtype)
        decay=F.softplus(self.raw_decay.float()).clamp(1e-5,10.0)
        frequency=torch.sigmoid(self.raw_frequency.float())*torch.pi
        k=torch.arange(1,c+1,device=x.device,dtype=torch.float32)
        envelope=torch.exp(-decay[...,None]*k)
        power_real=(envelope*torch.cos(frequency[...,None]*k)).to(u.dtype)
        power_imag=(envelope*torch.sin(frequency[...,None]*k)).to(u.dtype)
        for start in range(0,n,c):
            chunk=u[:,start:start+c,:]
            valid=chunk.shape[1]
            if valid<c:
                chunk=F.pad(chunk,(0,0,0,c-valid))
            # [B,1,D,C] x [1,M,D,C,C] -> [B,M,D,C]
            row=chunk.transpose(1,2)[:,None,:,None,:]
            local_real=torch.matmul(row,h_real[None].transpose(-1,-2)).squeeze(-2)
            local_imag=torch.matmul(row,h_imag[None].transpose(-1,-2)).squeeze(-2)
            carry_real=real.unsqueeze(-1)*power_real[None]-imag.unsqueeze(-1)*power_imag[None]
            carry_imag=real.unsqueeze(-1)*power_imag[None]+imag.unsqueeze(-1)*power_real[None]
            z_real=local_real+carry_real
            z_imag=local_imag+carry_imag
            current=(z_real*self.mode_gain.to(u.dtype)[None,:,:,None]).sum(dim=1).transpose(1,2)
            outputs.append(current[:,:valid,:])
            real=z_real[:,:,:,-1] if valid==c else z_real[:,:,:,valid-1]
            imag=z_imag[:,:,:,-1] if valid==c else z_imag[:,:,:,valid-1]
        y=torch.cat(outputs,dim=1) if outputs else u.new_zeros((b,0,d))
        result=x+self.output_projection(self.state_projection(y))
        next_state=WaveState(real.detach(),imag.detach()) if detach_state else WaveState(real,imag)
        return result,next_state

    def forward_fft(self,x:Tensor)->Tensor:
        if x.ndim!=3 or x.shape[-1]!=self.d_model: raise ValueError(f"x must be [batch,time,{self.d_model}]")
        b,n,d=x.shape
        if n==0: return x
        u=self.input_projection(x)
        nfft=1<<(2*n-2).bit_length() if n>1 else 1
        uf=torch.fft.rfft(u.float().transpose(1,2),n=nfft,dim=-1)
        t=torch.arange(n,device=x.device,dtype=torch.float32)
        decay=F.softplus(self.raw_decay.float()).clamp(1e-5,10.0)
        freq=torch.sigmoid(self.raw_frequency.float())*torch.pi
        kernels=torch.exp(-decay[...,None]*t)*torch.cos(freq[...,None]*t)
        hf=torch.fft.rfft(kernels,n=nfft,dim=-1)
        mixed=torch.fft.irfft(uf[:,None]*hf[None],n=nfft,dim=-1)[...,:n]
        y=(mixed*self.mode_gain.float()[None,:,:,None]).sum(dim=1).transpose(1,2)
        return x+self.output_projection(self.state_projection(y.to(dtype=x.dtype)))

    def forward_recurrent(self,x:Tensor,state:WaveState|None=None):
        if x.ndim!=3 or x.shape[-1]!=self.d_model: raise ValueError(f"x must be [batch,time,{self.d_model}]")
        b,n,d=x.shape
        u=self.input_projection(x)
        if state is None:
            real=u.new_zeros((b,self.modes,d));imag=u.new_zeros((b,self.modes,d))
        else:
            if state.real.shape!=(b,self.modes,d) or state.imag.shape!=(b,self.modes,d):
                raise ValueError("wave state shape mismatch")
            real=state.real.to(device=x.device,dtype=u.dtype);imag=state.imag.to(device=x.device,dtype=u.dtype)
        pr,pi=self.poles(x.device,u.dtype)
        outputs=[]
        for t in range(n):
            ur=u[:,t:t+1,:]
            nr=pr[None]*real-pi[None]*imag+ur
            ni=pi[None]*real+pr[None]*imag
            real,imag=nr,ni
            outputs.append((real*self.mode_gain[None].to(real.dtype)).sum(dim=1))
        y=torch.stack(outputs,dim=1) if outputs else u.new_zeros((b,0,d))
        return x+self.output_projection(self.state_projection(y)),WaveState(real.detach(),imag.detach())

    def forward(self,x:Tensor)->Tensor:
        return self.forward_chunked_gemm(x,detach_state=False)[0]
