"""Integer pair-LUT reference for five-symbol dot products.

Correctness-oriented PyTorch reference, not a fused CUDA/T-MAC kernel.
Final group scaling still requires floating-point multiplication.
"""
from __future__ import annotations
import torch
from torch import Tensor
from .quant_5sym import CODEBOOK_INTEGER_HALVES

def quantize_activations(x:Tensor,qmax:int=127):
    if not x.is_floating_point() or x.ndim!=2: raise ValueError("x must be floating [batch,features]")
    if qmax<=0: raise ValueError("qmax must be positive")
    scale=x.detach().abs().amax(-1,keepdim=True).clamp_min(1e-8)/qmax
    return torch.round(x/scale).clamp(-qmax,qmax).to(torch.int32),scale.squeeze(-1)

def lut_linear(x_int:Tensor,weight_codes:Tensor,weight_scales:Tensor,x_scale:Tensor,
               group_size:int=64,bias:Tensor|None=None)->Tensor:
    if x_int.ndim!=2 or weight_codes.ndim!=2: raise ValueError("x_int and weight_codes must be rank-2")
    batch,in_features=x_int.shape
    out_features,in2=weight_codes.shape
    if in2!=in_features or group_size<=0 or group_size%2 or in_features%group_size:
        raise ValueError("incompatible features or group_size (must be even)")
    groups=in_features//group_size
    if weight_scales.numel()!=out_features*groups:
        raise ValueError("weight_scales must contain out*groups values")
    if x_scale.numel()!=batch: raise ValueError("x_scale must contain one scale per batch row")
    if bool(((weight_codes<0)|(weight_codes>4)).any()): raise ValueError("weight codes must be in [0,4]")
    device=x_int.device
    code=torch.tensor(CODEBOOK_INTEGER_HALVES,dtype=torch.int32,device=device)
    ap=x_int.to(torch.int32).reshape(batch,groups,group_size//2,2)
    wp=weight_codes.to(torch.long).reshape(out_features,groups,group_size//2,2)
    encoded=wp[...,0]*5+wp[...,1]
    pair0,pair1=torch.meshgrid(torch.arange(5,device=device),torch.arange(5,device=device),indexing="ij")
    w0,w1=code[pair0.reshape(-1)],code[pair1.reshape(-1)]
    lut=ap[...,0,None]*w0+ap[...,1,None]*w1
    lut=lut[:,None].expand(batch,out_features,groups,group_size//2,25)
    idx=encoded[None,...,None].expand(batch,out_features,groups,group_size//2,1)
    accum=lut.gather(-1,idx).squeeze(-1).sum(-1).to(torch.float32)
    scales=weight_scales.to(torch.float32).reshape(out_features,groups)
    out=(accum*(scales[None,:,:]*0.5)).sum(-1)*x_scale.to(device=device,dtype=torch.float32)[:,None]
    return out+bias.to(device=device,dtype=out.dtype) if bias is not None else out
