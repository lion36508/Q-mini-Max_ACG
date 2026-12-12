"""Memory-efficient five-symbol quantization and trainable quantized Linear.

Nearest-code thresholds remove the temporary (...,5) distance tensor. The
annealing path transitions each weight group from full precision to the
five-symbol codebook over the configured warmup fraction. This is fake
quantization with STE gradients, not a packed low-bit inference kernel.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor,nn
import torch.nn.functional as F

CODEBOOK=(-1.5,-0.5,0.0,0.5,1.5)
CODEBOOK_INTEGER_HALVES=(-3,-1,0,1,3)

@dataclass(frozen=True)
class QuantizedTensor:
    weight:Tensor
    codes:Tensor
    scales:Tensor
    attraction_loss:Tensor

def branchless_five_symbol_quantize(weight:Tensor,group_size:int=64,eps:float=1e-8)->QuantizedTensor:
    if not isinstance(weight,Tensor) or not weight.is_floating_point():
        raise TypeError("weight must be a floating point tensor")
    if isinstance(group_size,bool) or not isinstance(group_size,int) or group_size<=0:
        raise ValueError("group_size must be a positive integer")
    if weight.numel()==0 or weight.numel()%group_size:
        raise ValueError("weight size must be non-zero and divisible by group_size")
    if not bool(torch.isfinite(weight).all()):
        raise ValueError("weight contains NaN or infinity")
    grouped=weight.reshape(-1,group_size).float()
    scales=(grouped.square().mean(-1,keepdim=True)+eps).sqrt().clamp_min(eps)
    normalized=grouped/scales
    codes=((normalized>-1.0).to(torch.int64)
           +(normalized>-0.25).to(torch.int64)
           +(normalized>0.25).to(torch.int64)
           +(normalized>1.0).to(torch.int64))
    levels=torch.tensor(CODEBOOK,device=weight.device,dtype=torch.float32)
    hard=(levels[codes]*scales).to(weight.dtype).reshape_as(weight)
    ste=weight+(hard-weight).detach()
    attraction=(weight.float()-hard.float()).square().mean()
    return QuantizedTensor(ste,codes.reshape_as(weight),scales.squeeze(-1),attraction)

def annealed_five_symbol_quantize(weight:Tensor,step:int,total_steps:int,*,group_size:int=64,
                                  anneal_fraction:float=0.1,eps:float=1e-8)->QuantizedTensor:
    """Blend full-precision weights into hard five-symbol values over warmup."""
    if total_steps<=0 or step<0: raise ValueError("step must be non-negative and total_steps positive")
    if not 0.0<anneal_fraction<=1.0: raise ValueError("anneal_fraction must be in (0,1]")
    if weight.numel()==0: raise ValueError("weight cannot be empty")
    flat=weight.reshape(-1)
    pad=(-flat.numel())%group_size
    padded=F.pad(flat,(0,pad)) if pad else flat
    quantized=branchless_five_symbol_quantize(padded,group_size,eps)
    codes=quantized.codes.reshape(-1)[:flat.numel()].clone()
    hard=quantized.weight.reshape(-1)[:flat.numel()].clone()
    scales=quantized.scales.clone()
    # The final partial group uses its actual element count for RMS scaling;
    # zero padding must not artificially lower its group scale.
    remainder=flat.numel()%group_size
    if remainder:
        start=flat.numel()-remainder
        tail=flat[start:].float()
        tail_scale=(tail.square().mean()+eps).sqrt().clamp_min(eps)
        normalized=tail/tail_scale
        tail_codes=((normalized>-1.0).to(torch.int64)
                    +(normalized>-0.25).to(torch.int64)
                    +(normalized>0.25).to(torch.int64)
                    +(normalized>1.0).to(torch.int64))
        levels=torch.tensor(CODEBOOK,device=weight.device,dtype=torch.float32)
        hard[start:]=(levels[tail_codes]*tail_scale).to(weight.dtype)
        codes[start:]=tail_codes
        scales[-1]=tail_scale
    hard=hard.reshape_as(weight)
    rho=min(1.0,float(step)/(float(total_steps)*anneal_fraction))
    blend=(1.0-rho)*weight+rho*hard
    ste=weight+(blend-weight).detach()
    attraction=(weight.float()-hard.float()).square().mean()
    return QuantizedTensor(ste,codes.reshape_as(weight),scales,attraction)

class FiveSymbolLinear(nn.Linear):
    """nn.Linear-compatible STE layer with a per-training-run quantization schedule."""
    def __init__(self,in_features:int,out_features:int,bias:bool=True,*,group_size:int=64,
                 device=None,dtype=None):
        super().__init__(in_features,out_features,bias=bias,device=device,dtype=dtype)
        if group_size<=0: raise ValueError("group_size must be positive")
        self.group_size=int(group_size)
        self.quantization_enabled=False
        self.quantization_step=0
        self.quantization_total_steps=1
        self.anneal_fraction=0.1
    def set_quantization_schedule(self,step:int,total_steps:int,*,enabled:bool=True,
                                  anneal_fraction:float=0.1)->None:
        if step<0 or total_steps<=0: raise ValueError("invalid quantization step schedule")
        if not 0.0<anneal_fraction<=1.0: raise ValueError("anneal_fraction must be in (0,1]")
        self.quantization_step=int(step)
        self.quantization_total_steps=int(total_steps)
        self.quantization_enabled=bool(enabled)
        self.anneal_fraction=float(anneal_fraction)
    def forward(self,input:Tensor)->Tensor:
        if not self.quantization_enabled:
            return F.linear(input,self.weight,self.bias)
        quantized=annealed_five_symbol_quantize(
            self.weight,self.quantization_step,self.quantization_total_steps,
            group_size=self.group_size,anneal_fraction=self.anneal_fraction)
        return F.linear(input,quantized.weight,self.bias)

def convert_to_five_symbol_linears(module:nn.Module,*,group_size:int=64)->int:
    """Recursively replace Linear leaves while preserving weights and biases.

    MultiheadAttention's out_proj is intentionally left as nn.Linear because
    PyTorch applies it through functional weights; that path does not call a
    child module's forward method and would otherwise bypass the quantizer.
    """
    if group_size<=0: raise ValueError("group_size must be positive")
    converted=0
    for name,child in list(module.named_children()):
        if isinstance(module,nn.MultiheadAttention) and name=="out_proj":
            continue
        if isinstance(child,FiveSymbolLinear):
            continue
        if isinstance(child,nn.Linear):
            replacement=FiveSymbolLinear(
                child.in_features,child.out_features,bias=child.bias is not None,
                group_size=group_size,device=child.weight.device,dtype=child.weight.dtype)
            with torch.no_grad():
                replacement.weight.copy_(child.weight)
                if child.bias is not None:
                    replacement.bias.copy_(child.bias)
            replacement.weight.requires_grad_(child.weight.requires_grad)
            if child.bias is not None:
                replacement.bias.requires_grad_(child.bias.requires_grad)
            setattr(module,name,replacement)
            converted+=1
        else:
            converted+=convert_to_five_symbol_linears(child,group_size=group_size)
    return converted

def set_five_symbol_schedule(module:nn.Module,step:int,total_steps:int,*,enabled:bool=True,
                             anneal_fraction:float=0.1)->int:
    """Apply one consistent quantization schedule to all converted Linear modules."""
    count=0
    for child in module.modules():
        if isinstance(child,FiveSymbolLinear):
            child.set_quantization_schedule(step,total_steps,enabled=enabled,
                                            anneal_fraction=anneal_fraction)
            count+=1
    return count

def decode_codes(codes:Tensor,scales:Tensor,group_size:int=64)->Tensor:
    if codes.numel()==0 or codes.numel()%group_size:
        raise ValueError("code size must be divisible by group_size")
    if codes.min().item()<0 or codes.max().item()>4:
        raise ValueError("codes must be in [0,4]")
    flat=codes.reshape(-1,group_size)
    if scales.numel()!=flat.shape[0]: raise ValueError("one scale is required per group")
    book=torch.tensor(CODEBOOK,device=codes.device,dtype=scales.dtype)
    return (book[flat.long()]*scales.reshape(-1,1)).reshape_as(codes)
