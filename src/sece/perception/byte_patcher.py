"""Lossless static byte patches and entropy-weighted 4-byte slots."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor
import torch.nn.functional as F

_INTEGER_DTYPES=(torch.uint8,torch.int8,torch.int16,torch.int32,torch.int64)

@dataclass(frozen=True)
class BytePatches:
    words:Tensor
    valid_bytes:Tensor
    original_length:int

@dataclass(frozen=True)
class EntropyBytePatchOutput:
    slot_weights:Tensor
    entropy:Tensor
    surprisal:Tensor
    patch_bytes:Tensor
    valid_mask:Tensor
    original_length:int

class EntropyWeightedBytePatcher:
    """Static 4-byte grouping with within-patch entropy/surprisal weighting.

    This is lossless grouping of raw UTF-8 bytes, not BPE or semantic tokenization.
    It preserves one weight per original byte; padding only fills the final slot.
    """
    def __init__(self,*,entropy_threshold:float=0.5,surprisal_threshold:float=1.0,
                 entropy_gain:float=2.0,surprisal_gain:float=0.25):
        if entropy_gain<0 or surprisal_gain<0: raise ValueError("gains must be non-negative")
        self.entropy_threshold=float(entropy_threshold)
        self.surprisal_threshold=float(surprisal_threshold)
        self.entropy_gain=float(entropy_gain)
        self.surprisal_gain=float(surprisal_gain)

    def __call__(self,byte_ids:Tensor)->EntropyBytePatchOutput:
        if byte_ids.ndim!=2 or byte_ids.shape[1]==0:
            raise ValueError("byte_ids must have non-empty shape [batch,sequence]")
        if byte_ids.dtype not in _INTEGER_DTYPES:
            raise TypeError("byte_ids must be an integer tensor")
        if bool(((byte_ids<0)|(byte_ids>255)).any()):
            raise ValueError("byte IDs must be in [0,255]")
        b,n=byte_ids.shape
        groups=(n+3)//4
        pad=groups*4-n
        patches=F.pad(byte_ids.long(),(0,pad)).reshape(b,groups,4)
        positions=torch.arange(groups*4,device=byte_ids.device).reshape(groups,4)
        valid=(positions<n).unsqueeze(0).expand(b,-1,-1)
        one_hot=F.one_hot(patches.clamp(0,255),num_classes=256).to(torch.float32)
        counts=one_hot.sum(dim=2)
        totals=valid.sum(dim=2,keepdim=True).clamp_min(1).to(torch.float32)
        probabilities=counts/totals
        entropy=-(probabilities*probabilities.clamp_min(1e-8).log()).sum(dim=-1)
        # A four-byte patch has at most four distinct outcomes, so ln(4)
        # is the correct local entropy ceiling for normalization.
        norm_entropy=entropy/torch.log(torch.tensor(4.0,device=byte_ids.device))
        selected=(one_hot*probabilities.unsqueeze(2)).sum(dim=-1).clamp_min(1e-8)
        surprisal=-selected.log()
        entropy_gate=torch.sigmoid(self.entropy_gain*(norm_entropy-self.entropy_threshold))
        surprisal_gate=torch.sigmoid(surprisal-self.surprisal_threshold)
        weights=(0.5+entropy_gate.unsqueeze(-1)+self.surprisal_gain*surprisal_gate)
        weights=weights*valid.to(weights.dtype)
        return EntropyBytePatchOutput(
            weights.reshape(b,-1)[:,:n],
            entropy.repeat_interleave(4,dim=1)[:,:n],
            surprisal.reshape(b,-1)[:,:n],
            patches.to(torch.uint8),valid, n)

def pack_four_bytes(byte_ids:Tensor)->BytePatches:
    if byte_ids.ndim!=2: raise ValueError("byte_ids must have shape [batch,sequence]")
    if byte_ids.dtype not in _INTEGER_DTYPES: raise TypeError("byte_ids must be an integer tensor")
    if bool(((byte_ids<0)|(byte_ids>255)).any()): raise ValueError("byte IDs must be in [0,255]")
    batch,length=byte_ids.shape
    groups=(length+3)//4
    pad=groups*4-length
    x=F.pad(byte_ids.to(torch.int64),(0,pad)).reshape(batch,groups,4)
    shifts=torch.tensor([0,8,16,24],device=x.device,dtype=torch.int64)
    packed=((x<<shifts).sum(-1)&0xFFFFFFFF)
    valid=torch.full((batch,groups),4,device=x.device,dtype=torch.int64)
    if pad: valid[:,-1]=4-pad
    return BytePatches(packed,valid,length)

def unpack_four_bytes(patches:BytePatches)->Tensor:
    shifts=torch.tensor([0,8,16,24],device=patches.words.device,dtype=torch.int64)
    raw=((patches.words.to(torch.int64)[...,None]>>shifts)&255).reshape(patches.words.shape[0],-1)
    return raw[:,:patches.original_length].to(torch.uint8)
