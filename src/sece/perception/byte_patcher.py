"""Lossless four-byte patching for UTF-8 byte streams."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor
import torch.nn.functional as F

@dataclass(frozen=True)
class BytePatches:
    words: Tensor
    valid_bytes: Tensor
    original_length: int

def pack_four_bytes(byte_ids: Tensor) -> BytePatches:
    if byte_ids.ndim != 2:
        raise ValueError("byte_ids must have shape [batch, sequence]")
    if byte_ids.dtype not in (torch.uint8,torch.int8,torch.int16,torch.int32,torch.int64):
        raise TypeError("byte_ids must be an integer tensor")
    if bool(((byte_ids<0)|(byte_ids>255)).any()):
        raise ValueError("byte IDs must be in [0,255]")
    batch,length=byte_ids.shape
    groups=(length+3)//4
    pad=groups*4-length
    x=F.pad(byte_ids.to(torch.int64),(0,pad)).reshape(batch,groups,4)
    shifts=torch.tensor([0,8,16,24],device=x.device,dtype=torch.int64)
    packed=((x<<shifts).sum(-1)&0xFFFFFFFF)
    valid=torch.full((batch,groups),4,device=x.device,dtype=torch.int64)
    if pad: valid[:,-1]=4-pad
    return BytePatches(packed,valid,length)

def unpack_four_bytes(patches: BytePatches) -> Tensor:
    shifts=torch.tensor([0,8,16,24],device=patches.words.device,dtype=torch.int64)
    raw=((patches.words.to(torch.int64)[...,None]>>shifts)&255).reshape(patches.words.shape[0],-1)
    return raw[:,:patches.original_length].to(torch.uint8)
