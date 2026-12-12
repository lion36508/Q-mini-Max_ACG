"""Anchored cellular-sheaf consistency energy for typed graph sections."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor

@dataclass(frozen=True)
class SheafResult:
    energy:Tensor
    edge_residual:Tensor
    anchor_residual:Tensor
    consistent:Tensor

class AnchoredSheafEnergy:
    def __init__(self,src:Tensor,dst:Tensor,src_maps:Tensor,dst_maps:Tensor,*,tolerance:float=1e-6):
        if src.ndim!=1 or dst.shape!=src.shape or src.dtype not in (torch.int32,torch.int64) or dst.dtype not in (torch.int32,torch.int64):
            raise ValueError("src and dst must be equal-length integer vectors")
        if src_maps.ndim!=3 or dst_maps.shape!=src_maps.shape or src_maps.shape[0]!=src.numel() or src_maps.shape[1]!=src_maps.shape[2]:
            raise ValueError("restriction maps must have shape [edges,width,width]")
        if tolerance<=0: raise ValueError("tolerance must be positive")
        self.src,self.dst=src.long(),dst.long()
        self.src_maps,self.dst_maps=src_maps,dst_maps
        self.tolerance=tolerance
    def __call__(self,sections:Tensor,anchors:dict[int,Tensor]|None=None)->SheafResult:
        if sections.ndim!=3: raise ValueError("sections must be [batch,vertices,width]")
        b,v,d=sections.shape
        if self.src.numel():
            all_indices=torch.cat((self.src,self.dst))
            if int(all_indices.min())<0 or int(all_indices.max())>=v: raise ValueError("edge vertex index outside sections")
        if self.src_maps.shape[1:]!=(d,d): raise ValueError("restriction width mismatch")
        sm=self.src_maps.to(device=sections.device,dtype=sections.dtype)
        dm=self.dst_maps.to(device=sections.device,dtype=sections.dtype)
        left=torch.einsum("eij,bej->bei",sm,sections[:,self.src,:])
        right=torch.einsum("eij,bej->bei",dm,sections[:,self.dst,:])
        edge=left-right
        anchor_parts=[]
        for index,value in (anchors or {}).items():
            if not 0<=int(index)<v: raise ValueError("anchor index out of range")
            target=torch.as_tensor(value,device=sections.device,dtype=sections.dtype)
            if target.shape!=(d,): raise ValueError("anchor vector shape mismatch")
            anchor_parts.append(sections[:,int(index),:]-target)
        anchor=torch.stack(anchor_parts,dim=1) if anchor_parts else sections.new_zeros((b,0,d))
        energy=0.5*(edge.square().sum((-1,-2))+anchor.square().sum((-1,-2)))
        max_edge=edge.abs().amax((-1,-2)) if edge.shape[1] else energy.new_zeros(b)
        max_anchor=anchor.abs().amax((-1,-2)) if anchor.shape[1] else energy.new_zeros(b)
        return SheafResult(energy,edge,anchor,(max_edge<=self.tolerance)&(max_anchor<=self.tolerance))
