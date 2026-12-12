"""Grounded glyph, acoustic-feature and structural-AST encoders.

The acoustic branch consumes aligned log-mel/phoneme features supplied by a
future data pipeline. This module does not open microphones or run an ASR
environment. AST inputs are typed graph tensors, not executable code.
"""
from __future__ import annotations
import torch
from torch import Tensor,nn
import torch.nn.functional as F

class VisualGlyphEncoder(nn.Module):
    """Encode aligned 16x16 monochrome glyph rasters to per-position vectors."""
    def __init__(self,d_model:int):
        super().__init__()
        if d_model<=0: raise ValueError("d_model must be positive")
        self.net=nn.Sequential(
            nn.Conv2d(1,16,3,padding=1),nn.GELU(),
            nn.Conv2d(16,32,3,stride=2,padding=1),nn.GELU(),
            nn.Conv2d(32,64,3,stride=2,padding=1),nn.GELU(),
            nn.AdaptiveAvgPool2d(1),nn.Flatten(),
            nn.Linear(64,d_model),nn.LayerNorm(d_model))
    def forward(self,pixels:Tensor)->Tensor:
        if pixels.ndim!=5 or pixels.shape[-3:]!=(1,16,16):
            raise ValueError("glyph pixels must have shape [batch,time,1,16,16]")
        b,t=pixels.shape[:2]
        return self.net(pixels.reshape(b*t,1,16,16).float()).reshape(b,t,-1)

class AcousticFeatureEncoder(nn.Module):
    """Encode aligned log-mel or phoneme feature frames (not raw audio capture)."""
    def __init__(self,input_features:int,d_model:int):
        super().__init__()
        if min(input_features,d_model)<=0: raise ValueError("feature dimensions must be positive")
        self.input_features=input_features
        self.net=nn.Sequential(nn.Linear(input_features,d_model),nn.GELU(),
                               nn.Linear(d_model,d_model),nn.LayerNorm(d_model))
    def forward(self,features:Tensor)->Tensor:
        if features.ndim!=3 or features.shape[-1]!=self.input_features:
            raise ValueError(f"acoustic features must have shape [batch,time,{self.input_features}]")
        return self.net(features.float())

class StructuralASTEncoder(nn.Module):
    """Typed graph message-passing encoder with bounded node/edge tensors."""
    def __init__(self,d_model:int,node_vocab:int=512,label_vocab:int=257,message_steps:int=3):
        super().__init__()
        if min(d_model,node_vocab,label_vocab,message_steps)<=0: raise ValueError("dimensions must be positive")
        self.d_model,self.node_vocab,self.label_vocab=d_model,node_vocab,label_vocab
        self.node=nn.Embedding(node_vocab,d_model)
        self.label=nn.Embedding(label_vocab,d_model,padding_idx=0)
        self.message=nn.ModuleList([nn.Linear(d_model*2,d_model) for _ in range(message_steps)])
        self.norm=nn.ModuleList([nn.LayerNorm(d_model) for _ in range(message_steps)])
        self.readout=nn.Sequential(nn.Linear(d_model*2,d_model),nn.GELU(),nn.LayerNorm(d_model))
    def forward(self,node_type_ids:Tensor,edge_index:Tensor,label_byte_ids:Tensor|None=None)->Tensor:
        if node_type_ids.ndim!=2 or edge_index.ndim!=3 or edge_index.shape[0]!=node_type_ids.shape[0] or edge_index.shape[-1]!=2:
            raise ValueError("node_type_ids [B,N], edge_index [B,E,2] required")
        if node_type_ids.shape[1]==0: raise ValueError("AST graph must contain at least one node")
        b,n=node_type_ids.shape
        if bool(((node_type_ids<0)|(node_type_ids>=self.node_vocab)).any()):
            raise ValueError("AST node type id out of range")
        h=self.node(node_type_ids.long())
        if label_byte_ids is not None:
            if label_byte_ids.ndim!=3 or label_byte_ids.shape[:2]!=(b,n):
                raise ValueError("label_byte_ids must have shape [B,N,L]")
            if bool(((label_byte_ids<0)|(label_byte_ids>=self.label_vocab)).any()):
                raise ValueError("AST label byte id out of range")
            mask=label_byte_ids.ne(0)
            label=self.label(label_byte_ids.long())
            pooled=(label*mask[...,None]).sum(dim=2)/mask.sum(dim=2,keepdim=True).clamp_min(1)
            h=h+pooled
        edges=edge_index.long()
        valid=(edges[...,0]>=0)&(edges[...,1]>=0)
        if bool((edges[valid]>=n).any()): raise ValueError("AST edge index out of range")
        batch_offsets=torch.arange(b,device=h.device)[:,None]*n
        src=(edges[...,0].clamp(0,n-1)+batch_offsets).reshape(-1)
        dst=(edges[...,1].clamp(0,n-1)+batch_offsets).reshape(-1)
        flat=h.reshape(b*n,self.d_model)
        for layer,norm in zip(self.message,self.norm):
            aggregate=torch.zeros_like(flat)
            degree=torch.zeros((b*n,1),device=h.device,dtype=h.dtype)
            mask=valid.reshape(-1)
            if bool(mask.any()):
                aggregate.index_add_(0,dst[mask],flat[src[mask]])
                aggregate.index_add_(0,src[mask],flat[dst[mask]])
                ones=torch.ones((int(mask.sum())*2,1),device=h.device,dtype=h.dtype)
                degree.index_add_(0,dst[mask],ones[:int(mask.sum())])
                degree.index_add_(0,src[mask],ones[int(mask.sum()):])
            aggregate=aggregate/degree.clamp_min(1)
            update=layer(torch.cat((flat,aggregate),dim=-1))
            flat=norm(flat+F.gelu(update))
        nodes=flat.reshape(b,n,self.d_model)
        mean=nodes.mean(dim=1)
        maximum=nodes.amax(dim=1)
        return self.readout(torch.cat((mean,maximum),dim=-1))

class MultimodalPerception(nn.Module):
    """Fuse available modalities into byte-aligned model positions."""
    def __init__(self,d_model:int,acoustic_features:int=80,*,enable_glyph:bool=True,
                 enable_acoustic:bool=True,enable_ast:bool=True):
        super().__init__()
        self.d_model=d_model
        self.glyph=VisualGlyphEncoder(d_model) if enable_glyph else None
        self.acoustic=AcousticFeatureEncoder(acoustic_features,d_model) if enable_acoustic else None
        self.ast=StructuralASTEncoder(d_model) if enable_ast else None
        self.glyph_gate=nn.Parameter(torch.tensor(0.0))
        self.acoustic_gate=nn.Parameter(torch.tensor(0.0))
        self.ast_gate=nn.Parameter(torch.tensor(0.0))
        self.norm=nn.LayerNorm(d_model)
    def forward(self,base:Tensor,*,glyph_pixels:Tensor|None=None,
                acoustic_features:Tensor|None=None,ast_node_types:Tensor|None=None,
                ast_edge_index:Tensor|None=None,ast_label_byte_ids:Tensor|None=None)->Tensor:
        if base.ndim!=3 or base.shape[-1]!=self.d_model: raise ValueError("base must be [B,T,d_model]")
        x=base
        if glyph_pixels is not None:
            if self.glyph is None: raise ValueError("glyph branch disabled")
            g=self.glyph(glyph_pixels)
            if g.shape[:2]!=base.shape[:2]: raise ValueError("glyph/byte sequence alignment mismatch")
            x=x+torch.tanh(self.glyph_gate)*g
        if acoustic_features is not None:
            if self.acoustic is None: raise ValueError("acoustic branch disabled")
            a=self.acoustic(acoustic_features)
            if a.shape[:2]!=base.shape[:2]: raise ValueError("acoustic/byte sequence alignment mismatch")
            x=x+torch.tanh(self.acoustic_gate)*a
        if ast_node_types is not None:
            if self.ast is None or ast_edge_index is None: raise ValueError("AST nodes and edges are required")
            graph=self.ast(ast_node_types,ast_edge_index,ast_label_byte_ids)
            if graph.shape[0]!=base.shape[0]: raise ValueError("AST batch does not match byte batch")
            x=x+torch.tanh(self.ast_gate)*graph[:,None,:]
        elif ast_edge_index is not None or ast_label_byte_ids is not None:
            raise ValueError("AST edges/labels require ast_node_types")
        return self.norm(x)
