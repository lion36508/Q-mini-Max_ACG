"""Compute-matched byte-level decoder-only Transformer opponent.

This is a conventional causal MHA + MLP baseline. It deliberately contains no
SECE memory, world model, recurrent wave, neuromodulator or special retrieval.
With the default 512/12/1786/512 configuration it has 35,000,248 parameters
(tied byte embedding/output head), within 0.001% of the 35M SECE ledger target.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor,nn

@dataclass(frozen=True)
class TransformerBaselineConfig:
    vocab_size:int=256
    d_model:int=512
    layers:int=12
    heads:int=8
    ffn_dim:int=1786
    max_sequence_length:int=512
    dropout:float=0.0
    def validate(self):
        if min(self.vocab_size,self.d_model,self.layers,self.heads,self.ffn_dim,self.max_sequence_length)<=0:
            raise ValueError("all model dimensions must be positive")
        if self.d_model%self.heads: raise ValueError("d_model must divide evenly by attention heads")
        if not 0.0<=self.dropout<1.0: raise ValueError("dropout must be in [0,1)")

class DecoderLayer(nn.Module):
    def __init__(self,config:TransformerBaselineConfig):
        super().__init__()
        d=config.d_model
        self.norm1=nn.LayerNorm(d)
        self.attention=nn.MultiheadAttention(d,config.heads,dropout=config.dropout,batch_first=True)
        self.norm2=nn.LayerNorm(d)
        self.mlp=nn.Sequential(nn.Linear(d,config.ffn_dim),nn.GELU(),
                               nn.Linear(config.ffn_dim,d),nn.Dropout(config.dropout))
    def forward(self,x:Tensor,causal_mask:Tensor)->Tensor:
        normalized=self.norm1(x)
        attended,_=self.attention(normalized,normalized,normalized,
                                  attn_mask=causal_mask,need_weights=False)
        x=x+attended
        return x+self.mlp(self.norm2(x))

class MatchedTransformer35M(nn.Module):
    """Raw-byte causal decoder used only as a matched opponent baseline."""
    def __init__(self,config:TransformerBaselineConfig=TransformerBaselineConfig()):
        super().__init__()
        config.validate()
        self.config=config
        self.token_embedding=nn.Embedding(config.vocab_size,config.d_model)
        self.position_embedding=nn.Embedding(config.max_sequence_length,config.d_model)
        self.layers=nn.ModuleList([DecoderLayer(config) for _ in range(config.layers)])
        self.final_norm=nn.LayerNorm(config.d_model)
        self.output=nn.Linear(config.d_model,config.vocab_size,bias=False)
        self.output.weight=self.token_embedding.weight
        self.dropout=nn.Dropout(config.dropout)
    def parameter_count(self)->int:
        return sum(parameter.numel() for parameter in self.parameters())
    def forward(self,byte_ids:Tensor)->Tensor:
        if byte_ids.ndim!=2 or byte_ids.shape[1]==0:
            raise ValueError("byte_ids must have non-empty shape [batch,time]")
        if byte_ids.dtype not in (torch.uint8,torch.int8,torch.int16,torch.int32,torch.int64):
            raise TypeError("byte_ids must be integer byte IDs")
        if bool(((byte_ids<0)|(byte_ids>=self.config.vocab_size)).any()):
            raise ValueError("byte_ids outside the configured vocabulary")
        batch,length=byte_ids.shape
        if length>self.config.max_sequence_length:
            raise ValueError("sequence exceeds configured positional embedding length")
        position=torch.arange(length,device=byte_ids.device).unsqueeze(0)
        x=self.dropout(self.token_embedding(byte_ids.long())+self.position_embedding(position))
        causal_mask=torch.triu(torch.ones(length,length,device=byte_ids.device,dtype=torch.bool),diagonal=1)
        for layer in self.layers:
            x=layer(x,causal_mask)
        return self.output(self.final_norm(x))
