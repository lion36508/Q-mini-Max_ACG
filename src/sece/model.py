"""Small-width integrated SECE-Ω reference engine.

The engine exercises interfaces and learning paths; its default configuration
is deliberately small and is NOT the 2.02B production target.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor,nn
from .contracts import SECEState
from .core.block import SECEBlock
from .core.wave_field import WaveState
from .core.plasticity import ChunkedOrthogonalPlasticity
from .reasoning.hamiltonian import RoutedHamiltonianAttractors
from .reasoning.sheaf_energy import AnchoredSheafEnergy

@dataclass
class SECEOutput:
    logits:Tensor
    mtp_logits:tuple[Tensor,...]
    hidden:Tensor
    state:SECEState
    sheaf_energy:Tensor
    thought_energy:Tensor
    selected_banks:Tensor

class SECEOmegaEngine(nn.Module):
    def __init__(self,vocab_size:int=256,d_model:int=128,layers:int=4,*,modes:int=4,
                 attractor_banks:int=8,attractors_per_bank:int=16,top_k_banks:int=2,
                 emergency_layers:tuple[int,...]=(6,12,18,24)):
        super().__init__()
        if vocab_size!=256 or d_model<=0 or d_model%8 or layers<=0:
            raise ValueError("byte model requires vocab_size=256, positive layers and d_model multiple of 8")
        self.vocab_size,self.d_model,self.layers=vocab_size,d_model,layers
        self.byte_embedding=nn.Embedding(vocab_size,d_model)
        self.blocks=nn.ModuleList([
            SECEBlock(d_model,modes=modes,use_emergency_attention=(i+1 in emergency_layers))
            for i in range(layers)
        ])
        self.fast_memory=ChunkedOrthogonalPlasticity(d_model,d_model)
        self.memory_gate=nn.Parameter(torch.tensor(0.0))
        self.attractors=RoutedHamiltonianAttractors(d_model,attractor_banks,attractors_per_bank,top_k_banks)
        self.thought_projection=nn.Linear(d_model,d_model)
        self.norm=nn.LayerNorm(d_model)
        self.output=nn.Linear(d_model,vocab_size)
        self.mtp_heads=nn.ModuleList([nn.Linear(d_model,vocab_size) for _ in range(4)])
        if layers>1:
            src=torch.arange(layers-1,dtype=torch.long); dst=src+1
        else:
            src=torch.empty(0,dtype=torch.long); dst=torch.empty(0,dtype=torch.long)
        maps=torch.eye(d_model).repeat(src.numel(),1,1)
        self.sheaf_verifier=AnchoredSheafEnergy(src,dst,maps,maps)

    def parameter_count(self)->int:
        return sum(p.numel() for p in self.parameters())

    def forward(self,byte_ids:Tensor,state:SECEState|None=None,*,streaming:bool=False,think_steps:int=3)->SECEOutput:
        if byte_ids.ndim!=2 or byte_ids.shape[1]==0:
            raise ValueError("byte_ids must have non-empty shape [batch,time]")
        if byte_ids.dtype not in (torch.uint8,torch.int8,torch.int16,torch.int32,torch.int64):
            raise TypeError("byte_ids must be integer byte IDs")
        if bool(((byte_ids<0)|(byte_ids>255)).any()):
            raise ValueError("byte_ids must be in [0,255]")
        state=state or SECEState()
        x=self.byte_embedding(byte_ids.long())
        pooled_layers=[]
        next_reals=[];next_imags=[]
        thought=None
        old_real,old_imag=state.workspace.wave_real,state.workspace.wave_imag
        for i,block in enumerate(self.blocks):
            previous=None
            if streaming and old_real is not None and old_imag is not None:
                if old_real.shape[1]!=self.layers or old_imag.shape!=old_real.shape:
                    raise ValueError("saved recurrent state has incompatible layer shape")
                previous=WaveState(old_real[:,i],old_imag[:,i])
            if streaming and block.emergency_attention is not None and block.emergency_attention.enabled and float(block.emergency_attention.gate.detach())!=0.0:
                raise RuntimeError("streaming with emergency attention needs a persisted KV cache; disable/detach the bridge for this path")
            x,next_state=block(x,previous,streaming=streaming)
            pooled_layers.append(x.mean(dim=1))
            if streaming:
                next_reals.append(next_state.real);next_imags.append(next_state.imag)
            # Three recurrent/sensory blocks are followed by one bounded
            # cognitive attractor update (3:1 macro-block rhythm).
            if (i+1)%3==0:
                thought=self.attractors(x.mean(dim=1),steps=think_steps)
                x=self.norm(x+self.thought_projection(thought.state).unsqueeze(1))
        if streaming:
            state.workspace.wave_real=torch.stack(next_reals,dim=1)
            state.workspace.wave_imag=torch.stack(next_imags,dim=1)
        else:
            state.workspace.wave_real=None;state.workspace.wave_imag=None
        session_weight=state.workspace.fast_weights
        if session_weight is None:
            session_weight=torch.zeros(self.d_model,self.d_model,device=x.device,dtype=torch.float32)
        if tuple(session_weight.shape)!=(self.d_model,self.d_model):
            raise ValueError("session fast-weight matrix has incompatible shape")
        session_weight=session_weight.to(device=x.device,dtype=torch.float32)
        memory=self.fast_memory(x.reshape(-1,self.d_model),session_weight).reshape_as(x)
        state.workspace.fast_weights=session_weight.detach()
        x=x+torch.tanh(self.memory_gate)*memory
        # Short dev models with fewer than three blocks still receive one
        # cognitive update. A trailing partial macro-block is closed here.
        if thought is None or self.layers%3:
            thought=self.attractors(x.mean(dim=1),steps=think_steps)
            x=self.norm(x+self.thought_projection(thought.state).unsqueeze(1))
        hidden=self.norm(x)
        logits=self.output(hidden)
        mtp=tuple(head(hidden) for head in self.mtp_heads)
        sections=torch.stack(pooled_layers,dim=1)
        identity=torch.eye(self.d_model,device=sections.device,dtype=sections.dtype).repeat(max(0,self.layers-1),1,1)
        verifier=AnchoredSheafEnergy(torch.arange(max(0,self.layers-1),device=sections.device),
                                     torch.arange(1,self.layers,device=sections.device),identity,identity)
        sheaf=verifier(sections)
        state.workspace.self_state=thought.state.detach()
        state.workspace.step+=1
        state.workspace.diagnostics.update({
            "parameter_count":self.parameter_count(),
            "thought_steps":thought.steps_used.detach(),
            "sheaf_consistent":sheaf.consistent.detach(),
        })
        return SECEOutput(logits,mtp,hidden,state,sheaf.energy,thought.energy,thought.selected_banks)

    @torch.no_grad()
    def learn_associations(self,keys:Tensor,values:Tensor,state:SECEState):
        """Update only this caller-owned session fast memory."""
        current=state.workspace.fast_weights
        if current is None:
            current=torch.zeros(self.d_model,self.d_model,device=keys.device,dtype=torch.float32)
        report,updated=self.fast_memory.functional_update(keys,values,current)
        state.workspace.fast_weights=updated
        return report

    @torch.no_grad()
    def set_protected_core(self,basis:Tensor):
        self.fast_memory.set_protected_basis(basis)

    @torch.no_grad()
    def detach_emergency_attention(self):
        for block in self.blocks:
            if block.emergency_attention is not None:
                block.emergency_attention.detach_bridge()
