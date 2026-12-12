"""Exact SECE-Ω Apex parameter ledger and zero-allocation meta shape graph.

The graph validates all declared tensor shapes and parameter arithmetic without
allocating billions of real weights. It is not the executable forward engine;
use SECEOmegaEngine for small-width CPU/GPU experiments. Materializing this
2.02B graph requires explicit device and dtype selection and does not imply
that optimizer/activation memory fits on that device.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any
import torch
from torch import nn

@dataclass(frozen=True)
class ApexConfig:
    d_model:int=2048
    layers:int=24
    attractor_banks:int=8
    attractors_per_layer:int=24576
    top_k_banks:int=2
    attention_layers:tuple[int,...]=(6,12,18,24)
    query_heads:int=16
    kv_heads:int=4
    attention_window:int=256
    auxiliary_params:int=15_100_000
    target_parameters:int=2_019_977_312

    def validate(self)->None:
        positive=(self.d_model,self.layers,self.attractor_banks,self.attractors_per_layer,
                  self.query_heads,self.kv_heads,self.attention_window,self.auxiliary_params)
        if any(x<=0 for x in positive): raise ValueError("all dimensions and auxiliary budget must be positive")
        if not 1<=self.top_k_banks<=self.attractor_banks: raise ValueError("top_k_banks outside configured bank count")
        if self.attractors_per_layer%self.attractor_banks: raise ValueError("attractor slots must divide evenly across banks")
        if self.d_model%self.query_heads or self.query_heads%self.kv_heads:
            raise ValueError("GQA head dimensions do not divide evenly")
        if len(set(self.attention_layers))!=len(self.attention_layers):
            raise ValueError("attention layer IDs must be unique")
        if any(layer<1 or layer>self.layers for layer in self.attention_layers):
            raise ValueError("attention layer ID outside model depth")
        if len(self.attention_layers)>self.layers: raise ValueError("too many attention bridge layers")

def parameter_ledger(config:ApexConfig=ApexConfig())->dict[str,Any]:
    config.validate()
    d,L=config.d_model,config.layers
    d2=d*d
    wave=3*d2*L
    plasticity=2*d2*L
    attractor_vectors=config.attractors_per_layer*d*L
    contact_shared=(2*d2+d*(d//2))*L
    contact=attractor_vectors+contact_shared
    kv_width=d*config.kv_heads//config.query_heads
    attention_per_layer=2*d2+2*d*kv_width
    attention=attention_per_layer*len(config.attention_layers)
    auxiliary=config.auxiliary_params
    total=wave+plasticity+contact+attention+auxiliary
    active_attractors=attractor_vectors*config.top_k_banks//config.attractor_banks
    active=wave+plasticity+active_attractors+contact_shared+attention+auxiliary
    return {
        "parts":{
            "dual_form_wave_field":wave,
            "plasticity_clifford_and_vault":plasticity,
            "routed_attractors_and_contact_core":contact,
            "emergency_attention":attention,
            "perception_jepa_and_heads":auxiliary,
        },
        "wave_parameters":wave,
        "plasticity_parameters":plasticity,
        "attractor_parameters":attractor_vectors,
        "contact_shared_parameters":contact_shared,
        "emergency_attention_parameters":attention,
        "auxiliary_parameters":auxiliary,
        "total_parameters":total,
        "active_parameters_per_token":active,
        "parameters_after_attention_detach":total-attention,
        "active_parameters_after_attention_detach":active-attention,
        "active_attractor_parameters_per_token":active_attractors,
        "attention_bridge_percent":100.0*attention/total,
        "active_fraction":active/total,
        "matches_target":total==config.target_parameters,
    }

class _ParameterGroup(nn.Module):
    def __init__(self,shapes:tuple[tuple[int,...],...],*,device,dtype):
        super().__init__()
        self.weights=nn.ParameterList([nn.Parameter(torch.empty(shape,device=device,dtype=dtype)) for shape in shapes])

class SECEApexShapeGraph(nn.Module):
    """Named 2B tensor graph for architecture inspection and memory planning."""
    def __init__(self,config:ApexConfig=ApexConfig(),*,device:str|torch.device="meta",
                 dtype:torch.dtype=torch.bfloat16):
        super().__init__()
        config.validate()
        self.config=config
        d=config.d_model
        self.wave=nn.ModuleList([_ParameterGroup(((d,d),(d,d),(d,d)),device=device,dtype=dtype)
                                 for _ in range(config.layers)])
        self.plasticity_clifford=nn.ModuleList([_ParameterGroup(((d,d),(d,d)),device=device,dtype=dtype)
                                                for _ in range(config.layers)])
        slots_per_bank=config.attractors_per_layer//config.attractor_banks
        self.contact=nn.ModuleList([
            _ParameterGroup(((config.attractor_banks,slots_per_bank,d),(d,d),(d,d),(d,d//2)),
                            device=device,dtype=dtype)
            for _ in range(config.layers)
        ])
        kv_width=d*config.kv_heads//config.query_heads
        self.emergency_attention=nn.ModuleDict({
            str(layer):_ParameterGroup(((d,d),(d,kv_width),(d,kv_width),(d,d)),device=device,dtype=dtype)
            for layer in config.attention_layers
        })
        # This named reserve is assigned to the fixed-byte perception, glyph/
        # audio front-ends, AST/Jepa auxiliaries and MTP heads in the full graph.
        # The exact sub-allocation is intentionally not fabricated here.
        self.auxiliary_reserve=nn.Parameter(torch.empty(config.auxiliary_params,device=device,dtype=dtype))

    def parameter_count(self)->int:
        return sum(p.numel() for p in self.parameters())

    def verify(self)->dict[str,Any]:
        ledger=parameter_ledger(self.config)
        actual=self.parameter_count()
        return {**ledger,"shape_graph_parameter_count":actual,
                "shape_graph_matches_ledger":actual==ledger["total_parameters"],
                "device":str(next(self.parameters()).device) if any(True for _ in self.parameters()) else "none",
                "allocated_weight_bytes":0 if next(self.parameters()).device.type=="meta" else sum(
                    p.numel()*p.element_size() for p in self.parameters()),
                "scope":"Tensor shape/parameter-count verification only; no forward pass or trained weights."}

    def materialize(self,device:str|torch.device,*,dtype:torch.dtype=torch.bfloat16,
                    init_std:float=0.02)->"SECEApexShapeGraph":
        """Explicitly allocate all parameter tensors on the requested device."""
        if init_std<=0: raise ValueError("init_std must be positive")
        graph=SECEApexShapeGraph(self.config,device="meta",dtype=dtype).to_empty(device=device)
        with torch.no_grad():
            for parameter in graph.parameters():
                parameter.normal_(mean=0.0,std=init_std)
        return graph

def dev_10m_config()->ApexConfig:
    return ApexConfig(d_model=416,layers=6,attractor_banks=8,attractors_per_layer=64,
                      top_k_banks=2,attention_layers=(6,),auxiliary_params=1_620_096,
                      target_parameters=10_000_000)

def benchmark_35m_config()->ApexConfig:
    return ApexConfig(d_model=512,layers=12,attractor_banks=8,attractors_per_layer=128,
                      top_k_banks=2,attention_layers=(6,12),auxiliary_params=9_309_888,
                      target_parameters=35_000_000)

def flagship_2b_config()->ApexConfig:
    return ApexConfig()
