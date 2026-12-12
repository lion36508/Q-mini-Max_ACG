"""Explicit, caller-owned state contracts; no hidden global session state."""
from __future__ import annotations
from dataclasses import dataclass,field
from typing import Any,Dict,List,Optional
import copy
import torch
from torch import Tensor

@dataclass
class WorkspaceState:
    wave_real:Optional[Tensor]=None
    wave_imag:Optional[Tensor]=None
    fast_weights:Optional[Tensor]=None
    protected_basis:Optional[Tensor]=None
    homeostasis:Optional[Tensor]=None
    self_state:Optional[Tensor]=None
    anw_workspace:Optional[Tensor]=None
    attention_schema:Optional[Tensor]=None
    free_energy:Optional[Tensor]=None
    valence:Optional[Tensor]=None
    landmark_vault:Any=None
    hawkes_memory:Any=None
    neuromodulators:Dict[str,Tensor]=field(default_factory=dict)
    hawkes_events:List[dict]=field(default_factory=list)
    episodic_records:List[dict]=field(default_factory=list)
    user_belief:Dict[str,float]=field(default_factory=dict)
    step:int=0
    diagnostics:Dict[str,Any]=field(default_factory=dict)

    def clone(self)->"WorkspaceState":
        def cloned(value):
            if isinstance(value,Tensor): return value.detach().clone()
            return copy.deepcopy(value)
        return WorkspaceState(**{name:cloned(getattr(self,name)) for name in self.__dataclass_fields__})

    def reset_episode(self,*,keep_fast_weights:bool=True,keep_episodic:bool=True)->None:
        self.wave_real=None;self.wave_imag=None;self.self_state=None
        self.anw_workspace=None;self.attention_schema=None;self.free_energy=None;self.valence=None
        self.homeostasis=None;self.neuromodulators={};self.user_belief={};self.step=0
        if not keep_fast_weights:
            self.fast_weights=None;self.protected_basis=None
        if not keep_episodic:
            self.episodic_records.clear();self.hawkes_events.clear()
            self.landmark_vault=None;self.hawkes_memory=None
        self.diagnostics.clear()

@dataclass
class SECEState:
    workspace:WorkspaceState=field(default_factory=WorkspaceState)
    schema_version:int=1
    session_id:Optional[str]=None
    def clone(self)->"SECEState":
        return SECEState(self.workspace.clone(),self.schema_version,self.session_id)
    def reset_episode(self,**kwargs)->None:
        self.workspace.reset_episode(**kwargs)
