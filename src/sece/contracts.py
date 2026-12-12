"""Explicit caller-owned SECE session contracts with versioned save/resume."""
from __future__ import annotations
from dataclasses import dataclass,field
from typing import Any,Dict,List,Optional
import copy
import math
import torch
from torch import Tensor

def _clone_value(value):
    if isinstance(value,Tensor): return value.detach().clone()
    if isinstance(value,dict): return {k:_clone_value(v) for k,v in value.items()}
    if isinstance(value,list): return [_clone_value(v) for v in value]
    if isinstance(value,tuple): return tuple(_clone_value(v) for v in value)
    return copy.deepcopy(value)

def _cpu_copy(value):
    if isinstance(value,Tensor): return value.detach().cpu().clone()
    if isinstance(value,dict): return {k:_cpu_copy(v) for k,v in value.items()}
    if isinstance(value,list): return [_cpu_copy(v) for v in value]
    if isinstance(value,tuple): return tuple(_cpu_copy(v) for v in value)
    return copy.deepcopy(value)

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
        return WorkspaceState(**{name:_clone_value(getattr(self,name))
                                 for name in self.__dataclass_fields__})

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
    FORMAT_VERSION=1
    workspace:WorkspaceState=field(default_factory=WorkspaceState)
    schema_version:int=1
    session_id:Optional[str]=None

    def clone(self)->"SECEState":
        return SECEState(self.workspace.clone(),self.schema_version,self.session_id)

    def reset_episode(self,**kwargs)->None:
        self.workspace.reset_episode(**kwargs)

    def state_dict(self)->dict:
        """Return versioned CPU-only session data for trusted local checkpointing.

        The returned dictionary contains exact payload bytes. Serialize it with
        a trusted storage format; do not load untrusted pickle files.
        """
        data={}
        for name in self.workspace.__dataclass_fields__:
            value=getattr(self.workspace,name)
            if name=="landmark_vault":
                data[name]=None if value is None else value.state_dict()
            elif name=="hawkes_memory":
                data[name]=None if value is None else value.state_dict()
            else:
                data[name]=_cpu_copy(value)
        return {"format_version":self.FORMAT_VERSION,"schema_version":self.schema_version,
                "session_id":self.session_id,"workspace":data}

    @classmethod
    def from_state_dict(cls,payload:dict)->"SECEState":
        if not isinstance(payload,dict) or payload.get("format_version")!=cls.FORMAT_VERSION:
            raise ValueError("unsupported SECE session state format")
        schema_version=int(payload.get("schema_version",0))
        if schema_version<=0: raise ValueError("invalid SECE schema version")
        raw=payload.get("workspace")
        if not isinstance(raw,dict): raise TypeError("workspace state must be a dictionary")
        expected=set(WorkspaceState.__dataclass_fields__)
        if set(raw)!=expected:
            missing=sorted(expected-set(raw));extra=sorted(set(raw)-expected)
            raise ValueError(f"workspace schema mismatch; missing={missing}, extra={extra}")
        values={}
        for name,value in raw.items():
            if name=="landmark_vault" and value is not None:
                from .workspace.landmark_vault import SparseLandmarkVault
                values[name]=SparseLandmarkVault.from_state_dict(value)
            elif name=="hawkes_memory" and value is not None:
                from .workspace.hawkes_memory import PowerLawHawkesMemory
                values[name]=PowerLawHawkesMemory.from_state_dict(value)
            else:
                values[name]=_cpu_copy(value)
        step=values.get("step")
        if isinstance(step,bool) or not isinstance(step,int) or step<0:
            raise ValueError("workspace step must be a non-negative integer")
        state=cls(workspace=WorkspaceState(**values),schema_version=schema_version,
                  session_id=payload.get("session_id"))
        if state.session_id is not None and not isinstance(state.session_id,str):
            raise TypeError("session_id must be text or None")
        return state
