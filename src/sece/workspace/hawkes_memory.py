"""Bounded power-law event memory with explicit timestamps and Poincare helpers."""
from __future__ import annotations
from dataclasses import asdict,dataclass
import math
import torch
from torch import Tensor
import torch.nn.functional as F

@dataclass(frozen=True)
class MemoryEvent:
    timestamp:float
    salience:float
    vector:tuple[float,...]
    source:str

class PowerLawHawkesMemory:
    FORMAT_VERSION=1
    def __init__(self,capacity:int=4096,exponent:float=1.2):
        if capacity<=0 or exponent<=0: raise ValueError("capacity and exponent must be positive")
        self.capacity,self.exponent=capacity,float(exponent)
        self.events:list[MemoryEvent]=[]
    def add(self,event:MemoryEvent):
        if not math.isfinite(event.salience) or event.salience<0 or not math.isfinite(event.timestamp):
            raise ValueError("event timestamp and salience must be finite; salience non-negative")
        if not event.vector or not all(math.isfinite(float(v)) for v in event.vector):
            raise ValueError("event vector must be non-empty and finite")
        if self.events and event.timestamp<self.events[-1].timestamp:
            raise ValueError("timestamps must be non-decreasing")
        self.events.append(event)
        if len(self.events)>self.capacity: self.events=self.events[-self.capacity:]
    def retrieve(self,query:Tensor,now:float,top_k:int=8)->list[tuple[MemoryEvent,float]]:
        if top_k<=0 or not math.isfinite(now): raise ValueError("top_k positive and now finite are required")
        if query.ndim!=1 or not query.is_floating_point() or not bool(torch.isfinite(query).all()):
            raise ValueError("query must be a finite floating-point vector")
        ranked=[]
        for event in self.events:
            vector=torch.tensor(event.vector,dtype=query.dtype,device=query.device)
            if vector.shape!=query.shape: continue
            age=max(0.0,float(now)-event.timestamp)
            semantic=float(F.cosine_similarity(query.reshape(1,-1),vector.reshape(1,-1)).item())
            score=event.salience*semantic/((1.0+age)**self.exponent)
            ranked.append((event,score))
        ranked.sort(key=lambda item:item[1],reverse=True)
        return ranked[:top_k]
    def state_dict(self)->dict:
        return {"format_version":self.FORMAT_VERSION,"capacity":self.capacity,
                "exponent":self.exponent,"events":[asdict(event) for event in self.events]}
    def load_state_dict(self,state:dict)->None:
        if not isinstance(state,dict) or state.get("format_version")!=self.FORMAT_VERSION:
            raise ValueError("unsupported Hawkes memory state version")
        capacity=int(state.get("capacity",0));exponent=float(state.get("exponent",0))
        raw=state.get("events")
        if capacity<=0 or exponent<=0 or not math.isfinite(exponent):
            raise ValueError("invalid Hawkes memory parameters")
        if not isinstance(raw,list) or len(raw)>capacity:
            raise ValueError("invalid Hawkes event list/capacity")
        events=[]
        for item in raw:
            if not isinstance(item,dict): raise TypeError("Hawkes event must be a dictionary")
            event=MemoryEvent(float(item["timestamp"]),float(item["salience"]),
                              tuple(float(v) for v in item["vector"]),str(item["source"]))
            if not math.isfinite(event.timestamp) or not math.isfinite(event.salience) or event.salience<0:
                raise ValueError("invalid Hawkes event metadata")
            if not event.vector or not all(math.isfinite(v) for v in event.vector):
                raise ValueError("invalid Hawkes event vector")
            if events and event.timestamp<events[-1].timestamp:
                raise ValueError("Hawkes event timestamps must be ordered")
            events.append(event)
        self.capacity,self.exponent,self.events=capacity,exponent,events
    @classmethod
    def from_state_dict(cls,state:dict)->"PowerLawHawkesMemory":
        memory=cls()
        memory.load_state_dict(state)
        return memory

def poincare_project(x:Tensor,eps:float=1e-5)->Tensor:
    if x.ndim<1 or eps<=0: raise ValueError("x must have a feature dimension and eps positive")
    norm=x.norm(dim=-1,keepdim=True).clamp_min(eps)
    return x*torch.clamp((1-eps)/norm,max=1.0)
