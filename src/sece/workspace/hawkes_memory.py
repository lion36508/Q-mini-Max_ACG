"""Bounded power-law event memory with explicit timestamps and Poincare helpers."""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch import Tensor
import torch.nn.functional as F

@dataclass(frozen=True)
class MemoryEvent:
    timestamp: float
    salience: float
    vector: tuple[float, ...]
    source: str

class PowerLawHawkesMemory:
    def __init__(self, capacity: int = 4096, exponent: float = 1.2):
        if capacity <= 0 or exponent <= 0: raise ValueError("capacity and exponent must be positive")
        self.capacity,self.exponent=capacity,exponent
        self.events: list[MemoryEvent]=[]
    def add(self,event: MemoryEvent):
        if event.salience < 0 or not math.isfinite(event.timestamp): raise ValueError("invalid event")
        if self.events and event.timestamp < self.events[-1].timestamp: raise ValueError("timestamps must be non-decreasing")
        self.events.append(event)
        if len(self.events)>self.capacity: self.events=self.events[-self.capacity:]
    def retrieve(self, query: Tensor, now: float, top_k: int = 8) -> list[tuple[MemoryEvent,float]]:
        if top_k <= 0: raise ValueError("top_k must be positive")
        ranked=[]
        for event in self.events:
            v=torch.tensor(event.vector,dtype=query.dtype,device=query.device)
            if v.shape != query.shape: continue
            age=max(0.0,now-event.timestamp)
            semantic=float(F.cosine_similarity(query.reshape(1,-1),v.reshape(1,-1)).item())
            score=event.salience*semantic/((1.0+age)**self.exponent)
            ranked.append((event,score))
        ranked.sort(key=lambda item:item[1],reverse=True)
        return ranked[:top_k]
    def state_dict(self):
        return {"capacity":self.capacity,"exponent":self.exponent,"events":[e.__dict__ for e in self.events]}

def poincare_project(x: Tensor, eps: float = 1e-5) -> Tensor:
    if x.ndim < 1: raise ValueError("x must have a feature dimension")
    norm=x.norm(dim=-1,keepdim=True).clamp_min(eps)
    return x*torch.clamp((1-eps)/norm,max=1.0)
