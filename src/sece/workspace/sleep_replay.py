"""Bounded replay storage and anchor-evaluation rollback helper."""
from __future__ import annotations
from dataclasses import dataclass
import copy
import hashlib
from collections import deque
from typing import Callable,Any
import torch
from torch import nn

@dataclass(frozen=True)
class ReplayRecord:
    payload:bytes
    sha256:str
    source:str
    timestamp:float

class ReplayBuffer:
    def __init__(self,capacity:int=10000):
        if capacity<=0: raise ValueError("capacity must be positive")
        self.records=deque(maxlen=capacity)
    def add(self,payload:bytes,source:str,timestamp:float):
        self.records.append(ReplayRecord(payload,hashlib.sha256(payload).hexdigest(),source,float(timestamp)))
    def verify(self,record:ReplayRecord)->bool:
        return hashlib.sha256(record.payload).hexdigest()==record.sha256

@dataclass(frozen=True)
class ConsolidationResult:
    accepted:bool
    metric_before:float
    metric_after:float
    reason:str

def guarded_consolidation(model:nn.Module,update:Callable[[nn.Module],Any],anchor_metric:Callable[[nn.Module],float],*,max_degradation:float=0.0)->ConsolidationResult:
    if max_degradation<0: raise ValueError("max_degradation must be non-negative")
    snapshot=copy.deepcopy(model.state_dict())
    before=float(anchor_metric(model))
    try:
        update(model)
        after=float(anchor_metric(model))
    except Exception:
        model.load_state_dict(snapshot)
        raise
    if not bool(torch.isfinite(torch.tensor([before,after])).all()):
        model.load_state_dict(snapshot)
        return ConsolidationResult(False,before,after,"non-finite anchor metric; rolled back")
    if after>before+max_degradation:
        model.load_state_dict(snapshot)
        return ConsolidationResult(False,before,after,"anchor regression exceeded tolerance; rolled back")
    return ConsolidationResult(True,before,after,"accepted")
