"""Bounded, checksum-verified replay storage and guarded consolidation."""
from __future__ import annotations
from dataclasses import asdict,dataclass
from collections import deque
import copy
import hashlib
import math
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
    FORMAT_VERSION=1
    def __init__(self,capacity:int=10000):
        if isinstance(capacity,bool) or not isinstance(capacity,int) or capacity<=0:
            raise ValueError("capacity must be a positive integer")
        self.capacity=capacity
        self.records=deque(maxlen=capacity)
    def add(self,payload:bytes,source:str,timestamp:float):
        if not isinstance(payload,(bytes,bytearray)):
            raise TypeError("replay payload must be bytes")
        if not isinstance(source,str) or not source.strip():
            raise ValueError("replay source must be non-empty text")
        if not math.isfinite(timestamp):
            raise ValueError("replay timestamp must be finite")
        raw=bytes(payload)
        record=ReplayRecord(raw,hashlib.sha256(raw).hexdigest(),source,float(timestamp))
        self.records.append(record)
    @staticmethod
    def verify(record:ReplayRecord)->bool:
        return (isinstance(record,ReplayRecord) and
                hashlib.sha256(record.payload).hexdigest()==record.sha256)
    def verified_records(self)->list[ReplayRecord]:
        return [record for record in self.records if self.verify(record)]
    def state_dict(self)->dict:
        return {"format_version":self.FORMAT_VERSION,"capacity":self.capacity,
                "records":[asdict(record) for record in self.records]}
    def load_state_dict(self,state:dict)->None:
        if not isinstance(state,dict) or state.get("format_version")!=self.FORMAT_VERSION:
            raise ValueError("unsupported replay-buffer state version")
        capacity=state.get("capacity")
        records=state.get("records")
        if isinstance(capacity,bool) or not isinstance(capacity,int) or capacity<=0:
            raise ValueError("invalid replay-buffer capacity")
        if not isinstance(records,list) or len(records)>capacity:
            raise ValueError("replay records must be a list within buffer capacity")
        restored=[]
        for raw in records:
            if not isinstance(raw,dict) or not isinstance(raw.get("payload"),(bytes,bytearray)):
                raise TypeError("malformed replay record")
            record=ReplayRecord(bytes(raw["payload"]),str(raw["sha256"]),
                                str(raw["source"]),float(raw["timestamp"]))
            if not record.source.strip() or not math.isfinite(record.timestamp):
                raise ValueError("invalid replay record metadata")
            if not self.verify(record):
                raise ValueError("replay record checksum mismatch")
            restored.append(record)
        self.capacity=capacity
        self.records=deque(restored,maxlen=capacity)
    @classmethod
    def from_state_dict(cls,state:dict)->"ReplayBuffer":
        buffer=cls()
        buffer.load_state_dict(state)
        return buffer

@dataclass(frozen=True)
class ConsolidationResult:
    accepted:bool
    metric_before:float
    metric_after:float
    reason:str

def guarded_consolidation(model:nn.Module,update:Callable[[nn.Module],Any],
                          anchor_metric:Callable[[nn.Module],float],*,
                          max_degradation:float=0.0)->ConsolidationResult:
    if not math.isfinite(max_degradation) or max_degradation<0:
        raise ValueError("max_degradation must be finite and non-negative")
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
