"""Bounded exact-payload landmark store with lossy vector candidate retrieval."""
from __future__ import annotations
from dataclasses import dataclass
import hashlib
import math
import torch
from torch import Tensor
import torch.nn.functional as F

@dataclass(frozen=True)
class LandmarkRecord:
    record_id:int
    key:tuple[float,...]
    payload:bytes
    sha256:str
    timestamp:float
    confidence:float
    source:str

class SparseLandmarkVault:
    """Vector keys select records; canonical payload bytes remain lossless."""
    def __init__(self,capacity:int=10000):
        if capacity<=0: raise ValueError("capacity must be positive")
        self.capacity=capacity
        self._records:list[LandmarkRecord]=[]
        self._next_id=1
    def store(self,key:Tensor,payload:bytes,*,timestamp:float,confidence:float=1.0,source:str="user")->int:
        if key.ndim!=1 or key.numel()==0 or not bool(torch.isfinite(key).all()): raise ValueError("key must be a finite vector")
        if not 0<=confidence<=1 or not math.isfinite(timestamp): raise ValueError("invalid confidence or timestamp")
        record=LandmarkRecord(self._next_id,tuple(float(v) for v in key.detach().cpu()),bytes(payload),
                              hashlib.sha256(payload).hexdigest(),float(timestamp),float(confidence),source)
        self._next_id+=1
        self._records.append(record)
        if len(self._records)>self.capacity: self._records=self._records[-self.capacity:]
        return record.record_id
    def retrieve(self,query:Tensor,now:float|None=None,*,top_k:int=4,min_score:float=-1.0)->list[tuple[LandmarkRecord,float]]:
        if query.ndim!=1 or top_k<=0: raise ValueError("query must be a vector and top_k positive")
        if now is not None and not math.isfinite(now): raise ValueError("now must be finite")
        ranked=[]
        for r in self._records:
            key=torch.tensor(r.key,device=query.device,dtype=query.dtype)
            if key.shape!=query.shape: continue
            age=0.0 if now is None else max(0.0,float(now)-r.timestamp)
            temporal_decay=(1.0+age)**(-1.0) if now is not None else 1.0
            score=float(F.cosine_similarity(query[None],key[None]).item())*r.confidence*temporal_decay
            if score>=min_score: ranked.append((r,score))
        ranked.sort(key=lambda pair:(pair[1],pair[0].timestamp),reverse=True)
        return [(r,score) for r,score in ranked[:top_k] if self.verify(r)]
    @staticmethod
    def verify(record:LandmarkRecord)->bool:
        return hashlib.sha256(record.payload).hexdigest()==record.sha256
    def delete(self,record_id:int)->bool:
        old=len(self._records)
        self._records=[r for r in self._records if r.record_id!=record_id]
        return len(self._records)!=old
    def __len__(self)->int: return len(self._records)
