"""Bounded exact-payload landmark store with lossy vector candidate retrieval."""
from __future__ import annotations
from dataclasses import asdict,dataclass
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
    """Vector keys select candidates; canonical payload bytes remain lossless."""
    FORMAT_VERSION=1
    def __init__(self,capacity:int=10000):
        if capacity<=0: raise ValueError("capacity must be positive")
        self.capacity=capacity
        self._records:list[LandmarkRecord]=[]
        self._next_id=1
    def store(self,key:Tensor,payload:bytes,*,timestamp:float,confidence:float=1.0,source:str="user")->int:
        if key.ndim!=1 or key.numel()==0 or not bool(torch.isfinite(key).all()): raise ValueError("key must be a finite vector")
        if not 0<=confidence<=1 or not math.isfinite(timestamp): raise ValueError("invalid confidence or timestamp")
        payload=bytes(payload)
        record=LandmarkRecord(self._next_id,tuple(float(v) for v in key.detach().cpu()),payload,
                              hashlib.sha256(payload).hexdigest(),float(timestamp),float(confidence),str(source))
        self._next_id+=1
        self._records.append(record)
        if len(self._records)>self.capacity: self._records=self._records[-self.capacity:]
        return record.record_id
    def retrieve(self,query:Tensor,now:float|None=None,*,top_k:int=4,min_score:float=-1.0)->list[tuple[LandmarkRecord,float]]:
        if query.ndim!=1 or top_k<=0: raise ValueError("query must be a vector and top_k positive")
        if not query.is_floating_point() or not bool(torch.isfinite(query).all()):
            raise ValueError("query must be a finite floating-point vector")
        if not math.isfinite(min_score): raise ValueError("min_score must be finite")
        if now is not None and not math.isfinite(now): raise ValueError("now must be finite")
        ranked=[]
        for record in self._records:
            key=torch.tensor(record.key,device=query.device,dtype=query.dtype)
            if key.shape!=query.shape: continue
            age=0.0 if now is None else max(0.0,float(now)-record.timestamp)
            temporal_decay=(1.0+age)**(-1.0) if now is not None else 1.0
            score=float(F.cosine_similarity(query[None],key[None]).item())*record.confidence*temporal_decay
            if score>=min_score: ranked.append((record,score))
        ranked.sort(key=lambda pair:(pair[1],pair[0].timestamp),reverse=True)
        return [(record,score) for record,score in ranked[:top_k] if self.verify(record)]
    @staticmethod
    def verify(record:LandmarkRecord)->bool:
        return hashlib.sha256(record.payload).hexdigest()==record.sha256
    def delete(self,record_id:int)->bool:
        old=len(self._records)
        self._records=[record for record in self._records if record.record_id!=record_id]
        return len(self._records)!=old
    def state_dict(self)->dict:
        return {"format_version":self.FORMAT_VERSION,"capacity":self.capacity,"next_id":self._next_id,
                "records":[asdict(record) for record in self._records]}
    def load_state_dict(self,state:dict)->None:
        if not isinstance(state,dict) or state.get("format_version")!=self.FORMAT_VERSION:
            raise ValueError("unsupported landmark vault state version")
        capacity=int(state.get("capacity",0));next_id=int(state.get("next_id",0))
        if capacity<=0 or next_id<=0: raise ValueError("invalid landmark vault capacity or next_id")
        records=[]
        seen=set()
        raw_records=state.get("records")
        if not isinstance(raw_records,list) or len(raw_records)>capacity:
            raise ValueError("invalid landmark record list/capacity")
        for item in raw_records:
            if not isinstance(item,dict): raise TypeError("landmark record must be a dictionary")
            if not isinstance(item.get("payload"),(bytes,bytearray)):
                raise TypeError("landmark payload must be bytes")
            record=LandmarkRecord(
                int(item["record_id"]),tuple(float(v) for v in item["key"]),bytes(item["payload"]),
                str(item["sha256"]),float(item["timestamp"]),float(item["confidence"]),str(item["source"]))
            if record.record_id<=0 or record.record_id in seen: raise ValueError("duplicate or non-positive landmark record ID")
            if not record.key or not all(math.isfinite(v) for v in record.key): raise ValueError("invalid landmark key")
            if not math.isfinite(record.timestamp) or not 0<=record.confidence<=1: raise ValueError("invalid landmark metadata")
            if not self.verify(record): raise ValueError(f"landmark payload checksum failed for record {record.record_id}")
            seen.add(record.record_id);records.append(record)
        if next_id<=max(seen,default=0): raise ValueError("next_id must exceed all stored record IDs")
        self.capacity=capacity;self._next_id=next_id;self._records=records
    @classmethod
    def from_state_dict(cls,state:dict)->"SparseLandmarkVault":
        vault=cls(max(1,int(state.get("capacity",1))) if isinstance(state,dict) else 1)
        vault.load_state_dict(state)
        return vault
    def __len__(self)->int: return len(self._records)
