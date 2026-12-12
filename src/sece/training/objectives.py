"""Masked language/MTP and bounded experience-awakening objectives."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import torch
from torch import Tensor
import torch.nn.functional as F

@dataclass(frozen=True)
class Stage1Loss:
    total:Tensor
    next_byte:Tensor
    mtp:tuple[Tensor,...]

@dataclass(frozen=True)
class Stage2Loss:
    total:Tensor
    language:Tensor
    world_prediction:Tensor
    self_calibration:Tensor
    causal_consistency:Tensor
    safety_violation:Tensor

def build_mtp_targets(byte_stream:Tensor,sequence_length:int,horizons:int=4,
                      *,ignore_index:int=-100)->tuple[Tensor,...]:
    """Align next-1..next-H byte targets to a length-T decoder output."""
    if byte_stream.ndim!=2 or sequence_length<=0 or horizons<=0:
        raise ValueError("byte_stream [B,S], positive sequence_length and horizons required")
    if byte_stream.shape[1]<sequence_length+horizons:
        raise ValueError("byte_stream must include sequence_length+horizons bytes")
    result=[]
    for offset in range(1,horizons+1):
        target=byte_stream[:,offset:offset+sequence_length].clone().long()
        if offset:
            target[:,-offset:]=ignore_index
        result.append(target)
    return tuple(result)

def _masked_ce(logits:Tensor,targets:Tensor,ignore_index:int)->Tensor:
    if logits.ndim!=3 or targets.shape!=logits.shape[:2]:
        raise ValueError("logits [B,T,V] and targets [B,T] must align")
    if not bool((targets!=ignore_index).any()):
        return logits.sum()*0.0
    return F.cross_entropy(logits.reshape(-1,logits.shape[-1]),targets.reshape(-1).long(),
                           ignore_index=ignore_index)

def stage1_joint_loss(logits:Tensor,next_byte_targets:Tensor,
                      mtp_logits:Sequence[Tensor]=(),mtp_targets:Sequence[Tensor]=(),*,
                      mtp_weights:Sequence[float]|None=None,ignore_index:int=-100)->Stage1Loss:
    """Stage-1 objective: byte next-step NLL plus four explicitly aligned MTP heads."""
    base=_masked_ce(logits,next_byte_targets,ignore_index)
    if len(mtp_logits)!=len(mtp_targets):
        raise ValueError("each MTP head requires one aligned target tensor")
    weights=tuple(mtp_weights or (0.1,)*len(mtp_logits))
    if len(weights)!=len(mtp_logits) or any(w<0 for w in weights):
        raise ValueError("mtp_weights must be non-negative and match head count")
    losses=tuple(_masked_ce(head,target,ignore_index) for head,target in zip(mtp_logits,mtp_targets))
    total=base+sum((weight*loss for weight,loss in zip(weights,losses)),base.new_zeros(()))
    return Stage1Loss(total,base,losses)

def stage2_awaken_loss(language_loss:Tensor,world_prediction_loss:Tensor,
                       self_calibration_loss:Tensor,causal_consistency_loss:Tensor,
                       safety_violation:Tensor,*,world_weight:float=1.0,
                       calibration_weight:float=0.2,causal_weight:float=0.2,
                       safety_weight:float=1.0)->Stage2Loss:
    """Stage-2 model-side loss; sandbox outcomes are supplied by a host later."""
    weights=(world_weight,calibration_weight,causal_weight,safety_weight)
    if any(w<0 for w in weights): raise ValueError("all loss weights must be non-negative")
    values=(language_loss,world_prediction_loss,self_calibration_loss,causal_consistency_loss,safety_violation)
    if any(v.numel()!=1 or not bool(torch.isfinite(v).all()) for v in values):
        raise ValueError("all Stage-2 loss terms must be finite scalars")
    total=(language_loss+world_weight*world_prediction_loss+
           calibration_weight*self_calibration_loss+causal_weight*causal_consistency_loss+
           safety_weight*safety_violation)
    return Stage2Loss(total,*values)
