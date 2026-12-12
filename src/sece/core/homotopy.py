"""Detachable-bridge homotopy schedule and distillation objective."""
from __future__ import annotations
import torch
from torch import Tensor
import torch.nn.functional as F

def homotopy_alpha(step:int,total_steps:int)->float:
    if total_steps<=0 or step<0: raise ValueError("step must be non-negative and total_steps positive")
    return max(0.0,1.0-min(step,total_steps)/total_steps)

def distillation_kl(student_logits:Tensor,teacher_logits:Tensor,temperature:float=1.0)->Tensor:
    if temperature<=0 or student_logits.shape!=teacher_logits.shape:
        raise ValueError("positive temperature and equal logit shapes required")
    t=float(temperature)
    target=F.softmax(teacher_logits.detach()/t,dim=-1)
    log_student=F.log_softmax(student_logits/t,dim=-1)
    return F.kl_div(log_student,target,reduction="batchmean")*(t*t)
