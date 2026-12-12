"""Bounded control signals inspired by neuromodulation, not biological chemistry."""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor

@dataclass(frozen=True)
class NeuromodulatorOutput:
    dopamine:Tensor
    norepinephrine:Tensor
    serotonin:Tensor
    plasticity_gain:Tensor
    friction:Tensor
    think_steps:Tensor

class NeuromodulatorController:
    def __init__(self,*,min_steps:int=1,max_steps:int=8,base_friction:float=0.1):
        if min_steps<=0 or max_steps<min_steps or base_friction<0: raise ValueError("invalid controller limits")
        self.min_steps,self.max_steps,self.base_friction=min_steps,max_steps,base_friction
    def __call__(self,prediction_error:Tensor,uncertainty:Tensor,novelty:Tensor)->NeuromodulatorOutput:
        if prediction_error.shape!=uncertainty.shape or uncertainty.shape!=novelty.shape:
            raise ValueError("control signals must have equal shapes")
        dopamine=torch.sigmoid(prediction_error)
        norepinephrine=torch.sigmoid(uncertainty+novelty)
        serotonin=torch.sigmoid(1.0-uncertainty)
        gain=(1.0+dopamine).clamp(1.0,2.0)
        friction=self.base_friction*(1.0+norepinephrine)
        steps=self.min_steps+torch.round(serotonin*(self.max_steps-self.min_steps)).long()
        return NeuromodulatorOutput(dopamine,norepinephrine,serotonin,gain,friction,steps.clamp(self.min_steps,self.max_steps))
