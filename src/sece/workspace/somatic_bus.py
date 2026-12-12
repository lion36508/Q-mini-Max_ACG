"""Bounded four-signal somatic control bus.

Dopamine/norepinephrine/serotonin/cortisol are engineering analogues controlling
plasticity gain, damping, reasoning budget and write protection. They are not
biological neurotransmitter concentrations or evidence of subjective feeling.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor

@dataclass(frozen=True)
class SomaticControl:
    dopamine:Tensor
    norepinephrine:Tensor
    serotonin:Tensor
    cortisol:Tensor
    plasticity_gain:Tensor
    friction:Tensor
    think_steps:Tensor
    salience_threshold:Tensor
    freeze_writes:Tensor

class SomaticNeuromodulatoryBus:
    def __init__(self,*,base_learning_rate:float=1.0,base_friction:float=0.1,
                 min_steps:int=1,max_steps:int=8,freeze_threshold:float=0.9):
        if base_learning_rate<=0 or base_friction<0 or min_steps<=0 or max_steps<min_steps:
            raise ValueError("invalid somatic controller settings")
        if not 0<=freeze_threshold<=1: raise ValueError("freeze_threshold must be in [0,1]")
        self.base_learning_rate,self.base_friction=base_learning_rate,base_friction
        self.min_steps,self.max_steps,self.freeze_threshold=min_steps,max_steps,freeze_threshold
    def __call__(self,valence:Tensor,curiosity:Tensor,fear:Tensor,integrity_error:Tensor,
                 *,neutral:bool=False)->SomaticControl:
        if len({tuple(x.shape) for x in (valence,curiosity,fear,integrity_error)})!=1:
            raise ValueError("somatic signals must have matching shapes")
        if neutral:
            one=torch.ones_like(valence)
            zero=torch.zeros_like(valence)
            return SomaticControl(one*0.5,one*0.5,one*0.5,zero,one*self.base_learning_rate,
                                  one*self.base_friction,torch.full_like(valence,self.min_steps,dtype=torch.long),
                                  one*0.5,torch.zeros_like(valence,dtype=torch.bool))
        dopamine=torch.sigmoid(2.0*valence+curiosity)
        norepinephrine=torch.sigmoid(fear+integrity_error)
        serotonin=torch.sigmoid(1.0-fear)
        cortisol=torch.sigmoid(integrity_error+fear-valence)
        gain=self.base_learning_rate*(0.2+1.8*dopamine)
        friction=self.base_friction*(1.0+norepinephrine)
        # Either urgent norepinephrine (risk/error) or high serotonin
        # (patience) can allocate more internal refinement steps. Fear must
        # never reduce the reasoning budget simply because serotonin falls.
        reasoning_drive=1.0-(1.0-norepinephrine)*(1.0-serotonin)
        steps=self.min_steps+torch.round(reasoning_drive*(self.max_steps-self.min_steps)).long()
        threshold=(0.8-0.6*norepinephrine).clamp(0.1,0.8)
        freeze=cortisol>=self.freeze_threshold
        return SomaticControl(dopamine,norepinephrine,serotonin,cortisol,gain,friction,
                              steps.clamp(self.min_steps,self.max_steps),threshold,freeze)
