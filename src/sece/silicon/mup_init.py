"""Explicit width-scaled initialization helpers.

These formulas are a configurable proposal, not proof that optimizer dynamics
transfer across widths. Each module family still needs empirical width tests.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
import torch
from torch import Tensor, nn

@dataclass(frozen=True)
class MuPPolicy:
    base_width: int = 256
    hidden_variance: str = "inverse_fan_in"
    hidden_lr_exponent: float = 1.0
    readout_variance: str = "inverse_fan_in_squared"
    def validate(self):
        if self.base_width <= 0: raise ValueError("base_width must be positive")
        if self.hidden_variance not in {"inverse_fan_in","fan_in"}: raise ValueError("unsupported hidden variance rule")
        if self.readout_variance not in {"inverse_fan_in_squared","inverse_fan_in"}: raise ValueError("unsupported readout variance rule")

def role_variance(fan_in:int,role:str,policy:MuPPolicy=MuPPolicy())->float:
    policy.validate()
    if fan_in<=0: raise ValueError("fan_in must be positive")
    if role=="input": return 1.0
    if role=="hidden": return 1.0/fan_in if policy.hidden_variance=="inverse_fan_in" else 1.0
    if role=="readout": return 1.0/(fan_in*fan_in) if policy.readout_variance=="inverse_fan_in_squared" else 1.0/fan_in
    raise ValueError("role must be input, hidden or readout")

def learning_rate_multiplier(fan_in:int,role:str,policy:MuPPolicy=MuPPolicy())->float:
    policy.validate()
    if fan_in<=0: raise ValueError("fan_in must be positive")
    if role=="input": return 1.0
    if role=="hidden": return (policy.base_width/fan_in)**policy.hidden_lr_exponent
    if role=="readout": return policy.base_width/fan_in
    raise ValueError("role must be input, hidden or readout")

def init_linear_(layer:nn.Linear,role:str,policy:MuPPolicy=MuPPolicy())->nn.Linear:
    variance=role_variance(layer.in_features,role,policy)
    with torch.no_grad():
        layer.weight.normal_(mean=0.0,std=math.sqrt(variance))
        if layer.bias is not None: layer.bias.zero_()
    layer.lr_multiplier=learning_rate_multiplier(layer.in_features,role,policy)
    return layer
