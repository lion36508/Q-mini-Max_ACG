"""Analytical Ornstein-Uhlenbeck homeostatic state update."""
from __future__ import annotations
import math
import torch
from torch import Tensor

def ou_time_jump(state: Tensor, dt: float, *, mean: float = 0.0, theta: float = 0.5,
                 sigma: float = 0.0, noise: Tensor | None = None) -> Tensor:
    if not all(math.isfinite(v) for v in (dt,mean,theta,sigma)) or dt<0 or theta<0 or sigma<0:
        raise ValueError("dt, mean, theta and sigma must be finite; dt, theta and sigma non-negative")
    decay=math.exp(-theta*dt)
    result=mean+(state-mean)*decay
    if sigma:
        if noise is None:
            raise ValueError("noise tensor is required when sigma > 0")
        if noise.shape != state.shape:
            raise ValueError("noise shape mismatch")
        variance=(sigma*sigma*(1-math.exp(-2*theta*dt))/(2*theta)) if theta else sigma*sigma*dt
        result=result+math.sqrt(max(variance,0.0))*noise
    return result

def valence_proxy(prediction_error: Tensor, risk: Tensor, novelty: Tensor) -> Tensor:
    if prediction_error.shape != risk.shape or risk.shape != novelty.shape:
        raise ValueError("signals must have identical shapes")
    return torch.tanh(novelty-prediction_error-risk)
