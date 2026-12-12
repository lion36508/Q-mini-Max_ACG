"""Bounded expected-free-energy-style action scores with deterministic guard."""
from __future__ import annotations
from dataclasses import dataclass
import math

@dataclass(frozen=True)
class ActionScore:
    action:str
    score:float
    utility:float
    risk:float
    ambiguity:float

def select_safe_action(utilities:dict[str,float],risks:dict[str,float],ambiguities:dict[str,float],
                       allowed_actions:set[str],*,risk_limit:float=0.25,ambiguity_weight:float=0.2)->ActionScore|None:
    if set(utilities)!=set(risks) or set(risks)!=set(ambiguities):
        raise ValueError("utility, risk and ambiguity maps must have equal keys")
    if risk_limit<0 or ambiguity_weight<0: raise ValueError("limits must be non-negative")
    candidates=[]
    for action,u in utilities.items():
        r,a=risks[action],ambiguities[action]
        if action not in allowed_actions or not all(math.isfinite(v) for v in (u,r,a)): continue
        if r<0 or a<0 or r>risk_limit: continue
        candidates.append(ActionScore(action,u-r-ambiguity_weight*a,u,r,a))
    return max(candidates,key=lambda item:(item.score,item.action)) if candidates else None
