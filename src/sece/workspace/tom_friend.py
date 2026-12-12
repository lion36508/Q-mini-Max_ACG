"""Evidence-aware belief updates; a user's assertion is not treated as proof."""
from __future__ import annotations
import torch

def update_hypothesis_beliefs(prior: dict[str,float], evidence_log_likelihood: dict[str,float]) -> dict[str,float]:
    if not prior or set(prior)!=set(evidence_log_likelihood):
        raise ValueError("prior and evidence must contain the same non-empty hypotheses")
    if any(v<0 for v in prior.values()) or sum(prior.values())<=0:
        raise ValueError("prior probabilities must be non-negative with positive total")
    keys=list(prior)
    logits=torch.tensor([float(prior[k]) for k in keys],dtype=torch.float64).clamp_min(1e-300).log()
    likelihood=torch.tensor([float(evidence_log_likelihood[k]) for k in keys],dtype=torch.float64)
    posterior=torch.softmax(logits+likelihood,dim=0)
    return {k:float(posterior[i]) for i,k in enumerate(keys)}
