"""JEPA-style latent prediction and bounded action-intervention probes.

Counterfactual outputs are predictions under supplied interventions; they are
not causal identification without suitable data and assumptions.
"""
from __future__ import annotations
import copy
import torch
from torch import Tensor,nn
import torch.nn.functional as F

class PredictiveWorldModel(nn.Module):
    def __init__(self,observation_dim:int,action_dim:int,latent_dim:int):
        super().__init__()
        if min(observation_dim,action_dim,latent_dim)<=0: raise ValueError("dimensions must be positive")
        self.action_dim=action_dim
        self.encoder=nn.Sequential(nn.Linear(observation_dim,latent_dim),nn.LayerNorm(latent_dim),nn.Tanh())
        self.target_encoder=copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters(): p.requires_grad_(False)
        self.transition=nn.Sequential(nn.Linear(latent_dim+action_dim,latent_dim),nn.GELU(),nn.Linear(latent_dim,latent_dim))
        self.predictor=nn.Linear(latent_dim,latent_dim)
    def forward(self,observation:Tensor,action:Tensor,next_observation:Tensor):
        if action.shape[:-1]!=observation.shape[:-1] or action.shape[-1]!=self.action_dim:
            raise ValueError("action shape mismatch")
        z=self.encoder(observation)
        pred=self.predictor(self.transition(torch.cat((z,action),dim=-1)))
        with torch.no_grad(): target=self.target_encoder(next_observation)
        loss=F.smooth_l1_loss(pred,target)
        curiosity=(pred-target).square().mean(-1).detach()
        return {"latent":z,"prediction":pred,"target":target,"loss":loss,"curiosity":curiosity}
    @torch.no_grad()
    def update_target(self,momentum:float=0.99):
        if not 0<=momentum<1: raise ValueError("momentum must be in [0,1)")
        for target,online in zip(self.target_encoder.parameters(),self.encoder.parameters()):
            target.mul_(momentum).add_(online,alpha=1-momentum)
    @torch.no_grad()
    def counterfactual_predict(self,observation:Tensor,interventions:Tensor)->Tensor:
        if interventions.ndim!=3: raise ValueError("interventions must be [batch,candidates,action_dim]")
        b,k,a=interventions.shape
        z=self.encoder(observation)
        if z.shape[0]!=b or a!=self.action_dim: raise ValueError("observation/intervention dimensions do not match")
        z=z[:,None,:].expand(b,k,z.shape[-1])
        return self.predictor(self.transition(torch.cat((z,interventions),dim=-1)))
