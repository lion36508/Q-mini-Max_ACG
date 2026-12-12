# SPDX-License-Identifier: Apache-2.0
"""Bounded damped Hamiltonian-style latent refinement with static unrolling."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ThoughtOutput:
    q: Tensor
    p: Tensor
    energy: Tensor
    steps_used: Tensor
    converged: Tensor


class ContactHamiltonianThought(nn.Module):
    """Damped separable oscillator; conservative KDK substep is symplectic.

    Damping makes the full map dissipative, not symplectic. Eight KDK updates
    are statically unrolled. Threshold masks freeze states per example, but all
    tensor kernels are still evaluated, so this does not yet save accelerator FLOPs.
    """
    MAX_STEPS = 8

    def __init__(self, d_model: int, *, initial_stiffness: float = 0.25, initial_damping: float = 0.15):
        super().__init__()
        if d_model <= 0 or initial_stiffness <= 0 or initial_damping < 0:
            raise ValueError("invalid Hamiltonian dimensions or coefficients")
        stiffness_raw = torch.log(torch.expm1(torch.tensor(float(initial_stiffness))))
        self.raw_stiffness = nn.Parameter(stiffness_raw.repeat(d_model))
        damping_value = max(initial_damping, 1e-6)
        damping_raw = torch.log(torch.expm1(torch.tensor(float(damping_value))))
        self.raw_damping = nn.Parameter(damping_raw)

    def _energy(self, q: Tensor, p: Tensor, target: Tensor, stiffness: Tensor) -> Tensor:
        return 0.5 * (stiffness * (q - target).square() + p.square()).sum(dim=-1)

    def _masked_kdk(self, q: Tensor, p: Tensor, target: Tensor, stiffness: Tensor,
                    damping: Tensor, step_size: float, active: Tensor) -> tuple[Tensor, Tensor]:
        p_half = p - (0.5 * step_size) * stiffness * (q - target)
        q_proposed = q + step_size * p_half
        p_proposed = p_half - (0.5 * step_size) * stiffness * (q_proposed - target)
        p_proposed = p_proposed * torch.exp(-damping * step_size)
        return torch.where(active[:, None], q_proposed, q), torch.where(active[:, None], p_proposed, p)

    def forward(self, target: Tensor, *, q0: Tensor | None = None, p0: Tensor | None = None,
                max_steps: int = 8, energy_threshold: float = 1e-3, step_size: float = 0.25) -> ThoughtOutput:
        if target.ndim != 2:
            raise ValueError("target must have shape [batch, d_model]")
        if not 1 <= max_steps <= self.MAX_STEPS:
            raise ValueError(f"max_steps must be in [1, {self.MAX_STEPS}]")
        if energy_threshold < 0 or step_size <= 0:
            raise ValueError("energy_threshold must be >=0 and step_size must be >0")
        q = torch.zeros_like(target) if q0 is None else q0
        p = torch.zeros_like(target) if p0 is None else p0
        if q.shape != target.shape or p.shape != target.shape:
            raise ValueError("q0 and p0 must match target shape")
        stiffness = F.softplus(self.raw_stiffness).to(device=target.device, dtype=target.dtype) + 1e-4
        damping = F.softplus(self.raw_damping).to(device=target.device, dtype=target.dtype)
        if not bool((step_size * stiffness.sqrt() < 2.0).all()):
            raise ValueError("unstable KDK step: require step_size * sqrt(stiffness) < 2")
        energy = self._energy(q, p, target, stiffness)
        active = energy > energy_threshold
        steps = torch.zeros(target.shape[0], device=target.device, dtype=torch.int64)

        active = active & (max_steps >= 1)
        q, p = self._masked_kdk(q, p, target, stiffness, damping, step_size, active)
        steps = steps + active.to(torch.int64)
        energy = self._energy(q, p, target, stiffness)
        active = (energy > energy_threshold) & (max_steps >= 2)
        q, p = self._masked_kdk(q, p, target, stiffness, damping, step_size, active)
        steps = steps + active.to(torch.int64)
        energy = self._energy(q, p, target, stiffness)
        active = (energy > energy_threshold) & (max_steps >= 3)
        q, p = self._masked_kdk(q, p, target, stiffness, damping, step_size, active)
        steps = steps + active.to(torch.int64)
        energy = self._energy(q, p, target, stiffness)
        active = (energy > energy_threshold) & (max_steps >= 4)
        q, p = self._masked_kdk(q, p, target, stiffness, damping, step_size, active)
        steps = steps + active.to(torch.int64)
        energy = self._energy(q, p, target, stiffness)
        active = (energy > energy_threshold) & (max_steps >= 5)
        q, p = self._masked_kdk(q, p, target, stiffness, damping, step_size, active)
        steps = steps + active.to(torch.int64)
        energy = self._energy(q, p, target, stiffness)
        active = (energy > energy_threshold) & (max_steps >= 6)
        q, p = self._masked_kdk(q, p, target, stiffness, damping, step_size, active)
        steps = steps + active.to(torch.int64)
        energy = self._energy(q, p, target, stiffness)
        active = (energy > energy_threshold) & (max_steps >= 7)
        q, p = self._masked_kdk(q, p, target, stiffness, damping, step_size, active)
        steps = steps + active.to(torch.int64)
        energy = self._energy(q, p, target, stiffness)
        active = (energy > energy_threshold) & (max_steps >= 8)
        q, p = self._masked_kdk(q, p, target, stiffness, damping, step_size, active)
        steps = steps + active.to(torch.int64)
        energy = self._energy(q, p, target, stiffness)
        return ThoughtOutput(q, p, energy, steps, energy <= energy_threshold)
