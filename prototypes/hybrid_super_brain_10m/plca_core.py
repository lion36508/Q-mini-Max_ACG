"""PLCA mathematical reference primitives.

This module is an isolated research oracle, not an integrated model component.
It provides small, testable operations for event gating, delta fast memory,
damped split-step latent dynamics, and Boltzmann branch weighting.

The implementation uses ordinary PyTorch floating-point arithmetic. It does
not implement Landauer hardware, a multiplier-free kernel, path-integral
sampling, autonomous scheduling, or Equilibrium Propagation training.
"""
from __future__ import annotations

import math
from typing import Callable

import torch
from torch import Tensor


def _as_finite_tensor(name: str, value: Tensor, *, device: torch.device | None = None) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if not value.is_floating_point():
        raise TypeError(f"{name} must use a floating-point dtype")
    if device is not None and value.device != device:
        raise ValueError(f"{name} must be on the same device")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite values")
    return value


def event_gate(
    prediction_error: Tensor,
    energy: Tensor | float,
    surprise: Tensor | float,
    *,
    base_threshold: float = 0.05,
    energy_sensitivity: float = 1.0,
    surprise_sensitivity: float = 1.0,
    max_log_scale: float = 8.0,
) -> tuple[Tensor, Tensor]:
    """Return an event mask and per-item threshold.

    Low normalized energy raises the threshold (more selective processing);
    high normalized surprise lowers it (more sensitive processing). The
    caller must compute prediction_error before this gate can be evaluated,
    so this gate only skips downstream work, not all energy expenditure.
    """
    error = _as_finite_tensor("prediction_error", prediction_error)
    if (error < 0).any():
        raise ValueError("prediction_error must be non-negative")
    for name, value in (
        ("base_threshold", base_threshold),
        ("energy_sensitivity", energy_sensitivity),
        ("surprise_sensitivity", surprise_sensitivity),
        ("max_log_scale", max_log_scale),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative")
    if base_threshold <= 0:
        raise ValueError("base_threshold must be positive")

    energy_tensor = torch.as_tensor(energy, device=error.device, dtype=error.dtype)
    surprise_tensor = torch.as_tensor(surprise, device=error.device, dtype=error.dtype)
    if not torch.isfinite(energy_tensor).all() or not torch.isfinite(surprise_tensor).all():
        raise ValueError("energy and surprise must be finite")
    if ((energy_tensor < 0) | (energy_tensor > 1)).any():
        raise ValueError("energy must be normalized to [0, 1]")
    if ((surprise_tensor < 0) | (surprise_tensor > 1)).any():
        raise ValueError("surprise must be normalized to [0, 1]")

    try:
        energy_tensor, surprise_tensor, error = torch.broadcast_tensors(
            energy_tensor, surprise_tensor, error
        )
    except RuntimeError as exc:
        raise ValueError("energy, surprise and prediction_error are not broadcastable") from exc

    log_scale = (
        energy_sensitivity * (1.0 - energy_tensor)
        - surprise_sensitivity * surprise_tensor
    ).clamp(-max_log_scale, max_log_scale)
    threshold = base_threshold * torch.exp(log_scale)
    return error > threshold, threshold


def delta_memory_update(
    memory: Tensor,
    key: Tensor,
    value: Tensor,
    write_strength: Tensor | float,
    *,
    decay: float = 0.0,
) -> Tensor:
    """Apply a normalized-key delta-rule update to fixed-size fast memory.

    Shapes:
      memory: [..., value_dim, key_dim] (square matrices are allowed)
      key:    [..., key_dim]
      value:  [..., value_dim]

    The update is M' = (1 - decay) M + beta (v - M k) k.T.
    decay is separate from write_strength. With decay=0, a unit key,
    and beta=1, the new read at that key is exactly value. A query
    orthogonal to the key is unchanged by the rank-one correction. Non-
    orthogonal keys may still interfere; this is not an unlimited orthogonal
    memory or a proof of interference-free storage.
    """
    matrix = _as_finite_tensor("memory", memory)
    keys = _as_finite_tensor("key", key, device=matrix.device)
    values = _as_finite_tensor("value", value, device=matrix.device)

    if matrix.ndim < 2 or matrix.shape[-2] <= 0 or matrix.shape[-1] <= 0:
        raise ValueError("memory must have at least two non-empty matrix dimensions")
    value_dim, key_dim = matrix.shape[-2:]
    if keys.shape != matrix.shape[:-2] + (key_dim,):
        raise ValueError("key shape must match memory leading dimensions and key_dim")
    if values.shape != matrix.shape[:-2] + (value_dim,):
        raise ValueError("value shape must match memory leading dimensions and value_dim")
    if keys.dtype != matrix.dtype or values.dtype != matrix.dtype:
        raise ValueError("memory, key and value must use the same dtype")
    if not math.isfinite(decay) or not 0.0 <= decay < 1.0:
        raise ValueError("decay must be finite and in [0, 1)")

    key_norm = torch.linalg.vector_norm(keys, dim=-1, keepdim=True)
    eps = torch.finfo(keys.dtype).eps
    if (key_norm <= eps).any():
        raise ValueError("key vectors must have non-zero norm")
    normalized_key = keys / key_norm

    beta = torch.as_tensor(write_strength, device=matrix.device, dtype=matrix.dtype)
    if not torch.isfinite(beta).all() or ((beta < 0) | (beta > 1)).any():
        raise ValueError("write_strength must be finite and in [0, 1]")
    try:
        beta = torch.broadcast_to(beta, matrix.shape[:-2])
    except RuntimeError as exc:
        raise ValueError("write_strength must broadcast to memory leading dimensions") from exc

    recalled = torch.matmul(matrix, normalized_key.unsqueeze(-1)).squeeze(-1)
    residual = values - recalled
    correction = residual.unsqueeze(-1) * normalized_key.unsqueeze(-2)
    return (1.0 - decay) * matrix + beta[..., None, None] * correction


def damped_verlet_step(
    position: Tensor,
    momentum: Tensor,
    grad_potential: Callable[[Tensor], Tensor],
    *,
    dt: float,
    damping: Tensor | float,
) -> tuple[Tensor, Tensor]:
    """One damped Strang-split Störmer-Verlet step for unit mass.

    The conservative middle map is kick-drift-kick (symplectic for a
    sufficiently smooth, time-independent potential). Linear momentum
    damping is applied as exact half-steps on either side. The combined
    dissipative map is not symplectic; it is a structure-aware split method.
    """
    z = _as_finite_tensor("position", position)
    p = _as_finite_tensor("momentum", momentum, device=z.device)
    if z.shape != p.shape or z.ndim < 1 or z.shape[-1] <= 0:
        raise ValueError("position and momentum must have the same non-empty shape")
    if z.dtype != p.dtype:
        raise ValueError("position and momentum must use the same dtype")
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")

    gamma = torch.as_tensor(damping, device=z.device, dtype=z.dtype)
    if not torch.isfinite(gamma).all() or (gamma < 0).any():
        raise ValueError("damping must be finite and non-negative")
    try:
        gamma = torch.broadcast_to(gamma, z.shape[:-1])
    except RuntimeError as exc:
        raise ValueError("damping must broadcast to the leading position dimensions") from exc
    half_decay = torch.exp(-0.5 * dt * gamma).unsqueeze(-1)

    grad_0 = _as_finite_tensor("grad_potential(position)", grad_potential(z), device=z.device)
    if grad_0.shape != z.shape or grad_0.dtype != z.dtype:
        raise ValueError("potential gradient at position must match position shape and dtype")

    p_half = p * half_decay - 0.5 * dt * grad_0
    z_next = z + dt * p_half

    grad_1 = _as_finite_tensor(
        "grad_potential(next_position)", grad_potential(z_next), device=z.device
    )
    if grad_1.shape != z.shape or grad_1.dtype != z.dtype:
        raise ValueError("potential gradient at next_position must match position shape and dtype")

    p_next = (p_half - 0.5 * dt * grad_1) * half_decay
    return z_next, p_next


def boltzmann_branch_weights(
    cognitive_actions: Tensor,
    *,
    inverse_temperature: float,
) -> Tensor:
    """Stable normalized weights favoring lower-action counterfactual branches."""
    actions = _as_finite_tensor("cognitive_actions", cognitive_actions)
    if actions.ndim < 1 or actions.shape[-1] <= 0:
        raise ValueError("cognitive_actions must have a non-empty branch dimension")
    if not math.isfinite(inverse_temperature) or inverse_temperature < 0:
        raise ValueError("inverse_temperature must be finite and non-negative")
    return torch.softmax(-inverse_temperature * actions, dim=-1)
