# SPDX-License-Identifier: Apache-2.0
"""Ridge-stabilized batched fast-weight update in a protected null-space."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class PlasticityReport:
    samples: int
    residual_before: float
    residual_after: float
    protected_drift: float
    cholesky_info: int


class OrthogonalFastWeights(nn.Module):
    """Fast associative memory with linear protection of an explicit subspace.

    X has shape [C,d_in], Y [C,d_out], U [d_in,r] orthonormal. The CxC
    ridge solve is bounded by max_batch<=64. The update is re-projected after
    the solve to remove finite-precision leakage; only U is protected, not the
    model's entire prior behavior.
    """
    def __init__(self, d_in: int, d_out: int, *, max_batch: int = 64, ridge: float = 1e-3):
        super().__init__()
        if min(d_in, d_out, max_batch) <= 0 or max_batch > 64 or ridge <= 0:
            raise ValueError("dimensions must be positive, max_batch <=64, ridge >0")
        self.d_in = d_in
        self.d_out = d_out
        self.max_batch = max_batch
        self.ridge = float(ridge)
        self.register_buffer("fast_weight", torch.zeros(d_out, d_in, dtype=torch.float32))
        self.register_buffer("protected_basis", torch.zeros(d_in, 0, dtype=torch.float32))

    @torch.no_grad()
    def set_protected_basis(self, basis: Tensor) -> None:
        if basis.ndim != 2 or basis.shape[0] != self.d_in:
            raise ValueError("basis must have shape [d_in, protected_rank]")
        if basis.shape[1] > self.d_in:
            raise ValueError("protected rank cannot exceed d_in")
        if not bool(torch.isfinite(basis).all()):
            raise ValueError("basis contains non-finite values")
        if basis.shape[1] == 0:
            self.protected_basis = basis.to(device=self.fast_weight.device, dtype=torch.float32)
            return
        q, _ = torch.linalg.qr(basis.to(device=self.fast_weight.device, dtype=torch.float32), mode="reduced")
        self.protected_basis = q

    @torch.no_grad()
    def reset(self) -> None:
        self.fast_weight.zero_()

    def forward(self, keys: Tensor) -> Tensor:
        return F.linear(keys, self.fast_weight.to(dtype=keys.dtype))

    @torch.no_grad()
    def update(self, keys: Tensor, targets: Tensor) -> PlasticityReport:
        if keys.ndim != 2 or keys.shape[1] != self.d_in:
            raise ValueError("keys must have shape [batch, d_in]")
        if targets.ndim != 2 or targets.shape != (keys.shape[0], self.d_out):
            raise ValueError("targets must have shape [batch, d_out]")
        count = keys.shape[0]
        if count == 0 or count > self.max_batch:
            raise ValueError(f"batch size must be in [1, {self.max_batch}]")
        if not bool(torch.isfinite(keys).all() and torch.isfinite(targets).all()):
            raise ValueError("keys and targets must be finite")

        device = self.fast_weight.device
        x = keys.to(device=device, dtype=torch.float32)
        y = targets.to(device=device, dtype=torch.float32)
        weight = self.fast_weight
        residual = y - F.linear(x, weight)
        basis = self.protected_basis
        x_projected = x - (x @ basis) @ basis.transpose(0, 1) if basis.shape[1] else x

        gram = x_projected @ x_projected.transpose(0, 1)
        gram = gram + self.ridge * torch.eye(count, device=device, dtype=torch.float32)
        chol, info = torch.linalg.cholesky_ex(gram)
        if int(info.max().item()) != 0:
            raise RuntimeError(f"ridge Cholesky failed with info={int(info.max().item())}")
        solved = torch.cholesky_solve(x_projected, chol)
        delta = residual.transpose(0, 1) @ solved
        if basis.shape[1]:
            delta = delta - (delta @ basis) @ basis.transpose(0, 1)
        weight.add_(delta)

        after = F.linear(x, weight)
        drift = (delta @ basis).abs().max().item() if basis.shape[1] else 0.0
        return PlasticityReport(
            samples=count,
            residual_before=float(torch.linalg.vector_norm(residual).item()),
            residual_after=float(torch.linalg.vector_norm(y - after).item()),
            protected_drift=float(drift),
            cholesky_info=int(info.max().item()),
        )
