# SPDX-License-Identifier: Apache-2.0
"""Integrated SECE-Ω proof-of-concept core (not a production language model)."""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from byte_patcher import BytePatchOutput, EntropyBytePatcher
from hamiltonian_thought import ContactHamiltonianThought, ThoughtOutput
from orthogonal_plasticity import OrthogonalFastWeights, PlasticityReport
from wave_field import DampedSpectralWaveField


@dataclass(frozen=True)
class SECEOmegaOutput:
    byte_patches: BytePatchOutput
    wave_features: Tensor
    pooled_state: Tensor
    memory_retrieval: Tensor
    thought: ThoughtOutput


class SECEOmegaCore(nn.Module):
    """Single-stream, zero-softmax cognitive core reference.

    This is not yet a full text-generative assistant: no decoder, language
    pretraining, or multimodal grounding is included.
    """
    def __init__(self, d_model: int = 64, *, patch_window: int = 16,
                 wave_kernel: int = 64, max_memory_batch: int = 64,
                 group_size: int = 64):
        super().__init__()
        if d_model * d_model % group_size:
            raise ValueError("d_model squared must be divisible by group_size")
        self.d_model = d_model
        self.byte_patcher = EntropyBytePatcher(d_model, window=patch_window)
        self.wave_field = DampedSpectralWaveField(
            d_model, kernel_size=wave_kernel, group_size=group_size
        )
        self.fast_memory = OrthogonalFastWeights(
            d_model, d_model, max_batch=max_memory_batch
        )
        self.thought_engine = ContactHamiltonianThought(d_model)

    def forward(self, byte_ids: Tensor, *, max_think_steps: int = 8,
                energy_threshold: float = 1e-3) -> SECEOmegaOutput:
        patched = self.byte_patcher(byte_ids)
        wave = self.wave_field(patched.features)
        pooled = wave.mean(dim=1)
        retrieval = self.fast_memory(pooled)
        thought = self.thought_engine(
            pooled + retrieval,
            max_steps=max_think_steps,
            energy_threshold=energy_threshold,
        )
        return SECEOmegaOutput(patched, wave, pooled, retrieval, thought)

    @torch.no_grad()
    def learn_associations(self, keys: Tensor, values: Tensor) -> PlasticityReport:
        """One-shot/batched inference-time update; no backpropagation call."""
        return self.fast_memory.update(keys, values)

    @torch.no_grad()
    def set_protected_core(self, basis: Tensor) -> None:
        self.fast_memory.set_protected_basis(basis)

    @torch.no_grad()
    def reset_episode_memory(self) -> None:
        self.fast_memory.reset()
