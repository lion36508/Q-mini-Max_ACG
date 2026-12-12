"""Hybrid Super-Brain 10M research prototype.

An untrained engineering test-bed: causal GQA/SDPA, bounded latent refinement,
and explicit state. Exact memory and arithmetic are separate modules.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Optional, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F

if __package__:
    from .anw import ANWConfig, ANWCore, ANWSessionState, BoundedEpisodicIndex
    from .cognitive_stack import CognitiveConfig, CognitiveDiagnostics, CognitiveSessionState, FunctionalCognition
else:
    from anw import ANWConfig, ANWCore, ANWSessionState, BoundedEpisodicIndex
    from cognitive_stack import CognitiveConfig, CognitiveDiagnostics, CognitiveSessionState, FunctionalCognition


@dataclass(frozen=True)
class HybridConfig:
    vocab_size: int = 6144
    d_model: int = 384
    n_layers: int = 6
    n_heads: int = 6
    n_kv_heads: int = 2
    ffn_dim: int = 768
    max_seq_len: int = 1024
    dropout: float = 0.0
    refinement_dim: int = 128
    max_reasoning_steps: int = 4
    five_symbol: bool = False
    rope_theta: float = 10000.0
    enable_anw: bool = False
    anw_local_window: int = 128
    anw_workspace_slots: int = 4
    anw_specialists: int = 8
    anw_specialist_top_k: int = 2
    anw_max_reasoning_ticks: int = 4
    anw_prediction_loss_weight: float = 0.1
    anw_confidence_loss_weight: float = 0.1
    adaptive_depth: bool = False
    refinement_ponder_loss_weight: float = 0.01
    adaptive_halt_threshold: float = 0.95
    enable_cognitive_stack: bool = False
    cognitive_max_events: int = 32
    cognitive_max_actors: int = 4
    cognitive_fast_rank: int = 4
    cognitive_branches: int = 4
    cognitive_loss_weight: float = 0.05
    cognitive_social_loss_weight: float = 0.05

    def validate(self) -> None:
        if self.vocab_size <= 8 or self.d_model <= 0 or self.n_layers <= 0 or self.ffn_dim <= 0:
            raise ValueError("vocabulary and model dimensions must be positive")
        if self.n_heads <= 0 or self.n_kv_heads <= 0 or self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.d_model % self.n_heads or (self.d_model // self.n_heads) % 2:
            raise ValueError("d_model/head_dim must be valid; head_dim must be even for RoPE")
        if self.max_seq_len <= 0 or not 0.0 <= self.dropout < 1.0:
            raise ValueError("invalid sequence length or dropout")
        if not 1 <= self.max_reasoning_steps <= 4:
            raise ValueError("max_reasoning_steps must be in [1, 4]")
        if self.anw_local_window <= 0 or self.anw_workspace_slots <= 0:
            raise ValueError("ANW local window and workspace slots must be positive")
        if self.anw_specialists <= 0 or not 1 <= self.anw_specialist_top_k <= self.anw_specialists:
            raise ValueError("invalid ANW specialist configuration")
        if not 1 <= self.anw_max_reasoning_ticks <= 4:
            raise ValueError("anw_max_reasoning_ticks must be in [1, 4]")
        if not math.isfinite(self.anw_prediction_loss_weight) or self.anw_prediction_loss_weight < 0:
            raise ValueError("anw_prediction_loss_weight must be finite and non-negative")
        if not math.isfinite(self.anw_confidence_loss_weight) or self.anw_confidence_loss_weight < 0:
            raise ValueError("anw_confidence_loss_weight must be finite and non-negative")
        if not isinstance(self.adaptive_depth, bool):
            raise ValueError("adaptive_depth must be a boolean")
        if (
            not math.isfinite(self.refinement_ponder_loss_weight)
            or self.refinement_ponder_loss_weight < 0
        ):
            raise ValueError("refinement_ponder_loss_weight must be finite and non-negative")
        if not math.isfinite(self.adaptive_halt_threshold) or not 0.0 < self.adaptive_halt_threshold < 1.0:
            raise ValueError("adaptive_halt_threshold must be within (0, 1)")
        if not isinstance(self.enable_cognitive_stack, bool):
            raise ValueError("enable_cognitive_stack must be a boolean")
        for name in ("cognitive_max_events", "cognitive_max_actors", "cognitive_fast_rank"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not isinstance(self.cognitive_branches, int) or isinstance(self.cognitive_branches, bool) or not 2 <= self.cognitive_branches <= 4:
            raise ValueError("cognitive_branches must be in [2, 4]")
        if not math.isfinite(self.cognitive_loss_weight) or self.cognitive_loss_weight < 0:
            raise ValueError("cognitive_loss_weight must be finite and non-negative")
        if not math.isfinite(self.cognitive_social_loss_weight) or self.cognitive_social_loss_weight < 0:
            raise ValueError("cognitive_social_loss_weight must be finite and non-negative")


def five_symbol_ste(weight: Tensor, eps: float = 1e-8) -> Tensor:
    """Per-output-row {-1.5,-0.5,0,0.5,1.5} fake quantization + STE.

    This is an experimental fake-quantization reference, not a packed kernel.
    """
    if weight.ndim != 2:
        raise ValueError("five_symbol_ste expects a 2D Linear weight")
    codebook = weight.new_tensor([-1.5, -0.5, 0.0, 0.5, 1.5])
    scale = weight.detach().abs().mean(dim=1, keepdim=True).clamp_min(eps)
    nearest = (weight.div(scale).unsqueeze(-1) - codebook).abs().argmin(dim=-1)
    quantized = codebook[nearest] * scale
    return weight + (quantized - weight).detach()


def _linear(x: Tensor, layer: nn.Linear, quantized: bool) -> Tensor:
    return F.linear(x, five_symbol_ste(layer.weight), layer.bias) if quantized else layer(x)


def _apply_rope(x: Tensor, start_position: int, theta: float) -> Tensor:
    _, _, seq_len, head_dim = x.shape
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32) / head_dim)
    )
    positions = torch.arange(start_position, start_position + seq_len, device=x.device, dtype=torch.float32)
    angles = torch.outer(positions, inv_freq)
    cos = angles.cos().to(x.dtype)[None, None, :, :]
    sin = angles.sin().to(x.dtype)[None, None, :, :]
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: HybridConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.d_model // config.n_heads
        self.dropout = config.dropout
        self.rope_theta = config.rope_theta
        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)

    def forward(
        self,
        x: Tensor,
        past_key_value: Optional[tuple[Tensor, Tensor]] = None,
        use_cache: bool = False,
        five_symbol: bool = False,
    ) -> tuple[Tensor, Optional[tuple[Tensor, Tensor]]]:
        batch, seq_len, _ = x.shape
        q = _linear(x, self.q_proj, five_symbol).view(
            batch, seq_len, self.n_heads, self.head_dim
        ).transpose(1, 2)
        k = _linear(x, self.k_proj, five_symbol).view(
            batch, seq_len, self.n_kv_heads, self.head_dim
        ).transpose(1, 2)
        v = _linear(x, self.v_proj, five_symbol).view(
            batch, seq_len, self.n_kv_heads, self.head_dim
        ).transpose(1, 2)

        past_len = 0 if past_key_value is None else past_key_value[0].shape[-2]
        q = _apply_rope(q, past_len, self.rope_theta)
        k = _apply_rope(k, past_len, self.rope_theta)
        if past_key_value is not None:
            old_k, old_v = past_key_value
            k, v = torch.cat((old_k, k), dim=-2), torch.cat((old_v, v), dim=-2)
        present = (k, v) if use_cache else None

        attn_mask = None
        is_causal = past_len == 0
        if past_len > 0 and seq_len > 1:
            q_positions = past_len + torch.arange(seq_len, device=x.device)
            k_positions = torch.arange(k.shape[-2], device=x.device)
            # SDPA boolean True means that a query-key pair is allowed.
            attn_mask = k_positions.unsqueeze(0) <= q_positions.unsqueeze(1)
            is_causal = False
        elif past_len > 0:
            is_causal = False  # one decode token can see all cached positions

        dropout_p = self.dropout if self.training else 0.0
        if self.n_heads != self.n_kv_heads and x.is_cuda:
            try:
                out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_mask, dropout_p=dropout_p,
                    is_causal=is_causal, enable_gqa=True,
                )
            except (RuntimeError, TypeError):
                repeat = self.n_heads // self.n_kv_heads
                out = F.scaled_dot_product_attention(
                    q, k.repeat_interleave(repeat, dim=1),
                    v.repeat_interleave(repeat, dim=1), attn_mask=attn_mask,
                    dropout_p=dropout_p, is_causal=is_causal,
                )
        else:
            repeat = self.n_heads // self.n_kv_heads
            if repeat != 1:
                k, v = k.repeat_interleave(repeat, dim=1), v.repeat_interleave(repeat, dim=1)
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_mask, dropout_p=dropout_p, is_causal=is_causal
            )
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, -1)
        return _linear(out, self.o_proj, five_symbol), present


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, hidden_dim, bias=False)
        self.up = nn.Linear(d_model, hidden_dim, bias=False)
        self.down = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: Tensor, five_symbol: bool = False) -> Tensor:
        return _linear(
            F.silu(_linear(x, self.gate, five_symbol)) * _linear(x, self.up, five_symbol),
            self.down, five_symbol,
        )


class HybridBlock(nn.Module):
    def __init__(self, config: HybridConfig) -> None:
        super().__init__()
        self.attn_norm = nn.LayerNorm(config.d_model)
        self.attn = GroupedQueryAttention(config)
        self.ffn_norm = nn.LayerNorm(config.d_model)
        self.ffn = SwiGLU(config.d_model, config.ffn_dim)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor, past_key_value=None, use_cache=False, five_symbol=False):
        attn_out, present = self.attn(self.attn_norm(x), past_key_value, use_cache, five_symbol)
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.ffn(self.ffn_norm(x), five_symbol))
        return x, present


class AdaptiveRefinement(nn.Module):
    """Shared-weight latent refinement with optional ACT-style adaptive halting."""

    def __init__(self, config: HybridConfig) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(config.d_model)
        self.down = nn.Linear(config.d_model, config.refinement_dim)
        self.up = nn.Linear(config.refinement_dim, config.d_model)
        self.gate = nn.Linear(config.d_model, 1)
        self.depth_controller = nn.Linear(config.d_model, config.max_reasoning_steps)

    def _refine_once(self, x: Tensor) -> Tensor:
        normalized = self.norm(x)
        proposal = self.up(F.silu(self.down(normalized)))
        return x + torch.sigmoid(self.gate(normalized)) * proposal

    def forward(
        self,
        x: Tensor,
        steps: int,
        *,
        adaptive: bool = False,
        halt_threshold: float = 0.95,
    ) -> tuple[Tensor, Tensor, Optional[Tensor], Tensor, int]:
        """Return hidden state, halt logits, ponder loss, expected depth and executed depth.

        Fixed mode preserves the previous deterministic loop. Adaptive training
        uses differentiable ACT-style halting weights; evaluation uses thresholded
        halting with a hard maximum.
        """
        if not isinstance(steps, int) or isinstance(steps, bool) or not 1 <= steps <= 4:
            raise ValueError("reasoning_steps must be an integer between 1 and 4")
        if not math.isfinite(halt_threshold) or not 0.0 < halt_threshold < 1.0:
            raise ValueError("halt_threshold must be within (0, 1)")
        batch = x.shape[0]

        if not adaptive:
            depth_logits = self.depth_controller(x.mean(dim=1))
            for _ in range(steps):
                x = self._refine_once(x)
            expected = torch.full(
                (batch, x.shape[1]), float(steps), device=x.device, dtype=torch.float32
            )
            return x, depth_logits, None, expected, steps

        if self.training:
            remaining = torch.ones(batch, 1, 1, device=x.device, dtype=x.dtype)
            accumulated = torch.zeros_like(x)
            expected = torch.zeros(batch, x.shape[1], device=x.device, dtype=torch.float32)
            logits_per_step: list[Tensor] = []
            for step in range(steps):
                x = self._refine_once(x)
                # Halt decisions are token-local: future tokens cannot change
                # an earlier token's computation-depth decision.
                halt_logit = self.depth_controller(x)[:, :, step]
                logits_per_step.append(halt_logit)
                probability = torch.sigmoid(halt_logit).to(x.dtype).unsqueeze(-1)
                if step == steps - 1:
                    weight = remaining
                    remaining = torch.zeros_like(remaining)
                else:
                    weight = remaining * probability
                    remaining = remaining * (1.0 - probability)
                accumulated = accumulated + weight * x
                expected = expected + weight.squeeze(-1).float() * float(step + 1)
            return accumulated, torch.stack(logits_per_step, dim=2), expected.mean(), expected, steps

        active = torch.ones(batch, x.shape[1], device=x.device, dtype=torch.bool)
        expected = torch.zeros(batch, x.shape[1], device=x.device, dtype=torch.float32)
        logits_per_step = []
        executed = 0
        for step in range(steps):
            candidate = self._refine_once(x)
            halt_logit = self.depth_controller(candidate)[:, :, step]
            logits_per_step.append(halt_logit)
            halt_now = torch.sigmoid(halt_logit) >= halt_threshold
            if step == steps - 1:
                halt_now = torch.ones_like(halt_now)
            x = torch.where(active.unsqueeze(-1), candidate, x)
            expected = expected + active.to(torch.float32)
            active = active & ~halt_now
            executed = step + 1
            if not bool(active.any()):
                break
        return x, torch.stack(logits_per_step, dim=2), expected.mean(), expected, executed


def _hybrid_config_fingerprint(config: HybridConfig) -> str:
    payload = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class HybridInferenceState:
    """Versioned, caller-owned GQA + ANW continuation state for one session."""

    past_key_values: Optional[tuple[tuple[Tensor, Tensor], ...]]
    anw_state: Optional[ANWSessionState]
    consumed_tokens: int
    config_sha256: str
    cognitive_state: Optional[CognitiveSessionState] = None

    SCHEMA_VERSION = 2

    def clone(self) -> "HybridInferenceState":
        return HybridInferenceState(
            None if self.past_key_values is None else tuple(
                (key.detach().clone(), value.detach().clone())
                for key, value in self.past_key_values
            ),
            None if self.anw_state is None else self.anw_state.clone(),
            int(self.consumed_tokens),
            self.config_sha256,
            None if self.cognitive_state is None else self.cognitive_state.clone(),
        )

    def validate(self, config: HybridConfig) -> None:
        config.validate()
        if self.config_sha256 != _hybrid_config_fingerprint(config):
            raise ValueError("inference state model configuration fingerprint mismatch")
        if (
            not isinstance(self.consumed_tokens, int)
            or isinstance(self.consumed_tokens, bool)
            or not 0 <= self.consumed_tokens <= config.max_seq_len
        ):
            raise ValueError("inference state consumed_tokens is invalid")
        cache = self.past_key_values
        batch_size: Optional[int] = None
        if cache is not None:
            if len(cache) != config.n_layers:
                raise ValueError("GQA cache layer count does not match model configuration")
            head_dim = config.d_model // config.n_heads
            for layer_index, pair in enumerate(cache):
                if not isinstance(pair, (tuple, list)) or len(pair) != 2:
                    raise ValueError(f"GQA cache layer {layer_index} is malformed")
                key, value = pair
                if not isinstance(key, Tensor) or not isinstance(value, Tensor):
                    raise ValueError(f"GQA cache layer {layer_index} must contain tensors")
                if (
                    key.ndim != 4 or value.shape != key.shape
                    or key.shape[1] != config.n_kv_heads
                    or key.shape[2] != self.consumed_tokens
                    or key.shape[3] != head_dim
                ):
                    raise ValueError(f"GQA cache layer {layer_index} shape is incompatible")
                if key.shape[0] <= 0 or key.device != value.device or key.dtype != value.dtype:
                    raise ValueError(f"GQA cache layer {layer_index} batch/device/dtype is invalid")
                if batch_size is None:
                    batch_size = key.shape[0]
                elif batch_size != key.shape[0]:
                    raise ValueError("GQA cache batch size differs between layers")
                if not torch.isfinite(key).all() or not torch.isfinite(value).all():
                    raise ValueError("GQA cache contains non-finite values")
        elif self.consumed_tokens:
            raise ValueError("inference state has consumed tokens but no GQA cache")

        cognitive = self.cognitive_state
        if config.enable_cognitive_stack:
            if cognitive is None:
                if self.consumed_tokens:
                    raise ValueError("cognitive-enabled inference state is missing its cognitive state")
            else:
                cognitive.validate(
                    CognitiveConfig(
                        d_model=config.d_model,
                        max_events=config.cognitive_max_events,
                        max_actors=config.cognitive_max_actors,
                        fast_rank=config.cognitive_fast_rank,
                        counterfactual_branches=config.cognitive_branches,
                    ),
                    batch_size=batch_size,
                )
                if batch_size is not None and cognitive.homeostasis.shape[0] != batch_size:
                    raise ValueError("GQA and cognitive cache batch sizes do not match")
        elif cognitive is not None:
            raise ValueError("cognitive state provided for a model with cognitive stack disabled")

        state = self.anw_state
        if not config.enable_anw:
            if state is not None:
                raise ValueError("ANW state provided for a model with ANW disabled")
            return
        if state is None:
            if self.consumed_tokens:
                raise ValueError("ANW-enabled inference state is missing its workspace state")
            return
        if state.workspace.ndim != 3 or state.workspace.shape[1:] != (
            config.anw_workspace_slots, config.d_model
        ):
            raise ValueError("ANW workspace shape is incompatible with model configuration")
        if state.self_state.shape != (state.workspace.shape[0], config.d_model):
            raise ValueError("ANW self-state shape is incompatible with workspace")
        if batch_size is not None and state.workspace.shape[0] != batch_size:
            raise ValueError("GQA and ANW cache batch sizes do not match")
        if (
            not isinstance(state.tick_count, int) or isinstance(state.tick_count, bool)
            or state.tick_count < self.consumed_tokens
        ):
            raise ValueError("ANW tick_count is invalid or behind consumed token count")
        if not torch.isfinite(state.workspace).all() or not torch.isfinite(state.self_state).all():
            raise ValueError("ANW state contains non-finite values")
        key_cache, value_cache = state.attention_key_cache, state.attention_value_cache
        if (key_cache is None) != (value_cache is None):
            raise ValueError("ANW attention key/value cache must be present together")
        if key_cache is not None:
            expected = (
                state.workspace.shape[0], config.n_heads,
                min(max(0, self.consumed_tokens), max(0, config.anw_local_window - 1)),
                config.d_model // config.n_heads,
            )
            if (
                key_cache.shape != expected or value_cache.shape != expected
                or not torch.isfinite(key_cache).all()
                or not torch.isfinite(value_cache).all()
            ):
                raise ValueError("ANW rolling attention cache is incompatible or non-finite")

    def save(self, path: str | Path, *, config: HybridConfig) -> None:
        self.validate(config)
        destination = Path(path).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        anw_payload = None
        if self.anw_state is not None:
            anw_payload = {
                "workspace": self.anw_state.workspace.detach().cpu(),
                "self_state": self.anw_state.self_state.detach().cpu(),
                "tick_count": self.anw_state.tick_count,
                "attention_key_cache": (
                    None if self.anw_state.attention_key_cache is None
                    else self.anw_state.attention_key_cache.detach().cpu()
                ),
                "attention_value_cache": (
                    None if self.anw_state.attention_value_cache is None
                    else self.anw_state.attention_value_cache.detach().cpu()
                ),
            }
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "config_sha256": self.config_sha256,
            "consumed_tokens": self.consumed_tokens,
            "past_key_values": None if self.past_key_values is None else [
                (key.detach().cpu(), value.detach().cpu())
                for key, value in self.past_key_values
            ],
            "anw_state": anw_payload,
            "cognitive_state": (
                None if self.cognitive_state is None
                else self.cognitive_state.tensor_payload()
            ),
        }
        try:
            torch.save(payload, temporary)
            with temporary.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary, destination)
            try:
                directory_fd = os.open(destination.parent, os.O_DIRECTORY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except (AttributeError, OSError):
                pass
        finally:
            if temporary.exists():
                temporary.unlink()

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        config: HybridConfig,
        map_location: str | torch.device = "cpu",
    ) -> "HybridInferenceState":
        config.validate()
        payload = torch.load(path, map_location=map_location, weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError("unsupported or malformed hybrid inference-state bundle")
        schema_version = payload.get("schema_version")
        if schema_version not in (1, cls.SCHEMA_VERSION):
            raise ValueError("unsupported or malformed hybrid inference-state bundle")
        expected_fingerprint = _hybrid_config_fingerprint(config)
        saved_fingerprint = payload.get("config_sha256")
        if saved_fingerprint != expected_fingerprint:
            # Schema-1 bundles predate cognitive settings in HybridConfig. Allow
            # migration only when all new capabilities remain disabled.
            legacy_config = asdict(config)
            for key in (
                "enable_cognitive_stack", "cognitive_max_events",
                "cognitive_max_actors", "cognitive_fast_rank",
                "cognitive_branches", "cognitive_loss_weight",
                "cognitive_social_loss_weight",
            ):
                legacy_config.pop(key, None)
            legacy_payload = json.dumps(
                legacy_config, sort_keys=True, separators=(",", ":"), allow_nan=False
            )
            legacy_fingerprint = hashlib.sha256(legacy_payload.encode("utf-8")).hexdigest()
            if (
                schema_version != 1 or config.enable_cognitive_stack
                or saved_fingerprint != legacy_fingerprint
            ):
                raise ValueError("inference state model configuration fingerprint mismatch")
        raw_cache = payload.get("past_key_values")
        if raw_cache is not None and not isinstance(raw_cache, (tuple, list)):
            raise ValueError("GQA inference cache must be a sequence of key/value pairs")
        cache = None if raw_cache is None else tuple(
            (pair[0], pair[1]) for pair in raw_cache
            if isinstance(pair, (tuple, list)) and len(pair) == 2
        )
        if raw_cache is not None and len(cache) != len(raw_cache):
            raise ValueError("GQA cache bundle contains a malformed layer")
        raw_anw = payload.get("anw_state")
        anw_state = None
        if raw_anw is not None:
            if not isinstance(raw_anw, dict):
                raise ValueError("ANW inference-state bundle is malformed")
            workspace = raw_anw.get("workspace")
            self_state = raw_anw.get("self_state")
            ticks = raw_anw.get("tick_count")
            if not isinstance(workspace, Tensor) or not isinstance(self_state, Tensor):
                raise ValueError("ANW inference state is missing tensors")
            if not isinstance(ticks, int) or isinstance(ticks, bool) or ticks < 0:
                raise ValueError("ANW inference tick_count is invalid")
            anw_state = ANWSessionState(
                workspace=workspace,
                self_state=self_state,
                tick_count=ticks,
                attention_key_cache=raw_anw.get("attention_key_cache"),
                attention_value_cache=raw_anw.get("attention_value_cache"),
            )
        raw_cognitive = payload.get("cognitive_state")
        cognitive_state = (
            None if raw_cognitive is None
            else CognitiveSessionState.from_payload(raw_cognitive)
        )
        consumed = payload.get("consumed_tokens")
        if not isinstance(consumed, int) or isinstance(consumed, bool):
            raise ValueError("inference-state consumed_tokens is invalid")
        state = cls(
            past_key_values=cache,
            anw_state=anw_state,
            consumed_tokens=consumed,
            config_sha256=expected_fingerprint,
            cognitive_state=cognitive_state,
        )
        state.validate(config)
        return state


@dataclass
class HybridOutput:
    logits: Tensor
    loss: Optional[Tensor]
    past_key_values: Optional[tuple[tuple[Tensor, Tensor], ...]]
    depth_logits: Tensor
    anw_state: Optional[ANWSessionState] = None
    anw_diagnostics: Optional[tuple[Any, ...]] = None
    retrieved_records: Optional[tuple[Any, ...]] = None
    language_loss: Optional[Tensor] = None
    prediction_loss: Optional[Tensor] = None
    prediction_residuals: Optional[Tensor] = None
    confidence_logits: Optional[Tensor] = None
    confidence_loss: Optional[Tensor] = None
    ponder_loss: Optional[Tensor] = None
    expected_refinement_steps: Optional[Tensor] = None
    refinement_steps_executed: Optional[int] = None
    cognitive_state: Optional[CognitiveSessionState] = None
    cognitive_diagnostics: Optional[CognitiveDiagnostics] = None
    cognitive_loss: Optional[Tensor] = None
    social_prediction_loss: Optional[Tensor] = None
    inference_state: Optional[HybridInferenceState] = None


class HybridSuperBrain10M(nn.Module):
    """One hybrid model: causal GQA, exact tools via sibling modules, bounded depth."""
    def __init__(self, config: Optional[HybridConfig] = None) -> None:
        super().__init__()
        self.config = config or HybridConfig()
        self.config.validate()
        c = self.config
        self.token_embedding = nn.Embedding(c.vocab_size, c.d_model)
        self.layers = nn.ModuleList([HybridBlock(c) for _ in range(c.n_layers)])
        self.final_norm = nn.LayerNorm(c.d_model)
        self.refinement = AdaptiveRefinement(c)
        self.output_bias = nn.Parameter(torch.zeros(c.vocab_size))
        self.anw: Optional[ANWCore] = None
        self.anw_fusion: Optional[nn.Module] = None
        self.anw_gate: Optional[nn.Module] = None
        self.cognitive: Optional[FunctionalCognition] = None
        if c.enable_cognitive_stack:
            self.cognitive = FunctionalCognition(CognitiveConfig(
                d_model=c.d_model,
                max_events=c.cognitive_max_events,
                max_actors=c.cognitive_max_actors,
                fast_rank=c.cognitive_fast_rank,
                counterfactual_branches=c.cognitive_branches,
            ))
        if c.enable_anw:
            self.anw = ANWCore(ANWConfig(
                d_model=c.d_model,
                n_heads=c.n_heads,
                local_window=c.anw_local_window,
                workspace_slots=c.anw_workspace_slots,
                specialists=c.anw_specialists,
                specialist_top_k=c.anw_specialist_top_k,
                max_latent_ticks=c.anw_max_reasoning_ticks,
            ))
            self.anw_fusion = nn.Sequential(
                nn.Linear(2 * c.d_model, c.d_model),
                nn.Tanh(),
            )
            self.anw_gate = nn.Linear(c.d_model, 1)

    def parameter_count(self, trainable_only: bool = True) -> int:
        return sum(
            p.numel() for p in self.parameters()
            if (p.requires_grad or not trainable_only)
        )

    def forward(
        self,
        input_ids: Tensor,
        labels: Optional[Tensor] = None,
        past_key_values: Optional[Sequence[tuple[Tensor, Tensor]]] = None,
        use_cache: bool = False,
        reasoning_steps: int = 1,
        five_symbol: Optional[bool] = None,
        anw_state: Optional[ANWSessionState] = None,
        episodic_index: Optional[BoundedEpisodicIndex] = None,
        inference_state: Optional[HybridInferenceState] = None,
        confidence_targets: Optional[Tensor] = None,
        cognitive_state: Optional[CognitiveSessionState] = None,
        coherence_conflict: Optional[Tensor] = None,
        social_observations: Optional[Tensor] = None,
        social_actor_mask: Optional[Tensor] = None,
        predicted_outcome: Optional[Tensor] = None,
        observed_outcome: Optional[Tensor] = None,
        cognitive_rest_ticks: int = 0,
    ) -> HybridOutput:
        if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must be an integer tensor with shape [batch, time]")
        if input_ids.numel() == 0:
            raise ValueError("input_ids cannot be empty")
        if (
            not isinstance(cognitive_rest_ticks, int)
            or isinstance(cognitive_rest_ticks, bool)
            or not 0 <= cognitive_rest_ticks <= 1_000_000
        ):
            raise ValueError("cognitive_rest_ticks must be an integer in [0, 1000000]")
        c = self.config
        if inference_state is not None:
            if not use_cache:
                raise ValueError("inference_state requires use_cache=True")
            if past_key_values is not None or anw_state is not None or cognitive_state is not None:
                raise ValueError("pass inference_state or separate cache/state arguments, not both")
            inference_state.validate(c)
            past_key_values = inference_state.past_key_values
            anw_state = inference_state.anw_state
            cognitive_state = inference_state.cognitive_state
        old_cache = tuple(past_key_values or ())
        if old_cache and len(old_cache) != len(self.layers):
            raise ValueError("past_key_values length must match number of layers")
        if self.anw is not None and old_cache and anw_state is None:
            raise ValueError(
                "ANW-enabled continuation requires the matching resumable anw_state"
            )
        past_len = old_cache[0][0].shape[-2] if old_cache else 0
        if inference_state is not None and inference_state.consumed_tokens != past_len:
            raise ValueError("inference-state token counter does not match GQA cache length")
        if past_len + input_ids.shape[1] > c.max_seq_len:
            raise ValueError("sequence plus cache exceeds max_seq_len")
        # Embedding performs device-side token-range validation without a host sync.
        use_q5 = c.five_symbol if five_symbol is None else bool(five_symbol)
        x = self.token_embedding(input_ids)
        new_cache = []
        for i, layer in enumerate(self.layers):
            old = old_cache[i] if old_cache else None
            x, present = layer(x, old, use_cache, use_q5)
            if use_cache and present is not None:
                new_cache.append(present)
        x, depth_logits, ponder_loss, expected_refinement_steps, refinement_steps_executed = self.refinement(
            x,
            reasoning_steps,
            adaptive=c.adaptive_depth,
            halt_threshold=c.adaptive_halt_threshold,
        )
        next_anw_state = None
        anw_diagnostics = None
        retrieved_records = None
        prediction_loss = None
        prediction_residuals = None
        confidence_logits = None
        confidence_loss = None
        if self.anw is not None:
            if reasoning_steps > c.anw_max_reasoning_ticks:
                raise ValueError("reasoning_steps exceeds configured ANW latent tick budget")
            if anw_state is None:
                anw_state = self.anw.initial_state(
                    input_ids.shape[0], device=x.device, dtype=x.dtype
                )
            x, next_anw_state, anw_diagnostics, retrieved_records = self.anw.encode_sequence(
                x, anw_state, episodic_index=episodic_index,
                # ANW still receives the explicit shared tick budget. The
                # ACT halt policy controls only the per-token refinement path;
                # using a sequence-global executed maximum here would couple
                # earlier ANW tokens to later-token difficulty.
                latent_ticks=reasoning_steps,
            )
            prediction_residuals = torch.stack(
                [item.prediction_residual for item in anw_diagnostics], dim=1
            )
            confidence_logits = torch.stack(
                [item.confidence_logit for item in anw_diagnostics], dim=1
            )
            # Use each token's post-update workspace/self-state. This preserves
            # causality: no final-sequence workspace is broadcast backwards.
            workspace_trace = torch.stack(
                [item.workspace_summary for item in anw_diagnostics], dim=1
            )
            self_trace = torch.stack(
                [item.self_state for item in anw_diagnostics], dim=1
            )
            fusion = self.anw_fusion(torch.cat((workspace_trace, self_trace), dim=-1))
            gate = torch.sigmoid(self.anw_gate(x))
            x = x + gate * fusion
        elif anw_state is not None or episodic_index is not None or confidence_targets is not None:
            raise ValueError(
                "anw_state/episodic_index/confidence_targets require HybridConfig.enable_anw=True"
            )

        next_cognitive_state = None
        cognitive_diagnostics = None
        cognitive_loss = None
        social_prediction_loss = None
        if self.cognitive is not None:
            cognitive_config = self.cognitive.config
            if cognitive_state is None:
                cognitive_state = self.cognitive.initial_state(
                    input_ids.shape[0], device=x.device, dtype=x.dtype
                )
            valid_cognitive_targets = None
            if labels is not None:
                if labels.shape != input_ids.shape:
                    raise ValueError("labels must have the same shape as input_ids")
                valid_cognitive_targets = labels[:, 1:] != -100
            x, next_cognitive_state, cognitive_diagnostics = self.cognitive(
                x,
                cognitive_state,
                prediction_residuals=prediction_residuals,
                coherence_conflict=coherence_conflict,
                social_observations=social_observations,
                social_actor_mask=social_actor_mask,
                predicted_outcome=predicted_outcome,
                observed_outcome=observed_outcome,
                valid_next_token_mask=valid_cognitive_targets,
                reasoning_ticks=reasoning_steps,
                rest_ticks=cognitive_rest_ticks,
            )
            social_prediction_loss = cognitive_diagnostics.social_prediction_loss
            loss_terms = []
            if cognitive_diagnostics.counterfactual_loss is not None:
                loss_terms.append(cognitive_diagnostics.counterfactual_loss)
            if social_prediction_loss is not None:
                loss_terms.append(c.cognitive_social_loss_weight * social_prediction_loss)
            if loss_terms:
                cognitive_loss = sum(loss_terms[1:], loss_terms[0])
        elif any(value is not None for value in (
            cognitive_state, coherence_conflict, social_observations,
            social_actor_mask, predicted_outcome, observed_outcome,
        )) or cognitive_rest_ticks != 0:
            raise ValueError(
                "cognitive inputs require HybridConfig.enable_cognitive_stack=True"
            )

        logits = F.linear(self.final_norm(x), self.token_embedding.weight, self.output_bias)
        language_loss = None
        loss = None
        if confidence_targets is not None and labels is None:
            raise ValueError("confidence_targets require labels for token alignment")
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("labels must have the same shape as input_ids")
            if input_ids.shape[1] < 2:
                raise ValueError("at least two tokens are required for next-token loss")
            valid_targets = labels[:, 1:] != -100
            if not valid_targets.any():
                raise ValueError("labels must contain at least one non-ignored next-token target")
            language_loss = F.cross_entropy(
                logits[:, :-1, :].contiguous().view(-1, c.vocab_size),
                labels[:, 1:].contiguous().view(-1),
            )
            loss = language_loss
            if cognitive_loss is not None:
                loss = loss + c.cognitive_loss_weight * cognitive_loss
            if ponder_loss is not None:
                if expected_refinement_steps is None:
                    raise RuntimeError("adaptive ponder loss is missing its expected-depth trace")
                ponder_targets = expected_refinement_steps[:, :-1]
                if ponder_targets.shape != valid_targets.shape:
                    raise ValueError("ACT expected-depth trace does not align with next-token targets")
                ponder_loss = (
                    ponder_targets * valid_targets.to(ponder_targets.dtype)
                ).sum() / valid_targets.sum().to(ponder_targets.dtype)
                loss = loss + c.refinement_ponder_loss_weight * ponder_loss
            if prediction_residuals is not None:
                # A residual at position t is only a supervised target when
                # token t predicts a non-ignored label at t+1.
                residual_targets = prediction_residuals[:, :-1]
                if residual_targets.shape != valid_targets.shape:
                    raise ValueError("ANW residual trace does not align with next-token targets")
                prediction_loss = (
                    residual_targets * valid_targets.to(residual_targets.dtype)
                ).sum() / valid_targets.sum().to(residual_targets.dtype)
                loss = loss + c.anw_prediction_loss_weight * prediction_loss
            if confidence_logits is not None:
                target_shape = labels[:, 1:].shape
                if confidence_targets is None:
                    targets = (
                        logits[:, :-1, :].detach().argmax(dim=-1) == labels[:, 1:]
                    ).to(dtype=confidence_logits.dtype)
                else:
                    if confidence_targets.shape != target_shape:
                        raise ValueError(
                            "confidence_targets must have shape [batch, sequence_length - 1]"
                        )
                    targets = confidence_targets.to(
                        device=confidence_logits.device, dtype=confidence_logits.dtype
                    )
                    if not torch.isfinite(targets).all():
                        raise ValueError("confidence_targets must be finite")
                    if ((targets < 0) | (targets > 1)).any():
                        raise ValueError("confidence_targets must be in [0, 1]")
                confidence_element_loss = F.binary_cross_entropy_with_logits(
                    confidence_logits[:, :-1], targets, reduction="none"
                )
                confidence_loss = (
                    confidence_element_loss * valid_targets.to(confidence_element_loss.dtype)
                ).sum() / valid_targets.sum().to(confidence_element_loss.dtype)
                loss = loss + c.anw_confidence_loss_weight * confidence_loss
        next_inference_state = None
        if use_cache:
            next_inference_state = HybridInferenceState(
                past_key_values=tuple(new_cache),
                anw_state=next_anw_state,
                consumed_tokens=past_len + input_ids.shape[1],
                cognitive_state=next_cognitive_state,
                config_sha256=_hybrid_config_fingerprint(c),
            )
            next_inference_state.validate(c)
        return HybridOutput(
            logits=logits, loss=loss,
            past_key_values=tuple(new_cache) if use_cache else None,
            depth_logits=depth_logits,
            anw_state=next_anw_state,
            anw_diagnostics=anw_diagnostics,
            retrieved_records=retrieved_records,
            language_loss=language_loss,
            prediction_loss=prediction_loss,
            prediction_residuals=prediction_residuals,
            confidence_logits=confidence_logits,
            confidence_loss=confidence_loss,
            ponder_loss=ponder_loss,
            expected_refinement_steps=expected_refinement_steps,
            refinement_steps_executed=refinement_steps_executed,
            cognitive_state=next_cognitive_state,
            cognitive_diagnostics=cognitive_diagnostics,
            cognitive_loss=cognitive_loss,
            social_prediction_loss=social_prediction_loss,
            inference_state=next_inference_state,
        )
