"""Autonomous Neural Workspace runtime primitives.

This is a correctness-first research prototype, not a trained cognitive system.
It provides explicit session state, O(T*W) local causal attention, exact top-k
workspace routing, bounded episodic lookup, calibration-gated stopping and a
scheduler permit for one bounded replay tick.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ANWConfig:
    d_model: int = 128
    n_heads: int = 4
    local_window: int = 128
    workspace_slots: int = 4
    specialists: int = 8
    specialist_top_k: int = 2
    max_latent_ticks: int = 4

    def validate(self) -> None:
        if self.d_model <= 0 or self.n_heads <= 0:
            raise ValueError("d_model and n_heads must be positive")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.local_window <= 0:
            raise ValueError("local_window must be positive")
        if self.workspace_slots <= 0 or self.specialists <= 0:
            raise ValueError("workspace_slots and specialists must be positive")
        if not 1 <= self.specialist_top_k <= self.specialists:
            raise ValueError("specialist_top_k must be in [1, specialists]")
        if not 1 <= self.max_latent_ticks <= 4:
            raise ValueError("max_latent_ticks must be in [1, 4]")


@dataclass
class ANWSessionState:
    """Caller-owned state. Never stored as shared mutable state on ANWCore."""

    workspace: Tensor
    self_state: Tensor
    tick_count: int = 0
    attention_key_cache: Optional[Tensor] = None
    attention_value_cache: Optional[Tensor] = None

    def clone(self) -> "ANWSessionState":
        return ANWSessionState(
            self.workspace.detach().clone(),
            self.self_state.detach().clone(),
            int(self.tick_count),
            None if self.attention_key_cache is None else self.attention_key_cache.detach().clone(),
            None if self.attention_value_cache is None else self.attention_value_cache.detach().clone(),
        )

    def save(self, path: str | Path) -> None:
        """Atomically save tensors and primitive metadata; no arbitrary objects."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        payload = {
            "schema_version": 1,
            "workspace": self.workspace.detach().cpu(),
            "self_state": self.self_state.detach().cpu(),
            "tick_count": int(self.tick_count),
            "attention_key_cache": (
                None if self.attention_key_cache is None
                else self.attention_key_cache.detach().cpu()
            ),
            "attention_value_cache": (
                None if self.attention_value_cache is None
                else self.attention_value_cache.detach().cpu()
            ),
        }
        try:
            torch.save(payload, temporary)
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        config: ANWConfig,
        map_location: str | torch.device = "cpu",
    ) -> "ANWSessionState":
        config.validate()
        payload = torch.load(path, map_location=map_location, weights_only=True)
        if not isinstance(payload, dict) or payload.get("schema_version") != 1:
            raise ValueError("unsupported or malformed ANW session state")
        workspace = payload.get("workspace")
        self_state = payload.get("self_state")
        ticks = payload.get("tick_count")
        if not isinstance(workspace, Tensor) or not isinstance(self_state, Tensor):
            raise ValueError("session state tensors are missing")
        if not isinstance(ticks, int) or ticks < 0:
            raise ValueError("tick_count must be a non-negative integer")
        if workspace.ndim != 3 or workspace.shape[1:] != (
            config.workspace_slots, config.d_model
        ):
            raise ValueError("workspace shape is incompatible with ANWConfig")
        if self_state.shape != (workspace.shape[0], config.d_model):
            raise ValueError("self_state shape is incompatible with workspace")
        if not torch.isfinite(workspace).all() or not torch.isfinite(self_state).all():
            raise ValueError("session state contains non-finite values")
        key_cache = payload.get("attention_key_cache")
        value_cache = payload.get("attention_value_cache")
        if (key_cache is None) != (value_cache is None):
            raise ValueError("attention cache key/value tensors must be present together")
        if key_cache is not None:
            expected_prefix = (workspace.shape[0], config.n_heads)
            if (
                not isinstance(key_cache, Tensor) or not isinstance(value_cache, Tensor)
                or key_cache.ndim != 4 or value_cache.ndim != 4
                or key_cache.shape != value_cache.shape
                or key_cache.shape[:2] != expected_prefix
                or key_cache.shape[-1] != config.d_model // config.n_heads
                or key_cache.shape[-2] > max(0, config.local_window - 1)
            ):
                raise ValueError("attention cache shape is incompatible with ANWConfig")
            if not torch.isfinite(key_cache).all() or not torch.isfinite(value_cache).all():
                raise ValueError("attention cache contains non-finite values")
        return cls(
            workspace.clone(), self_state.clone(), ticks,
            None if key_cache is None else key_cache.clone(),
            None if value_cache is None else value_cache.clone(),
        )


class SlidingWindowCausalAttention(nn.Module):
    """Exact sliding-window causal attention without a dense T x T score matrix.

    The implementation uses tensor unfold views and computes only W key/value
    positions per query. It is a correctness/reference kernel, not a fused
    production kernel. Temporary activation storage is O(B*H*T*W*D_head).
    """

    def __init__(self, d_model: int, n_heads: int, window: int) -> None:
        super().__init__()
        if d_model <= 0 or n_heads <= 0 or d_model % n_heads:
            raise ValueError("invalid attention dimensions")
        if window <= 0:
            raise ValueError("window must be positive")
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window = window
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.output = nn.Linear(d_model, d_model, bias=False)

    def forward_chunk(
        self,
        x: Tensor,
        past_key_value: Optional[tuple[Tensor, Tensor]] = None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Process a chunk and return the rolling W-1 key/value cache."""
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError("x must have shape [batch, time, d_model]")
        batch, length, _ = x.shape
        if length == 0:
            raise ValueError("sequence length must be non-zero")

        qkv = self.qkv(x).view(
            batch, length, 3, self.n_heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        q, key, value = qkv.unbind(0)

        past_len = 0
        if past_key_value is not None:
            old_key, old_value = past_key_value
            if (
                old_key.ndim != 4 or old_value.shape != old_key.shape
                or old_key.shape[:2] != (batch, self.n_heads)
                or old_key.shape[-1] != self.head_dim
                or old_key.shape[-2] > max(0, self.window - 1)
            ):
                raise ValueError("past key/value cache shape is invalid")
            if old_key.device != key.device or old_value.device != value.device:
                raise ValueError("past cache and chunk must share a device")
            if old_key.dtype != key.dtype or old_value.dtype != value.dtype:
                raise ValueError("past cache and chunk must share a dtype")
            past_len = old_key.shape[-2]
            key = torch.cat((old_key, key), dim=-2)
            value = torch.cat((old_value, value), dim=-2)

        # Every query sees exactly its trailing W positions. Left padding is
        # applied only while the complete stream has fewer than W items.
        key_windows = F.pad(key, (0, 0, self.window - 1, 0))
        value_windows = F.pad(value, (0, 0, self.window - 1, 0))
        key_windows = key_windows.unfold(2, self.window, 1).transpose(-1, -2)
        value_windows = value_windows.unfold(2, self.window, 1).transpose(-1, -2)
        key_windows = key_windows[:, :, past_len:past_len + length]
        value_windows = value_windows[:, :, past_len:past_len + length]

        positions = torch.arange(past_len, past_len + length, device=x.device)
        offsets = torch.arange(self.window, device=x.device)
        valid = offsets.unsqueeze(0) >= (
            self.window - 1 - positions
        ).unsqueeze(1)
        scores = (
            q.float().unsqueeze(-2) * key_windows.float()
        ).sum(dim=-1) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(
            ~valid.view(1, 1, length, self.window),
            torch.finfo(scores.dtype).min,
        )
        weights = torch.softmax(scores, dim=-1).to(value_windows.dtype)
        attended = (weights.unsqueeze(-1) * value_windows).sum(dim=-2)
        attended = attended.transpose(1, 2).contiguous().view(
            batch, length, self.d_model
        )
        output = self.output(attended)

        cache_size = max(0, self.window - 1)
        if cache_size:
            next_key = key[..., -cache_size:, :]
            next_value = value[..., -cache_size:, :]
        else:
            next_key = key[..., :0, :]
            next_value = value[..., :0, :]
        return output, (next_key, next_value)

    def forward(self, x: Tensor) -> Tensor:
        output, _ = self.forward_chunk(x)
        return output


class SpecialistGlobalWorkspace(nn.Module):
    """Competitive proposal routing with exact, index-based top-k selection."""

    def __init__(self, config: ANWConfig) -> None:
        super().__init__()
        config.validate()
        d = config.d_model
        self.config = config
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d, 2 * d), nn.SiLU(), nn.Linear(2 * d, d))
            for _ in range(config.specialists)
        ])
        self.query = nn.Linear(d, d, bias=False)
        self.key = nn.Linear(d, d, bias=False)
        self.value = nn.Linear(d, d, bias=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, observation: Tensor, workspace: Tensor) -> tuple[Tensor, Tensor]:
        if observation.ndim != 2 or observation.shape[-1] != self.config.d_model:
            raise ValueError("observation must have shape [batch, d_model]")
        if workspace.ndim != 3 or workspace.shape[1:] != (
            self.config.workspace_slots, self.config.d_model
        ):
            raise ValueError("workspace shape is incompatible with ANWConfig")
        if observation.shape[0] != workspace.shape[0]:
            raise ValueError("observation and workspace batch sizes differ")

        pooled = workspace.mean(dim=1)
        expert_input = observation + pooled
        proposals = torch.stack(
            [expert(expert_input) for expert in self.experts], dim=1
        )  # [B, E, D]
        scores = torch.einsum(
            "bld,bed->ble", self.query(workspace), self.key(proposals)
        ) / math.sqrt(self.config.d_model)
        top_scores, top_indices = torch.topk(
            scores, k=self.config.specialist_top_k, dim=-1, sorted=True
        )
        weights = torch.softmax(top_scores.float(), dim=-1).to(proposals.dtype)

        projected = self.value(proposals)
        selected = projected[:, None, :, :].expand(
            -1, self.config.workspace_slots, -1, -1
        ).gather(
            2,
            top_indices.unsqueeze(-1).expand(
                -1, -1, -1, self.config.d_model
            ),
        )
        update = (weights.unsqueeze(-1) * selected).sum(dim=2)
        return self.norm(workspace + update), top_indices


@dataclass(frozen=True)
class TickDiagnostics:
    prediction_residual: Tensor
    workspace_delta: Tensor
    selected_specialists: Tensor
    workspace_summary: Tensor
    self_state: Tensor
    confidence_logit: Tensor


@dataclass(frozen=True)
class DeliberationResult:
    state: ANWSessionState
    diagnostics: tuple[TickDiagnostics, ...]
    confidence: Tensor
    answered: Tensor
    ticks_used: int
    stop_reason: str


class ANWCore(nn.Module):
    """One model-owned set of weights; session state is always caller-owned."""

    def __init__(self, config: Optional[ANWConfig] = None) -> None:
        super().__init__()
        self.config = config or ANWConfig()
        self.config.validate()
        d = self.config.d_model
        self.local_attention = SlidingWindowCausalAttention(
            d, self.config.n_heads, self.config.local_window
        )
        self.workspace = SpecialistGlobalWorkspace(self.config)
        self.world_predictor = nn.Sequential(nn.Linear(d, d), nn.Tanh())
        self.self_monitor = nn.GRUCell(d + 2, d)
        self.confidence_head = nn.Linear(d, 1)

    def initial_state(
        self, batch_size: int, *, device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> ANWSessionState:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        parameter = next(self.parameters())
        device = parameter.device if device is None else device
        dtype = parameter.dtype if dtype is None else dtype
        return ANWSessionState(
            workspace=torch.zeros(
                batch_size, self.config.workspace_slots, self.config.d_model,
                device=device, dtype=dtype,
            ),
            self_state=torch.zeros(
                batch_size, self.config.d_model, device=device, dtype=dtype
            ),
        )

    def forward_tick(
        self, observation: Tensor, state: ANWSessionState, *,
        memory_context: Optional[Tensor] = None,
    ) -> tuple[ANWSessionState, TickDiagnostics]:
        d = self.config.d_model
        if observation.ndim != 2 or observation.shape[-1] != d:
            raise ValueError("observation must have shape [batch, d_model]")
        if state.workspace.shape != (
            observation.shape[0], self.config.workspace_slots, d
        ) or state.self_state.shape != (observation.shape[0], d):
            raise ValueError("session state shape/batch mismatch")
        if observation.device != state.workspace.device:
            raise ValueError("observation and session state must share a device")
        if not torch.isfinite(observation).all():
            raise ValueError("observation contains non-finite values")
        if memory_context is not None:
            if memory_context.shape != observation.shape:
                raise ValueError("memory_context must match observation shape")
            if memory_context.device != observation.device:
                raise ValueError("memory_context and observation must share a device")
            if not torch.isfinite(memory_context).all():
                raise ValueError("memory_context contains non-finite values")
            workspace_input = observation + memory_context
        else:
            workspace_input = observation

        old_pool = state.workspace.mean(dim=1)
        predicted_pool = self.world_predictor(old_pool)
        updated_workspace, selected = self.workspace(
            workspace_input + state.self_state, state.workspace
        )
        new_pool = updated_workspace.mean(dim=1)
        residual = (new_pool - predicted_pool).float().square().mean(dim=-1)
        delta = torch.linalg.vector_norm(
            (new_pool - old_pool).float(), dim=-1
        )
        monitor_input = torch.cat(
            [new_pool, residual.unsqueeze(-1).to(new_pool.dtype),
             delta.unsqueeze(-1).to(new_pool.dtype)],
            dim=-1,
        )
        new_self_state = self.self_monitor(monitor_input, state.self_state)
        next_state = ANWSessionState(
            workspace=updated_workspace,
            self_state=new_self_state,
            tick_count=state.tick_count + 1,
            attention_key_cache=state.attention_key_cache,
            attention_value_cache=state.attention_value_cache,
        )
        confidence_logit = self.confidence_head(new_self_state).squeeze(-1)
        return next_state, TickDiagnostics(
            residual, delta, selected, new_pool, new_self_state, confidence_logit
        )

    def encode_sequence(
        self,
        sequence: Tensor,
        state: ANWSessionState,
        *,
        episodic_index: Optional["BoundedEpisodicIndex"] = None,
        retrieval_top_k: int = 4,
        latent_ticks: int = 1,
    ) -> tuple[Tensor, ANWSessionState, tuple[TickDiagnostics, ...], tuple[Any, ...]]:
        """Run local causal attention, then process tokens in temporal order.

        Episodic recall is queried from each causally encoded token. The returned
        matches contain exact, provenance-bearing records; summaries/vectors
        never replace their canonical payloads.
        """
        if sequence.ndim != 3 or sequence.shape[-1] != self.config.d_model:
            raise ValueError("sequence must have shape [batch, time, d_model]")
        if sequence.shape[1] == 0:
            raise ValueError("sequence length must be non-zero")
        if sequence.shape[0] != state.workspace.shape[0]:
            raise ValueError("sequence and session state batch sizes differ")
        if not 1 <= latent_ticks <= self.config.max_latent_ticks:
            raise ValueError("latent_ticks must be within ANWConfig.max_latent_ticks")
        past = None
        if state.attention_key_cache is not None:
            past = (state.attention_key_cache, state.attention_value_cache)
        encoded, present = self.local_attention.forward_chunk(sequence, past)
        current_state = state
        diagnostics: list[TickDiagnostics] = []
        retrieved: list[Any] = []
        for position in range(encoded.shape[1]):
            token_state = encoded[:, position, :]
            if episodic_index is None:
                memory_context = None
                retrieved.append(tuple())
            else:
                memory_context, matches = episodic_index.retrieve_context(
                    token_state, top_k=retrieval_top_k
                )
                retrieved.append(matches)
            tick_residuals: list[Tensor] = []
            diagnostic = None
            for _ in range(latent_ticks):
                current_state, diagnostic = self.forward_tick(
                    token_state, current_state, memory_context=memory_context
                )
                tick_residuals.append(diagnostic.prediction_residual)
            # Preserve the final per-token state while supervising the mean
            # predictive residual across every bounded latent tick.
            diagnostics.append(TickDiagnostics(
                torch.stack(tick_residuals, dim=0).mean(dim=0),
                diagnostic.workspace_delta,
                diagnostic.selected_specialists,
                diagnostic.workspace_summary,
                diagnostic.self_state,
                diagnostic.confidence_logit,
            ))
        current_state = ANWSessionState(
            workspace=current_state.workspace,
            self_state=current_state.self_state,
            tick_count=current_state.tick_count,
            attention_key_cache=present[0],
            attention_value_cache=present[1],
        )
        return encoded, current_state, tuple(diagnostics), tuple(retrieved)

    def deliberate(
        self,
        observation: Tensor,
        state: ANWSessionState,
        *,
        min_ticks: int = 1,
        max_ticks: Optional[int] = None,
        calibrator: Optional["ConfidenceCalibrator"] = None,
        evidence_present: bool | Tensor = False,
        memory_context: Optional[Tensor] = None,
        confidence_threshold: float = 0.80,
    ) -> DeliberationResult:
        """Run bounded latent ticks. Uncalibrated confidence always abstains."""
        max_ticks = self.config.max_latent_ticks if max_ticks is None else max_ticks
        if not 1 <= min_ticks <= max_ticks <= self.config.max_latent_ticks:
            raise ValueError("require 1 <= min_ticks <= max_ticks <= configured max")
        if not 0.0 < confidence_threshold < 1.0:
            raise ValueError("confidence_threshold must be in (0, 1)")
        batch = observation.shape[0]
        if isinstance(evidence_present, bool):
            evidence = torch.full(
                (batch,), evidence_present, device=observation.device, dtype=torch.bool
            )
        else:
            evidence = evidence_present.to(device=observation.device, dtype=torch.bool)
            if evidence.shape != (batch,):
                raise ValueError("evidence_present tensor must have shape [batch]")

        diagnostics: list[TickDiagnostics] = []
        confidence = torch.zeros(batch, device=observation.device, dtype=torch.float32)
        answered = torch.zeros(batch, device=observation.device, dtype=torch.bool)
        current_state = state
        for tick in range(max_ticks):
            current_state, diag = self.forward_tick(
                observation, current_state, memory_context=memory_context
            )
            diagnostics.append(diag)
            if tick + 1 < min_ticks:
                continue
            if calibrator is not None and calibrator.is_calibrated:
                raw_score = self.confidence_head(current_state.self_state).squeeze(-1)
                confidence = calibrator.predict(raw_score)
                answered = (confidence >= confidence_threshold) & evidence
                if bool(answered.all()):
                    return DeliberationResult(
                        current_state, tuple(diagnostics), confidence, answered,
                        tick + 1, "calibrated_confidence_and_evidence_met",
                    )

        if calibrator is None or not calibrator.is_calibrated:
            confidence = torch.zeros_like(confidence)
            answered = torch.zeros_like(answered)
            reason = "uncalibrated_confidence_abstain"
        elif not bool(evidence.all()):
            answered = answered & evidence
            reason = "evidence_requirement_not_met"
        else:
            reason = "max_ticks_without_threshold"
        return DeliberationResult(
            current_state, tuple(diagnostics), confidence, answered,
            len(diagnostics), reason,
        )


class ConfidenceCalibrator(nn.Module):
    """One-dimensional logistic calibration fitted on held-out correctness labels.

    The confidence head must first be trained. Calibration data must be disjoint
    from the model's training data. A fresh calibrator is deliberately unready.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("temperature", torch.tensor(1.0, dtype=torch.float64))
        self.register_buffer("bias", torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer("calibrated", torch.tensor(False, dtype=torch.bool))

    @property
    def is_calibrated(self) -> bool:
        return bool(self.calibrated.item())

    def fit(self, validation_logits: Tensor, correctness: Tensor) -> None:
        logits = validation_logits.detach().reshape(-1).to(dtype=torch.float64, device="cpu")
        labels = correctness.detach().reshape(-1).to(dtype=torch.float64, device="cpu")
        if logits.numel() < 8 or logits.shape != labels.shape:
            raise ValueError("calibration requires at least 8 paired held-out examples")
        if not torch.isfinite(logits).all() or not torch.isfinite(labels).all():
            raise ValueError("calibration data must be finite")
        if not torch.all((labels == 0) | (labels == 1)):
            raise ValueError("correctness labels must be binary")
        if labels.min() == labels.max():
            raise ValueError("calibration requires both correct and incorrect examples")

        log_temperature = nn.Parameter(torch.zeros((), dtype=torch.float64))
        offset = nn.Parameter(torch.zeros((), dtype=torch.float64))
        optimizer = torch.optim.LBFGS(
            [log_temperature, offset], lr=0.25, max_iter=80,
            line_search_fn="strong_wolfe",
        )

        def closure() -> Tensor:
            optimizer.zero_grad()
            temperature = log_temperature.exp().clamp(1e-3, 1e3)
            loss = F.binary_cross_entropy_with_logits(
                logits / temperature + offset, labels
            )
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            self.temperature.copy_(log_temperature.exp().clamp(1e-3, 1e3))
            self.bias.copy_(offset)
            self.calibrated.fill_(True)

    def predict(self, logits: Tensor) -> Tensor:
        if not self.is_calibrated:
            raise RuntimeError("confidence calibrator has not been fitted")
        temperature = self.temperature.to(device=logits.device, dtype=logits.dtype)
        bias = self.bias.to(device=logits.device, dtype=logits.dtype)
        return torch.sigmoid(logits / temperature + bias)


@dataclass(frozen=True)
class EpisodicRecord:
    record_id: str
    payload: str
    source: str
    checksum_sha256: str
    embedding: tuple[float, ...]
    created_at: str
    confidence: float
    metadata_json: str

    @property
    def metadata(self) -> dict[str, Any]:
        return json.loads(self.metadata_json)


class BoundedEpisodicIndex:
    """Immutable source payloads plus a separate, hard-capped vector index.

    Retrieval scans at most max_records vectors (O(M*d)); Top-K limits the
    returned candidates, not scan work. This is bounded exact search, not ANN.
    """

    SCHEMA_VERSION = 2

    def __init__(self, max_records: int = 2048) -> None:
        if max_records <= 0:
            raise ValueError("max_records must be positive")
        self.max_records = max_records
        self._records: dict[str, EpisodicRecord] = {}
        self._derived: dict[str, list[tuple[str, str]]] = {}

    def __len__(self) -> int:
        return len(self._records)

    @staticmethod
    def _checksum(payload: str) -> str:
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def add(
        self, record_id: str, payload: str, embedding: Tensor, *,
        source: str = "unspecified", confidence: float = 1.0,
        metadata: Optional[dict[str, Any]] = None,
    ) -> EpisodicRecord:
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError("record_id must be non-empty")
        if not isinstance(payload, str):
            raise TypeError("canonical payload must be exact UTF-8 text")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("source provenance must be non-empty")
        if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
            raise ValueError("confidence must be finite and in [0, 1]")
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("metadata must be a JSON-serializable dictionary")
        if record_id in self._records:
            raise ValueError("canonical episodic records are immutable; use a new versioned ID")
        if len(self._records) >= self.max_records:
            raise OverflowError("bounded episodic bank is full")
        try:
            metadata_json = json.dumps(
                metadata or {}, ensure_ascii=False, sort_keys=True, allow_nan=False
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("metadata must contain finite JSON values") from exc
        vector = embedding.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        if vector.numel() == 0 or not torch.isfinite(vector).all():
            raise ValueError("embedding must be a non-empty finite vector")
        if self._records and vector.numel() != len(next(iter(self._records.values())).embedding):
            raise ValueError("all retrieval embeddings must have the same dimension")
        norm = torch.linalg.vector_norm(vector)
        if norm <= 0:
            raise ValueError("embedding norm must be positive")
        normalized = tuple(float(x) for x in (vector / norm).tolist())
        record = EpisodicRecord(
            record_id, payload, source, self._checksum(payload), normalized,
            datetime.now(timezone.utc).isoformat(), float(confidence), metadata_json,
        )
        self._records[record_id] = record
        return record

    def get(self, record_id: str) -> Optional[EpisodicRecord]:
        record = self._records.get(record_id)
        if record is not None and self._checksum(record.payload) != record.checksum_sha256:
            raise RuntimeError("canonical episodic payload checksum mismatch")
        return record

    def delete(self, record_id: str) -> bool:
        """Explicitly delete a source record and its derived summaries."""
        existed = self._records.pop(record_id, None) is not None
        self._derived.pop(record_id, None)
        return existed

    def add_derived_summary(self, source_record_id: str, summary: str) -> str:
        """Append a revisable derived hypothesis without changing source payload."""
        if self.get(source_record_id) is None:
            raise KeyError("source record does not exist")
        if not isinstance(summary, str):
            raise TypeError("summary must be text")
        digest = self._checksum(summary)
        self._derived.setdefault(source_record_id, []).append((summary, digest))
        return digest

    def derived_summaries(self, source_record_id: str) -> tuple[str, ...]:
        for summary, digest in self._derived.get(source_record_id, []):
            if self._checksum(summary) != digest:
                raise RuntimeError("derived summary checksum mismatch")
        return tuple(x[0] for x in self._derived.get(source_record_id, []))

    def retrieve(
        self, query: Tensor, top_k: int = 4
    ) -> list[tuple[EpisodicRecord, float]]:
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        records = list(self._records.values())
        if not records:
            return []
        top_k = min(top_k, len(records))
        query = query.detach().to(device="cpu", dtype=torch.float32).reshape(-1)
        if not torch.isfinite(query).all() or torch.linalg.vector_norm(query) <= 0:
            raise ValueError("query must be finite and non-zero")
        if query.numel() != len(records[0].embedding):
            raise ValueError("query embedding dimension mismatch")
        matrix = torch.tensor([r.embedding for r in records], dtype=torch.float32)
        query = F.normalize(query, dim=0)
        scores = matrix @ query
        values, indices = torch.topk(scores, k=top_k)
        return [(records[int(i)], float(v)) for v, i in zip(values, indices)]

    def retrieve_context(
        self, query: Tensor, top_k: int = 4
    ) -> tuple[Tensor, Any]:
        """Return a weighted latent vector and exact records supporting recall."""
        if query.ndim == 1:
            matches = self.retrieve(query, top_k)
            if not matches:
                return torch.zeros_like(query), []
            scores = torch.tensor([score for _, score in matches], dtype=torch.float32)
            weights = torch.softmax(scores, dim=0)
            vectors = torch.tensor(
                [record.embedding for record, _ in matches], dtype=torch.float32
            )
            context = (weights.unsqueeze(-1) * vectors).sum(dim=0)
            return context.to(device=query.device, dtype=query.dtype), matches
        if query.ndim == 2:
            results = [self.retrieve_context(row, top_k) for row in query]
            contexts = torch.stack([item[0] for item in results], dim=0)
            return contexts, tuple(item[1] for item in results)
        raise ValueError("query must have shape [d_model] or [batch, d_model]")

    def save(self, path: str | Path) -> None:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "max_records": self.max_records,
            "records": [
                {
                    "record_id": r.record_id, "payload": r.payload, "source": r.source,
                    "checksum_sha256": r.checksum_sha256,
                    "embedding": list(r.embedding), "created_at": r.created_at,
                    "confidence": r.confidence, "metadata_json": r.metadata_json,
                }
                for r in self._records.values()
            ],
            "derived": {
                key: [{"summary": s, "checksum_sha256": h} for s, h in values]
                for key, values in self._derived.items()
            },
        }
        temporary = destination.with_name(destination.name + ".tmp")
        try:
            temporary.write_text(
                json.dumps(payload, ensure_ascii=False, sort_keys=True),
                encoding="utf-8",
            )
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()

    @classmethod
    def load(cls, path: str | Path) -> "BoundedEpisodicIndex":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("schema_version") != cls.SCHEMA_VERSION:
            raise ValueError("unsupported episodic index schema")
        bank = cls(max_records=int(raw["max_records"]))
        for item in raw["records"]:
            record = bank.add(
                item["record_id"], item["payload"],
                torch.tensor(item["embedding"], dtype=torch.float32),
                source=item["source"], confidence=float(item["confidence"]),
                metadata=json.loads(item["metadata_json"]),
            )
            if record.checksum_sha256 != item["checksum_sha256"]:
                raise ValueError("episodic record checksum mismatch during load")
            bank._records[item["record_id"]] = EpisodicRecord(
                record.record_id, record.payload, record.source, record.checksum_sha256,
                record.embedding, item["created_at"], record.confidence, record.metadata_json,
            )
        for record_id, summaries in raw.get("derived", {}).items():
            if bank.get(record_id) is None:
                raise ValueError("derived summary references a missing source record")
            for item in summaries:
                if bank._checksum(item["summary"]) != item["checksum_sha256"]:
                    raise ValueError("derived summary checksum mismatch during load")
                bank._derived.setdefault(record_id, []).append(
                    (item["summary"], item["checksum_sha256"])
                )
        return bank


@dataclass(frozen=True)
class HeartbeatPermit:
    work_units: int


def request_heartbeat_tick(
    *, enabled: bool, requested_work_units: int, hard_limit: int = 1
) -> Optional[HeartbeatPermit]:
    """Return permission for one internal replay tick; never starts a background loop."""
    if hard_limit <= 0:
        raise ValueError("hard_limit must be positive")
    if not enabled:
        return None
    if not 1 <= requested_work_units <= hard_limit:
        raise ValueError("requested heartbeat work exceeds the explicit hard budget")
    return HeartbeatPermit(work_units=requested_work_units)
