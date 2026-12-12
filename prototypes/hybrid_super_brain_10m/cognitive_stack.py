"""Functional cognitive-state primitives for the Hybrid Super-Brain prototype.

This module implements testable computational proxies for homeostasis,
autobiographical continuity, counterfactual latent rollout, meta-attention,
social belief tracking and bounded session-local fast weights. It does not
claim sentience or phenomenal experience. External actions and observations
must be supplied by the caller; this module never executes tools or actuators.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class CognitiveConfig:
    d_model: int
    max_events: int = 32
    max_actors: int = 4
    fast_rank: int = 4
    counterfactual_branches: int = 4
    homeostasis_decay: float = 0.95
    curiosity_decay: float = 0.90
    energy_cost_per_tick: float = 0.0001
    fast_learning_rate: float = 0.05
    max_fast_update_norm: float = 0.10
    attention_stuck_threshold: float = 0.85

    def validate(self) -> None:
        if self.d_model <= 0:
            raise ValueError("d_model must be positive")
        for name in ("max_events", "max_actors", "fast_rank", "counterfactual_branches"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not 2 <= self.counterfactual_branches <= 4:
            raise ValueError("counterfactual_branches must be in [2, 4]")
        for name in ("homeostasis_decay", "curiosity_decay"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0.0 <= value < 1.0:
                raise ValueError(f"{name} must be in [0, 1)")
        if not math.isfinite(self.energy_cost_per_tick) or self.energy_cost_per_tick < 0:
            raise ValueError("energy_cost_per_tick must be finite and non-negative")
        if not math.isfinite(self.fast_learning_rate) or self.fast_learning_rate < 0:
            raise ValueError("fast_learning_rate must be finite and non-negative")
        if not math.isfinite(self.max_fast_update_norm) or self.max_fast_update_norm <= 0:
            raise ValueError("max_fast_update_norm must be finite and positive")
        if not math.isfinite(self.attention_stuck_threshold) or not 0.0 < self.attention_stuck_threshold < 1.0:
            raise ValueError("attention_stuck_threshold must be in (0, 1)")


@dataclass
class CognitiveSessionState:
    """Caller-owned state for one session; clone it to create a rollback point."""

    # [B, 4] = energy, cumulative surprise, coherence, curiosity; all in [0, 1].
    homeostasis: Tensor
    identity: Tensor
    attention_focus: Tensor
    attention_accumulator: Tensor
    attention_weight_sum: Tensor
    attention_weighted_log_sum: Tensor
    attention_count: Tensor
    event_vectors: Tensor
    event_valence: Tensor
    event_cursor: Tensor
    event_count: Tensor
    actor_beliefs: Tensor
    actor_active: Tensor
    fast_left: Tensor
    fast_right: Tensor
    fast_cursor: Tensor
    fast_update_count: Tensor

    @classmethod
    def initial(
        cls,
        batch_size: int,
        config: CognitiveConfig,
        *,
        device: torch.device | str,
        dtype: torch.dtype,
    ) -> "CognitiveSessionState":
        config.validate()
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        d, e, a, r = config.d_model, config.max_events, config.max_actors, config.fast_rank
        homeostasis = torch.zeros(batch_size, 4, device=device, dtype=torch.float32)
        homeostasis[:, 0] = 1.0  # start with a full normalized compute budget
        homeostasis[:, 2] = 1.0  # no conflict has been observed yet
        homeostasis[:, 3] = 0.5  # neutral initial novelty/curiosity prior
        return cls(
            homeostasis=homeostasis,
            identity=torch.zeros(batch_size, d, device=device, dtype=dtype),
            attention_focus=torch.zeros(batch_size, d, device=device, dtype=dtype),
            attention_accumulator=torch.zeros(batch_size, d, device=device, dtype=torch.float32),
            attention_weight_sum=torch.zeros(batch_size, device=device, dtype=torch.float32),
            attention_weighted_log_sum=torch.zeros(batch_size, device=device, dtype=torch.float32),
            attention_count=torch.zeros(batch_size, device=device, dtype=torch.long),
            event_vectors=torch.zeros(batch_size, e, d, device=device, dtype=dtype),
            event_valence=torch.zeros(batch_size, e, device=device, dtype=torch.float32),
            event_cursor=torch.zeros(batch_size, device=device, dtype=torch.long),
            event_count=torch.zeros(batch_size, device=device, dtype=torch.long),
            actor_beliefs=torch.zeros(batch_size, a, d, device=device, dtype=dtype),
            actor_active=torch.zeros(batch_size, a, device=device, dtype=torch.bool),
            fast_left=torch.zeros(batch_size, d, r, device=device, dtype=dtype),
            fast_right=torch.zeros(batch_size, r, d, device=device, dtype=dtype),
            fast_cursor=torch.zeros(batch_size, device=device, dtype=torch.long),
            fast_update_count=torch.zeros(batch_size, device=device, dtype=torch.long),
        )

    def clone(self) -> "CognitiveSessionState":
        return CognitiveSessionState(**{
            name: value.detach().clone()
            for name, value in vars(self).items()
        })

    def tensor_payload(self) -> dict[str, Tensor]:
        return {name: value.detach().cpu() for name, value in vars(self).items()}

    @classmethod
    def from_payload(cls, payload: object) -> "CognitiveSessionState":
        if not isinstance(payload, dict):
            raise ValueError("cognitive state payload must be a tensor dictionary")
        names = (
            "homeostasis", "identity", "attention_focus", "attention_accumulator",
            "attention_weight_sum", "attention_weighted_log_sum", "attention_count",
            "event_vectors", "event_valence", "event_cursor", "event_count", "actor_beliefs",
            "actor_active", "fast_left", "fast_right", "fast_cursor",
            "fast_update_count",
        )
        if set(payload) != set(names) or any(not isinstance(payload[k], Tensor) for k in names):
            raise ValueError("cognitive state payload is missing or has unexpected fields")
        return cls(**{name: payload[name] for name in names})

    def validate(
        self,
        config: CognitiveConfig,
        *,
        batch_size: Optional[int] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        config.validate()
        if self.homeostasis.ndim != 2 or self.homeostasis.shape[1] != 4:
            raise ValueError("homeostasis must have shape [batch, 4]")
        b = self.homeostasis.shape[0]
        if batch_size is not None and b != batch_size:
            raise ValueError("cognitive state batch size mismatch")
        d, e, a, r = config.d_model, config.max_events, config.max_actors, config.fast_rank
        expected = {
            "identity": (b, d), "attention_focus": (b, d),
            "attention_accumulator": (b, d), "attention_weight_sum": (b,),
            "attention_weighted_log_sum": (b,), "attention_count": (b,),
            "event_vectors": (b, e, d), "event_valence": (b, e),
            "event_cursor": (b,), "event_count": (b,),
            "actor_beliefs": (b, a, d), "actor_active": (b, a),
            "fast_left": (b, d, r), "fast_right": (b, r, d),
            "fast_cursor": (b,), "fast_update_count": (b,),
        }
        for name, shape in expected.items():
            value = getattr(self, name)
            if not isinstance(value, Tensor) or tuple(value.shape) != shape:
                raise ValueError(f"cognitive state {name} must have shape {shape}")
            if device is not None and value.device != device:
                raise ValueError(f"cognitive state {name} is on the wrong device")
        if self.homeostasis.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise ValueError("homeostasis must use a floating-point dtype")
        if device is not None and self.homeostasis.device != device:
            raise ValueError("cognitive state homeostasis is on the wrong device")
        for name in ("event_cursor", "event_count", "fast_cursor", "fast_update_count", "attention_count"):
            if getattr(self, name).dtype != torch.long:
                raise ValueError(f"cognitive state {name} must use int64")
        if self.actor_active.dtype != torch.bool:
            raise ValueError("actor_active must use bool")
        floating = (
            self.homeostasis, self.identity, self.attention_focus,
            self.attention_accumulator, self.attention_weight_sum,
            self.attention_weighted_log_sum, self.event_vectors,
            self.event_valence, self.actor_beliefs, self.fast_left, self.fast_right,
        )
        if any(not torch.isfinite(value).all() for value in floating):
            raise ValueError("cognitive state contains non-finite values")
        if ((self.homeostasis < 0.0) | (self.homeostasis > 1.0)).any():
            raise ValueError("homeostatic variables must be within [0, 1]")
        if ((self.attention_count < 0) | (self.attention_weight_sum < 0)).any():
            raise ValueError("attention accumulator counters cannot be negative")
        if ((self.event_cursor < 0) | (self.event_cursor >= e)).any():
            raise ValueError("event_cursor is outside the event ring")
        if ((self.event_count < 0) | (self.fast_update_count < 0)).any():
            raise ValueError("cognitive state counters cannot be negative")
        if ((self.fast_cursor < 0) | (self.fast_cursor >= r)).any():
            raise ValueError("fast_cursor is outside the fast-weight ring")


@dataclass
class CognitiveDiagnostics:
    homeostasis: Tensor
    valence: Tensor
    drives: Tensor
    novelty: Tensor
    surprise: Tensor
    attention_entropy: Tensor
    attention_stuck: Tensor
    branch_scores: Tensor
    selected_branch: Tensor
    actor_beliefs: Tensor
    counterfactual_loss: Optional[Tensor]
    social_prediction_loss: Optional[Tensor]


class FunctionalCognition(nn.Module):
    """Bounded functional-cognition stack; no self-starting loop or tool access."""

    def __init__(self, config: CognitiveConfig) -> None:
        super().__init__()
        config.validate()
        self.config = config
        d, k = config.d_model, config.counterfactual_branches

        self.identity_encoder = nn.Sequential(nn.Linear(d, d), nn.Tanh())
        self.identity_gate = nn.Linear(2 * d + 2, 1)
        nn.init.constant_(self.identity_gate.bias, -3.0)

        self.salience = nn.Linear(d, 1)
        self.focus_projection = nn.Linear(d, d, bias=False)
        self.focus_gate = nn.Linear(2 * d + 1, 1)
        nn.init.constant_(self.focus_gate.bias, -3.0)

        self.branch_actions = nn.Parameter(torch.randn(k, d) * 0.02)
        self.branch_transition = nn.Sequential(
            nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d)
        )
        self.branch_value = nn.Sequential(
            nn.Linear(d + 4, max(8, d // 4)), nn.SiLU(), nn.Linear(max(8, d // 4), 1)
        )
        self.branch_risk = nn.Sequential(
            nn.Linear(d + 4, max(8, d // 4)), nn.SiLU(), nn.Linear(max(8, d // 4), 1)
        )
        nn.init.zeros_(self.branch_value[-1].weight)
        nn.init.zeros_(self.branch_value[-1].bias)
        nn.init.zeros_(self.branch_risk[-1].weight)
        nn.init.zeros_(self.branch_risk[-1].bias)
        self.branch_fusion_gate = nn.Parameter(torch.zeros(()))

        self.valence_projection = nn.Linear(4, d, bias=False)
        self.valence_gate = nn.Parameter(torch.zeros(()))
        self.social_encoder = nn.Linear(d, d)
        # The prior actor slot is zero for a newly observed actor. Include the
        # current shared context so the predictor has a learning signal at t=0.
        self.social_predictor = nn.Sequential(
            nn.Linear(2 * d, d), nn.Tanh(), nn.Linear(d, d)
        )
        self.social_cell = nn.GRUCell(d, d)
        self.social_projection = nn.Linear(d, d, bias=False)
        self.social_gate = nn.Parameter(torch.zeros(()))
        self.fast_gain = nn.Parameter(torch.ones(()))

    def initial_state(
        self, batch_size: int, *, device: torch.device, dtype: torch.dtype
    ) -> CognitiveSessionState:
        return CognitiveSessionState.initial(
            batch_size, self.config, device=device, dtype=dtype
        )

    def _update_social(
        self,
        state: CognitiveSessionState,
        observations: Optional[Tensor],
        actor_mask: Optional[Tensor],
        context: Tensor,
    ) -> tuple[Tensor, Tensor, Optional[Tensor]]:
        batch = state.actor_beliefs.shape[0]
        if context.shape != (batch, self.config.d_model):
            raise ValueError("social context must have shape [batch, d_model]")
        actor_count = 0
        mask = None
        if observations is not None:
            if observations.ndim != 3 or observations.shape[0] != batch:
                raise ValueError("social_observations must have shape [batch, actors, d_model]")
            actor_count = observations.shape[1]
            if not 1 <= actor_count <= self.config.max_actors or observations.shape[2] != self.config.d_model:
                raise ValueError("social_observations actor/d_model dimensions are invalid")
            if observations.device != state.actor_beliefs.device or not torch.isfinite(observations).all():
                raise ValueError("social_observations must be finite and share the model device")
            if actor_mask is None:
                mask = torch.ones(batch, actor_count, device=state.actor_beliefs.device, dtype=torch.bool)
            else:
                if actor_mask.shape != (batch, actor_count) or actor_mask.dtype != torch.bool:
                    raise ValueError("social_actor_mask must be bool with shape [batch, actors]")
                mask = actor_mask.to(device=state.actor_beliefs.device)

        # Build new actor slots functionally. Mutating a view that was fed to
        # GRUCell invalidates autograd's saved tensor version during backward.
        belief_slots = []
        active_slots = []
        social_loss_terms = []
        social_loss_masks = []
        for actor in range(self.config.max_actors):
            previous = state.actor_beliefs[:, actor]
            previously_active = state.actor_active[:, actor]
            if observations is not None and actor < actor_count:
                encoded = torch.tanh(self.social_encoder(observations[:, actor]))
                updated = self.social_cell(encoded, previous)
                actor_mask_column = mask[:, actor]
                predicted_observation = self.social_predictor(
                    torch.cat((previous, context), dim=-1)
                )
                prediction_error = F.smooth_l1_loss(
                    predicted_observation, encoded.detach(), reduction="none"
                ).mean(dim=-1)
                belief_error = F.smooth_l1_loss(
                    updated, encoded.detach(), reduction="none"
                ).mean(dim=-1)
                social_loss_terms.append(prediction_error + 0.1 * belief_error)
                social_loss_masks.append(actor_mask_column)
                next_belief = torch.where(actor_mask_column[:, None], updated, previous)
                next_active = previously_active | actor_mask_column
            else:
                next_belief = previous
                next_active = previously_active
            belief_slots.append(next_belief)
            active_slots.append(next_active)
        beliefs = torch.stack(belief_slots, dim=1)
        active = torch.stack(active_slots, dim=1)
        social_prediction_loss = None
        if social_loss_terms:
            terms = torch.stack(social_loss_terms, dim=1)
            loss_mask = torch.stack(social_loss_masks, dim=1)
            if loss_mask.any():
                social_prediction_loss = (
                    terms * loss_mask.to(terms.dtype)
                ).sum() / loss_mask.sum().to(terms.dtype)
        return beliefs, active, social_prediction_loss

    def forward(
        self,
        hidden: Tensor,
        state: CognitiveSessionState,
        *,
        prediction_residuals: Optional[Tensor] = None,
        coherence_conflict: Optional[Tensor] = None,
        social_observations: Optional[Tensor] = None,
        social_actor_mask: Optional[Tensor] = None,
        predicted_outcome: Optional[Tensor] = None,
        observed_outcome: Optional[Tensor] = None,
        valid_next_token_mask: Optional[Tensor] = None,
        reasoning_ticks: int = 1,
        rest_ticks: int = 0,
    ) -> tuple[Tensor, CognitiveSessionState, CognitiveDiagnostics]:
        if hidden.ndim != 3 or hidden.shape[-1] != self.config.d_model or hidden.shape[1] == 0:
            raise ValueError("hidden must have shape [batch, non-empty time, d_model]")
        batch, time, d = hidden.shape
        state.validate(self.config, batch_size=batch, device=hidden.device)
        if not isinstance(reasoning_ticks, int) or isinstance(reasoning_ticks, bool) or reasoning_ticks <= 0:
            raise ValueError("reasoning_ticks must be a positive integer")
        if (
            not isinstance(rest_ticks, int)
            or isinstance(rest_ticks, bool)
            or not 0 <= rest_ticks <= 1_000_000
        ):
            raise ValueError("rest_ticks must be an integer in [0, 1000000]")

        if prediction_residuals is None:
            raw_surprise = hidden.new_zeros(batch, time, dtype=torch.float32)
        else:
            if prediction_residuals.shape != (batch, time):
                raise ValueError("prediction_residuals must have shape [batch, time]")
            if prediction_residuals.device != hidden.device or not torch.isfinite(prediction_residuals).all():
                raise ValueError("prediction_residuals must be finite and share the model device")
            raw_surprise = prediction_residuals.float().clamp_min(0.0)
            raw_surprise = raw_surprise / (1.0 + raw_surprise)

        if coherence_conflict is None:
            conflict = hidden.new_zeros(batch, time, dtype=torch.float32)
        else:
            if coherence_conflict.shape == (batch,):
                conflict = coherence_conflict.to(device=hidden.device, dtype=torch.float32).unsqueeze(1).expand(-1, time)
            elif coherence_conflict.shape == (batch, time):
                conflict = coherence_conflict.to(device=hidden.device, dtype=torch.float32)
            else:
                raise ValueError("coherence_conflict must have shape [batch] or [batch, time]")
            if not torch.isfinite(conflict).all() or ((conflict < 0) | (conflict > 1)).any():
                raise ValueError("coherence_conflict must be finite and in [0, 1]")

        if (predicted_outcome is None) != (observed_outcome is None):
            raise ValueError("predicted_outcome and observed_outcome must be supplied together")
        if predicted_outcome is not None:
            expected = (batch, d)
            if predicted_outcome.shape != expected or observed_outcome.shape != expected:
                raise ValueError("outcome feedback tensors must have shape [batch, d_model]")
            if (
                predicted_outcome.device != hidden.device or observed_outcome.device != hidden.device
                or not torch.isfinite(predicted_outcome).all() or not torch.isfinite(observed_outcome).all()
            ):
                raise ValueError("outcome feedback tensors must be finite and share the model device")

        social_context = hidden[:, -1]
        actor_beliefs, actor_active, social_prediction_loss = self._update_social(
            state, social_observations, social_actor_mask, social_context
        )
        actor_weights = actor_active.to(actor_beliefs.dtype)
        social_summary = (
            (actor_beliefs * actor_weights.unsqueeze(-1)).sum(dim=1)
            / actor_weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        )

        # Apply only previously committed fast weights. New feedback is committed
        # after this forward pass, so an outcome cannot leak into its own prediction.
        fast_delta = torch.matmul(torch.matmul(hidden, state.fast_left), state.fast_right)
        working = hidden + torch.tanh(self.fast_gain) * fast_delta
        if social_observations is not None:
            social_injection = torch.tanh(self.social_gate) * self.social_projection(social_summary)
            # Supplied actor observations describe the current end of this
            # chunk. Inject them only at its final token so earlier causal
            # positions cannot see a later external observation.
            working = torch.cat((
                working[:, :-1],
                working[:, -1:] + social_injection.unsqueeze(1),
            ), dim=1)

        homeostasis = state.homeostasis.float()
        energy, surprise, coherence, curiosity = (
            homeostasis[:, 0], homeostasis[:, 1], homeostasis[:, 2], homeostasis[:, 3]
        )
        # Rest is explicit scheduler input, not inferred wall-clock time.
        # One rest tick restores one compute-tick unit; clamp to the normalized
        # budget ceiling before the current sequence consumes its own ticks.
        energy = (
            energy + self.config.energy_cost_per_tick * rest_ticks
        ).clamp(0.0, 1.0)
        identity = state.identity
        prior_focus = state.attention_focus
        attention_accumulator = state.attention_accumulator
        attention_weight_sum = state.attention_weight_sum
        attention_weighted_log_sum = state.attention_weighted_log_sum
        attention_count = state.attention_count
        event_vectors = state.event_vectors.clone()
        event_valence = state.event_valence.clone()
        event_cursor = state.event_cursor.clone()
        event_count = state.event_count.clone()
        batch_index = torch.arange(batch, device=hidden.device)

        # Online causal attention schema with persistent sufficient statistics.
        # Carrying these sums makes chunked inference equivalent to one-shot input.
        salience_logits = self.salience(working).squeeze(-1).float().clamp(-8.0, 8.0)

        output_tokens = []
        homeostasis_trace = []
        valence_trace = []
        drives_trace = []
        novelty_trace = []
        surprise_trace = []
        stuck_trace = []
        entropy_trace = []
        for t in range(time):
            token = working[:, t]
            salience_logit = salience_logits[:, t]
            salience_weight = torch.exp(salience_logit)
            attention_weight_sum = attention_weight_sum + salience_weight
            attention_accumulator = attention_accumulator + salience_weight.unsqueeze(-1) * token.float()
            attention_weighted_log_sum = attention_weighted_log_sum + salience_weight * salience_logit
            attention_count = attention_count + 1
            focus = (attention_accumulator / attention_weight_sum.unsqueeze(-1).clamp_min(1e-8)).to(working.dtype)
            entropy = (
                attention_weight_sum.clamp_min(1e-8).log()
                - attention_weighted_log_sum / attention_weight_sum.clamp_min(1e-8)
            ).clamp_min(0.0)
            log_count = attention_count.float().clamp_min(2.0).log()
            normalized_entropy = torch.where(
                attention_count > 1,
                entropy / log_count,
                torch.zeros_like(entropy),
            ).clamp(0.0, 1.0)
            identity_norm = torch.linalg.vector_norm(identity.float(), dim=-1)
            similarity = F.cosine_similarity(token.float(), identity.float(), dim=-1, eps=1e-6)
            novelty = torch.where(
                identity_norm > 1e-5,
                ((1.0 - similarity) * 0.5).clamp(0.0, 1.0),
                torch.full_like(similarity, 0.5),
            )
            surprise = (
                self.config.homeostasis_decay * surprise
                + (1.0 - self.config.homeostasis_decay) * raw_surprise[:, t]
            ).clamp(0.0, 1.0)
            coherence_target = 1.0 - conflict[:, t]
            coherence = (
                self.config.homeostasis_decay * coherence
                + (1.0 - self.config.homeostasis_decay) * coherence_target
            ).clamp(0.0, 1.0)
            curiosity = (
                self.config.curiosity_decay * curiosity
                + (1.0 - self.config.curiosity_decay) * novelty
            ).clamp(0.0, 1.0)
            energy_cost = self.config.energy_cost_per_tick * reasoning_ticks
            energy = (energy - energy_cost).clamp(0.0, 1.0)
            current_homeostasis = torch.stack((energy, surprise, coherence, curiosity), dim=-1)
            # A signed control signal, not a claim of felt pleasure or suffering.
            valence = (
                0.30 * energy + 0.25 * coherence + 0.20 * curiosity - 0.45 * surprise
            ).clamp(-1.0, 1.0)
            drives = torch.stack((1.0 - energy, surprise, 1.0 - coherence, 1.0 - curiosity), dim=-1)

            focus_similarity = F.cosine_similarity(focus.float(), prior_focus.float(), dim=-1, eps=1e-6).clamp(0.0, 1.0)
            stuck = (focus_similarity * (1.0 - normalized_entropy)).clamp(0.0, 1.0)
            # If focus is both concentrated and repeatedly unchanged, deliberately
            # release it toward the current token rather than reinforcing the loop.
            meta_focus = torch.where(
                (stuck >= self.config.attention_stuck_threshold).unsqueeze(-1),
                token,
                focus,
            )
            meta_gate = torch.sigmoid(self.focus_gate(
                torch.cat((token, meta_focus, stuck.unsqueeze(-1).to(token.dtype)), dim=-1)
            ))
            token_out = token + meta_gate * self.focus_projection(meta_focus)
            token_out = token_out + torch.tanh(self.valence_gate) * self.valence_projection(
                current_homeostasis.to(token.dtype)
            )

            identity_candidate = self.identity_encoder(token)
            identity_gate = torch.sigmoid(self.identity_gate(torch.cat((
                token, identity, valence.unsqueeze(-1).to(token.dtype),
                curiosity.unsqueeze(-1).to(token.dtype),
            ), dim=-1)))
            identity = identity + identity_gate * (identity_candidate - identity)
            # Ring contains derived latent episode summaries only. Canonical exact
            # text/source records remain in the separate immutable hippocampus.
            event_vectors[batch_index, event_cursor] = token.detach()
            event_valence[batch_index, event_cursor] = valence.detach()
            event_cursor = (event_cursor + 1) % self.config.max_events
            event_count = event_count + 1
            prior_focus = meta_focus

            output_tokens.append(token_out)
            homeostasis_trace.append(current_homeostasis)
            valence_trace.append(valence)
            drives_trace.append(drives)
            novelty_trace.append(novelty)
            surprise_trace.append(surprise)
            stuck_trace.append(stuck)
            entropy_trace.append(normalized_entropy)

        focused = torch.stack(output_tokens, dim=1)
        homeostasis_trace_tensor = torch.stack(homeostasis_trace, dim=1)
        valence_trace_tensor = torch.stack(valence_trace, dim=1)
        drives_trace_tensor = torch.stack(drives_trace, dim=1)

        # Latent counterfactuals: K bounded candidate futures per position. The
        # selected branch uses predicted value/risk only; teacher future states
        # are used solely as detached self-supervision during training.
        branch_inputs = working.unsqueeze(2) + self.branch_actions.view(1, 1, -1, d)
        branch_candidates = branch_inputs + self.branch_transition(branch_inputs)
        homeo_features = homeostasis_trace_tensor.unsqueeze(2).expand(
            -1, -1, self.config.counterfactual_branches, -1
        )
        branch_features = torch.cat((branch_candidates, homeo_features.to(branch_candidates.dtype)), dim=-1)
        branch_value = torch.tanh(self.branch_value(branch_features).squeeze(-1))
        branch_risk = F.softplus(self.branch_risk(branch_features).squeeze(-1))
        branch_scores = (
            branch_value - branch_risk
            + 0.10 * homeostasis_trace_tensor[..., 2].unsqueeze(-1)
            + 0.05 * homeostasis_trace_tensor[..., 0].unsqueeze(-1)
            - 0.20 * homeostasis_trace_tensor[..., 1].unsqueeze(-1)
        )
        selected_branch = branch_scores.argmax(dim=-1)
        gather_index = selected_branch[..., None, None].expand(-1, -1, 1, d)
        selected_future = branch_candidates.gather(2, gather_index).squeeze(2)
        focused = focused + torch.tanh(self.branch_fusion_gate) * selected_future

        counterfactual_loss: Optional[Tensor] = None
        if time > 1:
            target_future = working[:, 1:].detach()
            per_branch_error = (
                branch_candidates[:, :-1] - target_future.unsqueeze(2)
            ).float().square().mean(dim=-1)
            if valid_next_token_mask is None:
                valid = torch.ones(batch, time - 1, device=hidden.device, dtype=torch.bool)
            else:
                if valid_next_token_mask.shape != (batch, time - 1):
                    raise ValueError("valid_next_token_mask must have shape [batch, time - 1]")
                valid = valid_next_token_mask.to(device=hidden.device, dtype=torch.bool)
            if valid.any():
                mask = valid.unsqueeze(-1).to(per_branch_error.dtype)
                denom = valid.sum().to(per_branch_error.dtype)
                best_error = per_branch_error.min(dim=-1).values
                best_loss = (best_error * valid.to(best_error.dtype)).sum() / denom
                risk_loss = (
                    F.smooth_l1_loss(branch_risk[:, :-1], per_branch_error.detach(), reduction="none")
                    * mask
                ).sum() / (denom * self.config.counterfactual_branches)
                value_loss = (
                    F.smooth_l1_loss(branch_value[:, :-1], -per_branch_error.detach(), reduction="none")
                    * mask
                ).sum() / (denom * self.config.counterfactual_branches)
                counterfactual_loss = best_loss + 0.1 * risk_loss + 0.1 * value_loss

        # Feedback is explicit and only changes the returned session state.
        # Clone the previous state before this call to retain a rollback point.
        fast_left = state.fast_left.clone()
        fast_right = state.fast_right.clone()
        fast_cursor = state.fast_cursor.clone()
        fast_update_count = state.fast_update_count.clone()
        if predicted_outcome is not None:
            context = F.normalize(working.mean(dim=1).detach().float(), dim=-1, eps=1e-6)
            error = (observed_outcome - predicted_outcome).detach().float()
            error_norm = torch.linalg.vector_norm(error, dim=-1, keepdim=True).clamp_min(1e-8)
            bounded_error = error * (
                self.config.max_fast_update_norm / error_norm
            ).clamp(max=1.0)
            update = bounded_error * self.config.fast_learning_rate
            update_norm = torch.linalg.vector_norm(update, dim=-1, keepdim=True).clamp_min(1e-8)
            update = update * (
                self.config.max_fast_update_norm / update_norm
            ).clamp(max=1.0)
            fast_left[batch_index, :, fast_cursor] = context.to(fast_left.dtype)
            fast_right[batch_index, fast_cursor, :] = update.to(fast_right.dtype)
            fast_cursor = (fast_cursor + 1) % self.config.fast_rank
            fast_update_count = fast_update_count + 1

        next_state = CognitiveSessionState(
            homeostasis=current_homeostasis.detach(),
            identity=identity.detach(),
            attention_focus=prior_focus.detach(),
            attention_accumulator=attention_accumulator.detach(),
            attention_weight_sum=attention_weight_sum.detach(),
            attention_weighted_log_sum=attention_weighted_log_sum.detach(),
            attention_count=attention_count.detach(),
            event_vectors=event_vectors.detach(),
            event_valence=event_valence.detach(),
            event_cursor=event_cursor.detach(),
            event_count=event_count.detach(),
            actor_beliefs=actor_beliefs.detach(),
            actor_active=actor_active.detach(),
            fast_left=fast_left.detach(),
            fast_right=fast_right.detach(),
            fast_cursor=fast_cursor.detach(),
            fast_update_count=fast_update_count.detach(),
        )
        next_state.validate(self.config, batch_size=batch, device=hidden.device)
        diagnostics = CognitiveDiagnostics(
            homeostasis=homeostasis_trace_tensor,
            valence=valence_trace_tensor,
            drives=drives_trace_tensor,
            novelty=torch.stack(novelty_trace, dim=1),
            surprise=torch.stack(surprise_trace, dim=1),
            attention_entropy=torch.stack(entropy_trace, dim=1),
            attention_stuck=torch.stack(stuck_trace, dim=1),
            branch_scores=branch_scores,
            selected_branch=selected_branch,
            actor_beliefs=actor_beliefs,
            counterfactual_loss=counterfactual_loss,
            social_prediction_loss=social_prediction_loss,
        )
        return focused, next_state, diagnostics
