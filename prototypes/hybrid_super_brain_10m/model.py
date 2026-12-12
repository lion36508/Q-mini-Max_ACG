"""Hybrid Super-Brain 10M research prototype.

An untrained engineering test-bed: causal GQA/SDPA, bounded latent refinement,
and explicit state. Exact memory and arithmetic are separate modules.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F

if __package__:
    from .anw import ANWConfig, ANWCore, ANWSessionState, BoundedEpisodicIndex
else:
    from anw import ANWConfig, ANWCore, ANWSessionState, BoundedEpisodicIndex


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
    """Shared-weight latent refinement; runtime steps are bounded to 1..4."""
    def __init__(self, config: HybridConfig) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(config.d_model)
        self.down = nn.Linear(config.d_model, config.refinement_dim)
        self.up = nn.Linear(config.refinement_dim, config.d_model)
        self.gate = nn.Linear(config.d_model, 1)
        self.depth_controller = nn.Linear(config.d_model, config.max_reasoning_steps)

    def forward(self, x: Tensor, steps: int) -> tuple[Tensor, Tensor]:
        if not 1 <= steps <= 4:
            raise ValueError("reasoning_steps must be between 1 and 4")
        depth_logits = self.depth_controller(x.mean(dim=1))
        for _ in range(steps):
            normalized = self.norm(x)
            proposal = self.up(F.silu(self.down(normalized)))
            x = x + torch.sigmoid(self.gate(normalized)) * proposal
        return x, depth_logits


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
    ) -> HybridOutput:
        if input_ids.ndim != 2 or input_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("input_ids must be an integer tensor with shape [batch, time]")
        if input_ids.numel() == 0:
            raise ValueError("input_ids cannot be empty")
        c = self.config
        old_cache = tuple(past_key_values or ())
        if old_cache and len(old_cache) != len(self.layers):
            raise ValueError("past_key_values length must match number of layers")
        if self.anw is not None and old_cache and anw_state is None:
            raise ValueError(
                "ANW-enabled continuation requires the matching resumable anw_state"
            )
        past_len = old_cache[0][0].shape[-2] if old_cache else 0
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
        x, depth_logits = self.refinement(x, reasoning_steps)
        next_anw_state = None
        anw_diagnostics = None
        retrieved_records = None
        prediction_loss = None
        if self.anw is not None:
            if reasoning_steps > c.anw_max_reasoning_ticks:
                raise ValueError("reasoning_steps exceeds configured ANW latent tick budget")
            if anw_state is None:
                anw_state = self.anw.initial_state(
                    input_ids.shape[0], device=x.device, dtype=x.dtype
                )
            x, next_anw_state, anw_diagnostics, retrieved_records = self.anw.encode_sequence(
                x, anw_state, episodic_index=episodic_index,
                latent_ticks=reasoning_steps,
            )
            prediction_loss = torch.stack(
                [item.prediction_residual for item in anw_diagnostics], dim=1
            ).mean()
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
        elif anw_state is not None or episodic_index is not None:
            raise ValueError("anw_state/episodic_index require HybridConfig.enable_anw=True")
        logits = F.linear(self.final_norm(x), self.token_embedding.weight, self.output_bias)
        language_loss = None
        loss = None
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("labels must have the same shape as input_ids")
            if input_ids.shape[1] < 2:
                raise ValueError("at least two tokens are required for next-token loss")
            language_loss = F.cross_entropy(
                logits[:, :-1, :].contiguous().view(-1, c.vocab_size),
                labels[:, 1:].contiguous().view(-1),
            )
            loss = language_loss
            if prediction_loss is not None:
                loss = loss + c.anw_prediction_loss_weight * prediction_loss
        return HybridOutput(
            logits=logits, loss=loss,
            past_key_values=tuple(new_cache) if use_cache else None,
            depth_logits=depth_logits,
            anw_state=next_anw_state,
            anw_diagnostics=anw_diagnostics,
            retrieved_records=retrieved_records,
            language_loss=language_loss,
            prediction_loss=prediction_loss,
        )
