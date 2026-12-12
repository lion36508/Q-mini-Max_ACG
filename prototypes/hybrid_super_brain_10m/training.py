"""Deterministic tokenized-data training and strict restartable checkpoints.

This module does not download data or claim that a model is trained. The
caller supplies reviewed tokenized train/validation JSONL files and a manifest.
Only load checkpoint files from trusted sources: PyTorch checkpoints use pickle.
"""
from __future__ import annotations

from array import array
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from datetime import date
import os
from pathlib import Path
import random
import re
import sys
import warnings
from typing import Any, Optional

import torch
from torch import Tensor
from torch.utils.data import Dataset

if __package__:
    from .model import HybridConfig, HybridSuperBrain10M
else:
    from model import HybridConfig, HybridSuperBrain10M


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
IGNORE_INDEX = -100


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_hash(value: Any) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def seed_everything(seed: int) -> None:
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass(frozen=True)
class DataManifest:
    path: Path
    vocab_size: int
    pad_token_id: int
    dataset_name: str
    dataset_source: str
    dataset_revision: str
    dataset_license: str
    retrieval_date: str
    privacy_review: str
    split_method: str
    tokenizer_path: Path
    tokenizer_sha256: str
    train_path: Path
    train_sha256: str
    validation_path: Path
    validation_sha256: str
    manifest_sha256: str

    @classmethod
    def load(cls, path: str | Path, *, verify_files: bool = True) -> "DataManifest":
        manifest_path = Path(path).expanduser().resolve()
        raw_bytes = manifest_path.read_bytes()
        raw = json.loads(raw_bytes.decode("utf-8"))
        if raw.get("schema_version") != 1:
            raise ValueError("unsupported tokenized-data manifest schema")
        vocab_size = raw.get("vocab_size")
        pad_token_id = raw.get("pad_token_id")
        if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size <= 8:
            raise ValueError("manifest vocab_size must be an integer greater than 8")
        if not isinstance(pad_token_id, int) or isinstance(pad_token_id, bool) or not 0 <= pad_token_id < vocab_size:
            raise ValueError("manifest pad_token_id is outside the vocabulary")
        dataset = raw.get("dataset")
        if not isinstance(dataset, dict):
            raise ValueError("manifest dataset provenance section is missing")
        required_text = {
            "name": "dataset_name",
            "source": "dataset_source",
            "revision": "dataset_revision",
            "license": "dataset_license",
            "retrieval_date": "retrieval_date",
            "privacy_review": "privacy_review",
            "split_method": "split_method",
        }
        provenance: dict[str, str] = {}
        for source_key, target_key in required_text.items():
            value = dataset.get(source_key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"manifest dataset.{source_key} must be a non-empty string")
            provenance[target_key] = value.strip()
        if provenance["dataset_license"].casefold() in ("unknown", "none", "unspecified"):
            raise ValueError("dataset license must be identified before training")
        try:
            date.fromisoformat(provenance["retrieval_date"][:10])
        except ValueError as exc:
            raise ValueError("dataset retrieval_date must begin with an ISO date") from exc

        tokenizer = raw.get("tokenizer")
        if not isinstance(tokenizer, dict):
            raise ValueError("manifest tokenizer section is missing")
        tokenizer_relative = tokenizer.get("path")
        tokenizer_hash = tokenizer.get("sha256")
        if not isinstance(tokenizer_relative, str) or not tokenizer_relative.strip():
            raise ValueError("manifest tokenizer.path is invalid")
        if not isinstance(tokenizer_hash, str) or not _SHA256_RE.fullmatch(tokenizer_hash):
            raise ValueError("manifest tokenizer.sha256 must be a lowercase SHA-256")
        tokenizer_path = (manifest_path.parent / tokenizer_relative).resolve()
        if not tokenizer_path.is_file():
            raise FileNotFoundError(f"tokenizer file does not exist: {tokenizer_path}")
        if verify_files and sha256_file(tokenizer_path) != tokenizer_hash:
            raise ValueError("tokenizer file SHA-256 does not match manifest")
        files = raw.get("files")
        if not isinstance(files, dict):
            raise ValueError("manifest files section is missing")
        base = manifest_path.parent
        resolved: dict[str, tuple[Path, str]] = {}
        for split in ("train", "validation"):
            item = files.get(split)
            if not isinstance(item, dict):
                raise ValueError(f"manifest {split} file entry is missing")
            relative = item.get("path")
            expected_hash = item.get("sha256")
            if not isinstance(relative, str) or not relative.strip():
                raise ValueError(f"manifest {split} path is invalid")
            if not isinstance(expected_hash, str) or not _SHA256_RE.fullmatch(expected_hash):
                raise ValueError(f"manifest {split} SHA-256 is invalid")
            resolved_path = (base / relative).resolve()
            if not resolved_path.is_file():
                raise FileNotFoundError(f"{split} data file does not exist: {resolved_path}")
            if verify_files and sha256_file(resolved_path) != expected_hash:
                raise ValueError(f"{split} data file SHA-256 does not match manifest")
            resolved[split] = (resolved_path, expected_hash)
        if resolved["train"][0] == resolved["validation"][0]:
            raise ValueError("train and validation must be separate files")
        return cls(
            path=manifest_path,
            vocab_size=vocab_size,
            pad_token_id=pad_token_id,
            dataset_name=provenance["dataset_name"],
            dataset_source=provenance["dataset_source"],
            dataset_revision=provenance["dataset_revision"],
            dataset_license=provenance["dataset_license"],
            retrieval_date=provenance["retrieval_date"],
            privacy_review=provenance["privacy_review"],
            split_method=provenance["split_method"],
            tokenizer_path=tokenizer_path,
            tokenizer_sha256=tokenizer_hash,
            train_path=resolved["train"][0],
            train_sha256=resolved["train"][1],
            validation_path=resolved["validation"][0],
            validation_sha256=resolved["validation"][1],
            manifest_sha256=hashlib.sha256(raw_bytes).hexdigest(),
        )


class TokenizedJsonlDataset(Dataset[dict[str, Tensor]]):
    """Strict lazy JSONL dataset; indexes document chunks without retaining token tensors.

    The in-memory index stores only a byte offset and two small integers per
    block. Token IDs are decoded on demand, so RAM use does not scale with the
    total number of tokens in the corpus. Documents never share a training block.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        block_size: int,
        vocab_size: int,
        pad_token_id: int,
    ) -> None:
        if not isinstance(block_size, int) or isinstance(block_size, bool) or block_size < 2:
            raise ValueError("block_size must be an integer of at least 2")
        if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size <= 8:
            raise ValueError("vocab_size must be an integer greater than 8")
        if not isinstance(pad_token_id, int) or isinstance(pad_token_id, bool) or not 0 <= pad_token_id < vocab_size:
            raise ValueError("invalid vocabulary or pad token")
        self.path = Path(path).resolve()
        self.block_size = block_size
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id
        self.file_sha256 = sha256_file(self.path)
        # Flat unsigned-64 array: [byte_offset, token_start, token_count, ...].
        # This is substantially smaller than a Python list of Tensor pairs.
        self._blocks = array("Q")
        self.document_count = 0
        # Hash IDs in memory to reduce RAM and avoid retaining potentially
        # identifying document labels; cross-split equality remains checkable.
        self.document_ids: set[bytes] = set()

        with self.path.open("rb") as handle:
            line_number = 0
            while True:
                offset = handle.tell()
                raw_line = handle.readline()
                if not raw_line:
                    break
                line_number += 1
                if not raw_line.strip():
                    continue
                try:
                    decoded_line = raw_line.decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise ValueError(f"invalid UTF-8 on line {line_number}") from exc
                try:
                    record = json.loads(decoded_line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"invalid JSON on line {line_number}") from exc
                if not isinstance(record, dict):
                    raise ValueError(f"line {line_number} must contain a JSON object")
                document_id = record.get("document_id")
                if not isinstance(document_id, str) or not document_id.strip():
                    raise ValueError(f"line {line_number} requires a non-empty document_id")
                document_digest = hashlib.sha256(document_id.encode("utf-8")).digest()
                if document_digest in self.document_ids:
                    raise ValueError(f"duplicate document_id on line {line_number}")
                self.document_ids.add(document_digest)
                token_ids = record.get("token_ids")
                if not isinstance(token_ids, list):
                    raise ValueError(f"line {line_number} is missing token_ids list")
                if any(
                    not isinstance(token, int) or isinstance(token, bool)
                    or token < 0 or token >= vocab_size
                    for token in token_ids
                ):
                    raise ValueError(f"line {line_number} contains invalid token IDs")
                if len(token_ids) < 2:
                    continue
                self.document_count += 1
                token_start = 0
                while token_start < len(token_ids) - 1:
                    count = min(block_size, len(token_ids) - token_start)
                    if count < 2:
                        break
                    self._blocks.extend((offset, token_start, count))
                    if token_start + block_size >= len(token_ids):
                        break
                    token_start += block_size - 1

        if len(self._blocks) == 0:
            raise ValueError("dataset contains no document with at least two valid tokens")
        after = self.path.stat()
        self._indexed_size = after.st_size
        self._indexed_mtime_ns = after.st_mtime_ns
        if sha256_file(self.path) != self.file_sha256:
            raise RuntimeError("dataset file changed while its lazy index was being built")
        self.fingerprint = _canonical_hash({
            "file_sha256": self.file_sha256,
            "block_size": block_size,
            "vocab_size": vocab_size,
            "pad_token_id": pad_token_id,
            "ignore_index": IGNORE_INDEX,
            "index_schema": "lazy-jsonl-byte-offset-v1",
        })

    def __len__(self) -> int:
        return len(self._blocks) // 3

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError("dataset index must be an integer")
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("dataset index out of range")
        stat = self.path.stat()
        if stat.st_size != self._indexed_size or stat.st_mtime_ns != self._indexed_mtime_ns:
            raise RuntimeError("dataset file changed after lazy index creation")
        offset, token_start, token_count = self._blocks[index * 3:index * 3 + 3]
        with self.path.open("rb") as handle:
            handle.seek(offset)
            raw_line = handle.readline()
        try:
            record = json.loads(raw_line.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise RuntimeError("indexed dataset record became invalid") from exc
        token_ids = record.get("token_ids") if isinstance(record, dict) else None
        if not isinstance(token_ids, list):
            raise RuntimeError("indexed dataset record no longer contains token_ids")
        chunk = token_ids[token_start:token_start + token_count]
        if len(chunk) != token_count or any(
            not isinstance(token, int) or isinstance(token, bool)
            or token < 0 or token >= self.vocab_size
            for token in chunk
        ):
            raise RuntimeError("indexed dataset tokens changed after index creation")
        input_ids = torch.full(
            (self.block_size,), self.pad_token_id, dtype=torch.long
        )
        labels = torch.full(
            (self.block_size,), IGNORE_INDEX, dtype=torch.long
        )
        input_ids[:token_count] = torch.tensor(chunk, dtype=torch.long)
        labels[:token_count] = torch.tensor(chunk, dtype=torch.long)
        return {"input_ids": input_ids, "labels": labels}


class StatefulBatcher:
    """CPU-generator-backed batch order whose exact cursor can be checkpointed."""

    def __init__(self, dataset: TokenizedJsonlDataset, batch_size: int, seed: int) -> None:
        if (
            not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0
            or not isinstance(seed, int) or isinstance(seed, bool) or seed < 0
        ):
            raise ValueError("batch_size must be positive and seed a non-negative integer")
        self.dataset = dataset
        self.batch_size = batch_size
        self.generator = torch.Generator(device="cpu")
        self.generator.manual_seed(seed)
        self.epoch = 0
        self.cursor = 0
        self.order = torch.randperm(len(dataset), generator=self.generator)

    def next_batch(self, device: torch.device | str = "cpu") -> dict[str, Tensor]:
        if self.cursor >= len(self.dataset):
            self.epoch += 1
            self.cursor = 0
            self.order = torch.randperm(len(self.dataset), generator=self.generator)
        end = min(self.cursor + self.batch_size, len(self.dataset))
        indices = self.order[self.cursor:end].tolist()
        self.cursor = end
        items = [self.dataset[index] for index in indices]
        batch = {
            "input_ids": torch.stack([item["input_ids"] for item in items]),
            "labels": torch.stack([item["labels"] for item in items]),
        }
        return {key: value.to(device) for key, value in batch.items()}

    def state_dict(self) -> dict[str, Any]:
        return {
            "dataset_fingerprint": self.dataset.fingerprint,
            "dataset_size": len(self.dataset),
            "batch_size": self.batch_size,
            "epoch": self.epoch,
            "cursor": self.cursor,
            "order": self.order.clone(),
            "generator_state": self.generator.get_state().clone(),
        }

    def validate_state_dict(self, state: dict[str, Any]) -> None:
        if not isinstance(state, dict):
            raise ValueError("batcher state must be a dictionary")
        if state.get("dataset_fingerprint") != self.dataset.fingerprint:
            raise ValueError("batcher dataset fingerprint mismatch")
        if state.get("dataset_size") != len(self.dataset):
            raise ValueError("batcher dataset size mismatch")
        if state.get("batch_size") != self.batch_size:
            raise ValueError("batcher batch_size mismatch")
        order = state.get("order")
        generator_state = state.get("generator_state")
        if not isinstance(order, Tensor) or order.dtype != torch.int64:
            raise ValueError("batcher permutation is invalid")
        if order.shape != (len(self.dataset),) or order.device.type != "cpu":
            raise ValueError("batcher permutation length/device mismatch")
        if not torch.equal(torch.sort(order).values, torch.arange(len(self.dataset))):
            raise ValueError("batcher order is not a valid permutation")
        epoch, cursor = state.get("epoch"), state.get("cursor")
        if not isinstance(epoch, int) or epoch < 0:
            raise ValueError("batcher epoch is invalid")
        if not isinstance(cursor, int) or not 0 <= cursor <= len(self.dataset):
            raise ValueError("batcher cursor is invalid")
        if not isinstance(generator_state, Tensor) or generator_state.dtype != torch.uint8:
            raise ValueError("batcher generator state is missing or malformed")
        probe = torch.Generator(device="cpu")
        try:
            probe.set_state(generator_state.cpu())
        except RuntimeError as exc:
            raise ValueError("batcher generator state is invalid") from exc

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.validate_state_dict(state)
        self.generator.set_state(state["generator_state"].cpu())
        self.order = state["order"].cpu().clone()
        self.epoch = state["epoch"]
        self.cursor = state["cursor"]


@dataclass(frozen=True)
class TrainingConfig:
    max_steps: int = 1000
    batch_size: int = 8
    block_size: int = 256
    grad_accum_steps: int = 1
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    adam_eps: float = 1e-8
    warmup_steps: int = 20
    max_grad_norm: float = 1.0
    reasoning_steps: int = 1
    precision: str = "none"
    seed: int = 42
    eval_every: int = 100
    save_every: int = 100

    def validate(self) -> None:
        integer_fields = (
            self.max_steps, self.batch_size, self.block_size, self.grad_accum_steps,
            self.warmup_steps, self.reasoning_steps, self.seed, self.eval_every,
            self.save_every,
        )
        if any(not isinstance(value, int) or isinstance(value, bool) for value in integer_fields):
            raise ValueError("step counts, sizes, seed and intervals must be integers")
        float_fields = (
            self.learning_rate, self.weight_decay, self.beta1, self.beta2,
            self.adam_eps, self.max_grad_norm,
        )
        if any(
            not isinstance(value, (int, float)) or isinstance(value, bool)
            or not math.isfinite(float(value))
            for value in float_fields
        ):
            raise ValueError("optimizer settings must be finite numbers")
        if self.max_steps <= 0 or self.batch_size <= 0 or self.block_size < 2:
            raise ValueError("max_steps/batch_size must be positive and block_size >= 2")
        if self.grad_accum_steps <= 0:
            raise ValueError("grad_accum_steps must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative")
        if not 0 < self.beta1 < 1 or not 0 < self.beta2 < 1:
            raise ValueError("Adam betas must be within (0, 1)")
        if self.adam_eps <= 0 or self.max_grad_norm <= 0:
            raise ValueError("adam_eps and max_grad_norm must be positive")
        if not 0 <= self.warmup_steps < self.max_steps:
            raise ValueError("warmup_steps must be in [0, max_steps)")
        if not 1 <= self.reasoning_steps <= 4:
            raise ValueError("reasoning_steps must be in [1, 4]")
        if self.precision not in ("none", "bf16", "fp16"):
            raise ValueError("precision must be none, bf16 or fp16")
        if self.seed < 0 or self.eval_every < 0 or self.save_every < 0:
            raise ValueError("seed and evaluation/save intervals must be non-negative")


class PrototypeTrainer:
    """Minimal reproducible AdamW trainer with strict restart validation."""

    CHECKPOINT_SCHEMA = 1

    def __init__(
        self,
        model: HybridSuperBrain10M,
        config: TrainingConfig,
        *,
        device: torch.device | str,
        manifest_sha256: str,
        tokenizer_sha256: str,
        source_revision: str = "unknown",
    ) -> None:
        config.validate()
        if not _SHA256_RE.fullmatch(manifest_sha256):
            raise ValueError("manifest_sha256 must be a lowercase SHA-256")
        if not _SHA256_RE.fullmatch(tokenizer_sha256):
            raise ValueError("tokenizer_sha256 must be a lowercase SHA-256")
        if not isinstance(source_revision, str) or not source_revision.strip():
            raise ValueError("source_revision must be a non-empty string")
        self.source_revision = source_revision.strip()
        self.config = config
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but CUDA is unavailable")
        if config.precision == "fp16" and self.device.type != "cuda":
            raise ValueError("fp16 training requires CUDA; use bf16 or none on CPU")
        if config.precision == "bf16" and self.device.type == "cuda":
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("this CUDA device does not support bfloat16")
        self.model = model.to(self.device)
        self.manifest_sha256 = manifest_sha256
        self.tokenizer_sha256 = tokenizer_sha256
        self.model_config = asdict(self.model.config)
        self.model_config_sha256 = _canonical_hash(self.model_config)
        self.train_config_sha256 = _canonical_hash(asdict(config))
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            betas=(config.beta1, config.beta2),
            eps=config.adam_eps,
            weight_decay=config.weight_decay,
        )

        def schedule(step: int) -> float:
            if config.warmup_steps and step < config.warmup_steps:
                return float(step + 1) / float(config.warmup_steps)
            remaining = max(1, config.max_steps - config.warmup_steps)
            progress = min(1.0, max(0.0, (step - config.warmup_steps) / remaining))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, schedule)
        self.use_autocast = config.precision != "none"
        self.autocast_dtype = (
            torch.bfloat16 if config.precision == "bf16" else torch.float16
        )
        self.use_scaler = config.precision == "fp16"
        try:
            self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_scaler)
        except (AttributeError, TypeError):
            # Compatibility fallback for older PyTorch versions.
            self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_scaler)
        self.global_step = 0
        # Persisted across restart so resumed runs never forget their best checkpoint.
        self.best_validation_loss = math.inf

    def _autocast(self):
        if not self.use_autocast:
            return nullcontext()
        return torch.autocast(
            device_type=self.device.type,
            dtype=self.autocast_dtype,
            enabled=True,
        )

    def train_step(self, batcher: StatefulBatcher) -> dict[str, float | int | bool]:
        """Apply one optimizer step with token-count-correct gradient accumulation.

        Each micro-batch objective is a mean over its non-ignored next-token
        targets. Weighting by the number of valid targets makes accumulation
        equivalent to one concatenated batch, including uneven final batches.
        """
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        cpu_batches: list[dict[str, Tensor]] = []
        target_counts: list[int] = []
        for _ in range(self.config.grad_accum_steps):
            batch = batcher.next_batch("cpu")
            count = int(batch["labels"][:, 1:].ne(IGNORE_INDEX).sum().item())
            if count <= 0:
                self.optimizer.zero_grad(set_to_none=True)
                raise ValueError("training micro-batch contains no next-token targets")
            cpu_batches.append(batch)
            target_counts.append(count)
        total_targets = sum(target_counts)
        if total_targets <= 0:
            raise ValueError("gradient-accumulation window contains no next-token targets")

        total_loss = 0.0
        language_loss = 0.0
        prediction_loss = 0.0
        confidence_loss = 0.0
        cognitive_loss = 0.0
        social_prediction_loss = 0.0
        prediction_batches = 0
        confidence_batches = 0
        cognitive_batches = 0
        social_batches = 0
        expected_refinement_steps = 0.0
        max_refinement_steps_executed = 0

        for cpu_batch, target_count in zip(cpu_batches, target_counts):
            batch = {key: value.to(self.device) for key, value in cpu_batch.items()}
            weight = target_count / total_targets
            with self._autocast():
                output = self.model(
                    batch["input_ids"],
                    labels=batch["labels"],
                    reasoning_steps=self.config.reasoning_steps,
                )
                if output.loss is None or not torch.isfinite(output.loss):
                    self.optimizer.zero_grad(set_to_none=True)
                    raise FloatingPointError("training loss is missing or non-finite")
                scaled_loss = output.loss * weight
            if self.use_scaler:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            total_loss += float(output.loss.detach().float().cpu()) * weight
            if output.language_loss is None or not torch.isfinite(output.language_loss):
                self.optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError("language loss is missing or non-finite")
            language_loss += float(output.language_loss.detach().float().cpu()) * weight
            if output.prediction_loss is not None:
                prediction_loss += float(output.prediction_loss.detach().float().cpu()) * weight
                prediction_batches += 1
            confidence_value = getattr(output, "confidence_loss", None)
            if confidence_value is not None:
                confidence_loss += float(confidence_value.detach().float().cpu()) * weight
                confidence_batches += 1
            cognitive_value = getattr(output, "cognitive_loss", None)
            if cognitive_value is not None:
                cognitive_loss += float(cognitive_value.detach().float().cpu()) * weight
                cognitive_batches += 1
            social_value = getattr(output, "social_prediction_loss", None)
            if social_value is not None:
                social_prediction_loss += float(social_value.detach().float().cpu()) * weight
                social_batches += 1
            expected_depth = getattr(output, "expected_refinement_steps", None)
            if expected_depth is not None:
                depth_targets = expected_depth[:, :-1]
                depth_mask = batch["labels"][:, 1:] != IGNORE_INDEX
                if depth_targets.shape != depth_mask.shape:
                    raise RuntimeError("expected refinement-depth trace is not token-aligned")
                depth_mean = (
                    depth_targets * depth_mask.to(depth_targets.dtype)
                ).sum() / depth_mask.sum().to(depth_targets.dtype)
                expected_refinement_steps += float(depth_mean.detach().float().cpu()) * weight
            executed_depth = getattr(output, "refinement_steps_executed", None)
            if isinstance(executed_depth, int):
                max_refinement_steps_executed = max(max_refinement_steps_executed, executed_depth)

        if self.use_scaler:
            self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.max_grad_norm
        )
        if not torch.isfinite(torch.as_tensor(grad_norm)):
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError("gradient norm is non-finite")
        if self.use_scaler:
            old_scale = self.scaler.get_scale()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            applied = self.scaler.get_scale() >= old_scale
        else:
            self.optimizer.step()
            applied = True
        if applied:
            self.scheduler.step()
            self.global_step += 1
        self.optimizer.zero_grad(set_to_none=True)
        return {
            "global_step": self.global_step,
            "loss": total_loss,
            "language_loss": language_loss,
            "prediction_loss": prediction_loss if prediction_batches else 0.0,
            "confidence_loss": confidence_loss if confidence_batches else 0.0,
            "cognitive_loss": cognitive_loss if cognitive_batches else 0.0,
            "social_prediction_loss": social_prediction_loss if social_batches else 0.0,
            "expected_refinement_steps": expected_refinement_steps,
            "refinement_steps_executed_max": max_refinement_steps_executed,
            "gradient_accumulation_targets": total_targets,
            "grad_norm": float(torch.as_tensor(grad_norm).detach().cpu()),
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
            "optimizer_step_applied": bool(applied),
        }

    @torch.inference_mode()
    def evaluate(
        self, dataset: TokenizedJsonlDataset, *, batch_size: int = 8
    ) -> dict[str, float | int]:
        """Report token NLL/perplexity separately from auxiliary training loss."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.model.eval()
        total_language_nll = 0.0
        total_objective = 0.0
        total_prediction_loss = 0.0
        total_confidence_loss = 0.0
        total_cognitive_loss = 0.0
        total_social_prediction_loss = 0.0
        prediction_batches = 0
        confidence_batches = 0
        cognitive_batches = 0
        social_batches = 0
        total_refinement_steps = 0.0
        max_refinement_steps_executed = 0
        total_tokens = 0
        for start in range(0, len(dataset), batch_size):
            items = [dataset[i] for i in range(start, min(start + batch_size, len(dataset)))]
            batch = {
                key: torch.stack([item[key] for item in items]).to(self.device)
                for key in ("input_ids", "labels")
            }
            with self._autocast():
                output = self.model(
                    batch["input_ids"], labels=batch["labels"],
                    reasoning_steps=self.config.reasoning_steps,
                )
            if output.loss is None or not torch.isfinite(output.loss):
                raise FloatingPointError("validation objective is missing or non-finite")
            if output.language_loss is None or not torch.isfinite(output.language_loss):
                raise FloatingPointError("validation language loss is missing or non-finite")
            targets = int(batch["labels"][:, 1:].ne(IGNORE_INDEX).sum().item())
            if targets:
                total_language_nll += float(output.language_loss.detach().float().cpu()) * targets
                total_objective += float(output.loss.detach().float().cpu()) * targets
                if output.prediction_loss is not None:
                    total_prediction_loss += float(output.prediction_loss.detach().float().cpu()) * targets
                    prediction_batches += 1
                confidence_value = getattr(output, "confidence_loss", None)
                if confidence_value is not None:
                    total_confidence_loss += float(confidence_value.detach().float().cpu()) * targets
                    confidence_batches += 1
                cognitive_value = getattr(output, "cognitive_loss", None)
                if cognitive_value is not None:
                    total_cognitive_loss += float(cognitive_value.detach().float().cpu()) * targets
                    cognitive_batches += 1
                social_value = getattr(output, "social_prediction_loss", None)
                if social_value is not None:
                    total_social_prediction_loss += float(social_value.detach().float().cpu()) * targets
                    social_batches += 1
                expected_depth = getattr(output, "expected_refinement_steps", None)
                if expected_depth is not None:
                    depth_targets = expected_depth[:, :-1]
                    depth_mask = batch["labels"][:, 1:] != IGNORE_INDEX
                    if depth_targets.shape != depth_mask.shape:
                        raise RuntimeError("validation refinement-depth trace is not token-aligned")
                    depth_sum = (
                        depth_targets * depth_mask.to(depth_targets.dtype)
                    ).sum()
                    total_refinement_steps += float(depth_sum.detach().float().cpu())
                executed_depth = getattr(output, "refinement_steps_executed", None)
                if isinstance(executed_depth, int):
                    max_refinement_steps_executed = max(max_refinement_steps_executed, executed_depth)
                total_tokens += targets
        if total_tokens == 0:
            raise ValueError("validation dataset contains no next-token targets")
        mean_language_loss = total_language_nll / total_tokens
        metrics: dict[str, float | int] = {
            "validation_loss": mean_language_loss,
            "validation_perplexity": math.exp(min(mean_language_loss, 20.0)),
            "validation_objective": total_objective / total_tokens,
            "expected_refinement_steps": total_refinement_steps / total_tokens,
            "refinement_steps_executed_max": max_refinement_steps_executed,
            "validation_tokens": total_tokens,
        }
        if prediction_batches:
            metrics["validation_prediction_loss"] = total_prediction_loss / total_tokens
        if confidence_batches:
            metrics["validation_confidence_loss"] = total_confidence_loss / total_tokens
        if cognitive_batches:
            metrics["validation_cognitive_loss"] = total_cognitive_loss / total_tokens
        if social_batches:
            metrics["validation_social_prediction_loss"] = total_social_prediction_loss / total_tokens
        return metrics

    @staticmethod
    def _move_optimizer_state(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
        for state in optimizer.state.values():
            for key, value in state.items():
                if isinstance(value, Tensor):
                    state[key] = value.to(device)

    def save_checkpoint(
        self, path: str | Path, *, batcher: Optional[StatefulBatcher] = None
    ) -> None:
        destination = Path(path).expanduser()
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(destination.name + ".tmp")
        payload = {
            "schema_version": self.CHECKPOINT_SCHEMA,
            "model_config_sha256": self.model_config_sha256,
            "train_config_sha256": self.train_config_sha256,
            "manifest_sha256": self.manifest_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "source_revision": self.source_revision,
            "python_version": sys.version,
            "torch_version": str(torch.__version__),
            "model_state": {
                key: value.detach().cpu()
                for key, value in self.model.state_dict().items()
            },
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict(),
            "scaler_state": self.scaler.state_dict(),
            "global_step": self.global_step,
            "best_validation_loss": (
                float(self.best_validation_loss)
                if math.isfinite(self.best_validation_loss) else None
            ),
            "batcher_state": None if batcher is None else batcher.state_dict(),
            "python_rng_state": random.getstate(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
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

    def load_checkpoint(
        self, path: str | Path, *, batcher: Optional[StatefulBatcher] = None
    ) -> None:
        # Checkpoints contain optimizer and RNG state; only load trusted files.
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, dict) or payload.get("schema_version") != self.CHECKPOINT_SCHEMA:
            raise ValueError("unsupported or malformed trainer checkpoint")
        expected = {
            "model_config_sha256": self.model_config_sha256,
            "train_config_sha256": self.train_config_sha256,
            "manifest_sha256": self.manifest_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
        }
        for key, value in expected.items():
            if payload.get(key) != value:
                raise ValueError(f"checkpoint {key} mismatch; refusing unsafe resume")
        saved_revision = payload.get("source_revision", "unknown")
        if saved_revision != self.source_revision:
            warnings.warn(
                f"checkpoint source revision {saved_revision} differs from current "
                f"{self.source_revision}; review implementation compatibility",
                RuntimeWarning,
            )
        global_step = payload.get("global_step")
        if not isinstance(global_step, int) or isinstance(global_step, bool) or not 0 <= global_step <= self.config.max_steps:
            raise ValueError("checkpoint global_step is invalid")
        saved_best_validation = payload.get("best_validation_loss")
        if saved_best_validation is None:
            best_validation_loss = math.inf  # Backward-compatible with schema-1 checkpoints.
        elif (
            isinstance(saved_best_validation, (int, float))
            and not isinstance(saved_best_validation, bool)
            and math.isfinite(float(saved_best_validation))
            and float(saved_best_validation) >= 0.0
        ):
            best_validation_loss = float(saved_best_validation)
        else:
            raise ValueError("checkpoint best_validation_loss is invalid")
        batcher_state = payload.get("batcher_state")
        if batcher is not None:
            if not isinstance(batcher_state, dict):
                raise ValueError("checkpoint has no batcher state to resume")
            batcher.validate_state_dict(batcher_state)
        python_rng_state = payload.get("python_rng_state")
        torch_rng_state = payload.get("torch_rng_state")
        for key in ("model_state", "optimizer_state", "scheduler_state", "scaler_state"):
            if not isinstance(payload.get(key), dict):
                raise ValueError(f"checkpoint {key} is missing or malformed")
        if not isinstance(torch_rng_state, Tensor) or torch_rng_state.dtype != torch.uint8:
            raise ValueError("checkpoint CPU RNG state is invalid")
        try:
            torch.Generator(device="cpu").set_state(torch_rng_state.cpu())
            random.Random().setstate(python_rng_state)
        except (RuntimeError, TypeError, ValueError) as exc:
            raise ValueError("checkpoint random-number-generator state is invalid") from exc
        if self.device.type == "cuda" and payload.get("cuda_rng_state") is None:
            raise ValueError("checkpoint has no CUDA RNG state")
        # All provenance/cursor/RNG preconditions are checked before mutating
        # the live model, optimizer, scheduler or caller-owned batcher.
        self.model.load_state_dict(payload["model_state"], strict=True)
        self.optimizer.load_state_dict(payload["optimizer_state"])
        self._move_optimizer_state(self.optimizer, self.device)
        self.scheduler.load_state_dict(payload["scheduler_state"])
        self.scaler.load_state_dict(payload.get("scaler_state", {}))
        self.global_step = global_step
        self.best_validation_loss = best_validation_loss
        if batcher is not None:
            batcher.load_state_dict(batcher_state)
        random.setstate(python_rng_state)
        torch.set_rng_state(torch_rng_state)
        cuda_state = payload.get("cuda_rng_state")
        if self.device.type == "cuda":
            torch.cuda.set_rng_state_all(cuda_state)


def build_datasets(manifest: DataManifest, block_size: int) -> tuple[TokenizedJsonlDataset, TokenizedJsonlDataset]:
    train = TokenizedJsonlDataset(
        manifest.train_path, block_size=block_size,
        vocab_size=manifest.vocab_size, pad_token_id=manifest.pad_token_id,
    )
    validation = TokenizedJsonlDataset(
        manifest.validation_path, block_size=block_size,
        vocab_size=manifest.vocab_size, pad_token_id=manifest.pad_token_id,
    )
    overlap = train.document_ids.intersection(validation.document_ids)
    if overlap:
        raise ValueError(
            f"train/validation document leakage detected ({len(overlap)} overlapping IDs)"
        )
    return train, validation
