"""Run a reviewed tokenized-data experiment for Hybrid Super-Brain 10M.

Example:
  python train.py --manifest data/manifest.json \
    --model-config configs/anw_integrated.json \
    --train-config configs/train_gpu.json \
    --output-dir /content/drive/MyDrive/Q-mini-Max/experiments/run-001 \
    --device cuda --resume-from /content/drive/MyDrive/Q-mini-Max/experiments/run-001/last.pt
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import torch

from model import HybridConfig, HybridSuperBrain10M
from training import (
    DataManifest, PrototypeTrainer, StatefulBatcher, TrainingConfig,
    build_datasets, seed_everything,
)


def read_json(path: str | Path) -> dict:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return raw


def atomic_write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    try:
        temporary.write_text(
            json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="reviewed tokenized-data manifest JSON")
    parser.add_argument("--model-config", required=True, help="HybridConfig JSON")
    parser.add_argument("--train-config", required=True, help="TrainingConfig JSON")
    parser.add_argument("--output-dir", required=True, help="local or mounted Drive output directory")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume-from", default=None, help="trusted full training checkpoint")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (
            args.device == "auto" and torch.cuda.is_available()
        ) else "cpu"
    )

    model_values = read_json(args.model_config)
    training_values = read_json(args.train_config)
    model_config = HybridConfig(**model_values)
    training_config = TrainingConfig(**training_values)
    training_config.validate()
    if training_config.block_size > model_config.max_seq_len:
        parser.error("training block_size exceeds model max_seq_len")
    if training_config.reasoning_steps > model_config.max_reasoning_steps:
        parser.error("reasoning_steps exceeds model max_reasoning_steps")
    if model_config.enable_anw and training_config.reasoning_steps > model_config.anw_max_reasoning_ticks:
        parser.error("reasoning_steps exceeds ANW latent tick budget")

    manifest = DataManifest.load(args.manifest, verify_files=True)
    repository_root = Path(__file__).resolve().parents[2]
    revision_result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repository_root,
        check=False, capture_output=True, text=True,
    )
    source_revision = revision_result.stdout.strip() if revision_result.returncode == 0 else "unknown"
    if manifest.vocab_size != model_config.vocab_size:
        parser.error("tokenized data vocabulary does not match HybridConfig.vocab_size")
    train_dataset, validation_dataset = build_datasets(
        manifest, block_size=training_config.block_size
    )
    seed_everything(training_config.seed)
    model = HybridSuperBrain10M(model_config)
    trainer = PrototypeTrainer(
        model, training_config, device=device,
        manifest_sha256=manifest.manifest_sha256,
        tokenizer_sha256=manifest.tokenizer_sha256,
        source_revision=source_revision,
    )
    batcher = StatefulBatcher(
        train_dataset, batch_size=training_config.batch_size,
        seed=training_config.seed,
    )
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.resume_from:
        trainer.load_checkpoint(args.resume_from, batcher=batcher)
    elif (output_dir / "last.pt").exists():
        parser.error("last.pt exists; pass --resume-from explicitly or use a new output directory")

    started = time.time()
    best_validation = trainer.best_validation_loss
    consecutive_skips = 0
    print(json.dumps({
        "event": "training_started",
        "device": str(device),
        "source_revision": source_revision,
        "torch_version": torch.__version__,
        "parameter_count": model.parameter_count(),
        "model_config": asdict(model_config),
        "training_config": asdict(training_config),
        "dataset_name": manifest.dataset_name,
        "dataset_license": manifest.dataset_license,
        "dataset_revision": manifest.dataset_revision,
        "tokenizer_sha256": manifest.tokenizer_sha256,
        "manifest_sha256": manifest.manifest_sha256,
        "train_blocks": len(train_dataset),
        "validation_blocks": len(validation_dataset),
        "training_status": "experiment_not_yet_trained",
    }, indent=2), flush=True)

    while trainer.global_step < training_config.max_steps:
        metrics = trainer.train_step(batcher)
        if not metrics["optimizer_step_applied"]:
            consecutive_skips += 1
            if consecutive_skips > 20:
                raise FloatingPointError("more than 20 consecutive optimizer steps were skipped")
            continue
        consecutive_skips = 0
        step = trainer.global_step
        event = {"event": "train_step", **metrics}
        if training_config.eval_every and step % training_config.eval_every == 0:
            validation = trainer.evaluate(
                validation_dataset, batch_size=training_config.batch_size
            )
            event.update(validation)
            if validation["validation_loss"] < trainer.best_validation_loss:
                trainer.best_validation_loss = validation["validation_loss"]
                best_validation = trainer.best_validation_loss
                trainer.save_checkpoint(output_dir / "best.pt", batcher=batcher)
                # Keep last.pt's embedded best metric current, even when
                # save_every and eval_every are not aligned.
                trainer.save_checkpoint(output_dir / "last.pt", batcher=batcher)
        print(json.dumps(event, allow_nan=False), flush=True)
        if training_config.save_every and step % training_config.save_every == 0:
            trainer.save_checkpoint(output_dir / "last.pt", batcher=batcher)

    final_validation = trainer.evaluate(
        validation_dataset, batch_size=training_config.batch_size
    )
    if final_validation["validation_loss"] < trainer.best_validation_loss:
        trainer.best_validation_loss = final_validation["validation_loss"]
        trainer.save_checkpoint(output_dir / "best.pt", batcher=batcher)
    best_validation = trainer.best_validation_loss
    trainer.save_checkpoint(output_dir / "last.pt", batcher=batcher)
    summary = {
        "training_status": "experiment_run_completed",
        "trained_general_assistant": False,
        "global_step": trainer.global_step,
        "parameter_count": model.parameter_count(),
        "elapsed_seconds": time.time() - started,
        "device": str(device),
        "source_revision": source_revision,
        "final_validation": final_validation,
        "best_validation_loss_seen": (
            best_validation if math.isfinite(best_validation) else None
        ),
        "checkpoint": str((output_dir / "last.pt").resolve()),
        "manifest_sha256": manifest.manifest_sha256,
        "tokenizer_sha256": manifest.tokenizer_sha256,
        "note": "A completed optimization run is not proof of assistant quality; inspect held-out task metrics and failure cases.",
    }
    atomic_write_json(output_dir / "run_summary.json", summary)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
