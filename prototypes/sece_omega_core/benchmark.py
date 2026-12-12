#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Reproducible SECE-Ω core smoke benchmark (CPU/CUDA, no external dataset)."""
from __future__ import annotations

import argparse
import json
import platform
import resource
import time

import torch

from orthogonal_plasticity import OrthogonalFastWeights
from sece_omega import SECEOmegaCore


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _select_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable in this runtime")
        return torch.device("cuda")
    return torch.device("cpu")


def _rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value * 1024 if platform.system() == "Linux" else value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--plasticity-batch", type=int, default=64)
    args = parser.parse_args()
    for name in ("seq_len", "batch_size", "d_model", "iterations", "plasticity_batch"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if args.warmup < 0 or args.plasticity_batch > 64:
        raise ValueError("warmup must be >=0 and plasticity_batch <=64")
    if args.d_model * args.d_model % 64:
        raise ValueError("d_model squared must be divisible by 64")

    device = _select_device(args.device)
    torch.manual_seed(20261212)
    model = SECEOmegaCore(d_model=args.d_model, patch_window=16, wave_kernel=128).to(device).eval()
    bytes_in = torch.randint(0, 256, (args.batch_size, args.seq_len), device=device, dtype=torch.int64)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with torch.inference_mode():
        for _ in range(args.warmup):
            model(bytes_in, max_think_steps=8)
        _sync(device)
        start = time.perf_counter()
        for _ in range(args.iterations):
            output = model(bytes_in, max_think_steps=8)
        _sync(device)
        elapsed = time.perf_counter() - start

    total_bytes = args.batch_size * args.seq_len
    average_seconds = elapsed / args.iterations
    report = {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor() or "CPU",
        "torch_version": torch.__version__,
        "batch_size": args.batch_size,
        "sequence_bytes": args.seq_len,
        "d_model": args.d_model,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "forward_ms_mean": average_seconds * 1000.0,
        "byte_positions_per_second": total_bytes / average_seconds,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "process_peak_rss_bytes": _rss_bytes(),
        "mean_think_steps_used": float(output.thought.steps_used.float().mean().cpu()),
        "spectral_kernel_taps": model.wave_field.kernel_size,
        "streaming_state_elements_per_batch": (model.wave_field.kernel_size - 1) * args.d_model,
        "attention_softmax_used": False,
        "notes": "Synthetic benchmark only; latency is not energy, and CPU/GPU results are not comparable without matching hardware/settings.",
    }

    memory = OrthogonalFastWeights(args.d_model, args.d_model, max_batch=64).to(device)
    protected_seed = torch.randn(args.d_model, min(8, args.d_model), device=device)
    protected, _ = torch.linalg.qr(protected_seed, mode="reduced")
    memory.set_protected_basis(protected)
    keys = torch.randn(args.plasticity_batch, args.d_model, device=device)
    values = torch.randn(args.plasticity_batch, args.d_model, device=device)
    _sync(device)
    plastic_start = time.perf_counter()
    plasticity_report = memory.update(keys, values)
    _sync(device)
    report["one_shot_plasticity_ms"] = (time.perf_counter() - plastic_start) * 1000.0
    report["plasticity_residual_before"] = plasticity_report.residual_before
    report["plasticity_residual_after"] = plasticity_report.residual_after
    report["protected_subspace_drift"] = plasticity_report.protected_drift
    report["plasticity_cholesky_info"] = plasticity_report.cholesky_info
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
