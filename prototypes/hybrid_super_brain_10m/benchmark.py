"""Reproducible synthetic forward benchmark; this script does not measure energy."""
from __future__ import annotations
import argparse
import json
import statistics
import time
import torch
from model import HybridSuperBrain10M


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=10)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.seq_len < 2 or args.steps <= 0 or args.warmup < 0:
        parser.error("batch-size/steps must be positive, seq-len >=2, warmup >=0")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available")
    device = "cuda" if args.device == "cuda" or (
        args.device == "auto" and torch.cuda.is_available()
    ) else "cpu"
    model = HybridSuperBrain10M().to(device).eval()
    tokens = torch.randint(0, model.config.vocab_size, (args.batch_size, args.seq_len), device=device)
    times = []
    with torch.inference_mode():
        for _ in range(args.warmup):
            model(tokens)
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        for _ in range(args.steps):
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            model(tokens)
            if device == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000.0)
    result = {
        "device": device, "torch_version": torch.__version__,
        "parameter_count": model.parameter_count(), "batch_size": args.batch_size,
        "sequence_length": args.seq_len, "warmup_iterations": args.warmup,
        "measured_iterations": args.steps, "latency_ms_p50": statistics.median(times),
        "latency_ms_p95": sorted(times)[min(len(times)-1, int(0.95 * len(times)))],
        "tokens_per_second": args.batch_size * args.seq_len / (statistics.mean(times) / 1000.0),
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
        "energy_measured": False,
        "note": "Synthetic random-token forward benchmark only; no quality or energy claim.",
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
