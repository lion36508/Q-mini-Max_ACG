"""One-step integration smoke test using synthetic random tokens only."""
from __future__ import annotations
import argparse
import json
import torch
from model import HybridSuperBrain10M
from memory import ExactHippocampus, RationalMemoryGate
from alu import ExactALU


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    device = "cuda" if args.device == "cuda" or (
        args.device == "auto" and torch.cuda.is_available()
    ) else "cpu"
    model = HybridSuperBrain10M().to(device).train()
    ids = torch.randint(0, model.config.vocab_size, (1, 16), device=device)
    out = model(ids, labels=ids, reasoning_steps=2)
    if out.loss is None or not torch.isfinite(out.loss):
        raise RuntimeError("loss is missing or non-finite")
    out.loss.backward()
    grad_ok = all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters())
    if not grad_ok:
        raise RuntimeError("non-finite gradient detected")
    decision = RationalMemoryGate().decide(novelty=0.95, usefulness=0.9, confidence=0.99)
    if not decision.accepted:
        raise RuntimeError("positive memory-gate fixture was rejected")
    with ExactHippocampus(":memory:") as bank:
        bank.put("user.favorite_color", "blue", source="smoke_test", confidence=1.0)
        record = bank.get("user.favorite_color")
        if record is None or record.value != "blue":
            raise RuntimeError("exact key-value memory round trip failed")
    answer = ExactALU().calculate("mul", 47, 38)
    if answer != 1786:
        raise RuntimeError("exact ALU arithmetic fixture failed")
    print(json.dumps({
        "status": "smoke_test_passed", "device": device,
        "torch_version": torch.__version__, "parameters": model.parameter_count(),
        "loss": float(out.loss.detach().cpu()), "finite_gradients": grad_ok,
        "memory_gate": decision.reason, "exact_memory": "passed",
        "alu_47_times_38": str(answer), "training_data": "synthetic_random_tokens_only",
        "trained_assistant": False,
    }, indent=2))


if __name__ == "__main__":
    main()
