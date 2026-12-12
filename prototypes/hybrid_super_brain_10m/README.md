# Hybrid Super-Brain 10M — PyTorch Engineering Prototype

**Role:** internal architecture and performance test-bed for Q-mini Max.  
**Primary project target remains:** one integrated EVO-Core 50M model.  
**Status:** untrained prototype; synthetic smoke tests only.

## Implemented

- Causal Grouped-Query Attention using PyTorch SDPA, RoPE and compact KV caching.
- SwiGLU feed-forward blocks and tied token embeddings.
- Shared-weight Adaptive System-2 latent refinement, bounded to 1–4 steps.
- Optional five-symbol straight-through fake quantization with QZ1 codebook `{-1.5, -0.5, 0, +0.5, +1.5}`. This is not a packed low-bit inference kernel.
- SQLite exact UTF-8 key/value Hippocampus with SHA-256 integrity checks, conflict protection and deletion.
- Rational memory gate using explicit novelty, usefulness and confidence inputs.
- Bounded exact arithmetic using `Fraction`, without `eval` or arbitrary code execution.
- Tests for causal isolation, KV-cache equivalence, gradients, memory integrity, gate policy and arithmetic.

## Default size

Default configuration: **10,144,645 trainable parameters** (actual count comes from the executable model). The exact memory bank and ALU are external tools, not neural parameters.

## Run

Python 3.10+ and PyTorch:

```bash
python -m unittest discover -s tests -v
python smoke_test.py --device auto
python benchmark.py --device auto --batch-size 1 --seq-len 128 --warmup 3 --steps 10
```

Colab notebook: [Hybrid-Super-Brain-10M-Smoke-Test.ipynb](colab/Hybrid-Super-Brain-10M-Smoke-Test.ipynb). Select GPU runtime for accelerator profiling; CPU also works for correctness.

## Limits

- Random-token smoke tests do not teach language, reasoning or fact extraction.
- Self-attention is not unlimited or perfectly reliable memory; compute and attention cost grow with context length. GQA reduces key/value-head cost but does not guarantee perfect recall.
- The 1–4 refinement count is bounded latent computation, not proof of human-like thought.
- A memory gate scores caller-provided metadata; it is not a truth detector.
- Exact storage preserves what was written, not whether the record was true.
- Five-symbol fake quantization does not yet provide a packed kernel or demonstrate faster execution.
- Benchmarks report latency and throughput, not energy. Energy needs physical power measurement.
- No consciousness, AGI, human-level or frontier-model capability claim is made.

This prototype tests a hybrid alternative to the older attention-free QZ1 path. Compare it with QZ1 and dense baselines at matched parameter count, data, context, compute and evaluation tasks before changing EVO-Core 50M.
