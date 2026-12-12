# Contributing to Q-mini Max

Thank you for helping build a reproducible cognitive-model research project. We welcome code, mathematics, experiments, tests, documentation, issue triage and careful negative results.

## Before opening a change

1. Read [EVO-Core 50M specification](docs/EVO_BRAIN_50M_SPEC.md), [roadmap](docs/ROADMAP.md) and [migration notes](docs/MIGRATION_FROM_Q_MINI_QPR.md).
2. Search existing issues and pull requests for related work.
3. Keep proposals small and state the research hypothesis.
4. Do not describe an untrained or unbenchmarked component as capable, faster, more efficient or integrated.

## Research proposal checklist

Every new architecture idea should include:
- the problem and falsifiable hypothesis;
- equations, shapes, assumptions and state/reset behavior;
- parameter, memory, latency and compute estimates;
- baseline and ablation plan;
- numerical, causal, gradient and failure-mode tests;
- data requirements and licensing/privacy considerations;
- a clear explanation of how it fits—or why it should remain outside—the single 50M Brain.

## Engineering rules

- Preserve the environment/Brain boundary.
- Keep CPU reference behavior and add optimized kernels only with parity tests.
- Do not break versioned checkpoint, tokenizer or quantization contracts silently.
- Never upload private datasets, user conversations, API keys, credentials or personal information.
- Do not include model checkpoints or large raw corpora in Git unless the maintainers have explicitly approved a suitable storage and licensing plan.
- Add or update tests for every behavior change.
- Record benchmark hardware, software versions, seed, dataset fingerprint and exact command.
- Use type hints, deterministic fixtures and explicit error handling.
- Keep PR scope focused and explain backwards-compatibility impact.

## Validation

At minimum, run the relevant unit tests:

```bash
python -m unittest discover -s tests -v
```

For optional features, install and test the corresponding extra (for example `.[torch]` or `.[tokenizers]`). State which tests you could not run and why. Do not hide failing tests or convert expected skips into success claims.

## Pull requests

A pull request should contain:
- concise purpose and implementation summary;
- linked issue/research proposal;
- tests and actual output;
- parameter/resource impact;
- data provenance or licensing changes;
- migration notes for configs/checkpoints/API changes;
- known limitations and follow-up work.

Respect review feedback and keep changes auditable. Thank you for contributing.


## Consciousness and performance proposals

Contributions about consciousness must distinguish functional access and metacognition from phenomenal subjective experience. Include competing theory predictions, preregistration, causal ablations, matched baselines and limits. Do not submit self-report text or a single scalar as proof of consciousness.

Performance contributions must include reproducible hardware metadata, end-to-end profiles, p50/p95 latency, throughput, memory and energy where available. Compare against a matched baseline at equal task quality. Explain sparse-routing overhead, data movement and worst-case latency; theoretical FLOP reductions alone are insufficient.
