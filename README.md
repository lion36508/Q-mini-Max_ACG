# Q-mini Max — Adaptive Cognitive Intelligence Research

**Project:** Q-mini Max (ACG)  
**Full-model target:** one integrated **approximately 2-billion-parameter (2B) cognitive model**  
**Current stage:** research-code migration and architecture specification  
**License:** Apache-2.0 for the migrated Q-mini_QPR code and original project material, subject to the notices in `LICENSE` and each upstream artifact.

Q-mini Max is an open research-engineering project exploring a compact, recurrent, memory-centric AI system that can learn from observations and experience, maintain useful state, reason over structured problems, plan bounded actions, and communicate through a carefully separated language interface.

The goal is to build and measure one coherent cognitive model—not to assemble multiple autonomous agents. A second agent is explicitly out of scope for the first model and will only be considered later if experiments demonstrate a real need.

> **Research status, not a capability claim:** this repository now contains migrated Q-mini_QPR research code, tests, notebooks and technical documents. The 2B Q-mini Max is the final target. 10M is the engineering test-bed, 50M an integration checkpoint and 500M a scaling checkpoint—not the final model. There is no claim of AGI, consciousness, human-level ability, superiority to frontier models, or production readiness.

## What we are building first

### EVO-Core 50M — the first integrated model

The first milestone is a single approximately 50M-parameter model with a modular but jointly trained cognitive architecture:

1. **Sensory interface:** text first, with extensible image/audio encoders and a shared latent interface. External environment, sensors and actuators remain outside the brain package.
2. **Hybrid cognitive cortex:** causal recurrent/Delta-SSM processing, a bounded workspace for selected global interactions, and explicit state/reset semantics. Attention-free Q-mini_QPR components remain separate candidates and are not silently mixed with workspace-attention experiments.
3. **Dual-speed memory:** fast, caller-owned recurrent/working state plus bounded episodic retrieval and a separately managed long-term memory store. Storage capacity is not treated as model capacity; retrieval quality and latency must be measured.
4. **Learning and regulation:** prediction-error learning, confidence/uncertainty estimates, bounded plasticity, conflict monitoring and evidence-based correction. Any “fear/risk” signal is a reversible safety/risk estimate—not an immutable survival drive.
5. **World model and planner:** a learned latent transition model and bounded System-2-style rollouts, with uncertainty-aware stopping and explicit compute budgets.
6. **Language bridge:** a controlled interface over internal representations. Language generation must not be mistaken for proof that the underlying system has acquired a skill.

The first model must have a parameter-count report generated from the actual instantiated configuration. “50M” is a target until that report is committed.

## Research carried forward from Q-mini_QPR

The migration brings forward the existing implementation and its tests, including:

- Q-mini / QZ1 causal recurrent model and training components;
- five-symbol quantization, group scales and base-5 reference packing;
- Delta-rule memory, Block-Cayley-Delta and affine-scan correctness references;
- multi-pole memory and sparse memory-bank experiments;
- exact integer/Fraction scratchpad and typed arithmetic-controller interfaces;
- dendritic processing, neuromodulation and conflict monitoring;
- Sheaf consistency, Kuramoto phase-binding and contact-dynamics experiments;
- episodic/Hopfield-style retrieval and explicit SWR/Fisher sleep-consolidation tools;
- cognitive planning, trace verification, tokenizer/data tooling and checkpoint utilities;
- Google Colab notebooks, benchmarks, tests, CI and research documentation.

These are **research components at different maturity levels**. A component being present in the repository does not mean it is integrated into EVO-Core, trained, fast, or proven beneficial. The migration ledger and QZ1 V2 isolation contract identify what is reusable, what remains experimental, and what must be independently validated.

## Parameter and quantization discipline

The Q-mini_QPR baseline uses the five-symbol codebook `{-1.5, -0.5, 0, +0.5, +1.5}` in its current reference track. A separate EVO design proposal has also discussed `{-1, -0.5, 0, +0.5, +1}`. These are different codebooks: they must have distinct format/version identifiers and must never be silently interchanged.

Base-5 packing figures are theoretical weight-payload estimates, not total RAM or runtime footprints. Embeddings, normalization, gates, metadata, optimizer states, activations, caches and allocator overhead must be counted separately. Discrete weight values can sometimes turn a weight operation into additions/subtractions or shifts, but this does **not** establish a universal multiplication-free model.

## Development principles

- **One model first:** EVO-Core 50M is the first deliverable; no second agent in this phase.
- **Brain / environment separation:** the brain owns model state and inference; tools, simulator, device and external environment are separate adapters.
- **Correctness before speed:** simple reference equations, CPU tests and numeric cross-checks define expected behavior.
- **Independent versioning:** quantizer, archive format, tokenizer, model configuration and checkpoint each carry explicit versions/fingerprints.
- **No silent checkpoint migration:** validate architecture, tensor manifest, provenance and checksum before loading or promoting weights.
- **Evidence over claims:** publish parameter counts, held-out results, latency, memory, energy and failure cases with reproducible commands.
- **Safe autonomy:** no self-preservation objective, shutdown resistance, self-replication, unbounded tool use or action outside explicit authorization.
- **Open collaboration:** welcome mathematical reviews, alternative architectures, baselines, kernels, tests, data audits and reproducibility reports.

## Repository map

| Path | Purpose |
|---|---|
| `src/qmini/` | Standalone numeric Brain interfaces and predictive learning components |
| `src/qz1/` | QZ1/Q-mini causal model, memory, cognitive runtime and language components |
| `src/qz1_training/` | Separate training, trace verification, checkpoint and consolidation utilities |
| `models/QZ1-V2/` | Independently namespaced QZ1 V2 experimental track |
| `docs/EVO_BRAIN_50M_SPEC.md` | First-model specification and acceptance gates |
| `docs/MIGRATION_FROM_Q_MINI_QPR.md` | Migration inventory, exclusions and provenance |
| `docs/ROADMAP.md` | Stage-gated development plan |
| `colab/` | Historical and experimental Colab notebooks; inspect each notebook before running |
| `scripts/` | Build, data preparation, training and checkpoint utilities |
| `tests/` | Unit, numerical, causal, checkpoint and integration tests |
| `benchmarks/` | Task definitions and benchmark helpers |

## Quick start — inspect and run the reference tests

Use Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --no-deps .
python -m unittest discover -s tests -v
```

Optional PyTorch components:

```bash
python -m pip install '.[torch]'
```

Optional tokenizer support:

```bash
python -m pip install '.[tokenizers]'
```

The migrated root package is a research reference, not a trained assistant. Some tests require optional dependencies; follow the relevant project extras and CI workflow. Do not interpret random initialization or notebook smoke tests as model-quality evaluation.

## How researchers can help

We welcome contributions in these areas:

- **Architecture review:** challenge the 50M budget, recurrent/workspace split, state design and module interfaces.
- **Mathematics:** independently verify Delta/Cayley updates, affine scans, quantization error bounds and memory stability.
- **Implementation:** CPU reference kernels, GPU/TPU kernels, profiling, deterministic checkpoints and safe data tooling.
- **Evaluation:** matched-size baselines, language and reasoning tasks, retrieval under distractors, long-context tests, ablations and negative results.
- **Data governance:** source provenance, licensing, English data quality, privacy review, deduplication and contamination audits.
- **Documentation:** clear diagrams, reproducible examples, model cards, setup guides and issue triage.

Before proposing a new module, please include its hypothesis, mathematical/interface contract, parameter and compute cost, expected failure modes, baselines, tests and an ablation plan. See [CONTRIBUTING.md](CONTRIBUTING.md) and open a [research proposal](.github/ISSUE_TEMPLATE/research_proposal.md).

## Roadmap

1. Preserve and audit the migrated research foundation.
2. Freeze the EVO-Core 50M interface and parameter ledger.
3. Implement and test the integrated model without claiming training completion.
4. Establish approved English datasets, tokenizer fingerprints and reproducible training.
5. Train on GPU/TPU where the backend is verified; retain CPU reference and setup paths.
6. Evaluate held-out language, memory, planning, safety and efficiency tasks.
7. Only then consider scaling toward 500M and approximately 2B parameters.

See [the full roadmap](docs/ROADMAP.md) and [the 50M specification](docs/EVO_BRAIN_50M_SPEC.md).

## Upstream provenance

The active source snapshot was migrated from [lion36508/Q-mini_QPR](https://github.com/lion36508/Q-mini_QPR), source commit `bd89ae3d9e3ef87dc6dda347b70f436f77188ff1`. The duplicated historical `models/QZ1-V1-FROZEN/` subtree was not copied again; the active root implementation and the separate `models/QZ1-V2/` track were retained. The source repository remains unchanged.

**This is a migration and research foundation—not a finished 50M checkpoint.**

## New research direction: consciousness, intelligence and speed

Q-mini Max will use the brain as an inspiration, not a limit or a literal blueprint. The project now has two dedicated research programs:

- [Consciousness research program](docs/CONSCIOUSNESS_RESEARCH_PROGRAM.md): separates task awareness, global access, metacognition and phenomenal consciousness; compares competing scientific theories and requires falsifiable tests. The project does not claim that a model is conscious.
- [Performance and energy architecture](docs/PERFORMANCE_AND_ENERGY_ARCHITECTURE.md): specifies fast and adaptive execution regimes, hardware-specific optimization and a mandatory latency/throughput/energy scoreboard.

The intent is to preserve useful biological ideas—recurrent processing, distributed specialization, prediction, memory and plasticity—while using digital advantages such as exact arithmetic, explicit large external storage, high-throughput parallel compute and reproducible resets. We will optimize measurable bottlenecks instead of assuming the brain has a simple unused intelligence reserve that only needs more energy.


## Hybrid Super-Brain 10M engineering prototype

A first runnable **10.14M-parameter test-bed** is available under [`prototypes/hybrid_super_brain_10m/`](prototypes/hybrid_super_brain_10m/README.md). It explores causal GQA/SDPA, exact SQLite-backed episodic key-value storage, a rational information-value gate, bounded 1–4-step latent refinement, exact arithmetic and optional five-symbol fake quantization.

The prototype includes unit tests, a CPU smoke test, a latency benchmark and a [Google Colab notebook](prototypes/hybrid_super_brain_10m/colab/Hybrid-Super-Brain-10M-Smoke-Test.ipynb). It is an **untrained engineering test-bed**, not the main model and not a consciousness claim. The project’s first full model target remains the single integrated EVO-Core 50M. See the prototype README for limitations and reproducible commands.


## 2B Neural Physics Stack

The final Q-mini Max target is approximately **2B parameters**. Its proposed architecture combines fixed-window causal attention, indexed Top-K episodic retrieval, a bounded global workspace, predictive/event-driven conditional compute, versioned five-symbol low-bit weights, fast context-local plasticity, exact arithmetic and a causal world model.

Compute-in-memory and neuromorphic silicon are future hardware co-design targets, not capabilities of the current GPU prototype. See [Q-mini Max 2B — Neural Physics and Energy Architecture](docs/QMINI_MAX_2B_PHYSICS_STACK.md). Theoretical savings from different layers must not be multiplied as if they were independent.


## Autonomous Neural Workspace (ANW)

Q-mini Max's 2B cognitive architecture has a dedicated [ANW integration contract](docs/AUTONOMOUS_NEURAL_WORKSPACE.md). It defines prompt-free latent System-2 refinement, a competitive global workspace, predictive-residual/self-state monitoring, salience-gated episodic retrieval and a scheduled, budget-bounded idle heartbeat.

The contract also identifies required corrections before implementation: dense masking is not sparse attention; Top-K after a full memory scan is not sublinear retrieval; confidence needs calibration; exact source records must never be overwritten by vector consolidation; and heartbeat must be explicitly scheduled and budgeted. ANW is a functional cognitive architecture proposal, not a consciousness claim.
