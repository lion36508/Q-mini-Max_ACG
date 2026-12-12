# Q-mini Max — Adaptive Cognitive Intelligence Research

**Project:** Q-mini Max (ACG)  
**Full-model target:** one integrated **approximately 2-billion-parameter (2B) cognitive model**  
**Current stage:** migrated research foundation plus CPU-CI-tested 10M ANW-integrated prototype; no trained Q-mini Max checkpoint  
**License:** Apache-2.0 for the migrated Q-mini_QPR code and original project material, subject to the notices in `LICENSE` and each upstream artifact.

Q-mini Max is an open research-engineering project exploring a compact, recurrent, memory-centric AI system that can learn from observations and experience, maintain useful state, reason over structured problems, plan bounded actions, and communicate through a carefully separated language interface.

The goal is to build and measure one coherent cognitive model—not to assemble multiple autonomous agents. A second agent is explicitly out of scope for the first model and will only be considered later if experiments demonstrate a real need.

> **Research status, not a capability claim:** this repository contains migrated Q-mini_QPR research code, tests, notebooks and documents, plus a separately namespaced 10M Hybrid Super-Brain/ANW engineering prototype. The 10M prototype is untrained and has only CPU correctness/CI evidence. EVO-Core 50M remains the first intended integrated model, 500M a conditional scaling checkpoint, and approximately 2B the final research target. There is no claim of AGI, consciousness, human-level ability, superiority to frontier models, or production readiness.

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

- [PLCA research specification](docs/PLCA_RESEARCH_SPEC.md): proposes a shared trajectory objective and provides an isolated mathematical reference for event gating, delta fast memory, damped latent dynamics and counterfactual branch weighting. PLCA remains a hypothesis and test program; the reference is not integrated into EVO-Core 50M and makes no consciousness or energy-saving claim.

## PLCA-Omega NumPy-only reference

An isolated [PLCA-Omega NumPy prototype](prototypes/plca_omega_numpy/README.md) now tests seven bounded, biology-inspired control ideas: neuromodulator scalars, verified reflex caching, fail-closed evidence gating, actor-conditioned state, explicit sleep/pruning, curiosity requests and a small two-phase Equilibrium Propagation oracle. It is a vector sandbox, not a trained language model or part of EVO-Core 50M. See the [engineering contract and acceptance gates](docs/PLCA_OMEGA_NUMPY_SPEC.md). Its unit suite does not prove energy savings, hallucination elimination, human-like cognition or consciousness.



## Hybrid Super-Brain 10M engineering prototype

A **10.14M-parameter base test-bed** is available under [`prototypes/hybrid_super_brain_10m/`](prototypes/hybrid_super_brain_10m/README.md). It explores causal GQA/SDPA, exact SQLite-backed key-value storage, a rational memory gate, bounded latent refinement, exact arithmetic and optional five-symbol fake quantization.

The prototype now also contains an optional **single-model ANW path** (`HybridConfig(enable_anw=True)`): local causal sequence processing, per-session global workspace state, bounded episodic recall, per-token self/workspace traces and resumable rolling KV cache are part of the same language-model forward pass, using one token embedding and one language output head. It does not add a second dialogue agent. The ANW-enabled instance has more parameters than the 10.14M base; measure its actual count with `parameter_count()` rather than reusing the base count.

The base default keeps ANW disabled for backward compatibility. Both the base prototype and ANW-enabled path have CPU tests and a successful GitHub CI run; the current prototype remains **untrained**. The [Colab notebook](prototypes/hybrid_super_brain_10m/colab/Hybrid-Super-Brain-10M-Smoke-Test.ipynb) has not yet been validated on a hosted GPU runtime. This test-bed is not the 50M EVO-Core model, not Q-Mini-LDL, and not a consciousness claim. See the [prototype README](prototypes/hybrid_super_brain_10m/README.md) for limits and commands.


## 2B Neural Physics Stack

The final Q-mini Max target is approximately **2B parameters**. Its proposed architecture combines fixed-window causal attention, indexed Top-K episodic retrieval, a bounded global workspace, predictive/event-driven conditional compute, versioned five-symbol low-bit weights, fast context-local plasticity, exact arithmetic and a causal world model.

Compute-in-memory and neuromorphic silicon are future hardware co-design targets, not capabilities of the current GPU prototype. See [Q-mini Max 2B — Neural Physics and Energy Architecture](docs/QMINI_MAX_2B_PHYSICS_STACK.md). Theoretical savings from different layers must not be multiplied as if they were independent.


## Autonomous Neural Workspace (ANW)

The [ANW integration contract](docs/AUTONOMOUS_NEURAL_WORKSPACE.md) is the design specification for the cognitive workspace research direction. A **first untrained executable prototype** is now available inside the 10M Hybrid Super-Brain test-bed and passes CPU CI. Implemented/tested pieces include per-session save/load and isolation, chunk-resumable local causal attention, exact-payload episodic recall with provenance and deletion, Top-K specialist workspace routing, optional one-model language fusion, bounded latent ticks and an auxiliary workspace prediction-residual loss.

Important limits remain: attention is an unfused reference kernel, retrieval is a hard-capped CPU (O(Md)) scan rather than an indexed/ANN backend, prediction residual is not full variational free energy, confidence/world-model heads are not trained or calibrated on real task data, and there is no production scheduler or 50M/500M/2B integration yet. The prototype’s passing tests establish implementation correctness on those fixtures—not task quality, speed, energy savings, consciousness or readiness to scale.


## SECE-Ω Apex engineering package

The original `prototypes/sece_omega_core/` reference remains preserved. A separate installable package now lives in `src/sece/` and adds explicit state contracts, five-symbol quantization/archive tools, an integer pair-LUT reference, dual-form wave dynamics, Cl(3,0) mixing, chunked null-space plasticity, local emergency attention, four-stream Sinkhorn fusion, routed attractors, sheaf consistency, exact arithmetic, workspace services and a small byte-language engine.

This is an engineering expansion, **not** a trained 2.02B model or a claim of Transformer superiority. See [implementation status](docs/SECE_OMEGA_APEX_IMPLEMENTATION_STATUS.md), [mathematical contracts](docs/SECE_OMEGA_APEX_MATH.md), and the [2.02B budget/math verifier](prototypes/sece_omega_core/SECE_OMEGA_2B_MATH_VERIFICATION.md).

With PyTorch installed, run the reference tests using:

```bash
python -m pip install -e '.[torch]'
python -m unittest discover -s tests -p 'test_sece_apex.py' -v
```

Training entry point: `scripts/train_sece_byte.py` (requires a locally supplied, licensed corpus). Smoke benchmark: `benchmarks/sece_apex_smoke.py`. GPU/TPU kernel speed, energy, and trained task quality remain unverified.


## SECE-Ω Apex model completion (current development)

The model-only implementation is being expanded in `src/sece/`:
- 3:1 fast/cognitive macro-block schedule and chunked 64-step wave GEMM training path.
- Byte, 16×16 glyph, aligned acoustic-feature and typed-AST encoders.
- Caller-owned session memory, recursive self-model, functional interoception, somatic integrity controls and ANW.
- Stage-1 byte+MTP-4 and Stage-2 objective composition.
- Exact 10M/35M/2.02B budget helpers and a zero-allocation 2.02B meta shape graph.

See [master blueprint](docs/SECE_OMEGA_APEX_BLUEPRINT.md), [implementation status](docs/SECE_OMEGA_APEX_IMPLEMENTATION_STATUS.md), and [math contracts](docs/SECE_OMEGA_APEX_MATH.md).

The executable `SECEOmegaEngine` is a small-width reference. `SECEApexShapeGraph` verifies flagship parameter shapes only; it is not a production forward graph or trained model. The external code/physics/adversarial/lifetime environments remain deferred.


### Latest model-only increment

The model reference now applies entropy-weighted fixed four-byte patching before its byte embeddings. Exact landmark payloads are stored per caller session with SHA-256 verification; top-8 vector candidate retrieval returns the original bytes and supplies an embedding-derived context to the model. The session also carries analytical elapsed-time homeostasis and a bounded event-memory service.

These are reference components: landmark candidate selection still scans the stored records, not an O(1) index; the exact 2.02B executable forward graph and real training checkpoint remain future engineering gates.


### Session memory persistence

Use `save_session_state(path, state)` and `load_session_state(path)` to atomically persist caller-owned recurrent state, fast weights, self/ANW state, exact landmark payloads, hashes and Hawkes events. The loader uses PyTorch `weights_only=True` and validates the session format and landmark checksums. Keep these files private to their session; never load untrusted serialized files.


### JEPA world-model and evidence-weighted belief interfaces

`SECEOmegaEngine.forward(..., world_action=..., next_observation_target=...)` optionally returns a JEPA-style latent prediction loss. `predict_counterfactual` accepts candidate latent interventions, but does not execute them. `update_world_target` performs an explicit EMA update. `update_social_beliefs` applies finite, evidence-weighted posterior updates rather than accepting statements as ground truth.


### Executable 35M Transformer opponent

`baselines/transformer_matched.py` contains a conventional causal raw-byte Transformer with tied embedding/output weights. Its default parameter count is **35,000,248** and its tests verify causal masking. It is a baseline implementation only; neither this opponent nor an executable 35M SECE flagship graph has been trained for a matched benchmark yet.


### Reproducible Stage-1 trainer

Run `python scripts/train_sece_byte.py --data /path/to/corpus.txt --output runs/sece-dev`. The trainer splits a validation tail automatically (or accepts `--validation-data`), uses the shared MTP-4 objective, checks finite loss/gradients, and writes atomic `latest.pt` and `best.pt` checkpoints. Resume with `--resume runs/sece-dev/latest.pt`; corpus hashes and core model/training settings are checked before continuing. The trainer operates on the small-width engine only, not the 2.02B flagship graph.


### Five-symbol training schedule

The small SECE engine converts its ordinary Linear leaves to STE-capable `FiveSymbolLinear` modules. Stage-1 training enables a soft-to-hard blend during the first 10% of total steps and keeps hard five-symbol forward weights afterwards. This is training-time fake quantization; the pair-LUT and packed archive remain separate inference/export paths.


The Stage-1 trainer now enables the five-symbol STE quantization schedule (0→hard over the first 10% of steps). Inference/export must restore the trained schedule explicitly with `model.set_quantization_schedule(step, total_steps, enabled=True)`; saved state-dicts do not secretly toggle the quantizer.


### Reasoning and integrity controls

The model exposes deterministic rational arithmetic, exact finite-difference rule discovery, evidence-weighted belief updates, risk-limited safe-action scoring and a guarded consolidation hook that rolls back if an anchor metric regresses. The somatic budget is bounded to 1–8 internal steps; urgency or patience can raise the budget, while severe integrity threat can freeze fast-memory writes.


### Emergency bridge is grouped-query attention

The detachable emergency bridge now uses a 4:1 query-to-key/value head ratio (16 Q heads / 4 KV heads at (d=2048)), a causal sliding window, and a persistent homotopy alpha buffer. The alpha control is not counted as a trainable parameter, so the q/k/v/o matrix count matches the flagship ledger. Streaming mode still requires a persisted KV cache; it refuses to use an enabled bridge without one.


### Streaming GQA cache and session migration

The emergency GQA bridge now has an incremental streaming API. The model stores only the compact KV-head cache per bridge layer in `SECEState` (bounded to the last window minus one positions), carries it across chunks, and persists it through atomic session save/resume. Session-state format v2 adds these cache maps and migrates format-v1 checkpoints by initializing empty caches.


### Replay memory and sleep rollback

`SECEOmegaEngine.remember_replay(...)` appends bounded, SHA-256-protected experience records to a caller-owned session. `verified_replay_records(...)` returns only valid records. The v3 session checkpoint saves replay data together with GQA caches and landmark/Hawkes memory; v1/v2 session schemas migrate to v3 with an empty replay buffer. Sleep/consolidation updates remain caller-supplied and are committed only when the anchor metric stays within tolerance.


Pair-LUT caches are stored as persistent buffers in the module state-dict. Loading a prepared export into a fresh `FiveSymbolLinear` resizes the buffers before strict state restoration and checks the saved group-size/feature metadata before inference.
