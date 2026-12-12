# EVO-Core 50M — First Model Specification

**Project:** Q-mini Max / Adaptive Cognitive Intelligence (ACG)  
**Model:** EVO-Core 50M  
**Target size:** approximately 50,000,000 trainable parameters for an intermediate integration checkpoint  
**Scope:** one integrated Brain; no second agent in this phase  
**Status:** intermediate checkpoint only; final Q-mini Max target is approximately 2B parameters

## 1. Mission

Build one compact cognitive model that learns from temporally ordered observations and outcomes, maintains explicit recurrent and episodic state, constructs a predictive latent model of its environment, plans within bounded compute, and exposes language as an interface. The objective is measurable cognitive utility—not a claim of consciousness or guaranteed AGI.

## 2. System boundary

The Brain is a standalone model package. It must not import, own or silently execute a simulator, web browser, filesystem, phone, robot, external tool or other environment. A separate adapter supplies observations and receives proposed actions. The adapter enforces authorization, validation, rate limits and audit logging.

The Brain exposes explicit interfaces for:
- observation input and modality masks;
- recurrent state input/output;
- episode/conversation reset;
- optional episodic-memory read/write requests;
- latent predictions, uncertainty and bounded plans;
- language-bridge input/output;
- model configuration and versioned checkpoint load/save.

No hidden global session state. Independent episodes must not leak recurrent state into one another.

## 3. Candidate module layout

The figures below are architectural planning choices, not a confirmed parameter ledger. The actual count must be produced from instantiated modules and reconciled before training.

### A. Sensory encoders

Start with text. Keep image and audio encoders modular and optional until paired, licensed data and held-out tests exist. A small image path may begin with 64×64 inputs, but resolution and modality support must be recorded in the configuration. Modality-specific features map into a shared latent interface with an explicit modality/type embedding and missing-modality mask.

### B. Hybrid cognitive cortex

Candidate layout: 24 causal recurrent/Delta-SSM blocks plus 8 bounded workspace-interaction blocks. The workspace may use attention-like global exchange, while the carried-forward Q-mini_QPR attention-free Delta model remains a separate ablation candidate. This deliberate split prevents contradictory architecture claims: the Max model can evaluate a hybrid design without rewriting the legacy attention-free track.

The recurrent path must specify:
- causal update equations and tensor shapes;
- per-layer state size and dtype;
- reset and chunk-continuation semantics;
- stability/contraction constraints;
- gradient and long-sequence memory behavior.

The workspace path must specify a fixed capacity, bounded interaction cost and a strict future-information mask for sequence training.

### C. Dual-speed memory

Separate three concepts:

1. **Working/recurrent state:** fixed-size per-layer state owned by the caller; reset explicitly at episode boundaries.
2. **Episodic memory:** bounded records with timestamps, provenance, confidence, task/context metadata and retrieval scores. Use an independent retrieval index and test false matches, stale memories and deletion.
3. **Long-term external store:** optional user-managed storage, not a parameter count and not assumed to be available in every deployment. A multi-terabyte capacity is a storage roadmap hypothesis; it must not be represented as current model memory or guaranteed retrieval capacity.

Memory writes require a policy, size limit, retention/expiry behavior, data minimization and user-controlled export/deletion. High-risk or uncertain events must not become permanent truth.

### D. Learning and regulation core

Candidate mechanisms include prediction-error objectives, bounded plasticity, confidence calibration, conflict monitoring, neuromodulatory gain signals and explicit replay/consolidation. These must remain measurable algorithmic signals. “Fear” or “risk” tagging means an evidence-linked risk estimate with confidence, expiry/decay and correction—not an immutable biological drive.

Any online update must be opt-in, checkpointed, reversible and evaluated against held-out anchor data to detect catastrophic forgetting.

### E. Latent world model and bounded planner

Train a causal latent transition model to predict the next latent observation and relevant outcomes. The planner evaluates a bounded number of candidate latent rollouts, scores predicted utility/risk/uncertainty and stops when the compute budget is exhausted or confidence is inadequate.

No real-world tool action is executed by the model itself. The environment adapter must request explicit approval where needed.

### F. Language bridge

Language maps observations and internal latent context to text and maps user input back to model state. Keep the bridge separable so language loss cannot silently replace predictive, memory or planning objectives. Train on reviewed English conversational data with provenance, privacy review and held-out conversation evaluation.

## 4. Reusable Q-mini_QPR components

The migration makes the following available as candidates, not automatically accepted dependencies:

| Research area | Migrated references | Required gate |
|---|---|---|
| Delta recurrent memory | `qz1.delta_memory`, `qz1.cayley_delta`, `qz1.affine_scan`, QZ1 V2 Delta scan | Equation parity, causality, long-sequence stability, gradient tests |
| Quantization | `qz1.quantization`, `qz1.muon_5sym`, `qz1_v2.quantization` | Versioned codebook, round-trip, error and quality-vs-size tests |
| Multi-timescale memory | `powerlaw_memory`, `sparse_bank_memory`, QZ1 V2 memory modules | Capacity, recall precision, latency, state-size and forgetting tests |
| Exact arithmetic | `scratchpad`, `exact_number`, V2 parser and QMA | Oracle verification, resource limits and fail-closed parsing |
| Cognitive integration | `dendritic`, `neuromodulation`, `conflict_monitor`, `qz1_unified_manifold` | Ablation, gradient, stability and parameter-cost reporting |
| Topology / phase / contact | `sheaf_consistency`, `kuramoto_binding`, `contact_gauge` | Independent mathematical review and measured task benefit |
| Episodic replay | `swr_replay`, Hopfield cache, sleep consolidation | Bounded storage, anchor rollback and no unreviewed weight updates |
| Planning | `means_ends_planner`, agenda/controller | Bounded rollouts, uncertainty calibration and adversarial tests |

The first integrated graph must select only a small subset that fits the 50M budget and demonstrably improves a defined task. All other modules remain isolated research candidates until accepted by an ADR (architecture decision record).

## 5. Quantization and arithmetic constraints

The current QZ1 research baseline and the EVO proposal use different five-symbol sets:
- QZ1 reference: `{-1.5, -0.5, 0, +0.5, +1.5}`;
- alternate EVO proposal: `{-1, -0.5, 0, +0.5, +1}`.

Never decode one using the other's codebook. Introduce a format identifier, codebook fingerprint, scale dtype, grouping rule, symbol count and versioned round-trip test before any checkpoint/export uses quantized weights.

Discrete weights may enable add/sub/shift implementations for selected layers. Normalization, gates, state updates and other operators may still require multiplication or division. No “zero multiply” guarantee is allowed unless an end-to-end integer kernel and operation audit proves it.

## 6. Initial parameter budget

The first model must remain within approximately 50M trainable parameters. Before any training run, commit:
- exact module-by-module parameter counts;
- total trainable and non-trainable counts;
- embedding, output-head and tied-weight accounting;
- recurrent state shape and bytes per batch element;
- optimizer-state, activation and checkpoint size estimates;
- peak measured RAM/VRAM at the target batch/sequence shape.

If the chosen design exceeds budget, simplify it or explicitly revise the target through an architecture decision record. Do not silently drop a module or misreport the count.

## 7. Training curriculum

1. **Reference correctness:** random/synthetic inputs for shape, causality, gradient and state-reset tests only.
2. **Predictive pretraining:** approved temporal observations and next-latent/next-vitals targets; split strictly by source/sequence to prevent leakage.
3. **Language bridge:** reviewed English data, explicit conversation boundaries and held-out conversations.
4. **Memory tasks:** controlled associative recall, overwrite, distractors, retrieval precision and stale-memory behavior.
5. **Planning/world model:** synthetic or simulated tasks with action/outcome labels and bounded planning.
6. **Consolidation:** optional replay/sleep experiments, with immutable anchor evaluation and rollback.
7. **Integrated evaluation:** all objectives measured separately and jointly.

Every dataset needs source URL, license, pinned revision, SHA-256, processing script/version, privacy review, split definition and removal procedure.

## 8. Release acceptance gates

A 50M release candidate is not complete until all are true:
- [ ] executable config and exact parameter ledger;
- [ ] architecture and state-interface docs match code;
- [ ] CPU forward, reset, save/load and deterministic smoke tests pass;
- [ ] causality/future-leak tests pass for every sequence path;
- [ ] gradient and long-sequence tests pass;
- [ ] quantization/archive version and round-trip tests pass;
- [ ] licensed, provenance-tracked data and independent held-out splits exist;
- [ ] training loss is finite and checkpoint resume is verified;
- [ ] memory, latency, throughput and accelerator requirements are measured;
- [ ] ablations and matched baselines are published;
- [ ] safety review, model card and limitations are documented.

## 9. Safety and user control

The model must not implement shutdown avoidance, self-preservation, self-replication, unauthorized external actions or unrestricted tool execution. Persistent memory and online learning must be controllable, auditable, reversible and subject to deletion/export policies. The system should be able to report uncertainty and abstain rather than inventing a result.

## 10. Non-claims

The specification does not establish AGI, sentience, human-level intelligence, frontier parity, guaranteed learning from every mistake, constant memory independent of model dimensions, or hardware efficiency. These remain research questions requiring independent evidence.


## 11. Consciousness research objective — without unsupported claims

Q-mini Max will investigate consciousness as a scientific question, not a feature label. Distinguish task awareness, global access, metacognitive self-modeling and phenomenal subjective experience. The first three can be operationalized and tested; the fourth remains unresolved and cannot be inferred from fluent self-report, recurrence, memory or a single information-integration score.

The architecture may compare recurrent processing, global workspace, higher-order metacognition, predictive processing, temporal/episodic continuity and operational information-integration measures. Each theory must generate discriminating predictions, matched baselines and causal ablations. See [the full consciousness research program](CONSCIOUSNESS_RESEARCH_PROGRAM.md).

A classical digital implementation is the default. Quantum or other speculative physical proposals are separate research hypotheses requiring a plausible mechanism, observables and predictions that distinguish them from classical alternatives. No physics vocabulary is included without a mathematical contract and an experiment.

## 12. Performance-first, brain-inspired-but-not-brain-limited design

The brain is an inspiration, not a system to copy exactly. Its metabolic and communication constraints shaped its operating regime; the commonly cited resting energy estimate is about 20% of total body energy, but this does not imply a simple evolutionary story in which humans lost a fixed reserve of intelligence. The model should borrow hierarchical organization, local recurrence, sparse activity, prediction and plasticity while exploiting digital parallelism, exact arithmetic and explicit storage.

One shared model will support two execution regimes:
- **Fast Path:** static shapes, fused/vectorized kernels, reuse of hot state, carefully validated low precision and minimized synchronization.
- **Adaptive Path:** bounded conditional depth, selective workspace broadcast, uncertainty-guided retrieval and early exit for easy inputs.

These are runtime policies, not separate agents or separate brains. Their relative value is hardware-dependent: sparse routing can save operations but lose wall-clock speed if dispatch and memory overhead dominate. Compare sequential Delta recurrence to a parallel/chunked scan while retaining the sequential implementation as the correctness oracle.

See [Performance and Energy Architecture](PERFORMANCE_AND_ENERGY_ARCHITECTURE.md) for device targets, scoreboard and acceptance gates.

## 13. Human-inspired limitations to test and improve

Treat these as hypotheses and benchmark categories, not as a complete account of human cognition:
- working-memory interference and limited active workspace;
- serial bottlenecks in some forms of attention and decision-making;
- communication and data-movement overhead;
- forgetting, interference and catastrophic forgetting during updates;
- limited precision and uncertainty miscalibration;
- slow adaptation when experience cannot be safely consolidated.

Digital alternatives to test include larger indexed episodic stores, fast exact scratchpads, parallel branches that share one model, bounded retrieval, higher precision for critical state, replay with anchor-based rollback and explicit uncertainty calibration. Do not remove useful biological constraints blindly: limitations can sometimes provide stability, robustness or energy savings.

## 14. New acceptance gates

Before calling EVO-Core “fast,” publish hardware-tagged p50/p95 first-token and per-token latency, throughput, energy, memory, quality and matched-baseline measurements. Before describing it as implementing a consciousness theory, publish the corresponding preregistered predictions, ablations, replications and limitations. A consciousness percentage or a self-report is not acceptable evidence.


> **Project target update:** this 50M design is now an intermediate integration checkpoint, not the final model. The authoritative 2B architecture and energy plan is [Q-mini Max 2B — Neural Physics and Energy Architecture](QMINI_MAX_2B_PHYSICS_STACK.md).
