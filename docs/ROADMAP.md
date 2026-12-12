# Q-mini Max — Research Roadmap

## Stage 0 — Migration and integrity

- [x] Identify Q-mini_QPR and Q-mini Max repositories.
- [x] Preserve the old source repository.
- [ ] Copy the active source snapshot to the migration branch.
- [ ] Verify file inventory, sizes, install metadata and license.
- [ ] Run the complete CI and record real results.
- [ ] Resolve failures before treating the migrated code as stable.

## Stage 1 — EVO-Core 50M architecture freeze

- [ ] Approve the single-Brain system boundary and explicit environment interface.
- [ ] Choose the first sensory path (text-only base or a verified multimodal subset).
- [ ] Decide recurrent Delta/SSM and workspace interaction split with ablation criteria.
- [ ] Select working, episodic and external-memory contracts.
- [ ] Set the first world-model/planner objective and compute budget.
- [ ] Publish module interfaces and architecture decision records.
- [ ] Generate an exact parameter ledger under 50M.
- [ ] Freeze config, tokenizer interface and checkpoint schema.

## Stage 2 — Correctness-first implementation

- [ ] Implement modules behind narrow typed interfaces.
- [ ] Add future-leak, reset, chunk-equivalence and state-isolation tests.
- [ ] Add finite-value, gradient, numerical stress and property tests.
- [ ] Verify memory bounds, retrieval behavior and deletion semantics.
- [ ] Keep CPU reference implementations for all optimized paths.
- [ ] Add reproducible config hashing and checkpoint compatibility checks.

## Stage 3 — Data and training pipeline

- [ ] Select approved, appropriately licensed English text and temporal data.
- [ ] Record source, exact revision, license, SHA-256, processing and privacy review.
- [ ] Create disjoint train/validation/test splits with deduplication.
- [ ] Train and fingerprint the tokenizer.
- [ ] Implement GPU training and restart-safe checkpointing; add TPU only after a dedicated backend passes tests.
- [ ] Keep data preparation, indexing and checkpoint orchestration on CPU where practical.
- [ ] Validate resume, RNG restoration, optimizer state and interrupted-write recovery.

## Stage 4 — Training and evaluation

- [ ] Predictive pretraining with held-out temporal sequences.
- [ ] English language-bridge training on reviewed conversations.
- [ ] Associative recall, overwrite, long-context and distractor tests.
- [ ] World-model prediction and bounded planning tasks.
- [ ] Safety, uncertainty calibration and abstention evaluation.
- [ ] Compare with matched-size recurrent and Transformer baselines.
- [ ] Publish full metrics, confidence intervals, resource use and failure cases.

## Stage 5 — Candidate release

- [ ] Produce a verified 50M weights-only export and model card.
- [ ] Run reproducible CPU inference and accelerator evaluation.
- [ ] Verify quantized export/decode round-trip, if quantization is enabled.
- [ ] Publish licenses, dataset cards, source fingerprints and reproduction commands.
- [ ] Mark unverified modalities and components as experimental.

## Later scaling — conditional, not promised

- **EVO-Edge 500M:** only after 50M shows reproducible utility and the training/runtime pipeline scales.
- **EVO-Flagship ~2.003B:** only after memory, data, distributed training and matched-baseline evidence justify the cost.

A second agent is not part of the roadmap's first model. Revisit only when measurable experiments show that one integrated model cannot meet a clearly defined requirement.

## Completion rule

A checkbox is marked complete only with a linked commit, test report, benchmark, data manifest or review record. Plans and notebooks are not evidence that training has happened.


## Stage 6 — Consciousness science and cognitive self-model

- [ ] Define and keep separate task awareness, access consciousness, metacognition and phenomenal experience.
- [ ] Select competing theory-derived predictions (GNW, recurrent processing, higher-order, predictive processing, memory/temporal accounts and operational integration measures).
- [ ] Preregister matched experiments and causal ablations before evaluation.
- [ ] Measure global access, recurrent dependence, confidence calibration, temporal continuity, self/world separation and counterfactual planning.
- [ ] Publish negative and ambiguous findings; never infer phenomenal experience from fluent self-report.
- [ ] Conduct independent scientific and ethics review before any stronger claim.

## Stage 7 — High-speed, energy-aware runtime

- [ ] Define low-latency and high-throughput performance profiles.
- [ ] Keep a CPU sequential correctness oracle and test parallel/chunked recurrent scans.
- [ ] Profile memory movement, kernel launch, host-device synchronization and retrieval overhead.
- [ ] Implement Fast Path and Adaptive Path as policies over one shared model.
- [ ] Test early exit, sparse routing, workspace limits and conditional depth against dense baselines.
- [ ] Benchmark CPU/GPU; validate TPU or neuromorphic backends independently.
- [ ] Publish p50/p95 latency, throughput, energy, memory and task quality at matched settings.

The consciousness program and performance scorecard are documented in `docs/CONSCIOUSNESS_RESEARCH_PROGRAM.md` and `docs/PERFORMANCE_AND_ENERGY_ARCHITECTURE.md`.


## Stage 1A — Hybrid Super-Brain 10M engineering test-bed

- [x] Implement causal GQA/SDPA prototype with RoPE and KV-cache path.
- [x] Add exact SQLite-backed UTF-8 key/value memory, checksum and conflict protection.
- [x] Add bounded rational memory gate and exact ALU interface.
- [x] Add shared-weight 1–4 step latent refinement and optional five-symbol STE ablation.
- [x] Add causal, cache-equivalence, gradient, memory and ALU unit tests.
- [x] Add Colab smoke-test notebook and reproducible latency benchmark.
- [ ] Run the new prototype CI on GitHub.
- [ ] Run the Colab notebook on a GPU and record the actual device/runtime metrics.
- [ ] Compare against the attention-free QZ1 baseline at matched parameter count and task quality.

The 10M test-bed is an internal architecture experiment. It does not replace the 50M EVO-Core primary target.


## Updated final target — Q-mini Max 2B

The full-model target is now **approximately 2 billion parameters**. The 50M milestone is an integration checkpoint only. The 500M milestone tests scaling; neither is the final model. See `docs/QMINI_MAX_2B_PHYSICS_STACK.md`.

## Stage 8 — 2B physics-aware architecture freeze

- [ ] Finalize local attention windows (128/256), Top-K retrieval (16/32) and router budget.
- [ ] Compare dense SDPA/FlashAttention with sparse attention at matched quality.
- [ ] Measure KV cache bytes/token and memory traffic on target hardware.
- [ ] Finalize five-symbol archive version and scale metadata; never mix codebooks.
- [ ] Implement event gating with control/idle energy measured.
- [ ] Freeze global workspace, fast-weight and exact-memory contracts.
- [ ] Produce exact 2B parameter and weight-payload ledger.

## Stage 9 — hardware and energy co-design

- [ ] Establish end-to-end GPU baseline first.
- [ ] Build a disjoint category energy ledger; do not multiply overlapping ratios.
- [ ] Benchmark add/shift low-bit kernels against BF16/INT8/INT4.
- [ ] Simulate CIM crossbars with ADC/DAC, noise, drift, calibration and array constraints.
- [ ] Prototype hardware only after workload and accuracy requirements stabilize.
- [ ] Measure wall-plug joules per equivalent task at matched quality and throughput.
- [ ] Publish theoretical predictions separately from measured results.


## Stage 10 — Autonomous Neural Workspace (ANW)

- [ ] Implement explicit per-session state, reset/save/load and isolation.
- [ ] Replace dense masked local attention with a verified block-sparse kernel; retain dense reference.
- [ ] Add indexed episodic retrieval with exact payload resolution, provenance and persistent counts.
- [ ] Implement exact top-k specialist selection and workspace broadcast tests.
- [ ] Train predictive residual and metacognitive stop/abstain heads with calibration.
- [ ] Add bounded prompt-free latent refinement and maximum-depth abstention.
- [ ] Add scheduled one-tick idle heartbeat with user-controlled budget and no external actions.
- [ ] Test memory immutability, versioned derived summaries and checkpoint recovery.
- [ ] Integrate validated ANW at 50M, profile at 500M and scale to 2B only after ablations.

Full contract: docs/AUTONOMOUS_NEURAL_WORKSPACE.md.
