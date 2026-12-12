# Q-mini Max 2B — Neural Physics and Energy Architecture

**Final model target:** one integrated model of approximately **2 billion parameters (2B)**.  
**Engineering test-bed:** Hybrid Super-Brain 10M (untrained prototype).  
**Intermediate integration checkpoint:** EVO-Core 50M.  
**Scaling checkpoint:** 500M. Neither replaces the final 2B target.

## 1. Mission and claim discipline

Build a high-capability, fast, energy-aware cognitive model by combining algorithm, mathematics, compiler/kernel engineering and—eventually—hardware co-design. Compare capability and energy on defined tasks, not slogans. “Thousands of times smarter” and “millions of times less energy” are research ambitions, not established results.

The four layers below interact. Do not multiply their advertised savings as independent factors: sparse attention can reduce both arithmetic and memory traffic; quantization changes both bytes and compute; compute-in-memory changes data movement but adds analog conversion and control overhead.

## 2. Layer 1 — Content-addressable sparse attention

Hybrid working memory:
- Causal exact local window: initially test W=128 and W=256 tokens.
- Content-addressable episodic retrieval: indexed Top-K candidates; initially test K=16 and K=32.
- Bounded global workspace to broadcast selected information between language, memory, planning and control.
- Exact record verification: the vector index locates candidates; the original structured record supplies the exact fact.
- GQA/compact KV representation to reduce cache bytes; benchmark latent/tied-KV variants separately.

For sequence length N, fixed W and fixed K imply attention work approximately O(N(W+K)) **after** the retrieval index is available and its construction/maintenance cost is accounted for. With W and K constant, this component can scale linearly in N. Naive exact global attention remains O(N²) in full-sequence training. During single-token decode, dense global attention reads a context-sized KV cache per new token; a bounded local-plus-retrieval path can read O(W+K) candidates plus routing/index cost.

Do not call attention perfect memory. It is a learned mixing operation. The separate digital store needs tests for distractors, conflicting facts, stale records, retrieval failures, privacy and deletion.

Use PyTorch SDPA/FlashAttention-class IO-aware kernels as the dense GPU baseline. FlashAttention shows that exact attention can reduce HBM traffic through tiling; it does not make overall attention linear-time or prove million-fold energy savings.

## 3. Layer 2 — Predictive/event-driven computation

Predict the next latent state/input features and use calibrated residual/surprise signals to activate optional branches selectively.

Candidate mechanisms:
- predictive residual and uncertainty heads;
- event thresholds with hysteresis and minimum/maximum duty cycle;
- token-, block- or expert-level conditional execution;
- state reuse for unchanged features;
- sparse activation maps with explicit event telemetry;
- bounded fallback computation when confidence is low.

Zero prediction residual does not mean zero device power. Clocking, memory, input sensing, control, state updates and leakage remain. Dynamic sparsity saves energy only when the hardware can skip work without larger routing, synchronization or memory overhead. Measure false skips, missed events, event density, quality, latency and actual energy. A biological spike-duty estimate is not a universal digital target.

## 4. Layer 3 — Five-symbol low-bit arithmetic

QZ1 codebook (versioned): `{-1.5, -0.5, 0, +0.5, +1.5}`.

The information-theoretic lower bound is `log2(5) ≈ 2.322 bits/weight`. Three base-5 symbol IDs per byte cost `8/3 ≈ 2.667 bits/weight` before scales and metadata. One illustrative 6-bit scale per group of 64 adds 0.09375 bits/weight, for ~2.7604 bits/weight.

For 2B weights (decimal payload estimates):
- FP16/BF16: 4.0 GB (~3.73 GiB);
- INT8: 2.0 GB;
- three-symbol-per-byte base-5 plus one 6-bit scale per 64 weights: ~690 MB before metadata, embeddings and high-precision exceptions.

These are weight-only estimates, not full RAM/VRAM, training memory or checkpoint size.

Weights of ±0.5x and ±1.5x can sometimes be implemented using shifts and add/subtract, but only with kernels designed for the representation. Accumulation, activation, normalization, gates, scaling, softmax and other operations may still require multiplication or higher precision. The 10M prototype's five-symbol STE is fake quantization, not yet a packed integer kernel.

Required: format ID, codebook fingerprint, scale format, round-trip tests, quantization-aware training, accelerator kernel parity, and comparisons against BF16/INT8/INT4 at equal quality.

## 5. Layer 4 — Compute-in-memory and neuromorphic silicon

Treat analog crossbars/memristor CIM as a future co-design backend, not a capability of the current GPU prototype. Conductance can encode weights and input voltages generate currents; Ohm's and Kirchhoff's laws provide an analog vector-matrix operation.

A real system must count:
- DAC input conversion and ADC output conversion;
- array size, wiring resistance/capacitance and IR drop;
- conductance variability, noise, nonlinearity and drift;
- finite precision, calibration and reprogramming;
- write endurance, retention and manufacturing yield;
- tiling, inter-array communication and digital accumulation.

Some CIM studies find ADC energy/area can dominate particular designs. Peripheral costs can erase gains if omitted. Start with circuit-aware simulation, then a small hardware proof, then system-level measurements. Do not claim that an analog pulse performs an entire attention layer with no data movement.

Neuromorphic event-driven silicon is a separate backend; compare accuracy, event rate, host/I/O energy and end-to-end cost against digital accelerators.

## 6. Correct energy accounting

Use a disjoint energy ledger:

`E_total = E_compute + E_memory + E_interconnect + E_conversion + E_control + E_idle + E_system_overhead`

Measure joules per token and per equivalent completed task, throughput, time-to-first-token, p50/p95 latency, HBM/DRAM/cache bytes, operation counts, event duty cycle and wall-plug energy where possible. Record hardware, driver, power limits, batch, context, output length, precision, software, warm/cold state, measurement equipment and confidence intervals.

A calculation such as 50× sparse × 10× event-driven × 15× low-bit × 60× CIM = 450,000× is not valid unless all factors are independently measured on the same task, against the same baseline, in non-overlapping energy categories and with all overheads included. The proposed factors overlap. Report theoretical estimates separately from measured results.

The human brain is often estimated around 20 W and approximately one-fifth of resting body energy. A 20 MW data-centre example yields a 1,000,000 ratio of two power numbers only; it does not compare equivalent tasks, throughput, quality, I/O, cooling or intelligence. The brain is inspiration—not a watt-to-intelligence conversion scale.

## 7. Cognitive capability stack for 2B

- **System 1:** low-latency default response.
- **System 2:** bounded latent refinement and candidate evaluation in the global workspace. Easy questions exit early; hard tasks may test 2–4 steps initially and 50–100 only as a controlled high-compute experiment. More steps are not automatically better.
- **Lossless episodic store:** exact structured records with provenance, timestamps, confidence, conflict/correction and deletion semantics.
- **Rational information gate:** novelty, relevance, confidence, user intent, privacy and storage budget. This is a retention policy, not a truth detector.
- **Fast weights/online plasticity:** start with context-local, reversible fast state instead of silent persistent-weight updates. Consolidation must be explicit, checkpointed, anchor-tested and rollback-protected.
- **Causal world model:** predict outcomes under alternative latent actions, report uncertainty and enforce rollout budgets.
- **Exact ALU:** verified integer/rational/symbolic operations for exact tasks.

External tools and environment actions remain in an isolated, authorized adapter.

## 8. Scaling plan

1. 10M engineering test-bed: test GQA, cache, exact memory, gate, bounded refinement and ALU. Existing and untrained.
2. 50M integration checkpoint: consolidate only validated modules and freeze interfaces.
3. 500M scaling checkpoint: test data, optimizer, retrieval, memory bandwidth and distributed training.
4. 2B final target: integrate only modules that pass ablations and hardware benchmarks.

A document or prototype does not equal a trained model. Each stage needs an executable config, exact parameter ledger, checkpoint, training record, tests and held-out results.

## 9. Release gates

- [ ] Exact 2B config and per-module parameter ledger.
- [ ] Local attention + Top-K retrieval causal and complexity tests.
- [ ] Exact-store provenance, conflict, corruption, update and deletion tests.
- [ ] Event-gating ablations with control overhead measured.
- [ ] Five-symbol codec, checksum, QAT and custom-kernel parity.
- [ ] GPU end-to-end energy ledger.
- [ ] CIM simulation with ADC/DAC, noise, drift, calibration and array limits.
- [ ] Matched-quality comparisons against dense, quantized and recurrent baselines.
- [ ] Safe, reversible online adaptation and checkpoint rollback.

## References

- [FlashAttention (NeurIPS 2022)](https://proceedings.neurips.cc/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract.html)
- [FlashAttention-2](https://arxiv.org/abs/2307.08691)
- [Neuromorphic dynamic sparsity (2025)](https://www.nature.com/articles/s41467-025-65387-7)
- [Memristor-based AI hardware accelerators (2024)](https://www.nature.com/articles/s44287-024-00037-6)
- [High-accuracy memristor CIM strategies (2026)](https://www.nature.com/articles/s41563-026-02600-y)
- [CIM ADC energy bottlenecks (2026)](https://www.nature.com/articles/s41467-025-65233-w)
- [Brain energy use](https://www.ncbi.nlm.nih.gov/books/NBK551718/)


## 10. Autonomous Neural Workspace (ANW)

ANW defines the internal latent-thinking control plane for the 2B model: specialist proposal competition, a bounded global workspace, predictive next-state residuals, a metacognitive self-state, adaptive continue/answer/abstain control, salience-gated episodic recall and a scheduled idle replay tick.

Intermediate thoughts remain latent and are not emitted as a text chain-of-thought. Active mode begins from an external observation; idle mode is a scheduler-triggered bounded replay operation, not an unbounded always-on process. See [AUTONOMOUS_NEURAL_WORKSPACE.md](AUTONOMOUS_NEURAL_WORKSPACE.md) for equations, code audit and tests.

Do not claim O(NW) for dense T x T scores with a mask, sublinear retrieval after a full memory scan, full variational free energy from plain MSE, or calibrated certainty from an untrained confidence gate.
