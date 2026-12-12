# SECE-Ω Apex — Master Model Blueprint (single source of truth)

**Target:** 2,019,977,312 parameters (nominal 2.02B)  
**Model width/depth:** (d=2048, L=24)  
**Repository:** `lion36508/Q-mini-Max_ACG`  
**Phase boundary:** model code, model-side learning, state contracts and mathematical verification only. External worlds, simulators, tool adapters and lifetime-agent environment are deferred.

## 1. Mission and scientific boundaries

SECE-Ω is a research attempt to combine grounded perception, recurrent sequence mixing, exact episodic recall, fast session-local plasticity, bounded internal refinement, calibrated self-monitoring and safe action selection in one model architecture.

The project does **not** assert that a digital controller has subjective qualia, a soul, human feelings or consciousness. Words such as pain, fear, relief, curiosity, attachment and loneliness name measurable control signals and state transitions in this design. Whether such computation produces subjective experience is unknown.

Do not call Transformer designs "fatally broken": they have real costs and limitations, but many are effective. The required comparison is a trained, compute-matched baseline evaluated on held-out tasks.

## 2. Four-layer model structure

### Layer 1 — Grounded perception

Inputs are aligned into the model width:

- UTF-8 bytes: IDs 0–255 with fixed four-byte patch slots and within-slot entropy/surprisal weights. This is lossless byte grouping, not semantic tokenization.
- Visual glyphs: optional 16×16 monochrome glyph rasters aligned to byte positions.
- Acoustic/phoneme features: optional aligned log-mel or phoneme-feature tensors. Microphone capture and ASR environment are not part of the model package.
- Code/logic: typed AST node IDs, edges and optional label-byte sequences. Parsing is separate from model encoding; AST processing never executes source code.

The executable small model exposes all four inputs through `MultimodalPerception` and applies the entropy-weighted four-byte patcher before encoding. Glyph/acoustic/AST branches start as optional residual channels with learned gates.

### Layer 2 — 3:1 recurrent macro-block backbone

The 24-layer target is six repetitions of:
- Three fast layers: chunked causal wave mixing + routed attractor retrieval + session-local plasticity read.
- One cognitive-fusion layer: four-stream Sinkhorn mixing + Clifford geometric product + bounded global workspace fusion.

The small-width engine now follows the same schedule: fusion at layers 4, 8, 12, 16, 20 and 24. Emergency local GQA bridges are independently placed at layers 6, 12, 18 and 24 and are detachable through a homotopy gate.

### Layer 3 — Reasoning and verification

- Damped complex wave update with chunked matrix training form and constant-size recurrent inference state.
- Routed attractor retrieval followed by bounded damped KDK refinement.
- Anchored cellular-sheaf residuals to detect contradictions between supplied constraints.
- Exact rational ALU and bounded finite-difference rule discovery.
- MTP-4 auxiliary next-byte heads.
- Explicit confidence, abstain and draft verification signals.

A Sheaf residual of zero means only that the encoded constraints are mutually consistent; it does not establish that the constraints are true. Exact arithmetic is deterministic for supported operations; general natural-language reasoning remains uncertain.

### Layer 4 — ANW, self-model and functional interoception

- Caller-owned Autonomous Neural Workspace state with four specialist proposals and continue/answer/abstain probabilities.
- Recursive self-state and an attention-schema vector.
- Interoception free-energy proxy, prediction-error, integrity, progress and valence signals.
- Four bounded somatic controller outputs: dopamine analogue, norepinephrine analogue, serotonin analogue and cortisol/integrity shield.
- Explicitly session-local fast weights and protected subspaces.
- Exact-payload landmark vault with vector candidate retrieval and hash verification.
- Integrated JEPA-style latent prediction from caller-supplied action/next-observation pairs, optional counterfactual predictions, evidence-weighted belief updates, risk-constrained planner and replay/rollback primitives.

These are operational modules. Their names do not imply biological chemistry, felt emotion, accurate Theory of Mind, independent agency or general causal understanding.

## 3. Parameter ledger

The exact arithmetic is implemented in `src/sece/apex.py`; the zero-allocation meta shape graph is `SECEApexShapeGraph`.

| Component | Formula | Parameters |
|---|---:|---:|
| Dual-form wave field | (3d^2L) | 301,989,888 |
| Plasticity / Clifford / vault budget | (2d^2L) | 201,326,592 |
| Routed attractor vectors | (24,576\times 2,048\times 24) | 1,207,959,552 |
| Shared contact core | (2.5d^2L) | 251,658,240 |
| Emergency GQA bridge | 4 layers × ((2d^2+2d\,d_{kv})) | 41,943,040 |
| Perception / JEPA / output auxiliary reserve | configured | 15,100,000 |
| **Total** | | **2,019,977,312** |
| **Estimated active / token before bridge removal** | top-2 of 8 attractor banks | **1,114,007,648** |
| **Estimated active / token after bridge removal** | bridge removed | **1,072,064,608** |

The ledger is exact for the declared formulas. The meta graph creates the corresponding tensor shapes on the `meta` device and allocates zero weight-storage bytes. It is not a forward-pass graph, trained model or optimizer-memory proof.

**Important open ledger item:** the 15.1M auxiliary allocation is still a named reserve in the flagship shape graph. Its final exact split across byte patcher, glyph/audio encoders, AST, JEPA and MTP output tensors must be frozen before claiming every 2.02B parameter has a final module owner. The small-width engine has working versions of these modules, but its parameter count is not equal to the flagship ledger.

## 4. Core mathematical contracts

### 4.1 Five-symbol quantization and packing

Codebook:
[
\mathcal S_5=\{-1.5,-0.5,0,0.5,1.5\},\quad
\gamma_g=\sqrt{\frac{1}{|g|}\sum_{i\in g}w_i^2+\epsilon}.
]

After normalization (z_i=w_i/\gamma_g), nearest-code boundaries are (-1,-0.25,0.25,1). The vectorized threshold quantizer removes the five-way distance temporary. The executable small model wraps its forward-called Linear leaves in `FiveSymbolLinear`; the Stage-1 trainer anneals the full-precision/quantized blend over the first 10% of steps. The identity STE is a gradient surrogate, not integer inference. After training, each `FiveSymbolLinear` can prepare a portable pair-LUT inference representation: row-aligned codes, FP32 scales and padded activation rows. The cache is persisted in the module state-dict. The pair-LUT remains a correctness-oriented PyTorch reference with floating-point scaling, not a fused T-MAC kernel.

Eleven base-5 symbols satisfy (5^{11}<2^{26}), so they fit in one 26-bit block. The `SE5B-v1` serializer packs a continuous 26-bit stream and stores the symbol count in its header. Group scales and metadata are separate and must be added to any complete checkpoint-size claim.

### 4.2 Dual-form wave field

For mode (m):
[
z_{t,m}=e^{-\alpha_m+i\omega_m}z_{t-1,m}+u_t,\quad \alpha_m>0,
\qquad y_t=\sum_m g_m\Re(z_{t,m}).
]

The chunked training form builds causal lower-triangular mode matrices for chunks of 64 and uses batched matrix multiplication within each chunk. The inference form keeps real/imaginary state per mode and channel. Chunk loops are over chunks, not individual training tokens. The inference reference scan is sequential; speed on an accelerator must be measured.

Mandatory numerical gate: compare chunked-GEMM, FFT and recurrent scan outputs over multiple lengths, chunk boundaries, dtypes and devices. The tolerance is a test threshold, not yet a universal guarantee.

### 4.3 Fast session plasticity

For a supplied orthonormal protected basis (U):
[
X_\perp=X-(XU)U^\top,\quad
(X_\perp X_\perp^\top+\lambda I)Z=X_\perp,\quad
\Delta W=R^\top Z,
]
followed by (Delta W\leftarrow\Delta W-(\Delta WU)U^\top).

The update is FP32 and Cholesky-based, with finite-value checks. It protects only the supplied subspace. Fast weights and protected bases belong to a caller-owned `SECEState`; they are not shared between sessions.

### 4.4 Sheaf energy and bounded dynamics

For edge (e=(u,v)):
[
r_e=\rho_{u,e}x_u-\rho_{v,e}x_v,\quad
E_{\mathrm{sheaf}}=\frac12\sum_e\|r_e\|^2+
\frac12\sum_a\|x_a-\bar x_a\|^2.
]
Anchors prevent unconstrained zero-state shortcuts. The implementation reports energy and residuals; external truth validation remains required.

The damped KDK update is bounded to at most eight steps in the runtime controller. Damping makes the complete update dissipative, not symplectic. A local CFL or scalar Lyapunov check is not a proof of stability for every learned nonlinear potential.

## 5. Model-side training objectives

Stage 1 uses byte next-step NLL plus four aligned MTP horizons. The targets are explicitly masked at unavailable future positions. The somatic controller defaults to neutral mode so early language training does not receive unstable feedback.

Stage 2 adds supplied world-prediction, calibration, causal-consistency and safety losses. The model package exposes objective composition and an optional caller-supplied JEPA training path. It does not execute interventions or provide causal identification without a suitable external environment; interactive code, physics, adversarial and lifetime environments are deferred.

## 6. Scale configurations

- `configs/sece_10m_dev.yaml`: (d=416,L=6), target ledger 10,000,000.
- `configs/sece_35m_bench.yaml`: (d=512,L=12), target ledger 35,000,000.
- `configs/sece_2b_flagship.yaml`: (d=2048,L=24), target ledger 2,019,977,312.
- `configs/transformer_35m_opp.yaml` and `baselines/transformer_matched.py`: conventional raw-byte MHA decoder opponent with 35,000,248 parameters (35M target), causal-prefix tested; not trained.

The 10M/35M exact ledger configs are verified by helper factories and tests. This does not mean the small-width `SECEOmegaEngine` instantiated with arbitrary constructor arguments automatically has those exact totals.

## 7. Current implementation gates

| Area | Status |
|---|---|
| Byte patching / glyph / acoustic feature / AST encoders | Executable reference |
| Chunked wave matrix training + recurrent inference reference | Implemented; numerical/accelerator profiling gates remain |
| 5-symbol quantizer / bitstream archive / pair-LUT | Reference implementation; no fused CUDA/T-MAC kernel |
| 3:1 small-engine macroblock and MTP-4 | Integrated small-width engine |
| Fast weights / null-space / session isolation | Integrated small-width engine |
| Interoception / self-model / ANW / four somatic controls | Integrated operational proxies |
| Exact landmark vault | Implemented utility; integration/evaluation gates remain |
| Sheaf / ALU / law discovery / KDK | Executable primitives |
| 10M, 35M, 2B parameter ledgers | Exact shape arithmetic; 2B shape graph is meta-only |
| Matched training, energy, 100K recall and causal-world proof | Not yet run |
| Consciousness / AGI / subjective feelings | Not established |
| External environments and tool adapters | Deferred by phase boundary |

## 8. Release gates

1. All CPU unit tests and exact ledger tests pass.
2. Chunked wave, recurrent and FFT forms agree within declared tolerances.
3. Stage-1 language training produces a reproducible checkpoint and held-out report.
4. Fast-memory tests cover 64–200 overlapping associations and anchor drift.
5. Matched 35M Transformer baseline uses the same data, token budget, optimizer and compute budget.
6. GPU/TPU profiling records throughput, latency, peak memory and measured energy.
7. T-MAC/CUDA/XLA kernels are separately implemented and benchmarked before any speed claim.
8. Flagship auxiliary reserve is fully assigned to concrete tensors and all production shapes are covered by the ledger.
9. 2.02B real forward/backward and optimizer memory are measured on the target hardware before training claims.


### Replay and sleep session contract

Each caller-owned `SECEState` may hold a bounded `ReplayBuffer`. Replay records retain their exact payload bytes, source, timestamp and SHA-256 checksum. The v3 session format serializes the bounded replay buffer and verifies each record on load. Format-v1 and format-v2 sessions migrate with an empty replay buffer. `guarded_sleep_consolidation` snapshots model state and restores it if the supplied anchor metric regresses beyond tolerance; the caller still supplies the update and evaluation functions.
