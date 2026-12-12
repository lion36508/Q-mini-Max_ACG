# Autonomous Neural Workspace (ANW) — 2B Cognitive Architecture Contract

**Target:** Q-mini Max, approximately 2B parameters.  
**Current implementation:** optional ANW-integrated path inside the untrained Hybrid Super-Brain 10M prototype.  
**Status:** design contract plus a CPU-CI-tested reference implementation; not a trained 2B architecture.  
**Claim boundary:** ANW provides experimental latent refinement, workspace routing and self-state monitoring functions. Its operation is not evidence of phenomenal consciousness.

## 0. Implementation status and boundary (updated 2026-12-12)

The first reference implementation has been added under `prototypes/hybrid_super_brain_10m/` and merged through [PR #5](https://github.com/lion36508/Q-mini-Max_ACG/pull/5), [PR #6](https://github.com/lion36508/Q-mini-Max_ACG/pull/6), [PR #7](https://github.com/lion36508/Q-mini-Max_ACG/pull/7) and [PR #8](https://github.com/lion36508/Q-mini-Max_ACG/pull/8).

**Implemented and CPU-CI-tested in the 10M prototype:**
- Caller-owned session workspace/self-state, isolation, save/load and rolling local-attention KV cache across chunks.
- Local causal-attention reference that computes only the configured window per query rather than materializing a dense T×T score matrix.
- Hard-capped episodic records with immutable exact text payloads, SHA-256 checksums, provenance, confidence, timestamp, metadata, separate derived summaries, retrieval and explicit deletion.
- Competitive specialist workspace with index-based exact Top-K selection and per-token workspace/self-state traces.
- Optional integration inside one HybridSuperBrain10M language-model path with shared token embedding and output head, causality checks, backward-gradient tests and paired GQA/ANW continuation state.
- Bounded 1–4 ANW latent updates and a separate one-step prediction-residual auxiliary objective.
- An explicit heartbeat permission token limited by a caller-provided work-unit budget; no always-running loop or external tool execution.

**Not implemented or not validated yet:**
- Production fused/block-sparse GPU attention; current sliding-window code is an unfused reference kernel with O(B·H·T·W·D_head) temporary activation storage.
- Indexed or accelerator-resident retrieval; current exact lookup is a hard-capped CPU O(M·d) scan.
- A trained world model, confidence head or calibrated stop/abstain policy on reviewed real task data.
- Full-model plus optimizer/scheduler/scaler/RNG/sampler checkpointing and interrupted-vs-uninterrupted training equivalence.
- A production external scheduler, task-quality evaluation, actual GPU profiling, power measurement, or integration into the 50M/500M/2B model.
- Any evidence establishing phenomenal consciousness.

The 10M prototype is an engineering experiment only. Its code and tests are not proof that the 2B target is implemented, trained, efficient or capable. The attention-free Q-Mini-LDL/QZ1 track remains separate from the GQA/SDPA Hybrid Super-Brain prototype.

## 1. Design objective

ANW performs internal refinement in latent state rather than requiring every intermediate operation to be emitted as text. An observation enters a bounded cognitive loop. The loop updates a compact global workspace, predicts an expected state, measures a prediction residual and uncertainty, retrieves relevant episodic records, and decides whether to continue, answer, or abstain.

Two entry modes are supported:
- **Active mode:** an observation or user request arrives; ANW performs a bounded number of latent ticks before producing a response.
- **Idle replay mode:** an external scheduler may request one bounded heartbeat tick over selected unresolved memories. This is not an always-running thread, a biological sleep process, or spontaneous consciousness. It consumes real compute and energy and must have a user-configurable budget.

No hidden background process may run without explicit runtime policy. No heartbeat may execute external tools or take environment actions.

## 2. State and notation

Let x_1:N be input tokens; h_t in R^d the sensory representation; W_tau in R^(L x d) the compact global workspace; s_tau in R^d_s the metacognitive state; M the episodic index pointing to exact canonical payloads; r_tau a prediction residual; and H_tau an output-distribution entropy or ambiguity estimate.

All recurrent state is explicit input/output. Episode reset, conversation reset, chunk continuation, save/load and user-directed deletion must be defined and tested.

## 3. Five-symbol quantization and STE

The QZ1 codebook is A5 = {-1.5, -0.5, 0, +0.5, +1.5}.

For output channel j:
- alpha_j = max(epsilon, sum_i abs(W[j,i]) / d_in)
- u[j,i] = W[j,i] / alpha_j
- q[j,i] = argmin(a in A5) abs(u[j,i] - a)
- W_q[j,i] = alpha_j * q[j,i]

For a straight-through estimator whose forward pass is quantized and whose backward derivative with respect to the original master weight is identity, use:

    W_STE = W + stopgrad(W_q - W)

This differs from applying STE to normalized weights and then multiplying by a differentiable scale; that alternative has an additional scale-gradient path and is a different estimator.

The raw information lower bound is log2(5) ~= 2.322 bits/symbol. Three base-5 symbol IDs per byte cost 8/3 ~= 2.667 bits/symbol before scale and metadata.

At fixed-point precision, multiplying by 0.5 can be implemented as a right shift with a specified rounding rule; 1.5 can be x + (x >> 1). But each output channel still has scale alpha_j. Unless alpha is represented and applied through a compatible fixed-point scheme, the whole layer is not multiplier-free. Accumulation width, signed shifts, overflow, rounding, scaling, activation, normalization and gates all need explicit contracts.

The 10M prototype's five-symbol STE is fake quantization for training experiments. It is not a packed low-bit kernel and does not demonstrate energy savings.

## 4. Hybrid local attention and episodic retrieval

### 4.1 Local causal attention

For token t, attend only to causal positions L_t = {j : max(0,t-W+1) <= j <= t}:

    A_local[t] = softmax(Q[t] K[L_t]^T / sqrt(d_h)) V[L_t]

Initial ablations: W in {128, 256}. GQA is a cache-reduction candidate.

**Critical implementation rule:** a dense T x T score matrix followed by a local mask is still O(N^2) arithmetic/storage. A true block-sparse or fused sliding-window kernel must avoid computing masked query-key pairs. PyTorch FlexAttention with a cached BlockMask is a GPU candidate; keep a simple CPU/dense reference for correctness. Reuse mask structures across layers where possible because mask construction itself has overhead.

### 4.2 Memory retrieval

Each memory record has an approximate search key k_m, a value embedding v_m, metadata and an identifier resolving to an exact canonical payload. Retrieve:

    I(q_t) = candidate set returned by an explicit router/index
    K_t = TopK_m in I(q_t) score(q_t, k_m)
    A_mem[t] = sum over m in K_t of softmax(score(q_t,k_m)/T) * v_m

The candidate source I(q_t) must be explicit. Computing q_t K^T against every one of M slots is a flat scan costing O(Md) per query; limiting the final result to Top-K does not remove this scan. Use a bounded in-device bank for small M, and evaluate an indexed approximate nearest-neighbour method or learned router for larger external memory. Count index build/update, query and exact-rerank costs.

Cosine similarity between normalized vectors lies in [-1,1]. Do not multiply it by sqrt(d) without calibrating the resulting softmax temperature.

### 4.3 Fusion

    g_t = sigmoid(W_g [h_t; A_local[t]; A_mem[t]] + b_g)
    h'_t = Norm(h_t + W_o(g_t*A_local[t] + (1-g_t)*A_mem[t]))

Missing-memory behavior must be explicit (validity bit or learned null vector). Do not treat empty memory as a retrieved zero-valued fact.

### 4.4 Complexity contract

For fixed W and K, candidate aggregation is O(N(W+K)d), hence linear in N for fixed dimensions, **provided** memory candidate search is also bounded or indexed. A flat scan adds O(NMd). Saying O(W+K)=O(1) per token is true only for bounded W/K and an explicitly bounded lookup, not for every Top-K implementation.

## 5. Global Workspace — specialist competition and broadcast

Let E specialists generate proposals:

    p_e = f_e([Pool(W_tau); u_tau])

Each workspace slot l scores proposals:

    z_le = (W_Q w_l)^T (W_K p_e) / sqrt(d)

Select the exact top-k_w indices I_l and normalize only those:

    beta_le = softmax over e in I_l (z_le), otherwise 0
    W'_l = Norm(w_l + sum_e beta_le W_V p_e)

Use explicit index/scatter masking when exactly k_w winners are required. Thresholding at the kth score can admit more than k winners when scores tie. Keep E and L small and measured. A bottleneck encourages selective broadcast but does not guarantee correctness or consciousness.

## 6. Prompt-free latent System-2 loop

"Prompt-free" means intermediate processing remains in latent tensors and is not rendered as a text chain-of-thought. Active mode still begins from an external observation.

### 6.1 World prediction and surprise proxy

    W_hat_tau = f_theta(W_(tau-1), s_(tau-1))
    W_tau = WorkspaceUpdate(W_(tau-1), u_tau, A_mem_tau)

A normalized prediction-residual proxy can be:

    r_tau = 0.5 * sum_i [
      (W_tau_i - W_hat_tau_i)^2 / (sigma_tau_i^2 + eps)
      + log(sigma_tau_i^2 + eps)
    ]

This is a Gaussian negative-log-likelihood term only when variance estimates and likelihood assumptions are trained appropriately. Plain MSE is a prediction-error proxy. Do not label it variational free energy until the generative model, approximate posterior and KL/prior terms are specified.

### 6.2 Self-monitor

    Delta_tau = norm(Pool(W_tau) - Pool(W_(tau-1)), 2)
    o_tau = [Pool(W_tau); norm(r_tau); norm(Delta_tau); H_tau]
    s_tau = GRU(o_tau, s_(tau-1))

Output entropy measures distributional ambiguity, not necessarily factual uncertainty or correctness. Confidence must be calibrated against held-out correctness outcomes and evidence coverage.

### 6.3 Continue, answer or abstain

    c_tau = CalibratedConfidence(s_tau, r_tau, H_tau, retrieval_evidence)

If c_tau >= theta_speak, answer. Otherwise retrieve or refine and tick again, subject to tau_max, latency and energy budgets.

Safeguards:
- Confidence must be trained and calibrated; a random-initialized sigmoid head cannot justify speech or factual certainty.
- Apply minimum thinking depth or minimum evidence requirements where needed.
- At maximum depth, return explicit abstention/uncertainty if the threshold is not met. Never force a guess merely because the loop ended.
- Add hysteresis and prevent endlessly oscillating continue/stop behavior.
- Store bounded latent diagnostics, not a mandatory natural-language reasoning transcript.
- Document stochasticity for reproducibility.

Start with 2–4 latent ticks. 50–100 ticks are a separate high-compute experiment and require measured benefit against latency and energy cost.

## 7. Idle heartbeat — scheduled bounded replay

An idle heartbeat is one explicit function call, not an unbounded background loop:
1. Check that the caller enabled heartbeat and supplied a compute/time budget.
2. Choose one unresolved episode by documented priority: uncertainty, contradiction, utility, age/decay and privacy policy.
3. Retrieve its exact source payload and provenance.
4. Run a bounded world-model comparison or counterfactual replay.
5. Create a new derived hypothesis/summary with provenance, or mark the record unresolved.
6. Preserve the canonical original record unchanged.
7. Return usage metrics and stop.

Canonical facts must not be blurred by vector averaging. Updating 0.7*v + 0.3*v_refined is acceptable only for a **derived embedding or revisable summary**, never for the lossless source payload. A memory record needs source, timestamp, confidence, conflict/version data, retention policy, unresolved status and deletion semantics.

A scheduler outside the model controls frequency and idle budgets. Continuous computation consumes energy even when no user is present; do not claim free background thinking.

## 8. Review of the supplied PyTorch sketch

The visible code is a useful design sketch, but it is not yet a release-ready implementation:

1. **Local attention remains dense:** it calculates all T x T scores and masks afterward. That is not an O(NW) kernel.
2. **Hippocampus candidate search is a full scan:** the matrix product visits all active M keys before Top-K. This is O(Md) per query, not O(1).
3. **Memory count is not persistent:** count is a Python integer, not a registered buffer or serialized metadata. Reloading state_dict loses the active-slot count.
4. **Vector memory is not lossless storage:** vectors are representations. Keep exact canonical payloads separately; vector indexes are retrieval aids.
5. **Consolidation can corrupt facts:** averaging a canonical value with a refined vector is not a lossless update. Store a versioned derived summary instead.
6. **Surprise score scaling is uncalibrated:** normalized cosine similarity multiplied by sqrt(d) can make softmax too sharp; calibrate temperature.
7. **Workspace top-k threshold can admit ties:** use exact selected indices and scatter.
8. **Confidence is untrained by construction:** a random sigmoid output cannot justify speech or factual certainty. Add held-out calibration and verification.
9. **MSE is not full variational free energy:** call it a residual proxy until the generative/variational objective is implemented.
10. **Python .item() in a per-tick loop synchronizes accelerators:** avoid it in compiled or batched execution where possible.
11. **The shown persistent workspace is batch-one:** define per-session state, concurrency isolation, dtype/device behavior and explicit reset; do not share one global mutable state across users.
12. **Heartbeat requires an explicit scheduler and budget:** no unbounded thread or autonomous external action.
13. **The supplied message is truncated in the final thought_refiner section:** the omitted tail cannot be reviewed or claimed to run.

## 9. Required ANW tests

- [ ] Causal local attention: future tokens cannot affect past outputs.
- [ ] Sparse kernel skips masked blocks; profile memory and latency as N doubles.
- [ ] Compare FlexAttention BlockMask output with a dense masked reference, forward and backward.
- [ ] GQA head expansion and KV-cache equivalence across chunk boundaries.
- [ ] Indexed retrieval recall@K, exact rerank, stale/conflicting record handling and index update cost.
- [ ] Memory count, records, checksums and metadata survive save/reload.
- [ ] Exact canonical payload is unchanged by replay/consolidation.
- [ ] Workspace selects exactly k_w specialists, including tied-score cases.
- [ ] Latent loop respects min/max ticks, calibrated stop threshold and abstention.
- [ ] Self-monitor remains finite under missing memory and conflicting observations.
- [ ] Concurrent sessions do not share mutable workspace state.
- [ ] Heartbeat runs one bounded tick, respects budget, has no side effects when disabled and never executes tools.
- [ ] Performance reports p50/p95, tokens/s, RAM/VRAM and measured energy where hardware instrumentation exists.

## 10. Integration sequence into the 2B model

1. Correct the 10M ANW interfaces and tests before combining modules.
2. Replace dense local masking with a verified sparse kernel while retaining a dense correctness oracle.
3. Add persistent indexed episodic retrieval and provenance-backed exact payloads.
4. Train/calibrate prediction residual, uncertainty and stop/abstain heads on explicit outcomes.
5. Integrate bounded global workspace and latent System-2 at the 50M checkpoint.
6. Validate continual/idle replay with immutable originals, anchor evaluation, rollback and explicit scheduler budgets.
7. Scale the validated architecture through 500M to 2B with measured parameter, state, cache and energy ledgers.

No item is implemented because this document exists. Every check requires code, tests and a reproducible benchmark.

## 11. Scientific scope

ANW implements testable functional properties: latent refinement, global information routing, prediction-error monitoring, metacognitive calibration and scheduled memory replay. These do not establish phenomenal consciousness or subjective experience. No generated self-report is evidence of sentience.

## References

- [PyTorch FlexAttention documentation](https://docs.pytorch.org/docs/stable/nn.attention.flex_attention.html)
- [PyTorch FlexAttention and BlockMask overview](https://pytorch.org/blog/flexattention/)
- [PyTorch scaled dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html)
