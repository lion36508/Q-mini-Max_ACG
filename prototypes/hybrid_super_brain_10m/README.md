# Hybrid Super-Brain 10M — PyTorch Engineering Prototype

**Role:** internal architecture and performance test-bed for Q-mini Max.  
**Primary project target:** one integrated Q-mini Max model, with approximately 2B parameters as the final research target.  
**Status:** untrained prototype; synthetic smoke tests only.

## Implemented

- Causal Grouped-Query Attention using PyTorch SDPA, RoPE and compact KV caching.
- SwiGLU feed-forward blocks and tied token embeddings.
- Shared-weight latent refinement, bounded to 1–4 steps. Fixed depth remains the default for backward compatibility; optional ACT mode makes the per-token halt controller part of the training objective and inference policy.
- Optional Adaptive Computation Time (ACT): with `HybridConfig(adaptive_depth=True)`, each token receives its own causal halt logits from its current latent state. Training uses differentiable normalized halting weights plus a configurable ponder cost; evaluation uses the learned halt threshold and a hard maximum. Later tokens cannot affect earlier tokens' halt decisions. The legacy fixed-depth path remains the default for backward compatibility.
- Optional five-symbol straight-through fake quantization with QZ1 codebook `{-1.5, -0.5, 0, +0.5, +1.5}`. This is not a packed low-bit inference kernel.
- SQLite exact UTF-8 key/value memory with SHA-256 integrity checks, conflict protection and deletion.
- Rational memory gate using explicit novelty, usefulness and confidence inputs.
- Bounded exact arithmetic using `Fraction`, without `eval` or arbitrary code execution.
- ANW runtime primitives: explicit per-session state, bounded O(T·W) local causal attention, exact specialist top-k, calibrated-confidence abstention, bounded exact-payload episodic retrieval, and scheduler-authorized single-tick replay.
- Connected ANW sequence path: each token passes through local causal attention, then bounded recurrent workspace updates; optional episodic retrieval returns exact source records and feeds a separate latent memory context into the workspace. Its rolling W−1 attention KV cache is part of the caller-owned session state, supports save/resume between chunks, and is checked against one-shot sequence processing.
- Optional single-model fusion: set `HybridConfig(enable_anw=True, ...)` to place ANW inside the same `HybridSuperBrain10M` forward path, sharing the token embedding and language-model output head. Per-token workspace/self-state traces are fused at the matching token position to preserve causal isolation; no second dialogue agent is introduced.
- Bounded latent ticks: `reasoning_steps` controls both shared-weight refinement and the ANW workspace update count (subject to `anw_max_reasoning_ticks`). With ANW enabled, training adds `anw_prediction_loss_weight × mean(prediction_residual)` to next-token cross-entropy; the component losses are exposed separately in `HybridOutput`.
- ACT exposes per-token halt logits, per-token expected refinement depth, the number of steps actually executed, and a ponder loss. The ponder objective uses the same valid next-token mask as language loss, so padded positions do not influence the halt policy. The trainer logs expected depth and executed-step maxima alongside language metrics.
- Supervised confidence head: the ANW confidence monitor emits per-token logits. During next-token training, its default target is whether the detached next-token argmax was correct; reviewed correctness labels can instead be supplied as `confidence_targets` with shape `[batch, sequence_length - 1]`. Masked `-100` language targets are excluded. `anw_confidence_loss_weight × BCEWithLogits` is added to the total objective, and confidence logits/loss are exposed separately for held-out calibration.
- The ANW predictive-residual auxiliary loss is aligned to next-token targets and masks `-100` padding positions; raw per-token residuals remain available separately for diagnostics.
- CPU tests for causal isolation, cache equivalence, state persistence/isolation, episodic immutability, calibration gates, finite gradients and arithmetic.
- Reproducible prototype training engine with manifest/tokenizer/data hashes, license and privacy provenance, disjoint document-level train/validation checks, deterministic batching, gradient accumulation, validation metrics and strict atomic full-state checkpoints.

## PLCA first-principles reference (isolated)

The experimental PLCA mathematical reference is in `plca_core.py`. It provides
CPU-testable PyTorch operations for a bounded prediction-error event gate,
normalized-key delta-memory updates, damped split-step Störmer-Verlet dynamics,
and Boltzmann counterfactual branch weights.

Run its focused tests from this directory:

~~~bash
python -m unittest discover -s tests -p 'test_plca_core.py' -v
~~~

This reference is not wired into `HybridSuperBrain10M`, does not change model
defaults or checkpoints, and has not been integrated into EVO-Core 50M. It is a
mathematical correctness oracle, not a trained PLCA brain or a hardware-energy
demonstration. See `../../docs/PLCA_RESEARCH_SPEC.md` for the equations,
assumptions, limits and integration gates.

## Default size

Default language-model configuration: **10,144,645 trainable parameters** (generated by the executable model). ANW is an additional research module and its parameter count must be included separately when instantiated. The exact memory bank and ALU are external components, not neural parameters.

## Reproducible training and recovery

The prototype now includes a small training engine in training.py and a CLI in train.py. It accepts pre-tokenized JSONL only; it does not download data, train a tokenizer or bundle a dataset. Before training, build a provenance manifest as specified in DATA_FORMAT.md. The loader verifies SHA-256 hashes for the tokenizer and data files, checks token ranges, requires unique document IDs and rejects train/validation document overlap. It builds a compact byte-offset index for JSONL documents and reads token blocks lazily, rather than retaining the full corpus as Python tensors in RAM. The index stores hashed document IDs for train/validation leakage checks and fails if the source file changes during or after indexing.

For a separate adaptive-depth experiment, use the paired files `configs/hybrid_super_brain_10m_anw_adaptive.json` and `configs/train_gpu_adaptive.json`. This runs up to four latent refinement steps during differentiable soft-halting training; evaluation may stop each token's refinement earlier, while the whole batch loop ends once all tokens have halted. The current implementation freezes already-halted token states but still executes the batch tensor kernel until all items stop; it is not yet a block-sparse per-token compute kernel. Training therefore costs up to four refinements per token, so profile GPU memory and throughput before a long run. The adaptive mode is opt-in; the standard model config remains fixed-depth until task-quality and compute trade-offs are measured.

Example from this directory:

~~~bash
python train.py \
  --manifest /path/to/reviewed-data/manifest.json \
  --model-config configs/hybrid_super_brain_10m_anw.json \
  --train-config configs/train_gpu_default.json \
  --output-dir /content/drive/MyDrive/Q-mini-Max/experiments/anw-run-001 \
  --device auto
~~~

To resume, pass --resume-from with the exact saved checkpoint path and reuse the same manifest, tokenizer, model configuration and training configuration. Checkpoints include model, optimizer, scheduler, scaler, Python/CPU/CUDA RNG states and the deterministic batch-order cursor; mismatched hashes/configurations are rejected. Save uses a temporary file and atomic replacement. They also preserve the best validation language loss, so resuming does not forget the previous best model-selection metric; a best-metric improvement updates both `best.pt` and `last.pt`. Checkpoints contain Python-pickled optimizer state: load only files from trusted sources.

For a CPU pipeline check, use configs/debug_model.json and configs/debug_train_cpu.json with a tiny, synthetic fixture manifest. That checks the mechanics only; random/synthetic tokens do not teach language or assistant quality. A mounted Google Drive path can be used as output-dir in Colab. Hosted Colab GPU execution has not yet been performed.

## Unified inference state save/resume

When calling the language model with `use_cache=True`, `HybridOutput.inference_state` bundles the GQA layer caches and (when enabled) the ANW workspace/self-state/rolling local-attention cache. Save and restore the bundle as one unit:

~~~python
from model import HybridConfig, HybridSuperBrain10M, HybridInferenceState

config = HybridConfig(enable_anw=True)
model = HybridSuperBrain10M(config).eval()

with torch.inference_mode():
    prefix = model(prefix_token_ids, use_cache=True)
    prefix.inference_state.save("session-state.pt", config=config)

restored = HybridInferenceState.load("session-state.pt", config=config)
with torch.inference_mode():
    continuation = model(
        next_token_ids,
        inference_state=restored,
        use_cache=True,
    )
~~~

The bundle schema is versioned and checks the model configuration, cache layer/head/sequence shapes, finite tensor values, batch consistency and ANW token/tick state. Use only the exact same model weights/checkpoint with which the state was created: the current fingerprint checks configuration, not the model tensor bytes. Episodic memory records are stored separately and are not included in this inference-state file. Treat session bundles as private because they contain internal activations and cached context.

## Run

Python 3.10+ and PyTorch:

```bash
python -m unittest discover -s tests -v
python smoke_test.py --device auto
python benchmark.py --device auto --batch-size 1 --seq-len 128 --warmup 3 --steps 10
```

Colab notebooks: [CPU/GPU smoke test](colab/Hybrid-Super-Brain-10M-Smoke-Test.ipynb) and [Drive-backed training with checkpoint resume](colab/Hybrid-Super-Brain-10M-ANW-Training.ipynb). Select a GPU runtime for training and provide a reviewed data bundle as specified in [DATA_FORMAT.md](DATA_FORMAT.md). Hosted Colab GPU training has not yet been executed.

## Limits

- Random-token smoke tests do not teach language, reasoning or fact extraction.
- The training engine cannot validate whether the source dataset is truthful, safe, correctly deduplicated or legally usable. It requires a dataset provenance/privacy review and held-out test partition; validation loss is not a general assistant-quality score.
- The legacy `HybridConfig()` defaults to `enable_anw=False` for backward compatibility. The ANW-integrated variant is opt-in and has a larger parameter count; use `parameter_count()` on the instantiated model rather than reusing the base-model count.
- The sliding-window ANW kernel avoids a dense T×T score matrix, but it is an unfused correctness reference with O(B·H·T·W·D_head) temporary activation storage. It is not claimed to be faster than FlashAttention/FlexAttention. Its rolling cache only preserves the local attention window; it is not an unlimited long-term context store.
- Episodic retrieval scans a hard-capped vector bank in O(M·d); this is bounded search, not a sublinear ANN index.
- The current sequence-to-memory adapter queries the capped index synchronously on CPU; accelerator-scale retrieval needs a separately profiled device-resident or ANN index.
- The unified inference-state bundle validates model configuration and cache shapes, but does not hash the full model tensor weights. Resume it only with the exact same model checkpoint; persistent episodic records remain a separate file.
- Confidence abstains until the confidence head has been trained from correctness targets and then calibrated on a disjoint held-out set with `ConfidenceCalibrator`; evidence is still required. Training-time self-correctness targets are not a substitute for held-out calibration, and calibration alone does not prove an answer true.
- ACT training evaluates the full configured refinement budget to preserve differentiable halting; it does not reduce training-time compute. Only evaluation/inference can exit early. Expected depth and maximum executed steps are logged so the quality/compute trade-off can be measured.
- The ANW residual objective is a one-step workspace prediction-error proxy, not a complete variational free-energy objective. Its usefulness must be demonstrated by ablations and held-out task metrics; the confidence head also requires training and separate calibration.
- Canonical episode payloads are immutable; derived summaries are versioned separately.
- Heartbeat permission is an explicit one-tick budget token; this module does not run a background process or execute tools.
- Five-symbol fake quantization is not a packed kernel and does not demonstrate energy savings.
- Benchmarks report latency and throughput, not energy. Energy requires physical power measurement.
- No consciousness, AGI, human-level or frontier-model capability claim is made.

The 10M language model is an engineering test-bed, not the final 2B model. ANW components require training, ablations, profiling and evaluation before integration into the 50M/500M/2B checkpoints.
