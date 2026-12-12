# SECE-Ω Core — isolated research prototype

**Status:** first executable PyTorch reference, not a trained assistant or production model. This is an experimental branch under prototypes/sece_omega_core/; it does not alter QZ1/EVO model graphs, checkpoints, tokenizer defaults, or training pipelines.

## Implemented

1. **EntropyBytePatcher** consumes raw UTF-8 byte IDs (0–255), estimates causal rolling-window byte-distribution entropy, and marks patch starts. It is not BPE; nor is it yet a semantic concept detector.
2. **DampedSpectralWaveField** learns damped oscillatory impulse responses and applies causal linear FFT convolution. No QKᵀ or softmax. Full-sequence mode is O(N log N) time and O(N) temporary memory. Chunk mode retains K−1 projected frames, O(K·d) state for fixed K and width d; the FIR response is truncated, not infinite-context.
3. **Five-symbol weights** use group-RMS nearest-codebook fake quantization to {-1.5,-0.5,0,+0.5,+1.5} with STE, plus offline base-5 bitstream packing (11 symbols per 26-bit block). Ordinary PyTorch linear kernels still multiply floating-point values; add/sub/shift-only inference needs a separately implemented and profiled integer kernel.
4. **ContactHamiltonianThought** uses bounded, statically unrolled KDK integration of a damped separable oscillator. The conservative KDK substep is symplectic; damping makes the total update dissipative and not symplectic. The energy mask freezes latent state per example, but all unrolled tensor steps are still evaluated, so this is not compute-saving early exit.
5. **OrthogonalFastWeights** performs a batched ridge update for up to 64 samples using a C×C Cholesky solve. The update is projected into the null space of a supplied orthonormal protected basis; finite precision drift is projected out after the solve. This protects the selected linear subspace, not all learned behavior or an entire neural network.
6. **SECEOmegaCore** integrates raw bytes → patch features → causal spectral mixing → pooled state → fast-memory retrieval → bounded latent thought state.

## Run tests and benchmark

Requires Python 3.10+ and PyTorch 2.2+ (locally tested with PyTorch 2.10.0 CPU):

~~~bash
python -m unittest discover -s tests -v
python benchmark.py --device auto --seq-len 1024 --batch-size 1 --d-model 64
~~~

For a Colab T4 run, open SECE_Omega_Core_Colab.ipynb and select a GPU runtime. It clones this feature branch, runs unit tests, and prints forward latency, throughput, peak CUDA allocation, process RSS, and one-shot plasticity/protected-subspace metrics. CPU is used when CUDA is unavailable. TPU is **not certified**: no XLA-specific kernel or end-to-end TPU run is included.

## Mathematics and limits

For byte sequence b₁…bₙ, a causal rolling histogram estimates pₜ(j) over the previous W bytes and Hₜ = −Σⱼ pₜ(j) log pₜ(j). A patch boundary is marked when Hₜ ≥ τ or Hₜ−Hₜ₋₁ ≥ δ. This is a deterministic segmentation heuristic, not semantic understanding.

Each channel has truncated Green taps gₘ[r] ∝ exp(−αₘr) cos(ωₘr), r=0…K−1, αₘ>0. Mixing is causal depthwise convolution yₜ,ₘ = Σᵣ gₘ[r]xₜ₋ᵣ,ₘ, implemented with zero-padded FFT so the output is linear rather than circular convolution.

Five-symbol quantization selects nearest codebook values after group-RMS scaling. The STE is a training surrogate, not a claim that inference executes only additions. The 11-symbol/26-bit serializer uses 2.36 bits per symbol per complete block (plus final byte padding); this is not an executable packed kernel.

For orthonormal protected basis U, Xₚ = X − (XU)Uᵀ, residual R = Y − XWᵀ, and A = XₚXₚᵀ + λI. Cholesky solves Z=A⁻¹Xₚ; ΔW=RᵀZ is then re-projected so ΔWU≈0. Thus WU is preserved up to numerical tolerance. It does not protect directions omitted from U.

This prototype does **not** establish a 35M model, 10 MB inference footprint, infinite context, zero forgetting, transformer superiority, AGI, consciousness, energy savings, or T4/TPU speed advantage. The benchmark is synthetic. A serious comparison needs a trained model, matched baselines, held-out tasks, power instrumentation, accuracy/quality metrics, and accelerator profiling.

## Next gates

- Learn reusable causal rules and evaluate on held-out layouts rather than memorized state/action pairs.
- Add a trained concept-patching objective, multi-task training and a validated language decoder before calling this a language model.
- Profile custom packed 5-symbol kernels; do not infer speed or energy from storage bit-rate.
- Measure quality/latency/memory/energy trade-offs against matched transformer and recurrent baselines.
- Validate XLA/TPU semantics and numerical behavior before advertising TPU support.


## SECE-Ω 2.02B architecture verification

The 2.02B parameter budget and math checks are implemented in \`verify_sece_2b_math.py\`. This tool computes the exact component budget from \`sece_omega_2b_config.json\`, builds a zero-storage PyTorch meta skeleton, validates the detachable-attention parameter delta, checks scalar BIBO / continuous Lyapunov / CFL / Cholesky / null-space equations, estimates Base-5 payload plus scale metadata, and can run a real scaled forward/backward smoke test.

\`\`\`bash
python -m unittest discover -s tests -v
python verify_sece_2b_math.py --device cpu --scaled-backward --seq-len 128 --d-model 64 --output verification_report.json
\`\`\`

For Colab width-0.25 testing (\`d_model=512\`), open \`SECE_Omega_2B_Math_Verification.ipynb\` and select a T4 GPU runtime. The meta skeleton verifies shapes only; the scaled run uses the existing compact reference core, not all 24 production layers. See \`SECE_OMEGA_2B_MATH_VERIFICATION.md\` for assumptions and memory estimates.
