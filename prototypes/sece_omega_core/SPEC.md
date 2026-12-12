# SECE-Ω Core — implementation specification

## Scope
A standalone PyTorch research component. No QZ1 model-package imports and no checkpoint changes. Tensor sequence operations are batched. Thought integration uses an explicit eight-step static unroll; offline base-5 serialization uses Python loops over 11-symbol blocks and is not part of the forward pass.

## Byte patcher
Input is an integer tensor [B,N] with values in [0,255]. The byte embedding retains exact byte positions; causal entropy thresholds generate patch-boundary metadata and a learned boundary embedding. A rolling histogram is built via one-hot prefix sums. Memory for this implementation is O(B·N·256), a known efficiency limit for long streams.

## Wave field
Per-channel taps:
g_m[r] = c_m exp(-softplus(a_m) r) cos(sigmoid(f_m) π r), for 0≤r<K.
The normalization c_m makes the absolute tap sum one. FFT length is the next power of two at least N+K−1, preventing circular aliasing in the returned first N samples. Full-sequence temporary storage is O(B·d·Nfft). Streaming state is [B,K−1,d], fixed with respect to total duration when K,d are fixed. This is a truncated FIR approximation; information older than K−1 projected frames is not retained exactly.

## 5-symbol quantization
Weights are flattened into equal groups. Each group receives RMS scale γ; normalized weights select the nearest member of the five-value codebook. The forward value is hard quantized and backward derivative is identity (STE). The packer maps 11 integer symbols into a 26-bit base-5 block and concatenates blocks little-endian. Packed bytes are a storage representation, not a low-bit execution kernel.

## Thought dynamics
Potential V(q;x)=½ Σᵢ kᵢ(qᵢ−xᵢ)², kinetic energy T(p)=½Σᵢpᵢ², stiffness kᵢ>0, damping γ≥0. One conservative KDK step:
p½ = p − η/2 ∇V(q;x)
q⁺ = q + ηp½
p* = p½ − η/2 ∇V(q⁺;x)
then dissipative contraction p⁺ = exp(−γη)p*.
The KDK part is symplectic for the separable Hamiltonian; the damped composition is not. Stability guard requires η sqrt(max(k)) < 2. Eight steps are statically unrolled. The threshold freezes per-example state and reports a step count, but does not skip kernels or reduce FLOPs yet.

## Orthogonal fast weights
Protected basis U is orthonormal. Batch count C is 1–64. Project X into the null space of U, add positive ridge λ to the C×C Gram matrix, solve using FP32 Cholesky, and compute least-squares ΔW. A final projection corrects numerical leakage into the protected span. Only U is protected; this is not global continual learning or a proof of zero forgetting.

## Verification
Tests cover UTF-8 byte input, causal patch detection, FFT causal isolation and chunk/full equivalence, codebook/STE and base-5 roundtrip, bounded differentiable thought, state freezing, one-shot association learning, protected-subspace drift, and integrated forward/backward. GPU metrics are reported only when benchmark.py is run on GPU. TPU remains unverified.
