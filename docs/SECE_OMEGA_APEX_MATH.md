# SECE-Ω Apex mathematical contracts

## Five-symbol quantization

Codebook (C=(-1.5,-0.5,0,0.5,1.5)), per-group RMS scale
[
s_g=sqrt{rac{1}{|g|}sum_{iin g}w_i^2+epsilon}.
]
Normalize (z_i=w_i/s_g). Nearest-symbol boundaries are (-1,-0.25,0.25,1). Strict threshold comparisons assign midpoint ties to the lower code, matching an ordered nearest-distance `argmin`. The identity STE is a training surrogate; it does not create an integer runtime.

## Base-5 archive

Eleven symbol IDs encode one integer
[
v=sum_{i=0}^{10} c_i 5^i < 5^{11}<2^{26}.
]
Blocks are concatenated as 26-bit little-endian fields. The versioned header stores magic, format version and symbol count. Group scales are not included in this symbol-only archive.

## Dual-form wave

For mode (m), let (p_m=e^{-alpha_m+iomega_m}), with (alpha_m>0). Define
[
z_{t,m}=p_m z_{t-1,m}+u_t,qquad y_{t,m}=Re(z_{t,m}).
]
The impulse response is (h_{r,m}=e^{-alpha_m r}cos(omega_m r)). The FFT path computes the same causal finite-sequence convolution; streaming retains one complex state per mode/channel. The recurrence is sequential across token positions and is not itself a parallel GPU speed claim.

## Orthogonal fast update

For protected orthonormal basis (U), project keys
[
X_perp=X-(XU)U^	op.
]
With residual (R=Y-XW^	op), solve
[
( X_perp X_perp^	op+lambda I )Z=X_perp
]
using FP32 Cholesky and set (Delta W=R^	op Z), followed by
[
Delta Wleftarrow Delta W-(Delta WU)U^	op.
]
This protects only the supplied span of (U), not all learned behavior.

## Sheaf consistency

For an oriented edge (e=(u,v)) with restriction maps (ho_{u,e},ho_{v,e}), residual
[
r_e=ho_{u,e}x_u-ho_{v,e}x_v.
]
Anchors add residual (x_a-ar x_a). Energy is half the sum of squared residual norms. Zero energy means the supplied linear edge and anchor constraints are satisfied; it does not certify factual truth.

## Damped KDK attractors

The routed module selects a bounded set of banks/centres, defines
[
V(q)=rac12sum_i k_i(q_i-c_i)^2,quad T(p)=rac12|p|^2,
]
and performs a fixed maximum of damped kick-drift-kick steps. Damping makes the full map dissipative; do not describe the damped composition as symplectic. The current stop signal is a bounded proxy, not a general Lyapunov proof for a learned nonlinear system.
