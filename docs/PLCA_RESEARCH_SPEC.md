# PLCA — Principle of Least Cognitive Action
## Research specification and mathematical correctness contract

**Status:** proposed research direction; not an accepted physical law, trained architecture, or consciousness claim.  
**Target:** first validate the reference mathematics in the 10M engineering test-bed, then consider an explicit architecture decision for EVO-Core 50M.  
**Scope:** one shared Brain. The environment, scheduler, actuator and external memory adapters remain outside the Brain.

## 1. Central hypothesis

PLCA proposes that a single bounded trajectory objective can coordinate latent inference, prediction, memory access, attention control, resource use and counterfactual planning:

> Given observations, caller-owned state and a finite compute budget, prefer cognitive trajectories that achieve the required predictive/task outcome with low accumulated prediction error, memory inconsistency, uncertainty and resource cost.

This is a useful **unifying design objective**. It is not yet a derivation of cognition from a new physical law. Classical stationary-action mechanics does not say that every physical path is a global minimum; action is generally stationary. External inputs, discrete memory writes, reset events and irreversible updates also make this a hybrid driven system rather than a closed conservative Hamiltonian system.

PLCA must earn acceptance through equations, numerical oracles, matched baselines, ablations and measured resource use. A self-report or low scalar energy is not evidence of consciousness.

## 2. State and boundary

For one session, define

\[
\Psi_t=(z_t,p_t,M_t,a_t,I_t,h_t,\mathcal E_t)
\]

where:

- \(z\in\mathbb R^d\): latent workspace position;
- \(p\in\mathbb R^d\): latent momentum;
- \(M\in\mathbb R^{H\times d_v\times d_k}\): fixed-size fast associative memory;
- \(a\in\mathbb R^{d_a}\): attention-schema state;
- \(I\in\mathbb R^d\): slow autobiographical identity;
- \(h=(E,S,D,B)\in[0,1]^4\): normalized resource, surprise, dissonance and boredom/novelty-control variables;
- \(\mathcal E\): bounded episodic records with provenance, timestamps, expiry and deletion semantics.

The Brain receives observations and returns latent predictions, proposed actions/tokens and updated caller-owned state. It does not own a terminal, robot, browser, filesystem, external sensor or scheduler. No unbounded background loop is part of this specification.

## 3. Candidate cognitive Hamiltonian and dissipative dynamics

A first candidate Hamiltonian is

\[
\mathcal H(z,p; x,M,I,h)
=\tfrac12p^\top G^{-1}p
+U_{\rm pred}(z;x)
+\lambda_M U_{\rm mem}(z;M,I)
+\lambda_h U_{\rm homeo}(h)
+\lambda_c C_{\rm compute}(z,h).
\]

Here \(G\succ0\) is a mass/metric matrix. \(C_{\rm compute}\) is an engineering resource regularizer, not automatically a thermodynamic potential. The coefficients and units must be calibrated or explicitly treated as dimensionless research hyperparameters.


### 3.1 One cognitive trajectory objective

To make “least cognitive action” operational, define one finite-horizon objective over admissible trajectories and controller choices:

\[
\boxed{
\mathcal J_{\rm PLCA}[\Psi,u]
=\Phi_T(\Psi_T)
+\int_0^T\!
\left[
\ell_{\rm pred}
+\lambda_M\ell_{\rm mem}
+\lambda_h\ell_{\rm homeo}
+\lambda_u\ell_{\rm uncertainty}
+\lambda_c C_{\rm compute}
+\lambda_r\mathcal R
\right]d\tau .
}
\]

The admissible trajectory must satisfy the latent dynamics below plus the declared bounded update maps for \(M,a,I,h,\mathcal E\). The control \(u\) contains bounded branch, focus and compute-allocation choices. The terminal term \(\Phi_T\) scores task completion, evidence coverage and unresolved uncertainty. Coefficients are explicit trade-offs that require ablation; do not silently call dimensionless penalties joules.

The engineering proposal is to minimize this single objective over a finite compute horizon. Its latent mechanical subproblem is described by the phase-space action below. This distinction matters: the optimization objective unifies the design, while Rayleigh friction, discrete writes and externally granted rest ticks make the actual runtime a driven dissipative hybrid system—not a new conservative physical law.

For the reversible latent subsystem, use the canonical equations:

\[
\dot z=\nabla_p\mathcal H=G^{-1}p,
\qquad
\dot p=-\nabla_z\mathcal H.
\]

Dissipation is a non-conservative force. A Rayleigh-style term

\[
\mathcal R(\dot z;h)=\tfrac12\dot z^\top\Gamma(h)\dot z,
\qquad \Gamma(h)\succeq0
\]

gives the driven damped dynamics

\[
\dot z=G^{-1}p,
\qquad
\dot p=-\nabla_z\mathcal H-\Gamma(h)G^{-1}p+B e_t,
\]

where \(e_t\) is an explicitly supplied prediction-error drive and \(B\) is a learned input map.

The corresponding conservative action is

\[
\mathcal S[z,p]=\int(p^\top\dot z-\mathcal H)\,d\tau.
\]

The dissipative force must be added through a Lagrange-d'Alembert/Rayleigh formulation or a structure-preserving split. It must not be described as a purely symplectic Hamiltonian flow. The full cognitive state is hybrid: \(M,a,I,h,\mathcal E\) have their own bounded discrete or continuous update contracts, and are not magically determined by the \(z,p\) equations.

### 3.1 Reference integrator

For unit mass and linear momentum damping, use a split step:

1. \(p\leftarrow e^{-\gamma\Delta\tau/2}p\)
2. \(p\leftarrow p-\frac{\Delta\tau}{2}\nabla U(z)\)
3. \(z\leftarrow z+\Delta\tau p\)
4. \(p\leftarrow p-\frac{\Delta\tau}{2}\nabla U(z)\)
5. \(p\leftarrow e^{-\gamma\Delta\tau/2}p\)

The conservative middle kick-drift-kick map is Störmer-Verlet and is symplectic for the smooth conservative subproblem. The combined damped map is not symplectic; it is a split, dissipative integrator. Step size must be checked against the highest relevant curvature/frequency. For the scalar harmonic oscillator, the fixed-step Verlet stability condition is \(\Delta\tau\,\omega<2\); this is not a universal guarantee for learned nonlinear potentials.

### 3.2 Equilibrium and stopping

A finite compute budget always applies. A candidate stop condition may combine

\[
\|p\|^2+\|\nabla_z U\|^2<\epsilon_{\rm eq}
\]

with uncertainty, task confidence, energy budget and a hard maximum tick count. The model must also support abstention or returning a partial result when the budget expires. A low gradient alone does not prove that a useful answer has been found; local minima and saddle points are possible.

## 4. Prediction-error event gate

A bounded control gate can use

\[
\tau_t=\tau_0\exp\left(
\kappa_E(1-E_t)-\kappa_S S_t
\right),
\qquad
g_t=\mathbf1[\eta_t>\tau_t],
\]

where \(\eta_t\ge0\) is a prediction-error norm, \(E,S\in[0,1]\), and the exponent is clipped for numerical safety.

Interpretation: low available budget raises the threshold; high surprise lowers it. The prediction and gate themselves still consume compute and energy. The gate only skips the downstream expensive path when the event is rejected. Exact zero power requires hardware-level power gating and measurement; it does not follow from \(\eta_t=0\).

## 5. Fixed-size delta fast memory

Let \(M\) map keys to values. Normalize a feature key:

\[
k=\frac{\phi(k_{\rm raw})}{\|\phi(k_{\rm raw})\|_2+\epsilon},
\qquad
\hat v=Mk,\qquad
\delta=v-\hat v.
\]

Use two distinct controls: write strength \(\beta\in[0,1]\), and optional global decay \(\lambda_d\in[0,1)\):

\[
\boxed{M^+=(1-\lambda_d)M+\beta\,\delta k^\top.}
\]

Do not combine \((1-\beta)M\) with a full-strength delta correction: these are different effects. With \(\lambda_d=0\), \(\|k\|=1\), and \(\beta=1\), the updated memory reads exactly \(M^+k=v\). For any query \(q\) with \(k^\top q=0\), the rank-one correction leaves \(Mq\) unchanged at that update. Neither property prevents interference between non-orthogonal keys across many writes.

The matrix has fixed shape with respect to token count \(N\), but its session memory is still \(O(Hd_vd_k)\), and each read/update is \(O(Hd_vd_k)\) per token. Total sequence work remains proportional to \(N\) times that per-token cost. This is not O(1) total memory, nor O(1) arithmetic independent of model width.

The current plca_core.py provides a differentiable PyTorch reference update and tests exact single-key correction and orthogonal-query preservation. It does not claim a production kernel or trained retrieval quality.

## 6. Attention-schema steering and trap escape

A testable controller can track a focus summary \(a_t\), current salience/concentration, focus persistence and unresolved residual. Define a trap score only when the latent state has stagnated while objective residual remains high, for example

\[
r_{\rm trap}=
\operatorname{clip}\left(
e^{-\|z_{t+1}-z_t\|^2/\sigma_z^2}
\operatorname{softplus}(U_t-U_{\rm target}),0,r_{\max}
\right).
\]

Then update \(a\) with a bounded focus objective plus a repulsion direction derived from the gradient of the trap score. The implementation must demonstrate that the new focus changes retrieval and improves held-out problem solving, rather than merely changing an internal vector. Limit kick magnitude and retry count; do not permit an unbounded oscillation.

## 7. Counterfactual branches

For \(K\) bounded branches, perturb momentum or action proposals and roll out a frozen-memory world model. Assign each branch a cumulative action

\[
\mathcal S_k=\sum_{\tau=1}^{T_{\rm imag}}
\left[
\ell_{\rm pred}^{(k)}
+\lambda_D D_\tau^{(k)}
+\lambda_S S_\tau^{(k)}
+\lambda_C C_\tau^{(k)}
\right]\Delta\tau.
\]

A stable branch weighting is

\[
w_k=\operatorname{softmax}_k(-\beta_{\rm inv}\mathcal S_k).
\]

The weighted outcome may be selected or fused under a declared policy. Three or four samples are a finite candidate search, not an exact Feynman path integral. Keep \(M\) frozen during imaginary rollouts, include uncertainty and compute cost in the action, and test whether the extra branches beat a one-branch baseline at matched compute.

## 8. Homeostasis and multiple time scales

A bounded starting point is:

\[
E_{t+1}=\operatorname{clip}(E_t-c_{\rm tick}n_{\rm ops}
+r_{\rm idle}n_{\rm rest},0,1),
\]

\[
S_{t+1}=\operatorname{clip}(\rho_S S_t+(1-\rho_S)\tilde\eta_t,0,1),
\]

\[
D_{t+1}=\operatorname{clip}(\rho_D D_t+(1-\rho_D)\tilde d_t,0,1),
\]

\[
B_{t+1}=\operatorname{clip}(\rho_B B_t+(1-\rho_B)(1-\tilde g_t),0,1).
\]

Here \(n_{\rm ops}\), \(n_{\rm rest}\), prediction error, memory conflict and information-gain proxy are supplied/measured quantities. These are internal control variables, not biological metabolism or felt pain, boredom or pleasure. Resource recharge must be granted by the external scheduler; the Brain must not assume that wall-clock idle time or a continuous process exists.

Use separate clocks:
- fast latent ticks for \(z,p,a\);
- session/task steps for \(M\), episodic retrieval and outcome feedback;
- slow authorized consolidation for \(I\), with explicit retention and rollback.

## 9. Five-symbol arithmetic: scope of the claim

The codebook \(\{-1.5,-0.5,0,+0.5,+1.5\}\) is a quantization alphabet, not by itself an integer multiplier-free execution proof. If activations are integer/fixed-point, \(0.5x\) can be a right shift under a declared rounding convention and \(1.5x=x+(x\gg1)\) can be shift-add. A general per-row real scale still needs a multiply or a separately represented power-of-two scale. Signed rounding, accumulator width, saturation, zero-skipping, sparsity metadata and end-to-end operator coverage must be tested. The current PyTorch fake-quantization path is not a packed low-bit kernel and does not demonstrate lower wall power.

## 10. Training proposal: Equilibrium Propagation as a hypothesis

Equilibrium Propagation (EP) has a defined two-phase formulation for energy-based models: a free phase and a weakly nudged phase. Under its assumptions and in the small-nudge limit, a contrast of parameter derivatives estimates the gradient of the corresponding objective. It is not a drop-in guarantee for any arbitrary latent simulator.

Required experiment:
1. use a tiny smooth float32/float64 energy network;
2. compare EP estimates against autograd gradients across several nudge strengths;
3. report convergence, truncation and fixed-point residual;
4. test recurrent and stateful terms separately;
5. only then add the five-symbol quantizer as a separately measured STE/quantization-aware approximation.

EP may reduce the need to retain a long unrolled trajectory in some implementations. It does not prove O(1) training memory: parameters, optimizer state, equilibrium activations, replay buffers and solver workspace still consume memory.

## 11. Executable reference and acceptance gates

Run the isolated CPU reference tests from the prototype directory:

~~~
cd prototypes/hybrid_super_brain_10m
python -m unittest discover -s tests -p 'test_plca_core.py' -v
~~~

Current reference coverage:
- event threshold responds monotonically to normalized energy and surprise;
- exact zero residual rejects the downstream event;
- normalized-key delta update corrects the current key at \(\beta=1\);
- orthogonal read direction is preserved for a no-decay rank-one write;
- write strength and global decay are independent;
- fast-memory tensor shape remains fixed over repeated writes;
- damped Verlet is finite and dissipates oscillator energy in a test fixture;
- undamped Verlet has bounded harmonic-oscillator energy error for the tested step size;
- state updates remain differentiable;
- Boltzmann weights are normalized and favor lower action.

These tests validate the reference equations on fixtures only. They do not establish energy savings, assistant quality, long-context retrieval, learned cognition, consciousness or a production runtime.

### Before integration into EVO-Core 50M

1. Derive and review the complete hybrid state/update equations, dimensions, units and reset semantics.
2. Add property tests and FP64 oracles for nonlinear potentials, batch/head broadcasting and long trajectories.
3. Compare delta memory against exact episodic retrieval and attention at matched quality, memory and compute.
4. Profile event-gate overhead and actual dynamic energy on hardware; report joules per equivalent task.
5. Compare damped split integration with ordinary recurrent updates over matched latent-tick budgets.
6. Measure counterfactual improvement against one-branch and no-planning ablations.
7. Compare EP gradients with autograd on the same energy model; quantify all approximation error.
8. Freeze a parameter/state/activation/optimizer ledger and produce the actual instantiated 50M parameter count.
9. Integrate only behind an opt-in config after review; preserve the current baseline and checkpoint migration guarantees.

## 12. References

- Landauer's principle and the distinction between reversible/irreversible logical operations: [Stanford Encyclopedia of Philosophy — Information, Entropy, and the Physics of Computation](https://plato.stanford.edu/entries/information-entropy/).
- Scellier & Bengio, *Equilibrium Propagation: Bridging the Gap between Energy-Based Models and Backpropagation* (2017): [Frontiers in Computational Neuroscience](https://doi.org/10.3389/fncom.2017.00024).
- Structure-preserving integration for damped Hamiltonian systems: [Discrete and Continuous Dynamical Systems](https://doi.org/10.3934/dcds.2020407).
- Störmer-Verlet/leapfrog symplectic integration and its fixed-step harmonic stability limit: [Modified trigonometric integrators](https://arxiv.org/abs/1305.3216).
- Fast-weight associative memory and later delta-rule correction: [Jürgen Schmidhuber — Fast Weight Programmers](https://people.idsia.ch/~juergen/fast-weight-programmer-1991-transformer.html).

---

**Decision requested from research review:** accept PLCA as a hypothesis and test program, not yet as the sole proven law of cognition. The next evidence should come from reproducible reference tests and ablations, not from naming the architecture a physical field.
