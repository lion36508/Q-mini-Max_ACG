# PLCA-Omega NumPy reference — engineering specification

## Decision

Keep PLCA-Omega as an isolated, optional research prototype. Do not wire it into
EVO-Core 50M, change the default model graph, or migrate existing checkpoints
until an architecture decision record selects modules and matched-budget
ablations demonstrate value.

## State and boundaries

The vector sandbox maintains latent workspace z, momentum p, a slow self
summary, fixed-shape fast associative memory, bounded episodic records, bounded
actor-conditioned estimates, four scalar modulators, homeostatic controls,
a bounded attention-schema focus controller and finite counterfactual latent rollouts.
The environment, actor observations, evidence verifier, compute meter and
scheduler remain external. The code does not own a background task or action
channel.

Mutable memory, actor beliefs, self state, focus and control signals are local to
one PLCAOmegaBrain instance. Use one instance per concurrent session, or call
`reset_session()` before reusing an instance for a different session. Reset
clears session state but retains encoder, predictor and learned EP parameters.
Concurrent session multiplexing is not implemented.

## Seven module contracts

1. Neuromodulation: four bounded scalar control signals. Update sources are
   named numerical inputs. Their mappings are heuristics and require ablation.
2. Reflex cache: a canonical float32 signature is hashed in O(d); dictionary
   lookup is expected O(1) in entry count. Cache insertion requires verified
   feedback and error no greater than the configured threshold. Repeated
   verified observations are required before use.
3. Go/No-Go brake: output is approved only when every required evidence field
   exists, is finite/in-range, meets thresholds and the caller passes a boolean
   true verification flag. Truthy strings such as "false" are rejected. This
   is an interface-level veto, not an anti-hallucination theorem.
4. Other-mind state: one bounded, isolated vector per actor identifier.
   Belief updates require explicit observations; absence is represented by
   maximum uncertainty.
5. Sleep and pruning: caller-authorized rest invokes one bounded cleanup tick.
   Fast-memory values below threshold are removed; remaining values decay.
   Episodic salience is decayed and low-salience records are deleted. Conflict
   and surprise controls decay after consolidation; physical energy is not
   created by sleep. The reference does not prune neural model weights.
6. Curiosity: boredom is updated from explicit information-gain input. When
   its threshold is crossed, the module asks the caller for candidates or ranks
   a supplied candidate pool by vector novelty. It has no language-question
   generator or environment-exploration authority.
7. Attention schema: a bounded focus vector is updated from the current
   target. A focus perturbation is permitted only after at least one prior
   position exists, residual remains high while movement stagnates, and the
   configured escape cap has not been reached. This is a heuristic, not proof
   of self-awareness or guaranteed escape from local minima.
8. Counterfactual rollouts: a finite number of latent trajectories is
   simulated with real fast memory held frozen. Each branch is scored by
   prediction residual, target mismatch and momentum cost; normalized
   softmax weights fuse the endpoints. It is not an exact path integral, and
   no trained world-model calibration is implied.
9. Equilibrium Propagation: the small output layer uses energy
   E(s;W,x)=0.5||s-(Wx+b)||² and target cost C(s,y)=0.5||s-y||². Its free
   equilibrium is s0=Wx+b; its nudged equilibrium is
   s_beta=(s0+beta*y)/(1+beta). The update uses
   (dE/dtheta at s_beta - dE/dtheta at s0)/beta. This tests two-phase contrast
   on a model where equilibrium is analytic. It does not imply that arbitrary
   PLCA dynamics or the five-symbol quantizer satisfy EP assumptions.

## Five-symbol integer operator

Each row uses a power-of-two scale 2^e; codes are {-3,-1,0,1,3} and represent
{-1.5,-0.5,0,0.5,1.5} times 2^e. The runtime accumulator computes c*x by
selecting x, x+(x<<1), and their sign inverses, then applies the row's final
bit shift. The integer activation operator does not perform floating multiplies.
Weight quantization and all non-quantized parts of the synthetic brain remain
ordinary floating-point NumPy operations. The reference is slow, intentionally
simple, and bounded to int64 output.

## Memory and compute accounting

Fast-memory storage is O(H*d^2) for H heads of width d; it is independent
of token count only while configured dimensions remain fixed. Episodic storage
is O(K*d) for capacity K. Reflex storage is bounded by entry count and vector
width. Hashing an input costs O(d), so cache lookup is not O(1) in the full
input-size model.

A prediction and event threshold are computed before a skip. Therefore an
accepted skip does not have zero cost. No energy estimate is inferred from
nonzero weights or a hand-selected operation multiplier. The caller may pass
`measured_compute_cost` to any inference step, including a reflex-cache hit;
otherwise the energy-control state is unchanged by compute. External measurement
must provide compute cost and any rest credit.

## Validation gates before any integration

- Compare the attention-schema focus controller with a no-schema baseline and
  report bounded escape counts, false-trap rates and task outcomes.
- Compare counterfactual rollouts against one-branch/no-branch baselines at
  matched compute, and report model-prediction calibration and branch diversity.
- Compare modulators against fixed-seed ablations and show each scalar changes
  a measurable policy outcome rather than just its log value.
- Measure reflex exact-hit precision, false-hit rate, cache-key cost and end-to-end
  latency against an uncached baseline at the same quality requirement.
- Evaluate brake calibration, false-accept/false-veto rates and adversarial
  evidence failures on held-out tasks.
- Test actor isolation, missing-observation behavior and actor-capacity eviction.
- Compare sleep consolidation against no-sleep and replay-only baselines with
  immutable anchor tasks and rollback.
- Evaluate curiosity on a controlled environment where selected probes have
  measurable information gain.
- Compare EP gradient estimates with analytical gradients over several beta
  values; extend to a convergent recurrent energy model before broad claims.
- Benchmark the integer matvec against an int8/int4 baseline and verify
  accumulation, saturation, rounding, scale metadata and export round-trip.
- Report latency, peak RAM, task quality and measured joules per equivalent task.

A passing unit suite is necessary but is not evidence that all seven modules
improve intelligence, nor that the synthetic agent is conscious.
