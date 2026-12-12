# PLCA-Omega — NumPy-only reference sandbox

**Status:** experimental, untrained vector-state prototype.  
**Runtime dependency:** NumPy. Python standard library otherwise.  
**Scope:** correctness-first research sandbox for seven biology-inspired control ideas; it is not EVO-Core 50M and is not connected to a language tokenizer or trained model weights.

## Run it

From this directory, install NumPy and run:

    python -m pip install numpy
    python -m unittest discover -s tests -v

The entry point is plca_omega_brain.py. The following is an API sketch:

    import numpy as np
    from plca_omega_brain import PLCAOmegaBrain

    brain = PLCAOmegaBrain(d_in=32, d_model=64, n_heads=4, d_out=16)
    observation = np.random.default_rng(7).normal(size=32).astype(np.float32)
    result = brain.perceive_and_think(
        observation,
        confidence=0.9,
        evidence_coverage=0.9,
        uncertainty=0.1,
        risk=0.1,
        contradiction=0.1,
        evidence_verified=True,  # must come from a trusted caller/evaluator
    )
    print(result["mode"], result["approved"], result["ticks"])

Without caller-supplied evidence the output brake fails closed. The example's
numbers are only an API demonstration; they are not calibrated confidence or
proof that a prediction is correct.

## Seven modules and their actual contracts

| Proposed biological analogy | Implemented software contract | Important boundary |
|---|---|---|
| Four neuromodulators | Bounded DA/NA/ACh/5-HT control scalars updated from explicit reward, surprise, novelty, conflict and budget inputs | Heuristic control signals; not neurotransmitters, feelings or a faithful neuroscience model |
| Cerebellum / System-0 | Exact canonical float32 input-signature cache with expected O(1) dictionary lookup after O(d) hashing | A hit requires repeated, externally verified feedback below an error threshold; not approximate generalization or a proven 10× speedup |
| Basal-ganglia Go/No-Go | Explicit confidence, evidence coverage, uncertainty, risk and contradiction thresholds | Fails closed on missing/unverified evidence; cannot guarantee hallucination elimination |
| Theory of Mind | Actor-keyed and isolated belief vectors updated only from explicit actor observations | A small state estimator, not access to another person's actual intentions |
| Sleep / pruning | Explicit rest-scheduler call, fast-memory threshold pruning and bounded episodic-record decay/removal | No background heartbeat, circadian clock, biological NREM/REM, automatic energy creation or model-weight pruning |
| Epistemic curiosity | Boredom-like control variable plus a bounded candidate-selection request | It does not invent semantic questions; caller/environment supplies candidates |
| Attention schema / trap escape | Bounded focus summary, residual-and-stagnation check, and capped focus perturbation | A heuristic controller; it must beat a no-schema baseline on held-out tasks |
| Counterfactual planning | Three bounded latent rollouts by default, with frozen real memory and softmax action weighting | A finite rollout heuristic, not an exact path integral or a learned calibrated world model |
| Equilibrium Propagation | Two-phase free/nudged equilibrium update for a tiny quadratic energy model, plus a fast-memory update in the wrapper | Demonstration only: it does not prove EP for the whole recurrent system and does not directly train discrete five-symbol codes |

## Corrected numerical contracts

- Five-symbol arithmetic: quantize_5_symbol_power2 stores codes {-3,-1,0,1,3} and a per-row power-of-two exponent. shift_add_matvec_int performs the integer activation operator with Python integer additions/subtractions and bit shifts. It is a slow correctness oracle, not a fast kernel. Quantization is a floating-point setup operation; the rest of the brain still uses float32/float64 NumPy operations. This is not an end-to-end multiplier-free model.
- Memory complexity: ResonantDeltaField has fixed shape with respect to sequence length, but stores O(heads × width²) values. Reads and writes also scale with width. EpisodicMemory is bounded by configured capacity, not constant-size independently of that capacity.
- Event gate: prediction and threshold calculation run before a skip decision. A skip can avoid later refinement, but does not have zero energy cost. Hardware energy must be measured externally.
- Verlet: exact half-damping surrounds a conservative kick-drift-kick substep. Only that conservative middle map is symplectic; damping makes the complete map dissipative.
- Counterfactual weighting: softmax weighting of a finite candidate list is a bounded branch-selection approximation, not an exact path integral.
- Online learning: the EP example stores one small parameter matrix and uses two equilibrium states. Its memory is bounded with respect to an unrolled sequence in this reference, but is not O(1) in parameter count and is not a general local-learning proof for the whole architecture.
- Energy/homeostasis: no synthetic operation-count multiplier is presented as physical energy. Compute cost and rest credit must be measured/granted by an external runtime. `perceive_and_think(..., measured_compute_cost=...)` accepts an externally measured charge; its default is zero rather than a fabricated operation-count estimate.

## Session and safety boundary

The module has no autonomous scheduler, process loop, network access, tools, filesystem access or actuators. scheduler_tick requires an actual boolean scheduler grant; truthy strings do not grant execution. A sleep call does not manufacture energy. It decays stored conflict/surprise after cleanup, while energy changes only through measured compute cost or explicit rest credit.

**Session isolation:** mutable latent state, fast/episodic memory, reflex cache, actor beliefs, focus and control signals belong to one PLCAOmegaBrain instance. Use a separate instance for each concurrent session. Before reusing an instance for a different session, call `reset_session()`; it clears the per-session state while retaining encoder/predictor and learned EP parameters. The prototype does not provide concurrent multi-session state multiplexing.

Actor observations, feedback verification, output confidence and risk evidence are all caller inputs. Verification flags must be booleans; a string such as `"false"` is not accepted as verification. Reflex-hit computation is charged using the caller-supplied `measured_compute_cost`, like the other inference paths. Keep these interfaces behind a trusted environment adapter in any future integration.

No language model, tokenizer, real-world action policy, training dataset, trained checkpoint, model-quality benchmark, hardware-power measurement or consciousness claim is included.

## Test coverage

The unit tests check five-symbol integer arithmetic against an integer oracle, memory correction and separate decay/write-strength controls, strict boolean verification, verified reflex eligibility and reflex-path energy accounting, fail-closed output gating, actor-state isolation, session reset/parameter retention, sleep conflict recovery without energy creation, scheduler-grant typing, explicit curiosity candidate requirements, bounded attention escape, frozen-memory counterfactual rollouts, damped-oscillator stability, measured runtime energy input, branch weights, EP loss reduction and EP gradient parity with the analytic quadratic gradient.

Passing these tests establishes only that the tested reference contracts behave as specified. It does not establish task quality, biological fidelity, hallucination elimination, energy savings or production readiness.
