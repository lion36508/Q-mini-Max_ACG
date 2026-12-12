# Causal World Model — isolated deterministic prototype

This sandbox is the first executable slice of the proposed world-model pillar. It is deliberately separate from QZ1/EVO model graphs, training defaults, and checkpoints.

## Run it

Requires Python 3.10+ and only the Python standard library:

~~~bash
cd prototypes/causal_world_model
python -m unittest discover -s tests -v
python run_demo.py
~~~

The demo explores a bounded grid-world state graph, fits an empirical dynamics table, compares two do(action) interventions from the same immutable state, then plans to a goal using only learned transitions. It independently replays the plan through the environment after planning as a check.

## Mathematical contract

Let the fully observed state be

\[
s_t=(p_t,c_t,k_t,d_t,e_t,\ell),\qquad s_{t+1}=F_\ell(s_t,a_t),
\]

where p is the player position, c the crate position, k key possession, d door status, e remaining energy, and ell the immutable layout identity.

The data collector obtains records

\[
\mathcal D=\{(s_i,a_i,F_\ell(s_i,a_i))\}_{i=1}^{N}.
\]

The current model is an exact empirical finite-state dynamics table:

\[
\widehat F(s,a)=\begin{cases}
 y & \text{if all observations for }(s,a)\text{ agree on }y,\\
 \bot & \text{if }(s,a)\text{ has not been observed.}
\end{cases}
\]

Contradictory observations are rejected. support_count records how many matching observations support a transition; it is not a calibrated probability. A counterfactual action intervention queries

\[
\hat s'_{a}=\widehat F(s,\operatorname{do}(a))
\]

for multiple actions while holding the same source state fixed. Breadth-first planning searches only edges present in the learned model; missing edges are not guessed.

## What this prototype proves — and does not prove

- It is a working deterministic environment with walls, a pushable crate, key, locked door, energy limit, rewards, terminal and truncated episodes.
- The learned component is fitted from observed transitions; the planner and counterfactual evaluator have no oracle reference.
- It tests intervention differences and model-based shortest-path planning on a finite state graph.
- It is not a neural JEPA, a learned causal abstraction, a generalizing dynamics network, or a world model for real physical environments.
- The table memorizes exact (layout, state, action) edges. A new state/layout is unknown until observed. This safe abstention is intentional; no out-of-distribution generalization is claimed.
- Exhaustive collection is only feasible for small bounded worlds. max_states limits exploration.
- Passing these tests does not establish AGI, consciousness, human-level reasoning, or energy savings.

## Next research gate

Before connecting this sandbox to the single-model EVO-Core, replace or augment exact transition lookup with a factored learned dynamics model and evaluate on held-out layouts. Report transition accuracy, intervention accuracy, model coverage, planning success, sample efficiency, and uncertainty calibration separately. Integration remains opt-in and requires an independent ablation.
