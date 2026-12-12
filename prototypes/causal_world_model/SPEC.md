# Causal World Model — engineering specification

## Scope and isolation

A CPU-only, standard-library reference implementation. No imports from qz1, PyTorch, the 10M prototype, PLCA-Omega, or the 50M model. No checkpoint, model graph, tokenizer, or training-default changes.

## Environment

WorldConfig is immutable and validated. Its layout_id is a SHA-256-derived fingerprint over dimensions, walls, start, crate, key, door, goal, and energy budget. Every state includes this ID so transitions cannot silently mix layouts.

GridWorld.transition(state, action) is a pure deterministic oracle. Supported actions are four moves, four directional pushes, PICK, OPEN, and WAIT. Every action consumes one energy unit. The goal terminates successfully; energy exhaustion truncates. Invalid action names raise; blocked actions produce explicit feedback and a penalty.

## Learning interface

collect_reachable_transitions performs bounded breadth-first exploration of the oracle's reachable nonterminal states and emits state/action/outcome records. TabularWorldModel.fit ingests these records. It has no environment object or callback. Identical observations increase support; conflicting outputs for a deterministic state/action pair fail closed.

Prediction returns None for unseen edges. Support count is a frequency count, not probability calibration. Current complexity is O(number of stored state/action edges) memory and expected O(1) dictionary lookup.

## Causal interventions and planning

intervene(model, s, actions) queries every action from the same immutable s; the branches do not mutate one another. plan_to_goal runs BFS over known model edges only, so a plan cannot be produced by accidentally consulting the environment oracle during search. Plan replay through the oracle occurs only after planning and is an independent verification step.

## Acceptance tests

- Deterministic wall collision and energy accounting.
- Key pickup and door opening require explicit actions.
- Push changes crate and agent positions correctly.
- Unknown edges abstain; conflicting deterministic outcomes are rejected.
- Different layouts have different model keys.
- Counterfactual branches share the exact same initial state.
- A learned-model plan solves the locked-door fixture and succeeds on independent replay.
- State-space collection respects its configured hard cap.

## Known limits

The empirical model does not infer reusable rules or generalize to held-out states/layouts. The first upgrade must add a factored model and evaluate held-out layouts without oracle access at inference/planning time. Do not promote this prototype into a model checkpoint until that gate passes.
