#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Collect a tiny world graph, fit the empirical model, and plan without the oracle."""
from __future__ import annotations

from counterfactual import intervene, state_difference
from dataset import collect_reachable_transitions
from dynamics_model import TabularWorldModel
from planner import plan_to_goal
from world import Action, GridWorld, WorldConfig


def make_demo_world() -> GridWorld:
    config = WorldConfig(
        width=5,
        height=3,
        start=(0, 1),
        crate_start=(4, 2),
        key_position=(1, 1),
        door_position=(2, 1),
        goal=(4, 1),
        walls=frozenset({(1, 0), (2, 0), (3, 0), (1, 2), (2, 2), (3, 2)}),
        energy_limit=10,
    )
    return GridWorld(config)


def main() -> int:
    oracle = make_demo_world()
    records = collect_reachable_transitions(oracle)
    model = TabularWorldModel().fit(records)
    initial = oracle.reset()

    alternatives = intervene(model, initial, (Action.MOVE_EAST, Action.MOVE_NORTH))
    east = alternatives[Action.MOVE_EAST]
    north = alternatives[Action.MOVE_NORTH]
    print(f"world layout: {initial.world_id}")
    print(f"observed transitions: {model.known_transition_count}")
    print(f"same-start intervention delta (east vs north): {state_difference(east.result.state, north.result.state)}")

    plan = plan_to_goal(model, initial, oracle.config.goal)
    if not plan.found:
        print("planner: no path found using known transitions")
        return 2

    # Independent post-hoc check. This oracle is not passed into the planner.
    state = initial
    for action in plan.actions:
        state = oracle.transition(state, action).state
    verified = state.position == oracle.config.goal and state.done
    print("plan:", " -> ".join(action.value for action in plan.actions))
    print(f"expanded states: {plan.expanded_states}")
    print(f"independent environment check: {'PASS' if verified else 'FAIL'}")
    return 0 if verified else 1


if __name__ == "__main__":
    raise SystemExit(main())
