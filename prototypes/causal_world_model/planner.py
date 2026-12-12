# SPDX-License-Identifier: Apache-2.0
"""Breadth-first planning using only observed learned-model transitions."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Tuple

from dynamics_model import TabularWorldModel
from world import ACTIONS, Action, Position, WorldState


@dataclass(frozen=True)
class Plan:
    actions: Tuple[Action, ...]
    states: Tuple[WorldState, ...]
    expanded_states: int
    found: bool


def plan_to_goal(
    model: TabularWorldModel,
    initial_state: WorldState,
    goal: Position,
    *,
    max_expansions: int = 50_000,
) -> Plan:
    """Find a shortest known-edge plan; unknown edges are never guessed."""
    if isinstance(max_expansions, bool) or not isinstance(max_expansions, int) or max_expansions <= 0:
        raise ValueError("max_expansions must be a positive integer")
    if initial_state.position == goal:
        return Plan((), (initial_state,), 0, True)

    queue = deque([(initial_state, (), (initial_state,))])
    visited = {initial_state}
    expanded = 0

    while queue and expanded < max_expansions:
        state, path, state_path = queue.popleft()
        expanded += 1
        for action in ACTIONS:
            prediction = model.predict(state, action)
            if prediction is None:
                continue
            next_state = prediction.result.state
            if next_state.position == goal and prediction.result.terminated:
                return Plan(path + (action,), state_path + (next_state,), expanded, True)
            if next_state.done or next_state in visited:
                continue
            visited.add(next_state)
            queue.append((next_state, path + (action,), state_path + (next_state,)))

    return Plan((), (initial_state,), expanded, False)
