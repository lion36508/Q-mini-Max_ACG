# SPDX-License-Identifier: Apache-2.0
"""Bounded data collection from the oracle environment."""
from __future__ import annotations

from collections import deque
from typing import List, Set, Tuple

from dynamics_model import TransitionRecord
from world import ACTIONS, GridWorld, WorldState


class StateSpaceLimitError(RuntimeError):
    pass


def collect_reachable_transitions(
    world: GridWorld, *, max_states: int = 20_000
) -> Tuple[TransitionRecord, ...]:
    """Enumerate reachable nonterminal states and query each legal action.

    Oracle access ends when this function returns. The planner and learned model
    receive only TransitionRecords and have no reference to world.
    """
    if isinstance(max_states, bool) or not isinstance(max_states, int) or max_states <= 0:
        raise ValueError("max_states must be a positive integer")
    initial = world.reset()
    queue = deque([initial])
    visited: Set[WorldState] = {initial}
    records: List[TransitionRecord] = []

    while queue:
        state = queue.popleft()
        if state.done:
            continue
        for action in ACTIONS:
            result = world.transition(state, action)
            records.append(TransitionRecord(state, action, result))
            next_state = result.state
            if not next_state.done and next_state not in visited:
                if len(visited) >= max_states:
                    raise StateSpaceLimitError(
                        f"reachable state count exceeded max_states={max_states}"
                    )
                visited.add(next_state)
                queue.append(next_state)
    return tuple(records)
