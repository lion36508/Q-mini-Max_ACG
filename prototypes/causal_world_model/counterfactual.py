# SPDX-License-Identifier: Apache-2.0
"""Same-start action interventions over an immutable learned-model state."""
from __future__ import annotations

from typing import Dict, Iterable, Optional

from dynamics_model import ModelPrediction, TabularWorldModel
from world import Action, WorldState


def intervene(
    model: TabularWorldModel,
    initial_state: WorldState,
    actions: Iterable[Action | str],
) -> Dict[Action, Optional[ModelPrediction]]:
    """Evaluate do(action) branches from exactly the same state snapshot."""
    outcomes: Dict[Action, Optional[ModelPrediction]] = {}
    for raw_action in actions:
        action = Action(raw_action)
        outcomes[action] = model.predict(initial_state, action)
    return outcomes


def state_difference(left: WorldState, right: WorldState) -> Dict[str, tuple[object, object]]:
    """Return the changed state variables; useful for inspecting an intervention."""
    fields = ("position", "crate_position", "has_key", "door_open", "energy", "done")
    return {
        name: (getattr(left, name), getattr(right, name))
        for name in fields
        if getattr(left, name) != getattr(right, name)
    }
