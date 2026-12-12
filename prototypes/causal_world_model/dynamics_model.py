# SPDX-License-Identifier: Apache-2.0
"""Empirical deterministic dynamics model with explicit unknown-state abstention."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Tuple

from world import Action, WorldState, StepResult


@dataclass(frozen=True)
class TransitionRecord:
    state: WorldState
    action: Action
    result: StepResult

    def __post_init__(self) -> None:
        object.__setattr__(self, "action", Action(self.action))
        if self.state.world_id != self.result.state.world_id:
            raise ValueError("transition cannot cross world layouts")


@dataclass(frozen=True)
class ModelPrediction:
    result: StepResult
    support_count: int


class UnknownTransitionError(KeyError):
    """Raised when the model has not observed a state/action pair."""


class InconsistentTransitionError(ValueError):
    """Raised if a supposedly deterministic state/action pair has two outcomes."""


class TabularWorldModel:
    """An empirical state-action graph, not a neural or generalizing model.

    Only observed transitions are predicted. Unknown state/action pairs return
    None; the model never silently consults the environment's transition rule.
    """

    def __init__(self) -> None:
        self._outcomes: Dict[Tuple[WorldState, Action], StepResult] = {}
        self._counts: Dict[Tuple[WorldState, Action], int] = {}

    def observe(self, record: TransitionRecord) -> None:
        if not isinstance(record, TransitionRecord):
            raise TypeError("observe expects a TransitionRecord")
        key = (record.state, record.action)
        previous = self._outcomes.get(key)
        if previous is not None and previous != record.result:
            raise InconsistentTransitionError(
                "conflicting outcomes for a deterministic state/action pair"
            )
        self._outcomes[key] = record.result
        self._counts[key] = self._counts.get(key, 0) + 1

    def fit(self, records: Iterable[TransitionRecord]) -> "TabularWorldModel":
        for record in records:
            self.observe(record)
        return self

    def predict(self, state: WorldState, action: Action | str) -> Optional[ModelPrediction]:
        action = Action(action)
        key = (state, action)
        result = self._outcomes.get(key)
        if result is None:
            return None
        return ModelPrediction(result=result, support_count=self._counts[key])

    def predict_required(self, state: WorldState, action: Action | str) -> ModelPrediction:
        prediction = self.predict(state, action)
        if prediction is None:
            raise UnknownTransitionError((state, Action(action)))
        return prediction

    @property
    def known_transition_count(self) -> int:
        return len(self._outcomes)

    @property
    def observation_count(self) -> int:
        return sum(self._counts.values())

    @property
    def world_ids(self) -> frozenset[str]:
        return frozenset(state.world_id for state, _ in self._outcomes)
