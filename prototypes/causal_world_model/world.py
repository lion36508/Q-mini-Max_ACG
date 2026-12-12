# SPDX-License-Identifier: Apache-2.0
"""Deterministic, fully observable grid world used as a causal test fixture."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import hashlib
import json
from typing import FrozenSet, Tuple

Position = Tuple[int, int]


class Action(str, Enum):
    MOVE_NORTH = "move_north"
    MOVE_EAST = "move_east"
    MOVE_SOUTH = "move_south"
    MOVE_WEST = "move_west"
    PUSH_NORTH = "push_north"
    PUSH_EAST = "push_east"
    PUSH_SOUTH = "push_south"
    PUSH_WEST = "push_west"
    PICK = "pick"
    OPEN = "open"
    WAIT = "wait"


ACTIONS: Tuple[Action, ...] = tuple(Action)
MOVE_DELTAS = {
    Action.MOVE_NORTH: (0, -1),
    Action.MOVE_EAST: (1, 0),
    Action.MOVE_SOUTH: (0, 1),
    Action.MOVE_WEST: (-1, 0),
}
PUSH_DELTAS = {
    Action.PUSH_NORTH: (0, -1),
    Action.PUSH_EAST: (1, 0),
    Action.PUSH_SOUTH: (0, 1),
    Action.PUSH_WEST: (-1, 0),
}


def _add(position: Position, delta: Position) -> Position:
    return position[0] + delta[0], position[1] + delta[1]


def _valid_position(value: Position, width: int, height: int, name: str) -> None:
    if (not isinstance(value, tuple) or len(value) != 2
            or any(isinstance(v, bool) or not isinstance(v, int) for v in value)):
        raise TypeError(f"{name} must be an (x, y) integer tuple")
    if not (0 <= value[0] < width and 0 <= value[1] < height):
        raise ValueError(f"{name}={value!r} is outside the {width}x{height} world")


@dataclass(frozen=True)
class WorldConfig:
    width: int
    height: int
    start: Position
    crate_start: Position
    key_position: Position
    door_position: Position
    goal: Position
    walls: FrozenSet[Position] = frozenset()
    energy_limit: int = 20

    def __post_init__(self) -> None:
        for name, value in (("width", self.width), ("height", self.height), ("energy_limit", self.energy_limit)):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        try:
            walls = frozenset(self.walls)
        except TypeError as exc:
            raise TypeError("walls must be an iterable of positions") from exc
        object.__setattr__(self, "walls", walls)
        for name in ("start", "crate_start", "key_position", "door_position", "goal"):
            _valid_position(getattr(self, name), self.width, self.height, name)
        for wall in walls:
            _valid_position(wall, self.width, self.height, "wall")
        if len(walls) != len(self.walls):
            raise ValueError("walls contain duplicate positions")
        if any(pos in walls for pos in (self.start, self.crate_start, self.key_position, self.door_position, self.goal)):
            raise ValueError("walls cannot overlap start, crate, key, door, or goal")
        if len({self.start, self.crate_start, self.key_position, self.door_position, self.goal}) != 5:
            raise ValueError("start, crate, key, door, and goal must occupy distinct cells")

    @property
    def layout_id(self) -> str:
        payload = {
            "width": self.width,
            "height": self.height,
            "start": self.start,
            "crate_start": self.crate_start,
            "key_position": self.key_position,
            "door_position": self.door_position,
            "goal": self.goal,
            "walls": sorted(self.walls),
            "energy_limit": self.energy_limit,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()[:16]


@dataclass(frozen=True)
class WorldState:
    """Complete state snapshot; immutable to make branch isolation explicit."""

    world_id: str
    position: Position
    crate_position: Position
    has_key: bool
    door_open: bool
    energy: int
    done: bool = False


@dataclass(frozen=True)
class StepResult:
    state: WorldState
    reward: float
    terminated: bool
    truncated: bool
    blocked: bool


class GridWorld:
    """Oracle environment. The learned model does not hold a reference to it."""

    def __init__(self, config: WorldConfig):
        self.config = config

    def reset(self) -> WorldState:
        return WorldState(
            world_id=self.config.layout_id,
            position=self.config.start,
            crate_position=self.config.crate_start,
            has_key=False,
            door_open=False,
            energy=self.config.energy_limit,
            done=False,
        )

    def _validate_state(self, state: WorldState) -> None:
        if not isinstance(state, WorldState):
            raise TypeError("state must be a WorldState")
        if state.world_id != self.config.layout_id:
            raise ValueError("state belongs to a different world layout")
        _valid_position(state.position, self.config.width, self.config.height, "state.position")
        _valid_position(state.crate_position, self.config.width, self.config.height, "state.crate_position")
        if state.position in self.config.walls or state.crate_position in self.config.walls:
            raise ValueError("state places the player or crate inside a wall")
        if state.position == state.crate_position:
            raise ValueError("player and crate cannot occupy the same cell")
        if isinstance(state.energy, bool) or not isinstance(state.energy, int) or not 0 <= state.energy <= self.config.energy_limit:
            raise ValueError("state.energy is outside the configured range")
        if type(state.has_key) is not bool or type(state.door_open) is not bool or type(state.done) is not bool:
            raise TypeError("state flags must be booleans")

    def _inside(self, position: Position) -> bool:
        return 0 <= position[0] < self.config.width and 0 <= position[1] < self.config.height

    def _blocked(self, position: Position, crate_position: Position, door_open: bool) -> bool:
        return (
            not self._inside(position)
            or position in self.config.walls
            or position == crate_position
            or (position == self.config.door_position and not door_open)
        )

    def transition(self, state: WorldState, action: Action | str) -> StepResult:
        """Pure transition function: same (state, action) always gives same result."""
        self._validate_state(state)
        if state.done:
            raise RuntimeError("cannot transition a terminal state")
        try:
            action = Action(action)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"unsupported action: {action!r}") from exc

        position = state.position
        crate_position = state.crate_position
        has_key = state.has_key
        door_open = state.door_open
        blocked = False

        if action in MOVE_DELTAS:
            candidate = _add(position, MOVE_DELTAS[action])
            if self._blocked(candidate, crate_position, door_open):
                blocked = True
            else:
                position = candidate
        elif action in PUSH_DELTAS:
            adjacent = _add(position, PUSH_DELTAS[action])
            destination = _add(adjacent, PUSH_DELTAS[action])
            if adjacent != crate_position or self._blocked(destination, crate_position, door_open):
                blocked = True
            else:
                crate_position = destination
                position = adjacent
        elif action is Action.PICK:
            if position == self.config.key_position and not has_key:
                has_key = True
            else:
                blocked = True
        elif action is Action.OPEN:
            adjacent_to_door = abs(position[0] - self.config.door_position[0]) + abs(position[1] - self.config.door_position[1]) == 1
            if adjacent_to_door and has_key and not door_open:
                door_open = True
            else:
                blocked = True
        elif action is Action.WAIT:
            pass

        energy = max(0, state.energy - 1)
        terminated = position == self.config.goal
        truncated = energy == 0 and not terminated
        next_state = WorldState(
            world_id=state.world_id,
            position=position,
            crate_position=crate_position,
            has_key=has_key,
            door_open=door_open,
            energy=energy,
            done=terminated or truncated,
        )
        reward = 1.0 if terminated else -0.01 - (0.04 if blocked else 0.0) - (0.10 if truncated else 0.0)
        return StepResult(next_state, reward, terminated, truncated, blocked)
