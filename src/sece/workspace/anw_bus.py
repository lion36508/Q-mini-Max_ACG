"""Autonomous Neural Workspace bus over caller-owned SECE state."""
from __future__ import annotations
from dataclasses import dataclass
from sece.contracts import SECEState

@dataclass
class ANWBus:
    state: SECEState
    def tick(self, *, diagnostics: dict | None = None) -> int:
        self.state.workspace.step += 1
        if diagnostics:
            self.state.workspace.diagnostics.update(diagnostics)
        return self.state.workspace.step
    def clone(self) -> "ANWBus":
        return ANWBus(self.state.clone())
    def reset(self, *, keep_fast_weights: bool = True, keep_episodic: bool = True):
        self.state.reset_episode(keep_fast_weights=keep_fast_weights,keep_episodic=keep_episodic)
