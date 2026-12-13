"""Optimizer interface + small helpers shared by all optimizers."""
from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..cost import HPWLCost
from ..placement import Placement


@dataclass
class RunResult:
    name: str
    initial_cost: float
    final_cost: float
    moves: int = 0
    accepted: int = 0
    seconds: float = 0.0
    history: list[tuple[int, float]] = field(default_factory=list)  # (moves, cost)

    def __str__(self) -> str:
        gain = 100 * (1 - self.final_cost / self.initial_cost) if self.initial_cost else 0.0
        return (f"{self.name:<10} {self.initial_cost:>10.1f} -> {self.final_cost:>10.1f} "
                f"({gain:5.1f}% better)  moves={self.moves:<9} {self.seconds:6.2f}s")


class Optimizer(ABC):
    """Improves a placement *in place*. The cost object is kept consistent with it.

    ``observer``: optional ``callable(stage_name, placement, cost)`` that the optimizer
    calls now and then while it runs (e.g. once per temperature) to record progress;
    it must not modify the placement."""

    name = "optimizer"
    observer = None

    def notify(self, pl: Placement, cost: float) -> None:
        if self.observer is not None:
            self.observer(self.name, pl, cost)

    @abstractmethod
    def run(self, pl: Placement, cost: HPWLCost, rng: random.Random) -> RunResult: ...


def try_move(pl: Placement, cost: HPWLCost, cell: int, slot: int):
    """Apply a swap-move tentatively. Returns (old_slot, delta, pending).
    Undo with ``pl.move(cell, old_slot)``; keep with ``cost.commit(delta, pending)``."""
    old = pl.slot_of[cell]
    other = pl.move(cell, slot)
    changed = (cell,) if other < 0 else (cell, other)
    delta, pending = cost.delta(pl, changed)
    return old, delta, pending
