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


class BestTracker:
    """Remembers the best placement seen, at amortised O(1) cost per move.

    Copying the placement (O(n)) at every new best makes always-accepting searches
    (EO, ruin & recreate) quadratic on large netlists. Instead we keep a base snapshot
    plus a log of the moves made since, each as (cells, their new slots); the best state
    is "base + first k moves". Every ~2n moves the log is folded into a new base (and
    the best state, if older, is materialised once), so memory stays O(n).

    Call ``moved(cells, cost)`` after every *kept* move, ``restore_best(cost_obj)`` at
    the end.
    """

    def __init__(self, pl: Placement, value: float) -> None:
        self.pl, self.best = pl, value
        self.base = pl.snapshot()
        self.log: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
        self.k = 0                       # best = base + log[:k]
        self.frozen = None               # or: materialised best snapshot (older than base)

    def moved(self, cells, value: float) -> None:
        slot_of = self.pl.slot_of
        cells = tuple(dict.fromkeys(cells))      # a "move" onto its own slot repeats it
        self.log.append((tuple(cells), tuple(slot_of[c] for c in cells)))
        if value < self.best - 1e-9:
            self.best, self.k, self.frozen = value, len(self.log), None
        if len(self.log) > 2 * self.pl.n + 1000:
            if self.frozen is None and self.k < len(self.log):
                self.frozen = self._replay(self.k)
            self.base, self.log, self.k = self.pl.snapshot(), [], 0

    def _replay(self, k: int) -> list[int]:
        scratch = Placement(self.pl.rows, self.pl.cols, self.pl.n)
        scratch.restore(self.base)
        for cells, slots in self.log[:k]:
            scratch.place_cells(cells, slots)
        return scratch.slot_of[:]

    def restore_best(self, cost: HPWLCost) -> None:
        if self.frozen is not None:
            snap = self.frozen
        elif self.k == len(self.log):
            return                       # the current placement is the best one
        else:
            snap = self._replay(self.k)
        self.pl.restore(snap)
        cost.init(self.pl)
