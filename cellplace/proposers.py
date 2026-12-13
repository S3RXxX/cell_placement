"""Move proposal = (which cell?) x (where to?).  Fully pluggable.

Every optimizer (SA, EO, ...) just asks a ``Proposer`` for ``(cell, target_slot)``.
Changing *what* is tried is independent from *how* it is accepted, which is where the
hybrid ideas live (e.g. SA acceptance + EO-style cell selection + force-directed target).
"""
from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Sequence

from .cost import HPWLCost
from .forces import force_magnitude, zft_target
from .netlist import Netlist
from .placement import Placement


@dataclass
class SearchContext:
    """Shared, mutable state handed to selectors on every call."""

    pl: Placement
    nl: Netlist
    cost: HPWLCost
    rng: random.Random
    t_ratio: float = 1.0  # T / T0 for annealing (1.0 = hot, 0.0 = frozen)
    radius: Optional[float] = None  # range-limiter window radius set by the optimizer


# ------------------------------------------------------------- cell selectors
class CellSelector(ABC):
    @abstractmethod
    def pick(self, ctx: SearchContext) -> int: ...


class UniformCell(CellSelector):
    def pick(self, ctx):
        return ctx.rng.randrange(ctx.pl.n)


class EORankedCell(CellSelector):
    """tau-EO selection [Boettcher & Percus]: rank cells from worst to best fitness and
    pick rank k with probability ~ k^-tau. Fitness = ZFT force magnitude by default
    (a cell far from its zero-force target is 'badly placed').

    Ranking is refreshed every ``refresh`` calls (exact EO re-ranks every step, which
    costs O(n log n); a periodic refresh is the usual practical approximation)."""

    def __init__(self, tau: float = 1.4, refresh: Optional[int] = None, badness=None) -> None:
        self.tau = tau
        self.refresh = refresh
        self.badness = badness or force_magnitude
        self._order: list[int] = []
        self._age = 0

    def _rerank(self, ctx: SearchContext) -> None:
        b = [(self.badness(ctx.nl, ctx.pl, c), c) for c in range(ctx.pl.n)]
        b.sort(reverse=True)
        self._order = [c for _, c in b]
        self._age = 0

    def pick(self, ctx):
        n = ctx.pl.n
        period = self.refresh or max(10, n // 4)
        if not self._order or self._age >= period:
            self._rerank(ctx)
        self._age += 1
        u = ctx.rng.random()
        t = self.tau
        if abs(t - 1.0) < 1e-9:
            k = n ** u
        else:
            k = ((n ** (1 - t) - 1.0) * u + 1.0) ** (1.0 / (1.0 - t))
        return self._order[min(n - 1, max(0, int(k) - 1))]


class MixedCell(CellSelector):
    def __init__(self, options: Sequence[tuple[CellSelector, float]]) -> None:
        self.sel = [o for o, _ in options]
        self.w = [w for _, w in options]

    def pick(self, ctx):
        return ctx.rng.choices(self.sel, self.w)[0].pick(ctx)


# ------------------------------------------------------------- slot selectors
class SlotSelector(ABC):
    @abstractmethod
    def pick(self, ctx: SearchContext, cell: int) -> int: ...


class RandomSlot(SlotSelector):
    def pick(self, ctx, cell):
        return ctx.rng.randrange(ctx.pl.num_slots)


class WindowSlot(SlotSelector):
    """Random slot in a window around the cell (range limiter, as in VPR/TimberWolf).

    Radius = ``ctx.radius`` when the optimizer manages one (VPR: adapted to keep the
    acceptance rate near 0.44), otherwise it shrinks with T/T0. Always capped at
    ``max_radius_frac`` * grid size."""

    def __init__(self, max_radius_frac: float = 1.0, min_radius: int = 1) -> None:
        self.frac = max_radius_frac
        self.min_radius = min_radius

    def pick(self, ctx, cell):
        pl = ctx.pl
        top = max(pl.rows, pl.cols) * self.frac
        r = min(top, ctx.radius) if ctx.radius is not None else top * ctx.t_ratio
        r = max(self.min_radius, math.ceil(r))
        x = min(pl.cols - 1, max(0, pl.x[cell] + ctx.rng.randint(-r, r)))
        y = min(pl.rows - 1, max(0, pl.y[cell] + ctx.rng.randint(-r, r)))
        return pl.slot_at(x, y)


class ZFTSlot(SlotSelector):
    """Slot at/near the cell's zero-force target (+- jitter)."""

    def __init__(self, jitter: int = 1) -> None:
        self.jitter = jitter

    def pick(self, ctx, cell):
        pl = ctx.pl
        t = zft_target(ctx.nl, pl, cell)
        if t is None:
            return RandomSlot().pick(ctx, cell)
        j = self.jitter
        x = round(t[0]) + (ctx.rng.randint(-j, j) if j else 0)
        y = round(t[1]) + (ctx.rng.randint(-j, j) if j else 0)
        x = min(pl.cols - 1, max(0, x))
        y = min(pl.rows - 1, max(0, y))
        return pl.slot_at(x, y)


class MixedSlot(SlotSelector):
    def __init__(self, options: Sequence[tuple[SlotSelector, float]]) -> None:
        self.sel = [o for o, _ in options]
        self.w = [w for _, w in options]

    def pick(self, ctx, cell):
        return ctx.rng.choices(self.sel, self.w)[0].pick(ctx, cell)


# ------------------------------------------------------------------- proposer
class Proposer:
    def __init__(self, cells: CellSelector, slots: SlotSelector) -> None:
        self.cells, self.slots = cells, slots

    def propose(self, ctx: SearchContext) -> Optional[tuple[int, int]]:
        cell = self.cells.pick(ctx)
        slot = self.slots.pick(ctx, cell)
        if slot == ctx.pl.slot_of[cell]:
            return None  # no-op; caller just skips
        return cell, slot
