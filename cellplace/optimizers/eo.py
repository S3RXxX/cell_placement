"""Extremal Optimization (tau-EO), Boettcher & Percus 2003."""
from __future__ import annotations

import random
import time
from typing import Optional

from ..cost import HPWLCost
from ..forces import zft_target
from ..placement import Placement
from ..proposers import (EORankedCell, MixedSlot, Proposer, RandomSlot, SearchContext,
                         SlotSelector, ZFTSlot)
from .base import BestTracker, Optimizer, RunResult, try_move


class ExtremalOptimization(Optimizer):
    """No temperature, no acceptance test: repeatedly pick a *bad* cell (power-law over
    its fitness rank) and move it, always accepting the result. The best placement
    seen is restored at the end.

    Destination of the selected cell:
      * ``dest="best"`` (default): every slot within ``radius`` of the cell's zero-force
        target is evaluated and the best one is taken, *even if it is uphill*. EO still
        decides *which* cell moves (the extremal choice) and never rejects; only the
        landing spot is greedy. Without this, the occupant of the ZFT slot gets thrown
        to an arbitrary place and the search degenerates into a random walk.
      * ``dest="sample"``: one slot drawn from ``slots`` (classic, much weaker here).

    ``tau`` ~1.2-1.8 works best for this problem."""

    name = "eo"

    def __init__(self, tau: float = 1.4, iters_factor: float = 100.0, dest: str = "best",
                 radius: int = 1, slots: Optional[SlotSelector] = None,
                 refresh: Optional[int] = None, max_seconds: Optional[float] = None,
                 name: str = "eo") -> None:
        if dest not in ("best", "sample"):
            raise ValueError("dest must be 'best' or 'sample'")
        self.tau = tau
        self.iters_factor = iters_factor
        self.dest = dest
        self.radius = radius
        self.slots = slots or MixedSlot([(ZFTSlot(jitter=1), 0.7), (RandomSlot(), 0.3)])
        self.refresh = refresh
        self.max_seconds = max_seconds
        self.name = name

    def _best_near_zft(self, pl: Placement, cost: HPWLCost, cell: int) -> int:
        t = zft_target(cost.nl, pl, cell)
        if t is None:
            return -1
        tx, ty, r, cur = round(t[0]), round(t[1]), self.radius, pl.slot_of[cell]
        best_d, best_s = None, -1
        for y in range(max(0, ty - r), min(pl.rows, ty + r + 1)):
            for x in range(max(0, tx - r), min(pl.cols, tx + r + 1)):
                s = y * pl.cols + x
                if s == cur:
                    continue
                old, d, _ = try_move(pl, cost, cell, s)
                pl.move(cell, old)
                if best_d is None or d < best_d:
                    best_d, best_s = d, s
        return best_s

    def run(self, pl: Placement, cost: HPWLCost, rng: random.Random) -> RunResult:
        t0 = time.perf_counter()
        start = cost.init(pl)
        res = RunResult(self.name, start, start)
        ctx = SearchContext(pl, cost.nl, cost, rng)
        cells = EORankedCell(self.tau, self.refresh)
        proposer = Proposer(cells, self.slots)
        tracker = BestTracker(pl, start)
        iters = int(self.iters_factor * pl.n)
        log_every = max(1, iters // 100)
        for it in range(iters):
            if self.dest == "best":
                cell = cells.pick(ctx)
                slot = self._best_near_zft(pl, cost, cell)
                if slot < 0:
                    continue
            else:
                mv = proposer.propose(ctx)
                if mv is None:
                    continue
                cell, slot = mv
            other = pl.cell_at[slot]
            _, delta, pending = try_move(pl, cost, cell, slot)
            cost.commit(delta, pending)  # EO: always accept
            res.moves += 1
            res.accepted += 1
            tracker.moved((cell,) if other < 0 else (cell, other), cost.total)
            if it % log_every == 0:
                res.history.append((res.moves, cost.total))
                self.notify(pl, cost.total)
                if self.max_seconds and time.perf_counter() - t0 > self.max_seconds:
                    break
        tracker.restore_best(cost)
        res.final_cost = cost.total
        res.seconds = time.perf_counter() - t0
        return res
