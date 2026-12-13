"""Simulated annealing (slide 55) with an adaptive schedule and pluggable proposals."""
from __future__ import annotations

import logging
import math
import random
import time
from typing import Optional

from ..cost import HPWLCost
from ..placement import Placement
from ..proposers import Proposer, SearchContext, UniformCell, WindowSlot
from .base import Optimizer, RunResult, try_move

log = logging.getLogger(__name__)


class SimulatedAnnealing(Optimizer):
    """
    proposer        : what to try (default: uniform cell, range-limited window)
    init_accept     : target acceptance of uphill moves at T0 (0.9 = hot start from a
                      random placement; use ~0.2-0.4 to *refine* a decent placement)
    moves_factor    : moves per temperature = moves_factor * num_cells
    adaptive        : VPR-style cooling: slow down when acceptance is in the 'useful' band
    alpha           : geometric cooling factor when adaptive=False
    range_limit     : VPR range limiter: the move window radius (ctx.radius) is adapted
                      so that ~``target_accept`` of the moves are accepted
    freeze_temps    : stop after this many consecutive temperatures with ~0 acceptance
                      and no new best
    Stops when T < 0.005 * cost / num_nets (VPR exit criterion, on the *current* cost).
    """

    name = "sa"

    def __init__(self, proposer: Optional[Proposer] = None, init_accept: float = 0.9,
                 moves_factor: float = 5.0, adaptive: bool = True, alpha: float = 0.95,
                 range_limit: bool = True, target_accept: float = 0.44,
                 init_radius_frac: float = 1.0, freeze_temps: int = 4,
                 max_seconds: Optional[float] = None, name: str = "sa") -> None:
        if not 0.0 < init_accept < 1.0:
            raise ValueError("init_accept must be in (0, 1)")
        self.proposer = proposer or Proposer(UniformCell(), WindowSlot())
        self.init_accept = init_accept
        self.moves_factor = moves_factor
        self.adaptive = adaptive
        self.alpha = alpha
        self.range_limit = range_limit
        self.target_accept = target_accept
        self.init_radius_frac = init_radius_frac
        self.freeze_temps = freeze_temps
        self.max_seconds = max_seconds
        self.name = name

    # ---------------------------------------------------------------- helpers
    def _estimate_t0(self, ctx: SearchContext) -> float:
        pl, cost = ctx.pl, ctx.cost
        ups = []
        for _ in range(max(100, pl.n)):
            mv = self.proposer.propose(ctx)
            if mv is None:
                continue
            old, delta, _ = try_move(pl, cost, *mv)
            pl.move(mv[0], old)  # undo; cache untouched
            if delta > 0:
                ups.append(delta)
        mean_up = sum(ups) / len(ups) if ups else 1.0
        return mean_up / -math.log(self.init_accept)

    @staticmethod
    def _next_alpha(rate: float) -> float:
        if rate > 0.96: return 0.5
        if rate > 0.8: return 0.9
        if rate > 0.15: return 0.95
        return 0.8

    # -------------------------------------------------------------------- run
    def run(self, pl: Placement, cost: HPWLCost, rng: random.Random) -> RunResult:
        t_start = time.perf_counter()
        start_cost = cost.init(pl)
        res = RunResult(self.name, start_cost, start_cost)
        n_nets = cost.nl.num_nets
        if n_nets == 0:
            return res
        max_r = float(max(pl.rows, pl.cols))
        ctx = SearchContext(pl, cost.nl, cost, rng,
                            radius=max_r * self.init_radius_frac if self.range_limit else None)
        T0 = self._estimate_t0(ctx)
        T = T0
        inner = max(10, int(self.moves_factor * pl.n))
        best, best_snap = cost.total, pl.snapshot()
        frozen = 0
        exp, rand, propose = math.exp, rng.random, self.proposer.propose

        while T > 0.005 * cost.total / n_nets:
            ctx.t_ratio = T / T0
            acc = tried = 0
            for _ in range(inner):
                mv = propose(ctx)
                if mv is None:
                    continue
                tried += 1
                cell = mv[0]
                old, delta, pending = try_move(pl, cost, cell, mv[1])
                if delta <= 0 or rand() < exp(-delta / T):
                    cost.commit(delta, pending)
                    acc += 1
                else:
                    pl.move(cell, old)
            res.moves += tried
            res.accepted += acc
            rate = acc / tried if tried else 0.0
            res.history.append((res.moves, cost.total))
            self.notify(pl, cost.total)
            improved = cost.total < best - 1e-9
            if improved:
                best, best_snap = cost.total, pl.snapshot()
            frozen = frozen + 1 if (rate < 0.005 and not improved) else 0
            log.debug("T=%.4g R=%.1f cost=%.1f acc=%.3f best=%.1f",
                      T, ctx.radius, cost.total, rate, best)
            if frozen >= self.freeze_temps:
                break
            if self.max_seconds and time.perf_counter() - t_start > self.max_seconds:
                break
            if self.range_limit:
                ctx.radius = min(max_r, max(1.0, ctx.radius * (1.0 - self.target_accept + rate)))
            T *= self._next_alpha(rate) if self.adaptive else self.alpha

        if best < cost.total - 1e-9:  # annealing ended above the best seen: go back
            pl.restore(best_snap)
            cost.init(pl)
        res.final_cost = cost.total
        res.seconds = time.perf_counter() - t_start
        return res
