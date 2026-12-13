"""Deterministic greedy refiners: force-directed (slides 47-48) and detailed placement
by neighbour swaps (slides 63, 67)."""
from __future__ import annotations

import random
import time

from ..cost import HPWLCost
from ..forces import zft_target
from ..placement import Placement
from .base import Optimizer, RunResult, try_move


class ForceDirected(Optimizer):
    """Process cells by decreasing degree; try to move each to its zero-force target.
    If the slot is occupied (or the exact target is not best) we evaluate the target and
    its neighbourhood and take the best *improving* swap/move (the 'compute the cost
    difference and swap only if it reduces L(P)' rule from the slides)."""

    name = "fdp"

    def __init__(self, max_passes: int = 10, radius: int = 1, name: str = "fdp") -> None:
        self.max_passes, self.radius, self.name = max_passes, radius, name

    def run(self, pl: Placement, cost: HPWLCost, rng: random.Random) -> RunResult:
        t0 = time.perf_counter()
        start = cost.init(pl)
        res = RunResult(self.name, start, start)
        nl = cost.nl
        order = sorted(range(pl.n), key=lambda c: (-nl.degree(c), rng.random()))
        for _ in range(self.max_passes):
            before = cost.total
            for cell in order:
                tgt = zft_target(nl, pl, cell)
                if tgt is None:
                    continue
                tx, ty = round(tgt[0]), round(tgt[1])
                cur = pl.slot_of[cell]
                best = (-1e-9, None, None)  # (delta, slot, pending)
                for dx in range(-self.radius, self.radius + 1):
                    for dy in range(-self.radius, self.radius + 1):
                        x, y = tx + dx, ty + dy
                        if not (0 <= x < pl.cols and 0 <= y < pl.rows):
                            continue
                        slot = pl.slot_at(x, y)
                        if slot == cur:
                            continue
                        old, delta, pending = try_move(pl, cost, cell, slot)
                        pl.move(cell, old)
                        res.moves += 1
                        if delta < best[0]:
                            best = (delta, slot, pending)
                if best[1] is not None:
                    _, delta, pending = try_move(pl, cost, cell, best[1])
                    cost.commit(delta, pending)
                    res.accepted += 1
            res.history.append((res.moves, cost.total))
            self.notify(pl, cost.total)
            if cost.total > before - 1e-9:
                break
        res.final_cost = cost.total
        res.seconds = time.perf_counter() - t0
        return res


class GreedyNeighborSwap(Optimizer):
    """Detailed placement: swap/slide cells with their 4-neighbours while it helps."""

    name = "greedy"

    def __init__(self, max_passes: int = 20, min_rel_gain: float = 2e-3,
                 name: str = "greedy") -> None:
        # stop once a pass gains < min_rel_gain of the cost: on big netlists the tail of
        # passes 5..20 gains ~0.1 % each while costing O(n) each
        self.max_passes, self.min_rel_gain, self.name = max_passes, min_rel_gain, name

    def run(self, pl: Placement, cost: HPWLCost, rng: random.Random) -> RunResult:
        t0 = time.perf_counter()
        start = cost.init(pl)
        res = RunResult(self.name, start, start)
        cols, rows = pl.cols, pl.rows
        slots = list(range(pl.num_slots))
        for _ in range(self.max_passes):
            improved = False
            before = cost.total
            rng.shuffle(slots)
            for s in slots:
                x, y = s % cols, s // cols
                for s2 in ((s + 1) if x + 1 < cols else -1, (s + cols) if y + 1 < rows else -1):
                    if s2 < 0:
                        continue
                    a, b = pl.cell_at[s], pl.cell_at[s2]
                    if a < 0 and b < 0:
                        continue
                    mover, dest = (a, s2) if a >= 0 else (b, s)
                    old, delta, pending = try_move(pl, cost, mover, dest)
                    res.moves += 1
                    if delta < -1e-9:
                        cost.commit(delta, pending)
                        res.accepted += 1
                        improved = True
                    else:
                        pl.move(mover, old)
            res.history.append((res.moves, cost.total))
            self.notify(pl, cost.total)
            if not improved or before - cost.total < self.min_rel_gain * before:
                break
        res.final_cost = cost.total
        res.seconds = time.perf_counter() - t0
        return res
