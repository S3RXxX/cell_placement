"""Tile-parallel detailed placement (domain decomposition).

The grid is cut into disjoint rectangular tiles. For every tile we build an exact
*sub-problem*: the tile's cells are the movable cells of a small netlist on a
(tile height x tile width) grid, and every other pin of their nets (cells in other
tiles, pads) becomes a fixed pin at its current position, shifted into tile
coordinates. For a single tile this sub-problem has exactly the same cost change as
the full problem, so *any* existing stage (rr, ism, greedy, fdp, eo, sa) can run on it
unchanged.

Tiles are solved concurrently in a process pool (Python threads would not help: the
GIL). Each worker sees the other tiles as they were at the start of the round, so nets
crossing a tile border are optimised against slightly stale positions; the next round
shifts the tile grid by half a tile, so former borders become tile interiors. The true
cost is recomputed after every round and a round that made things worse is undone.

With ``workers=1`` everything runs in-process (handy for tests and to measure the
effect of the decomposition itself).
"""
from __future__ import annotations

import os
import random
import time
from typing import Optional

from ..cost import HPWLCost
from ..placement import Placement
from .base import Optimizer, RunResult


# ----------------------------------------------------------------- sub-problems
def build_tile(nl, pl: Placement, x0: int, x1: int, y0: int, y1: int):
    """Sub-problem of the slots [x0,x1) x [y0,y1). Returns (payload, cells) where cells
    are the global ids of the tile's cells in local order, or None for an empty tile."""
    cols = pl.cols
    cells = [c for y in range(y0, y1) for c in pl.cell_at[y * cols + x0: y * cols + x1] if c >= 0]
    if not cells:
        return None
    local = {c: i for i, c in enumerate(cells)}
    w = x1 - x0
    slots = [(pl.y[c] - y0) * w + (pl.x[c] - x0) for c in cells]
    seen = set()
    nets, fixed, weights = [], [], []
    xs, ys = pl.x, pl.y
    for c in cells:
        for ni in nl.cell_nets[c]:
            if ni in seen:
                continue
            seen.add(ni)
            mov, fx = [], []
            for p in nl.nets[ni]:
                i = local.get(p)
                if i is not None:
                    mov.append(i)
                else:
                    fx.append((xs[p] - x0, ys[p] - y0))
            for (px, py) in nl.fixed[ni]:
                fx.append((px - x0, py - y0))
            # all fixed pins are kept (not just their bounding box): the HPWL would be
            # the same, but forces / quadratic models use their centroid
            nets.append(tuple(mov)); fixed.append(tuple(fx)); weights.append(nl.weights[ni])
    return (len(cells), nets, fixed, weights, y1 - y0, w, slots), cells


def solve_tile(payload, spec: str, effort: float, seed: int, budget: Optional[float]):
    """Run the stages of ``spec`` on one sub-problem; returns the new local slots.
    Top-level function so that it can be pickled for worker processes."""
    from ..netlist import Netlist
    from ..registry import stage_factories

    n, nets, fixed, weights, rows, cols, slots = payload
    nl = Netlist(n, nets, weights, fixed)
    pl = Placement(rows, cols, n)
    for c, s in enumerate(slots):
        pl.assign(c, s)
    cost = HPWLCost(nl)
    cost.init(pl)
    rng = random.Random(seed)
    factories = stage_factories(effort)
    for name in spec.split("+"):
        st = factories[name]()
        if budget and hasattr(st, "max_seconds"):
            st.max_seconds = budget
        st.run(pl, cost, rng)
    return pl.slot_of[:]


# ----------------------------------------------------------------- the stage
class TileParallel(Optimizer):
    """Run ``inner`` (a '+'-separated list of stage names) on disjoint tiles in parallel.

    workers         : processes (default: all cores); 1 = serial, in-process
    tiles_per_worker: tiles per round ~= workers * this (load balancing)
    min_tile        : smallest tile side (small tiles freeze too many border nets)
    rounds          : rounds; the tile grid is shifted by half a tile between rounds
    budget          : max seconds per tile and stage (for stages that support it)
    """

    def __init__(self, inner: str = "rr+ism+greedy", rounds: int = 4, effort: float = 1.0,
                 workers: Optional[int] = None, tiles_per_worker: int = 2,
                 min_tile: int = 12, budget: Optional[float] = None,
                 name: Optional[str] = None) -> None:
        self.inner, self.rounds, self.effort = inner, rounds, effort
        self.workers = workers or os.cpu_count() or 1
        self.tiles_per_worker, self.min_tile, self.budget = tiles_per_worker, min_tile, budget
        self.max_seconds: Optional[float] = None
        self.name = name or f"tiles({inner})"

    def _tiling(self, rows: int, cols: int, shift: bool):
        target = max(1, self.workers * self.tiles_per_worker)
        # k x k tiles, k as large as allowed by min_tile
        k = max(1, min(round(target ** 0.5 + 0.49), rows // self.min_tile, cols // self.min_tile))
        th, tw = -(-rows // k), -(-cols // k)
        oy, ox = (th // 2, tw // 2) if shift else (0, 0)
        ys = sorted({0, rows} | {min(rows, max(0, oy + i * th)) for i in range(-1, k + 1)})
        xs = sorted({0, cols} | {min(cols, max(0, ox + i * tw)) for i in range(-1, k + 1)})
        return [(x0, x1, y0, y1) for y0, y1 in zip(ys, ys[1:]) for x0, x1 in zip(xs, xs[1:])
                if x1 > x0 and y1 > y0]

    def run(self, pl: Placement, cost: HPWLCost, rng: random.Random) -> RunResult:
        t0 = time.perf_counter()
        nl = cost.nl
        start = cost.init(pl)
        res = RunResult(self.name, start, start)
        pool = None
        try:
            for r in range(self.rounds):
                tiles = self._tiling(pl.rows, pl.cols, shift=r % 2 == 1)
                jobs = [(build_tile(nl, pl, *t), t) for t in tiles]
                jobs = [(j[0], j[1], t) for j, t in jobs if j is not None]
                # biggest tiles first: better load balance
                jobs.sort(key=lambda j: -len(j[1]))
                seeds = [rng.randrange(2 ** 31) for _ in jobs]
                args = [(p, self.inner, self.effort, s, self.budget) for (p, _, _), s in zip(jobs, seeds)]
                if self.workers > 1 and len(args) > 1 and pool is None:
                    from concurrent.futures import ProcessPoolExecutor
                    pool = ProcessPoolExecutor(max_workers=min(self.workers, len(args)))
                if pool is None:
                    outs = [solve_tile(*a) for a in args]
                else:
                    outs = list(pool.map(solve_tile, *zip(*args)))
                before = cost.total
                undo = []
                for (payload, cells, (x0, x1, y0, y1)), local in zip(jobs, outs):
                    w = x1 - x0
                    undo.append((cells, [pl.slot_of[c] for c in cells]))
                    pl.place_cells(cells, [(x0 + s % w) + (y0 + s // w) * pl.cols for s in local])
                    res.moves += len(cells)
                cost.init(pl)
                if cost.total > before + 1e-9:        # border effects made it worse: undo
                    for cells, slots in undo:
                        pl.place_cells(cells, slots)
                    cost.init(pl)
                else:
                    res.accepted += 1
                res.history.append((res.moves, cost.total))
                self.notify(pl, cost.total)
                if self.max_seconds and time.perf_counter() - t0 > self.max_seconds:
                    break
        finally:
            if pool is not None:
                pool.shutdown()
        res.final_cost = cost.total
        res.seconds = time.perf_counter() - t0
        return res
