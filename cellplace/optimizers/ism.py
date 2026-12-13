"""Independent-Set Matching (ISM) detailed placement (as in NTUplace / FastPlace-DP).

Pick, inside a w x w window, a set S of cells that share no net (an *independent set*).
Then the wirelength contribution of each cell of S depends only on its own slot, because
all the other pins of its nets are not in S and stay put. So re-placing S onto the pool
P = (slots of S) + (empty slots in the window) is a *linear assignment problem*:

    C[i][j] = sum over nets of cell i of HPWL(net) with i at slot j

solved exactly (Hungarian / Jonker-Volgenant via scipy). One step moves up to |S| cells
at once to their jointly optimal positions, a large-neighbourhood move that pairwise
swaps cannot make. Windows tile the grid with a random offset in every pass.
"""
from __future__ import annotations

import random
import time

from ..cost import HPWLCost
from ..placement import Placement
from .base import Optimizer, RunResult


class IndependentSetMatching(Optimizer):
    name = "ism"

    def __init__(self, window: int = 6, max_set: int = 48, max_passes: int = 10,
                 min_gain: float = 1e-3, name: str = "ism") -> None:
        self.window, self.max_set, self.max_passes = window, max_set, max_passes
        self.min_gain, self.name = min_gain, name

    def run(self, pl: Placement, cost: HPWLCost, rng: random.Random) -> RunResult:
        import numpy as np
        from scipy.optimize import linear_sum_assignment

        t0 = time.perf_counter()
        start = cost.init(pl)
        res = RunResult(self.name, start, start)
        nl, cols, rows, W = cost.nl, pl.cols, pl.rows, self.window
        nets, weights, cell_nets, fbox = nl.nets, nl.weights, nl.cell_nets, nl.fbox

        for _ in range(self.max_passes):
            before = cost.total
            ox, oy = rng.randrange(W), rng.randrange(W)
            windows = [(x0, y0) for y0 in range(-oy, rows, W) for x0 in range(-ox, cols, W)]
            rng.shuffle(windows)
            for x0, y0 in windows:
                xa, xb = max(0, x0), min(cols, x0 + W)
                ya, yb = max(0, y0), min(rows, y0 + W)
                slots = [y * cols + x for y in range(ya, yb) for x in range(xa, xb)]
                occupied = [s for s in slots if pl.cell_at[s] >= 0]
                if len(occupied) < 2:
                    continue
                rng.shuffle(occupied)
                used_nets: set[int] = set()
                S: list[int] = []
                for s in occupied:
                    c = pl.cell_at[s]
                    cn = cell_nets[c]
                    if any(ni in used_nets for ni in cn):
                        continue
                    S.append(c)
                    used_nets.update(cn)
                    if len(S) >= self.max_set:
                        break
                if len(S) < 2:
                    continue
                pool = [pl.slot_of[c] for c in S] + [s for s in slots if pl.cell_at[s] < 0]
                px = np.array([s % cols for s in pool], dtype=float)
                py = np.array([s // cols for s in pool], dtype=float)
                C = np.zeros((len(S), len(pool)))
                for i, c in enumerate(S):
                    row = C[i]
                    for ni in cell_nets[c]:
                        xs = [pl.x[p] for p in nets[ni] if p != c]
                        ys = [pl.y[p] for p in nets[ni] if p != c]
                        fb = fbox[ni]
                        if fb is not None:
                            xs += fb[:2]; ys += fb[2:]
                        lx, hx, ly, hy = min(xs), max(xs), min(ys), max(ys)
                        row += weights[ni] * (np.maximum(hx, px) - np.minimum(lx, px)
                                              + np.maximum(hy, py) - np.minimum(ly, py))
                res.moves += 1
                ri, ci = linear_sum_assignment(C)
                cur = float(C[np.arange(len(S)), np.arange(len(S))].sum())  # pool[i] = slot of S[i]
                new = float(C[ri, ci].sum())
                if new < cur - 1e-9:
                    for i in range(len(S)):
                        pl.cell_at[pool[i]] = -1
                    for i, j in zip(ri, ci):
                        pl.assign(S[i], pool[j])
                    delta, pending = cost.delta(pl, S)
                    cost.commit(delta, pending)
                    res.accepted += 1
            res.history.append((res.moves, cost.total))
            self.notify(pl, cost.total)
            if before - cost.total < self.min_gain * before:
                break
        res.final_cost = cost.total
        res.seconds = time.perf_counter() - t0
        return res
