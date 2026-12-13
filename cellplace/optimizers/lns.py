"""Ruin & Recreate / Large Neighbourhood Search (Schrimpf et al. 2000; Shaw 1998).

Deterministic constructive methods (analytical placement, greedy insertion) are very
good at building a *local* arrangement but have no mobility once the placement is
legal. LNS gives them that mobility by randomising *where* and *how* they are applied:

  repeat:
    ruin      pick a random window (random size and position) and lift its cells off
    recreate  re-place them inside the window with a randomised constructive method:
              * "quad"   : local quadratic placement with every outside pin fixed
                           (exact small linear solve), plus Gaussian noise, then
                           2D spreading into the window slots
              * "greedy" : insertion in random order; each cell picks one of the best
                           ``rcl`` free slots at random (GRASP restricted candidate list)
              * "shuffle": random permutation (pure kick)
    refine    improving swaps between 4-neighbours inside the window
    accept    Metropolis criterion with a temperature decaying linearly to 0 (so it ends
              as pure descent); the best placement ever seen is returned.

``recreate="mix"`` draws the method at random for every window.

Tuning notes (400-1000 cell benchmarks): small windows (2-5) beat large ones; the useful
randomness is *where* the ruin happens, while noise/RCL inside the recreate is about
neutral, so defaults are low noise and rcl=1 (greedy picks the best slot).
"""
from __future__ import annotations

import math
import random
import time
from typing import Optional

from ..cost import HPWLCost
from ..placement import Placement
from .base import BestTracker, Optimizer, RunResult, try_move

RECREATE = ("quad", "greedy", "shuffle")


class RuinRecreate(Optimizer):
    name = "rr"

    def __init__(self, rounds: float = 100.0, wmin: int = 2, wmax: int = 5,
                 recreate: str = "mix", weights: tuple = (0.5, 0.5, 0.0),
                 noise: float = 0.05, rcl: int = 1, temp0: float = 0.3,
                 refine_passes: int = 2, max_seconds: Optional[float] = None,
                 name: str = "rr") -> None:
        if recreate not in RECREATE + ("mix",):
            raise ValueError(f"recreate must be one of {RECREATE + ('mix',)}")
        self.rounds, self.wmin, self.wmax = rounds, wmin, wmax
        self.recreate, self.weights = recreate, weights
        self.noise, self.rcl, self.temp0 = noise, rcl, temp0
        self.refine_passes, self.max_seconds, self.name = refine_passes, max_seconds, name

    # ------------------------------------------------------------- recreate
    def _quad(self, pl, nl, K, win, rng):
        """Local quadratic placement of K (outside pins fixed) + noise + spreading."""
        import numpy as np

        from ..initial import spread_recursive

        x0, y0, w, h = win
        idx = {c: i for i, c in enumerate(K)}
        k = len(K)
        A = np.zeros((k, k))
        bx, by = np.zeros(k), np.zeros(k)
        seen = set()
        for c in K:
            for ni in nl.cell_nets[c]:
                if ni in seen:
                    continue
                seen.add(ni)
                pins = nl.nets[ni]
                fx, fy, kf = nl.fsum[ni]
                a = nl.weights[ni] / (len(pins) + kf - 1)
                if kf:  # fixed pins anchor every window cell of the net
                    for p in pins:
                        ip = idx.get(p)
                        if ip is not None:
                            A[ip, ip] += a * kf; bx[ip] += a * fx; by[ip] += a * fy
                for i, p in enumerate(pins):
                    for q in pins[i + 1:]:
                        ip, iq = idx.get(p), idx.get(q)
                        if ip is not None and iq is not None:
                            A[ip, ip] += a; A[iq, iq] += a; A[ip, iq] -= a; A[iq, ip] -= a
                        elif ip is not None:
                            A[ip, ip] += a; bx[ip] += a * pl.x[q]; by[ip] += a * pl.y[q]
                        elif iq is not None:
                            A[iq, iq] += a; bx[iq] += a * pl.x[p]; by[iq] += a * pl.y[p]
        eps = 1e-3 * (A.trace() / k if k else 1.0) + 1e-9   # keeps it non-singular
        A[np.diag_indices(k)] += eps
        bx += eps * np.array([pl.x[c] for c in K], float)
        by += eps * np.array([pl.y[c] for c in K], float)
        x, y = np.linalg.solve(A, bx), np.linalg.solve(A, by)
        if self.noise:
            x += np.array([rng.gauss(0, self.noise * w) for _ in K])
            y += np.array([rng.gauss(0, self.noise * h) for _ in K])
        local = spread_recursive(x - x0, y - y0, h, w)
        return [(y0 + local.y[i]) * pl.cols + x0 + local.x[i] for i in range(k)]

    def _greedy(self, pl, nl, K, slots, rng):
        """Randomised-order insertion; each cell takes one of the rcl best free slots."""
        order = K[:]
        rng.shuffle(order)
        Kset = set(K)
        placed: dict[int, int] = {}
        free = slots[:]
        cols = pl.cols
        out = {}
        for c in order:
            boxes = []
            for ni in nl.cell_nets[c]:
                xs, ys = [], []
                for p in nl.nets[ni]:
                    if p == c:
                        continue
                    if p in Kset:
                        if p not in placed:
                            continue
                        s = placed[p]; xs.append(s % cols); ys.append(s // cols)
                    else:
                        xs.append(pl.x[p]); ys.append(pl.y[p])
                fb = nl.fbox[ni]
                if fb is not None:
                    xs += fb[:2]; ys += fb[2:]
                if xs:
                    boxes.append((nl.weights[ni], min(xs), max(xs), min(ys), max(ys)))
            scored = []
            for s in free:
                sx, sy = s % cols, s // cols
                v = 0.0
                for wt, lx, hx, ly, hy in boxes:
                    v += wt * (max(hx, sx) - min(lx, sx) + max(hy, sy) - min(ly, sy))
                scored.append((v, rng.random(), s))
            scored.sort()
            s = scored[rng.randrange(min(self.rcl, len(scored)))][2]
            free.remove(s)
            placed[c] = s
            out[c] = s
        return [out[c] for c in K]

    # ------------------------------------------------------------------ run
    def run(self, pl: Placement, cost: HPWLCost, rng: random.Random) -> RunResult:
        t0 = time.perf_counter()
        start = cost.init(pl)
        res = RunResult(self.name, start, start)
        nl, rows, cols = cost.nl, pl.rows, pl.cols
        if nl.num_nets == 0 or pl.n < 2:
            return res
        mean_area = ((self.wmin + self.wmax) / 2) ** 2
        iters = max(1, int(self.rounds * pl.num_slots / mean_area))
        T0 = self.temp0 * start / nl.num_nets          # ~ fraction of an average net
        tracker = BestTracker(pl, cost.total)
        methods = list(RECREATE) if self.recreate == "mix" else [self.recreate]
        wts = list(self.weights) if self.recreate == "mix" else [1.0]
        log_every = max(1, iters // 100)
        for it in range(iters):
            w = min(cols, rng.randint(self.wmin, self.wmax))
            h = min(rows, rng.randint(self.wmin, self.wmax))
            x0, y0 = rng.randrange(cols - w + 1), rng.randrange(rows - h + 1)
            slots = [y * cols + x for y in range(y0, y0 + h) for x in range(x0, x0 + w)]
            K = [pl.cell_at[s] for s in slots if pl.cell_at[s] >= 0]
            if len(K) < 2:
                continue
            before = cost.total
            old = [pl.slot_of[c] for c in K]
            method = rng.choices(methods, wts)[0]
            if method == "quad":
                new = self._quad(pl, nl, K, (x0, y0, w, h), rng)
            elif method == "greedy":
                new = self._greedy(pl, nl, K, slots, rng)
            else:
                new = rng.sample(slots, len(K))
            pl.place_cells(K, new)
            d, pend = cost.delta(pl, K)
            cost.commit(d, pend)
            # refine: improving moves to 4-neighbour slots inside the window
            for _ in range(self.refine_passes):
                improved = False
                for c in K:
                    sx, sy = pl.x[c], pl.y[c]
                    for nx, ny in ((sx + 1, sy), (sx - 1, sy), (sx, sy + 1), (sx, sy - 1)):
                        if x0 <= nx < x0 + w and y0 <= ny < y0 + h:
                            o, dd, pp = try_move(pl, cost, c, ny * cols + nx)
                            if dd < -1e-9:
                                cost.commit(dd, pp); improved = True
                                sx, sy = nx, ny
                            else:
                                pl.move(c, o)
                if not improved:
                    break
            res.moves += 1
            delta = cost.total - before
            T = T0 * (1.0 - it / iters)
            if delta <= 1e-9 or (T > 0 and rng.random() < math.exp(-delta / T)):
                res.accepted += 1
                tracker.moved(K, cost.total)
            else:
                pl.place_cells(K, old)
                d, pend = cost.delta(pl, K)
                cost.commit(d, pend)
            if it % log_every == 0:
                res.history.append((res.moves, cost.total))
                self.notify(pl, cost.total)
                if self.max_seconds and time.perf_counter() - t0 > self.max_seconds:
                    break
        tracker.restore_best(cost)
        res.final_cost = cost.total
        res.seconds = time.perf_counter() - t0
        return res
