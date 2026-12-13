"""Min-cut placement by recursive bisection [Breuer 77] with Fiduccia-Mattheyses (FM)
hypergraph bipartitioning and terminal propagation [Dunlop & Kernighan 85].

The grid is cut recursively (always across the longer side of the region). At every cut
the cells of the region are split between the two halves so that
  * each half receives a number of cells it can hold (slot capacity), close to the
    proportional share (``balance`` tolerance), and
  * the (weighted) number of nets crossing the cut is minimised by FM.
Nets that also connect to cells *outside* the region are not ignored: those outside pins
are projected onto the cut axis (their current region centre) and act as fixed
terminals on one side ("terminal propagation"), so the cut is aware of the rest of the
chip. Regions are processed breadth-first, so outside positions get refined level by
level. A leaf region (one slot) receives its single cell.
"""
from __future__ import annotations

import heapq
import math
import random
from collections import deque

from .initial import Initializer
from .netlist import Netlist
from .placement import Placement


def fm_bipartition(cells: list[int], side: dict[int, int], nl: Netlist,
                   fixed: dict[int, tuple[int, int]], lo: int, hi: int,
                   rng: random.Random, max_passes: int = 8, temp0: float = 0.0,
                   cooling: float = 0.8, anneal_passes: int = 20) -> dict[int, int]:
    """Improve the 0/1 assignment ``side`` of ``cells`` with FM passes.

    ``fixed[ni] = (f0, f1)``: number of terminals of net ni fixed on side 0 / side 1.
    The size of side 0 must stay within [lo, hi]. Returns the improved assignment.

    Annealed FM (``temp0 > 0``, in units of the mean net weight): for up to
    ``anneal_passes`` passes with temperature T = temp0 * cooling^k,
      * move selection is a Boltzmann sample, P(cell) ~ exp(gain / T) over the free
        cells (Gumbel-max trick on the gain heap: priority = gain/T + Gumbel noise);
      * the pass keeps a prefix of its move sequence sampled with
        P(prefix) ~ exp(cumulative gain / T), instead of the best prefix.
    So a pass may end *worse* than it started, which lets the partition leave the local
    minimum classic FM gets stuck in. The best partition ever seen is kept, and classic
    (T = 0) FM passes finish from it. temp0 = 0 is exactly classic FM.
    """
    cellset = set(side)
    nets_of = {c: nl.cell_nets[c] for c in cells}
    local_nets = {ni for c in cells for ni in nets_of[c]}
    w = nl.weights
    wmean = (sum(w[ni] for ni in local_nets) / len(local_nets)) if local_nets else 1.0
    log, rand = math.log, rng.random

    def counts():
        cnt = {}
        for ni in local_nets:
            f0, f1 = fixed.get(ni, (0, 0))
            a = [f0, f1]
            for p in nl.nets[ni]:
                if p in cellset:
                    a[side[p]] += 1
            cnt[ni] = a
        return cnt

    def gain(c, cnt):
        s = side[c]
        g = 0.0
        for ni in nets_of[c]:
            a = cnt[ni]
            if a[s] == 1 and a[1 - s] > 0:
                g += w[ni]          # net becomes uncut
            elif a[1 - s] == 0 and a[s] > 1:
                g -= w[ni]          # net becomes cut
        return g

    def prio(g, T):
        if T <= 0:
            return -g, rand()
        return -(g / T - log(-log(rand() or 1e-300))), 0.0

    T = temp0 * wmean
    annealed = 0
    cur_cut, best_cut, best_side = 0.0, 0.0, dict(side)   # cut relative to the start
    size0 = sum(1 for c in cells if side[c] == 0)
    classic = 0
    while True:
        if T <= 0:
            if classic >= max_passes:
                break
            classic += 1
        cnt = counts()
        locked: set[int] = set()
        g_now = {c: gain(c, cnt) for c in cells}
        heap = [(*prio(g, T), c, g) for c, g in g_now.items()]
        heapq.heapify(heap)
        cum, moves, cums = 0.0, [], [0.0]
        while heap:
            _, _, c, g = heapq.heappop(heap)
            if c in locked or g != g_now[c]:
                continue                      # stale heap entry
            s = side[c]
            new0 = size0 - 1 if s == 0 else size0 + 1
            if not (lo <= new0 <= hi):
                continue                      # would break balance; skip this pass
            locked.add(c)
            cum += g
            side[c] = 1 - s
            size0 = new0
            moves.append(c)
            cums.append(cum)
            touched = set()
            for ni in nets_of[c]:
                a = cnt[ni]
                a[s] -= 1
                a[1 - s] += 1
                # pin gains of this net only change if a side count passed 0/1/2
                if a[1 - s] <= 2 or a[s] <= 1:
                    for p in nl.nets[ni]:
                        if p in cellset and p not in locked:
                            touched.add(p)
            for p in touched:
                gp = gain(p, cnt)
                if gp != g_now[p]:
                    g_now[p] = gp
                    heapq.heappush(heap, (*prio(gp, T), p, gp))
        # which prefix of the pass to keep
        if T > 0:
            top = max(cums)
            ws = [math.exp((x - top) / T) for x in cums]
            keep = rng.choices(range(len(cums)), ws)[0]
        else:
            keep = max(range(len(cums)), key=lambda i: (cums[i] > 1e-12, cums[i], -i))
            if cums[keep] <= 1e-12:
                keep = 0
        for c in moves[keep:]:
            side[c] = 1 - side[c]
            size0 += 1 if side[c] == 0 else -1
        cur_cut -= cums[keep]
        if cur_cut < best_cut - 1e-12:
            best_cut, best_side = cur_cut, dict(side)
        if T > 0:
            annealed += 1
            T *= cooling
            if annealed >= anneal_passes:
                T = 0.0
                side.update(best_side)        # finish classic FM from the best seen
                cur_cut = best_cut
                size0 = sum(1 for c in cells if side[c] == 0)
        elif keep == 0:
            break
    if best_cut < cur_cut - 1e-12:
        side.update(best_side)
    return side


def bfs_order(cells: list[int], nl: Netlist, rng: random.Random) -> list[int]:
    """Cells of the sub-netlist ordered by BFS distance from a pseudo-peripheral cell
    (double sweep), so any prefix/suffix split gives two contiguous halves."""
    cellset = set(cells)

    def sweep(src: int) -> list[int]:
        seen, out, dq = {src}, [src], deque([src])
        while dq:
            c = dq.popleft()
            for ni in nl.cell_nets[c]:
                for p in nl.nets[ni]:
                    if p in cellset and p not in seen:
                        seen.add(p); out.append(p); dq.append(p)
        return out

    order: list[int] = []
    left = set(cells)
    while left:  # one double sweep per connected component of the sub-netlist
        start = rng.choice(sorted(left))
        comp = sweep(start)
        comp = sweep(comp[-1])
        comp = [c for c in comp if c in left]
        order += comp
        left.difference_update(comp)
    return order


def cut_weight(cells: list[int], side: dict[int, int], nl: Netlist,
               fixed: dict[int, tuple[int, int]]) -> float:
    """Weighted number of nets of ``cells`` that have pins (or fixed terminals) on
    both sides of the cut."""
    total, seen = 0.0, set()
    for c in cells:
        for ni in nl.cell_nets[c]:
            if ni in seen:
                continue
            seen.add(ni)
            f0, f1 = fixed.get(ni, (0, 0))
            a = [f0, f1]
            for p in nl.nets[ni]:
                if p in side:
                    a[side[p]] += 1
            if a[0] and a[1]:
                total += nl.weights[ni]
    return total


class MinCutInitializer(Initializer):
    """Recursive-bisection min-cut placement.

    balance : allowed deviation (fraction of the region's cells) from the
              capacity-proportional split; uses the free slots as slack.
    trials  : randomised best-of-K: every cut is attempted ``trials`` times from
              independently perturbed seeds and the smallest cut is kept
    noise   : seed perturbation for trials > 1 (quadratic seed: Gaussian noise of
              ``noise`` x region size on the coordinates; bfs: random BFS root;
              random: a fresh shuffle)
    anneal  : annealed FM start temperature (units of mean net weight); 0 = classic FM
    cooling, anneal_passes : annealing schedule of every bisection
    anneal_min : only regions with at least this many cells are annealed
    seed    : how each bisection is initialised before FM refines it:
              "random"    - random split (classic min-cut placement);
              "bfs"       - split a BFS ordering of the region (contiguous halves);
              "quadratic" - split by the coordinates of an analytical placement
                            (hybrid: analytical global view + min-cut local refinement).
    """

    name = "mincut"

    def __init__(self, balance: float = 0.05, passes: int = 20, terminal_prop: bool = True,
                 seed: str = "random", trials: int = 1, noise: float = 0.15,
                 anneal: float = 0.0, cooling: float = 0.8, anneal_passes: int = 20,
                 anneal_min: int = 0):
        if seed not in ("random", "bfs", "quadratic"):
            raise ValueError("seed must be 'random', 'bfs' or 'quadratic'")
        self.balance, self.passes, self.terminal_prop, self.seed = balance, passes, terminal_prop, seed
        self.trials, self.noise = max(1, trials), noise
        self.anneal, self.cooling, self.anneal_passes = anneal, cooling, anneal_passes
        self.anneal_min = anneal_min
        if seed != "random":
            self.name = "mincut-" + seed
        if self.trials > 1:
            self.name += f"x{self.trials}"
        if anneal > 0:
            self.name += "-annealed"

    def build(self, nl, rows, cols, rng):
        n = nl.num_cells
        pl = Placement(rows, cols, n)
        if self.seed == "quadratic":
            from .initial import QuadraticInitializer
            q = QuadraticInitializer().build(nl, rows, cols, rng)
            kx = [x + 1e-3 * rng.random() for x in q.x]
            ky = [y + 1e-3 * rng.random() for y in q.y]
        else:
            kx = [rng.random() for _ in range(n)]
            ky = kx
        # current estimated position of each cell = centre of its region
        px = [cols / 2.0] * n
        py = [rows / 2.0] * n
        queue = deque([(list(range(n)), 0, cols, 0, rows)])
        while queue:
            cells, x0, x1, y0, y1 = queue.popleft()
            if not cells:
                continue
            w, h = x1 - x0, y1 - y0
            if w * h == 1:
                pl.assign(cells[0], y0 * cols + x0)
                continue
            vertical = w >= h
            if vertical:
                m = x0 + w // 2
                cap_a, cap_b = (m - x0) * h, (x1 - m) * h
                ra, rb = (x0, m, y0, y1), (m, x1, y0, y1)
                pos, cut = px, m
            else:
                m = y0 + h // 2
                cap_a, cap_b = w * (m - y0), w * (y1 - m)
                ra, rb = (x0, x1, y0, m), (x0, x1, m, y1)
                pos, cut = py, m
            k = len(cells)
            target = round(k * cap_a / (cap_a + cap_b))
            tol = max(1, int(self.balance * k))
            lo = max(k - cap_b, target - tol, 0)
            hi = min(cap_a, target + tol, k)
            lo = min(lo, hi)
            target = min(hi, max(lo, target))

            fixed: dict[int, tuple[int, int]] = {}
            if self.terminal_prop:
                cellset = set(cells)
                for c in cells:
                    for ni in nl.cell_nets[c]:
                        if ni in fixed:
                            continue
                        f0 = f1 = 0
                        for p in nl.nets[ni]:
                            if p not in cellset:
                                if pos[p] < cut: f0 += 1
                                elif pos[p] > cut: f1 += 1
                        for fp in nl.fixed[ni]:      # pads: compare with the cut line
                            v = fp[0] if vertical else fp[1]
                            if v < cut - 0.5: f0 += 1
                            elif v > cut - 0.5: f1 += 1
                        fixed[ni] = (f0, f1)
            span = (x1 - x0) if vertical else (y1 - y0)
            best_cut, side = None, None
            for t in range(self.trials):
                # initial split: by the seed key along the cut axis
                if self.seed == "bfs":
                    order = bfs_order(cells, nl, rng)
                else:
                    key = kx if vertical else ky
                    if t == 0:
                        order = sorted(cells, key=key.__getitem__)
                    elif self.seed == "quadratic":
                        sig = self.noise * span
                        order = sorted(cells, key=lambda c: key[c] + rng.gauss(0, sig))
                    else:
                        order = cells[:]
                        rng.shuffle(order)
                cand = {c: (0 if i < target else 1) for i, c in enumerate(order)}
                cand = fm_bipartition(cells, cand, nl, fixed, lo, hi, rng, self.passes,
                                      self.anneal if k >= self.anneal_min else 0.0,
                                      self.cooling, self.anneal_passes)
                if self.trials == 1:
                    side = cand
                    break
                cut = cut_weight(cells, cand, nl, fixed)
                if best_cut is None or cut < best_cut:
                    best_cut, side = cut, cand
            a = [c for c in cells if side[c] == 0]
            b = [c for c in cells if side[c] == 1]
            for part, (rx0, rx1, ry0, ry1) in ((a, ra), (b, rb)):
                cx, cy = (rx0 + rx1 - 1) / 2.0, (ry0 + ry1 - 1) / 2.0
                for c in part:
                    px[c], py[c] = cx, cy
            queue.append((a, *ra))
            queue.append((b, *rb))
        return pl
