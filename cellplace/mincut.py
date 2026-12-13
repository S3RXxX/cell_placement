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
import random
from collections import deque

from .initial import Initializer
from .netlist import Netlist
from .placement import Placement


def fm_bipartition(cells: list[int], side: dict[int, int], nl: Netlist,
                   fixed: dict[int, tuple[int, int]], lo: int, hi: int,
                   rng: random.Random, max_passes: int = 8) -> dict[int, int]:
    """Improve the 0/1 assignment ``side`` of ``cells`` with FM passes.

    ``fixed[ni] = (f0, f1)``: number of terminals of net ni fixed on side 0 / side 1.
    The size of side 0 must stay within [lo, hi]. Returns the improved assignment.
    """
    cellset = set(side)
    nets_of = {c: nl.cell_nets[c] for c in cells}
    local_nets = {ni for c in cells for ni in nets_of[c]}
    w = nl.weights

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

    size0 = sum(1 for c in cells if side[c] == 0)
    for _ in range(max_passes):
        cnt = counts()
        locked: set[int] = set()
        heap = [(-gain(c, cnt), rng.random(), c) for c in cells]
        heapq.heapify(heap)
        cur_gain, best_gain, moves, best_len = 0.0, 0.0, [], 0
        g_now = {c: -g for g, _, c in heap}
        while heap:
            ng, _, c = heapq.heappop(heap)
            if c in locked or -ng != g_now[c]:
                continue                      # stale heap entry
            s = side[c]
            new0 = size0 - 1 if s == 0 else size0 + 1
            if not (lo <= new0 <= hi):
                continue                      # would break balance; skip this pass
            # move c
            locked.add(c)
            cur_gain += g_now[c]
            side[c] = 1 - s
            size0 = new0
            moves.append(c)
            touched = set()
            for ni in nets_of[c]:
                a = cnt[ni]
                a[s] -= 1
                a[1 - s] += 1
                for p in nl.nets[ni]:
                    if p in cellset and p not in locked:
                        touched.add(p)
            for p in touched:
                g = gain(p, cnt)
                if g != g_now[p]:
                    g_now[p] = g
                    heapq.heappush(heap, (-g, rng.random(), p))
            if cur_gain > best_gain + 1e-12:
                best_gain, best_len = cur_gain, len(moves)
        # roll back to the best prefix of the pass
        for c in moves[best_len:]:
            side[c] = 1 - side[c]
            size0 += 1 if side[c] == 0 else -1
        if best_gain <= 1e-12:
            break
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


class MinCutInitializer(Initializer):
    """Recursive-bisection min-cut placement.

    balance : allowed deviation (fraction of the region's cells) from the
              capacity-proportional split; uses the free slots as slack.
    seed    : how each bisection is initialised before FM refines it:
              "random"    - random split (classic min-cut placement);
              "bfs"       - split a BFS ordering of the region (contiguous halves);
              "quadratic" - split by the coordinates of an analytical placement
                            (hybrid: analytical global view + min-cut local refinement).
    """

    name = "mincut"

    def __init__(self, balance: float = 0.05, passes: int = 20, terminal_prop: bool = True,
                 seed: str = "random"):
        if seed not in ("random", "bfs", "quadratic"):
            raise ValueError("seed must be 'random', 'bfs' or 'quadratic'")
        self.balance, self.passes, self.terminal_prop, self.seed = balance, passes, terminal_prop, seed
        if seed != "random":
            self.name = "mincut-" + seed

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

            # initial split: by the seed key along the cut axis (random, or analytical)
            if self.seed == "bfs":
                order = bfs_order(cells, nl, rng)
            else:
                key = kx if vertical else ky
                order = sorted(cells, key=key.__getitem__)
            side = {c: (0 if i < target else 1) for i, c in enumerate(order)}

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
                        fixed[ni] = (f0, f1)
            side = fm_bipartition(cells, side, nl, fixed, lo, hi, rng, self.passes)
            a = [c for c in cells if side[c] == 0]
            b = [c for c in cells if side[c] == 1]
            for part, (rx0, rx1, ry0, ry1) in ((a, ra), (b, rb)):
                cx, cy = (rx0 + rx1 - 1) / 2.0, (ry0 + ry1 - 1) / 2.0
                for c in part:
                    px[c], py[c] = cx, cy
            queue.append((a, *ra))
            queue.append((b, *rb))
        return pl
