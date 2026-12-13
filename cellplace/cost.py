"""Incremental weighted half-perimeter wirelength (HPWL)."""
from __future__ import annotations

from typing import Iterable

from .netlist import Netlist
from .placement import Placement


class HPWLCost:
    """Keeps a per-net HPWL cache so a move only re-evaluates the nets it touches.

    Usage pattern for a tentative move:
        delta, pending = cost.delta(pl, changed_cells)   # placement already modified
        cost.commit(delta, pending)                      # keep it
        # ... or undo the placement move and simply drop `pending`.
    """

    def __init__(self, netlist: Netlist) -> None:
        self.nl = netlist
        self.net_len = [0.0] * netlist.num_nets
        self.total = 0.0

    def net_hpwl(self, ni: int, x: list[int], y: list[int]) -> float:
        pins = self.nl.nets[ni]
        fb = self.nl.fbox[ni]
        if fb is None:
            c = pins[0]
            x0 = x1 = x[c]
            y0 = y1 = y[c]
        else:
            x0, x1, y0, y1 = fb
        for c in pins:
            xc, yc = x[c], y[c]
            if xc < x0: x0 = xc
            elif xc > x1: x1 = xc
            if yc < y0: y0 = yc
            elif yc > y1: y1 = yc
        return self.nl.weights[ni] * ((x1 - x0) + (y1 - y0))

    def full(self, pl: Placement) -> float:
        """Recompute from scratch (no cache). Used for verification/reporting."""
        return sum(self.net_hpwl(i, pl.x, pl.y) for i in range(self.nl.num_nets))

    def init(self, pl: Placement) -> float:
        """(Re)build the cache for the given placement."""
        self.net_len = [self.net_hpwl(i, pl.x, pl.y) for i in range(self.nl.num_nets)]
        self.total = sum(self.net_len)
        return self.total

    def delta(self, pl: Placement, changed: Iterable[int]) -> tuple[float, list[tuple[int, float]]]:
        cell_nets = self.nl.cell_nets
        affected: set[int] = set()
        for c in changed:
            affected.update(cell_nets[c])
        pending, d = [], 0.0
        x, y, old = pl.x, pl.y, self.net_len
        for ni in affected:
            new = self.net_hpwl(ni, x, y)
            d += new - old[ni]
            pending.append((ni, new))
        return d, pending

    def lower_bound(self, rows: int, cols: int) -> float:
        """Trivial lower bound: each net alone in its smallest possible bounding box.
        A p-pin net needs a w x h box with w*h >= p, so HPWL >= min (w-1)+(h-1).
        Counts movable pins only (fixed pins could only make the true value larger)."""
        best: dict[int, int] = {}
        lb = 0.0
        for pins, w in zip(self.nl.nets, self.nl.weights):
            p = len(pins)
            if p not in best:
                best[p] = min((bw - 1) + (-(-p // bw) - 1)
                              for bw in range(1, min(p, cols) + 1) if -(-p // bw) <= rows)
            lb += w * best[p]
        return lb

    def commit(self, delta: float, pending: list[tuple[int, float]]) -> None:
        nl = self.net_len
        for ni, v in pending:
            nl[ni] = v
        self.total += delta
