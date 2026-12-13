"""Force-directed concepts from the slides: zero-force target (ZFT) of a cell."""
from __future__ import annotations

from typing import Optional

from .netlist import Netlist
from .placement import Placement


def zft_target(nl: Netlist, pl: Placement, cell: int) -> Optional[tuple[float, float]]:
    """Weighted centroid of the cell's neighbours (position where net 'forces' cancel).

    Every net contributes the centroid of its *other* pins with weight w/(p-1)
    (clique-style weighting; for 2-pin nets this is exactly the slide formula)."""
    sx = sy = sw = 0.0
    x, y = pl.x, pl.y
    for ni in nl.cell_nets[cell]:
        pins = nl.nets[ni]
        fx, fy, kf = nl.fsum[ni]
        k = len(pins) - 1 + kf
        if k == 0:
            continue
        ox, oy = fx, fy
        for c in pins:
            if c != cell:
                ox += x[c]
                oy += y[c]
        a = nl.weights[ni] / k
        sx += a * ox / k
        sy += a * oy / k
        sw += a
    if sw == 0.0:
        return None
    return sx / sw, sy / sw


def force_magnitude(nl: Netlist, pl: Placement, cell: int) -> float:
    """Manhattan distance from the cell to its ZFT: how 'unhappy' the cell is."""
    t = zft_target(nl, pl, cell)
    if t is None:
        return 0.0
    return abs(t[0] - pl.x[cell]) + abs(t[1] - pl.y[cell])
