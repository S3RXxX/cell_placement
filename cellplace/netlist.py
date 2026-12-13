"""Netlist: a hypergraph of cells (nodes) connected by nets (hyperedges)."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class Netlist:
    """Cells are integers 0..num_cells-1. Each net is a tuple of >= 2 distinct cells."""

    num_cells: int
    nets: list[tuple[int, ...]]
    weights: list[float] = field(default_factory=list)
    cell_nets: list[list[int]] = field(init=False, repr=False)
    # Optional known-good (x, y) per cell, e.g. the planted layout of a synthetic netlist.
    reference: Optional[list[tuple[int, int]]] = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not self.weights:
            self.weights = [1.0] * len(self.nets)
        if len(self.weights) != len(self.nets):
            raise ValueError("weights and nets must have the same length")
        nets, weights = [], []
        for pins, w in zip(self.nets, self.weights):
            uniq = tuple(dict.fromkeys(pins))  # drop duplicate pins, keep order
            if len(uniq) < 2:
                continue  # single-pin nets have no wirelength
            if min(uniq) < 0 or max(uniq) >= self.num_cells:
                raise ValueError(f"net {pins} references a cell out of range")
            nets.append(uniq)
            weights.append(float(w))
        self.nets, self.weights = nets, weights
        self.cell_nets = [[] for _ in range(self.num_cells)]
        for ni, pins in enumerate(self.nets):
            for c in pins:
                self.cell_nets[c].append(ni)

    # ------------------------------------------------------------------ info
    @property
    def num_nets(self) -> int:
        return len(self.nets)

    def degree(self, cell: int) -> int:
        return len(self.cell_nets[cell])

    # -------------------------------------------------------------------- IO
    @classmethod
    def from_file(cls, path: str | Path) -> "Netlist":
        """Text format. First non-comment line: number of cells.
        Then one net per line: ``c1 c2 c3 [@weight]``. '#' starts a comment."""
        lines = [ln.split("#")[0].strip() for ln in Path(path).read_text().splitlines()]
        lines = [ln for ln in lines if ln]
        n = int(lines[0])
        nets, weights = [], []
        for ln in lines[1:]:
            w = 1.0
            if "@" in ln:
                ln, ws = ln.split("@")
                w = float(ws)
            nets.append(tuple(int(t) for t in ln.split()))
            weights.append(w)
        return cls(n, nets, weights)

    def to_file(self, path: str | Path) -> None:
        out = [str(self.num_cells)]
        for pins, w in zip(self.nets, self.weights):
            suffix = "" if w == 1.0 else f" @{w:g}"
            out.append(" ".join(map(str, pins)) + suffix)
        Path(path).write_text("\n".join(out) + "\n")

    # ------------------------------------------------------------- generator
    @classmethod
    def random_local(
        cls,
        num_cells: int,
        num_nets: Optional[int] = None,
        max_degree: int = 4,
        radius: float = 2.5,
        seed: Optional[int] = None,
    ) -> "Netlist":
        """Synthetic netlist with a hidden 2D structure ("planted" placement).

        Nets connect cells that are close on a hidden square grid, then cell ids are
        shuffled. So a good placement exists, but ids carry no information."""
        rng = random.Random(seed)
        num_nets = num_nets or int(1.2 * num_cells)
        side = math.ceil(math.sqrt(num_cells))
        pos = [(i % side, i // side) for i in range(num_cells)]
        by_xy = {p: i for i, p in enumerate(pos)}
        r = int(math.ceil(radius))

        def neighbours(i: int) -> list[int]:
            x, y = pos[i]
            out = []
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1):
                    j = by_xy.get((x + dx, y + dy))
                    if j is not None and j != i and dx * dx + dy * dy <= radius * radius:
                        out.append(j)
            return out

        nets: list[tuple[int, ...]] = []
        for _ in range(num_nets):
            a = rng.randrange(num_cells)
            near = neighbours(a)
            if not near:
                continue
            deg = min(len(near) + 1, 2 + int(rng.expovariate(1.0)))
            deg = min(deg, max_degree)
            nets.append((a, *rng.sample(near, deg - 1)))
        covered = {c for net in nets for c in net}
        for c in range(num_cells):  # guarantee no isolated cell
            if c not in covered:
                near = neighbours(c)
                if near:
                    nets.append((c, rng.choice(near)))
        perm = list(range(num_cells))
        rng.shuffle(perm)
        nets = [tuple(perm[c] for c in net) for net in nets]
        ref: list[tuple[int, int]] = [(0, 0)] * num_cells
        for i, p in enumerate(pos):
            ref[perm[i]] = p
        return cls(num_cells, nets, reference=ref)

    def reference_placement(self, rows: int, cols: int):
        """The ``reference`` layout as a Placement, or None if absent / it does not fit."""
        from .placement import Placement

        if self.reference is None:
            return None
        if any(not (0 <= x < cols and 0 <= y < rows) for x, y in self.reference):
            return None
        pl = Placement(rows, cols, self.num_cells)
        for c, (x, y) in enumerate(self.reference):
            pl.assign(c, y * cols + x)
        return pl
