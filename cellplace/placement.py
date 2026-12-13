"""Placement state: which cell sits in which slot of a rows x cols grid."""
from __future__ import annotations

import math


def grid_for(num_cells: int, slack: float = 0.1) -> tuple[int, int]:
    """Near-square (rows, cols) with at least num_cells*(1+slack) slots."""
    total = max(num_cells, math.ceil(num_cells * (1.0 + slack)))
    cols = math.ceil(math.sqrt(total))
    rows = math.ceil(total / cols)
    return rows, cols


class Placement:
    """Slot index = row * cols + col.  x = column, y = row.

    ``move(cell, slot)`` places the cell in the slot; if the slot was occupied the
    occupant takes the cell's old slot (a swap). Calling ``move(cell, old_slot)`` again
    undoes it exactly, which is what the optimizers rely on for cheap rollback."""

    __slots__ = ("rows", "cols", "n", "slot_of", "cell_at", "x", "y")

    def __init__(self, rows: int, cols: int, num_cells: int) -> None:
        if rows * cols < num_cells:
            raise ValueError("grid too small for the number of cells")
        self.rows, self.cols, self.n = rows, cols, num_cells
        self.slot_of = [-1] * num_cells
        self.cell_at = [-1] * (rows * cols)
        self.x = [0] * num_cells
        self.y = [0] * num_cells

    @property
    def num_slots(self) -> int:
        return self.rows * self.cols

    def assign(self, cell: int, slot: int) -> None:
        """Initial assignment only (slot must be empty, cell unplaced)."""
        self.slot_of[cell] = slot
        self.cell_at[slot] = cell
        self.x[cell], self.y[cell] = slot % self.cols, slot // self.cols

    def move(self, cell: int, slot: int) -> int:
        """Swap-move. Returns the displaced cell, or -1 if the slot was empty."""
        old = self.slot_of[cell]
        if slot == old:
            return -1
        other = self.cell_at[slot]
        cols = self.cols
        self.cell_at[slot] = cell
        self.slot_of[cell] = slot
        self.x[cell], self.y[cell] = slot % cols, slot // cols
        self.cell_at[old] = other
        if other >= 0:
            self.slot_of[other] = old
            self.x[other], self.y[other] = old % cols, old // cols
        return other

    def place_cells(self, cells, slots) -> None:
        """Move ``cells`` to ``slots`` at once (a permutation of a region). Every target
        slot must be empty or currently held by one of ``cells``."""
        for c in cells:
            self.cell_at[self.slot_of[c]] = -1
        for c, s in zip(cells, slots):
            assert self.cell_at[s] < 0, "target slot held by a cell outside the group"
            self.assign(c, s)

    def slot_at(self, x: int, y: int) -> int:
        return y * self.cols + x

    # snapshots (used to keep the best solution seen)
    def snapshot(self) -> list[int]:
        return self.slot_of[:]

    def restore(self, snap: list[int]) -> None:
        self.cell_at = [-1] * (self.rows * self.cols)
        for c, s in enumerate(snap):
            self.assign(c, s)

    def copy(self) -> "Placement":
        p = Placement(self.rows, self.cols, self.n)
        p.restore(self.slot_of)
        return p

    def to_file(self, path) -> None:
        from pathlib import Path
        lines = [f"# rows={self.rows} cols={self.cols} cells={self.n}  (cell x y)"]
        lines += [f"{c} {self.x[c]} {self.y[c]}" for c in range(self.n)]
        Path(path).write_text("\n".join(lines) + "\n")

    def validate(self) -> None:
        seen = set()
        for c, s in enumerate(self.slot_of):
            assert 0 <= s < self.num_slots, f"cell {c} outside grid"
            assert s not in seen, f"slot {s} used twice"
            seen.add(s)
            assert self.cell_at[s] == c
            assert (self.x[c], self.y[c]) == (s % self.cols, s // self.cols)
