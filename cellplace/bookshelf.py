"""Reader for GSRC Bookshelf placement benchmarks (ISPD 2002 IBM, ICCAD04, ISPD 2005/06).

    netlist = cellplace.bookshelf.read("data/ispd02/ibm01/ibm01.aux")

Mapping to this project's model (one unit cell per grid slot):
  * every movable node becomes a cell; its real width/height is ignored;
  * terminal nodes (pads, fixed macros) become *fixed pins* at the centre of their
    ``.pl`` position, converted to grid units through the die outline of ``.scl``.
    Pads on the periphery therefore sit on or just outside the grid border;
  * the grid gets the die's aspect ratio and ``slack`` spare slots
    (``netlist.grid`` = (rows, cols));
  * pin offsets in ``.nets`` are ignored, net weights default to 1.
Files may be gzip-compressed (``.gz``), as in the ISPD 2005 distribution.
HPWL values are in slot units, so they are comparable between our algorithms but not
with published results in database units.
"""
from __future__ import annotations

import gzip
import math
from pathlib import Path

from .netlist import Netlist


def _lines(path: Path):
    if not path.exists() and Path(str(path) + ".gz").exists():
        path = Path(str(path) + ".gz")
    if path.suffix == ".gz":
        with gzip.open(path, "rt", errors="replace") as f:
            yield from f
    else:
        with open(path, errors="replace") as f:
            yield from f


def _body(path: Path):
    """Non-empty, non-comment lines after the 'UCLA xxx 1.0' header."""
    for ln in _lines(path):
        ln = ln.split("#", 1)[0].strip()
        if ln and not ln.startswith("UCLA"):
            yield ln


def read(aux: str | Path, slack: float = 0.1) -> Netlist:
    aux = Path(aux)
    if not aux.exists() and Path(str(aux) + ".gz").exists():
        aux = Path(str(aux) + ".gz")
    files = next(_body(aux)).split(":", 1)[1].split()
    by_ext = {Path(f.removesuffix(".gz")).suffix: aux.parent / f.removesuffix(".gz") for f in files}

    # ---- nodes: movable vs terminal, with sizes
    movable: dict[str, int] = {}
    terminal: dict[str, tuple[float, float]] = {}
    for ln in _body(by_ext[".nodes"]):
        if ":" in ln:
            continue                                  # NumNodes / NumTerminals
        t = ln.split()
        name, w, h = t[0], float(t[1]), float(t[2])
        if len(t) > 3 and t[3].startswith("terminal"):
            terminal[name] = (w, h)
        else:
            movable[name] = len(movable)

    # ---- die outline from the rows
    xs0, xs1, ys0, ys1 = [], [], [], []
    row: dict[str, float] = {}
    for ln in _body(by_ext[".scl"]):
        k, _, v = ln.partition(":")
        k = k.strip()
        if k == "Coordinate":
            row = {"y": float(v)}
        elif k == "Height":
            row["h"] = float(v)
        elif k == "Sitespacing":
            row["sp"] = float(v)
        elif k == "SubrowOrigin":            # "SubrowOrigin : 0  Numsites : 2295"
            parts = v.replace(":", " ").split()
            origin, nsites = float(parts[0]), float(parts[2])
            xs0.append(origin)
            xs1.append(origin + nsites * row.get("sp", 1.0))
            ys0.append(row["y"])
            ys1.append(row["y"] + row.get("h", 1.0))
    X0, X1, Y0, Y1 = min(xs0), max(xs1), min(ys0), max(ys1)

    # ---- grid with the die's aspect ratio
    n = len(movable)
    total = max(n, math.ceil(n * (1 + slack)))
    aspect = (X1 - X0) / (Y1 - Y0)
    rows = max(1, round(math.sqrt(total / aspect)))
    cols = math.ceil(total / rows)

    # ---- terminal positions -> grid units
    fixed_xy: dict[str, tuple[float, float]] = {}
    for ln in _body(by_ext[".pl"]):
        t = ln.split()
        if len(t) < 3 or t[0] not in terminal:
            continue
        w, h = terminal[t[0]]
        cx, cy = float(t[1]) + w / 2, float(t[2]) + h / 2
        fixed_xy[t[0]] = ((cx - X0) / (X1 - X0) * cols - 0.5,
                          (cy - Y0) / (Y1 - Y0) * rows - 0.5)

    # ---- nets
    nets, fixed = [], []
    cur: list[int] = []
    cur_f: list[tuple[float, float]] = []
    remaining = 0
    for ln in _body(by_ext[".nets"]):
        if ln.startswith("NetDegree"):
            remaining = int(ln.split(":", 1)[1].split()[0])
            cur, cur_f = [], []
            if remaining == 0:
                continue
            continue
        if ":" in ln and ln.split(":", 1)[0].strip() in ("NumNets", "NumPins"):
            continue
        if remaining <= 0:
            continue
        name = ln.split()[0]
        if name in movable:
            cur.append(movable[name])
        elif name in fixed_xy:
            cur_f.append(fixed_xy[name])
        remaining -= 1
        if remaining == 0:
            nets.append(tuple(cur))
            fixed.append(tuple(cur_f))
    nl = Netlist(n, nets, fixed_pins=fixed)
    nl.name = aux.name.split(".")[0]
    nl.grid = (rows, cols)
    nl.cell_names = list(movable)
    return nl
