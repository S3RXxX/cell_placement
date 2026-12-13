"""Plots for bench.py CSV output:  python plot_bench.py results/ladder.csv results/"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#2a6fdb", "#e07b39", "#3a9d5d", "#c23b5b", "#7b5cc4", "#8a8a8a", "#d4a017"]


def main(csv_path: str, out_dir: str) -> None:
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(csv_path)))
    circuits = list(dict.fromkeys(r["circuit"] for r in rows))
    pipes = list(dict.fromkeys(r["pipeline"] for r in rows))
    cells = {r["circuit"]: int(r["cells"]) for r in rows}
    hp = {(r["circuit"], r["pipeline"]): float(r["hpwl"]) for r in rows}
    sec = {(r["circuit"], r["pipeline"]): float(r["seconds"]) for r in rows}
    col = {p: COLORS[i % len(COLORS)] for i, p in enumerate(pipes)}

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    # --- runtime scaling
    a = ax[0]
    for p in pipes:
        cs = [c for c in circuits if (c, p) in sec]
        a.loglog([cells[c] for c in cs], [sec[c, p] for c in cs], "o-", color=col[p], label=p)
    n = np.array(sorted(cells.values()), float)
    base = min(sec.values())
    a.loglog(n, base * n / n[0], "k:", lw=1, label="∝ n")
    a.loglog(n, base * (n / n[0]) ** 1.5, "k--", lw=1, label="∝ n^1.5")
    a.set_xlabel("movable cells"); a.set_ylabel("wall time (s)")
    a.set_title("Runtime scaling (single core, stages capped at 60 s)")
    a.grid(True, which="both", alpha=.3); a.legend(fontsize=8)
    # --- quality relative to the quadratic initializer
    a = ax[1]
    w = 0.8 / len(pipes)
    for i, p in enumerate(pipes):
        vals = [hp.get((c, p), np.nan) / hp[c, "quadratic"] for c in circuits]
        a.bar(np.arange(len(circuits)) + i * w - 0.4 + w / 2, vals, w, color=col[p], label=p)
    a.axhline(1, color="k", lw=.8)
    a.set_xticks(range(len(circuits)), [f"{c}\n{cells[c] // 1000}k" for c in circuits])
    a.set_ylabel("HPWL / HPWL(quadratic)  (lower is better)")
    a.set_ylim(0.6, max(1.2, min(4.0, np.nanmax([hp[k] / hp[k[0], "quadratic"] for k in hp])) + .1))
    a.set_title("Quality on ISPD02 IBM / ISPD05 adaptec1")
    a.grid(True, axis="y", alpha=.3); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "bench_scaling.png", dpi=130)
    print("wrote", out / "bench_scaling.png")


if __name__ == "__main__":
    main(*sys.argv[1:3])
