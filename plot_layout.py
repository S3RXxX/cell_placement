"""Heat-map pictures of a benchmark placement after each pipeline stage.

    python plot_layout.py data/ispd02/ibm01/ibm01.aux quadratic+fdp+ism+greedy results/ibm01_layout.png
Each slot is coloured by the wirelength of the nets touching its cell (sum of
HPWL / pins), pads are drawn in red around the core."""
from __future__ import annotations

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from cellplace import HPWLCost, build_pipeline
from cellplace.bookshelf import read


def heat(nl, pl):
    cost = HPWLCost(nl)
    cost.init(pl)
    img = np.full((pl.rows, pl.cols), np.nan)
    for c in range(nl.num_cells):
        img[pl.y[c], pl.x[c]] = sum(cost.net_len[ni] / nl.net_size(ni) for ni in nl.cell_nets[c])
    return img


def main(aux, spec, out):
    nl = read(aux)
    rows, cols = nl.grid
    snaps = []
    build_pipeline(spec, effort=0.5).run(
        nl, rows, cols, seed=0, observer=lambda name, pl, c: snaps.append((name, pl.copy(), c)))
    keep = [snaps[0]] + [s for s in snaps[1:] if not s[0].startswith("init")]
    seen, final = set(), []
    for name, pl, c in reversed(keep):          # last snapshot of every stage
        if name not in seen:
            seen.add(name); final.append((name, pl, c))
    final.reverse()
    imgs = [heat(nl, pl) for _, pl, _ in final]
    vmax = np.nanpercentile(imgs[0], 99)
    pads = np.array([p for f in nl.fixed for p in f]) if nl.has_fixed else None
    fig, axs = plt.subplots(1, len(final), figsize=(4.2 * len(final), 4.6))
    for a, (name, pl, c), img in zip(np.atleast_1d(axs), final, imgs):
        im = a.imshow(img, origin="lower", cmap="magma", vmin=0, vmax=vmax, interpolation="nearest")
        if pads is not None:
            a.scatter(pads[:, 0], pads[:, 1], s=3, c="red")
        a.set_title(f"{name}\nHPWL {c:,.0f}", fontsize=10)
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"{nl.name}: {nl.num_cells:,} cells, {nl.num_nets:,} nets — local wirelength per cell")
    fig.colorbar(im, ax=axs, shrink=.8, label="Σ HPWL/pins of the cell's nets")
    fig.savefig(out, dpi=120, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
