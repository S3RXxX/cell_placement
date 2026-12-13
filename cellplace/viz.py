"""Optional plotting (needs matplotlib)."""
from __future__ import annotations

from .netlist import Netlist
from .placement import Placement


def plot_placement(pl: Placement, nl: Netlist, path: str, max_nets: int = 3000) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(7, 7))
    for pins in nl.nets[:max_nets]:
        xs, ys = [pl.x[c] for c in pins], [pl.y[c] for c in pins]
        ax.add_patch(Rectangle((min(xs), min(ys)), max(xs) - min(xs), max(ys) - min(ys),
                               fill=False, lw=0.3, alpha=0.35, color="tab:blue"))
    ax.scatter(pl.x, pl.y, s=max(4, 3000 / max(pl.rows, pl.cols) ** 1.5), c="k", zorder=3)
    ax.set_xlim(-1, pl.cols); ax.set_ylim(-1, pl.rows); ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title("Placement (net bounding boxes in blue)")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_history(stages, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    offset = 0
    for r in stages:
        if not r.history:
            continue
        ax.plot([offset + m for m, _ in r.history], [c for _, c in r.history], label=r.name)
        offset += r.history[-1][0]
    ax.set_xlabel("moves evaluated"); ax.set_ylabel("HPWL"); ax.legend()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
