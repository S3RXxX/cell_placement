"""Serial vs tile-parallel: HPWL against wall time, one panel per circuit.

    python plot_tiles.py results/ladder.csv results/tiles.csv results/tiles_vs_serial.png"""
import csv
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(serial_csv, tiled_csv, out):
    ser = list(csv.DictReader(open(serial_csv)))
    til = list(csv.DictReader(open(tiled_csv)))
    circuits = list(dict.fromkeys(r["circuit"] for r in til))
    quad = {r["circuit"]: float(r["hpwl"]) for r in ser if r["pipeline"] == "quadratic"}
    fig, axs = plt.subplots(1, len(circuits), figsize=(5.2 * len(circuits), 4.6))
    for a, c in zip(axs, circuits):
        for rows, mk, col, lab in ((ser, "o", "#8a8a8a", "serial (1 core)"),
                                   (til, "^", "#2a6fdb", "tile-parallel (20 workers)")):
            pts = [r for r in rows if r["circuit"] == c and "+" in r["pipeline"]]
            a.scatter([float(r["seconds"]) for r in pts], [float(r["hpwl"]) / quad[c] for r in pts],
                      marker=mk, s=60, color=col, label=lab, zorder=3)
            for r in pts:
                a.annotate(r["pipeline"].replace("quadratic+", ""), (float(r["seconds"]), float(r["hpwl"]) / quad[c]),
                           fontsize=7, xytext=(4, 3), textcoords="offset points")
        a.set_title(f"{c} ({int(til[[r['circuit'] for r in til].index(c)]['cells']) // 1000}k cells)")
        a.set_xlabel("wall time incl. quadratic (s)"); a.set_ylabel("HPWL / HPWL(quadratic)")
        a.grid(alpha=.3); a.margins(x=0.15, y=0.1)
    axs[0].legend(fontsize=8)
    fig.suptitle("Detailed placement after quadratic: serial vs tile-parallel (lower-left is better)")
    fig.tight_layout(); fig.savefig(out, dpi=130)
    print("wrote", out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
