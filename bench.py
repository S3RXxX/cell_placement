"""Run placement pipelines on real Bookshelf benchmarks (ISPD02 IBM, ISPD05 ...).

    python bench.py data/ispd02/ibm01/ibm01.aux --specs quadratic+ism+greedy quadratic+rr+ism
    python bench.py "data/ispd02/ibm0[1-4]/*.aux" --budget 60 --csv results.csv

Benchmarks are not in the repo: see README ("Real benchmarks") for download links.
Each improvement stage gets at most ``--budget`` seconds (it stops at its next log point).
HPWL is in grid-slot units (unit cells, pads mapped onto the grid border).
"""
from __future__ import annotations

import argparse
import csv
import glob
import time

from cellplace import HPWLCost, build_pipeline
from cellplace.bookshelf import read

DEFAULT_SPECS = ["mincut", "quadratic", "quadratic+greedy", "quadratic+ism+greedy",
                 "quadratic+rr+ism+greedy"]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("aux", nargs="+", help=".aux files (globs allowed)")
    ap.add_argument("--specs", nargs="+", default=DEFAULT_SPECS)
    ap.add_argument("--effort", type=float, default=0.5)
    ap.add_argument("--budget", type=float, default=120.0, help="max seconds per stage")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--slack", type=float, default=0.1, help="spare slots fraction")
    ap.add_argument("--csv", help="append results to this CSV file")
    a = ap.parse_args(argv)
    files = sorted({f for pat in a.aux for f in (glob.glob(pat) or [pat])})
    rows_out = []
    for f in files:
        t = time.perf_counter()
        nl = read(f, slack=a.slack)
        rows, cols = nl.grid
        cost = HPWLCost(nl)
        print(f"\n{nl.name}: {nl.num_cells} cells, {nl.num_nets} nets, grid {rows}x{cols}, "
              f"read {time.perf_counter() - t:.1f}s, lower bound {cost.lower_bound(rows, cols):.0f}")
        print(f"  {'pipeline':<30}{'HPWL':>12}{'time':>9}   per stage")
        for spec in a.specs:
            pipe = build_pipeline(spec, effort=a.effort)
            for st in pipe.stages:
                if hasattr(st, "max_seconds"):
                    st.max_seconds = a.budget
            res = pipe.run(nl, rows, cols, seed=a.seed)
            stages = "  ".join(f"{r.name}:{r.final_cost:.0f}/{r.seconds:.1f}s" for r in res.stages)
            print(f"  {spec:<30}{res.cost:12.0f}{res.seconds:8.1f}s   {stages}", flush=True)
            rows_out.append(dict(circuit=nl.name, cells=nl.num_cells, nets=nl.num_nets,
                                 pipeline=spec, hpwl=round(res.cost, 1),
                                 seconds=round(res.seconds, 2), effort=a.effort, seed=a.seed))
    if a.csv and rows_out:
        import os
        new = not os.path.exists(a.csv)
        with open(a.csv, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
            if new:
                w.writeheader()
            w.writerows(rows_out)


if __name__ == "__main__":
    main()
