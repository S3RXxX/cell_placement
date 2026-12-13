"""Benchmark several pipelines on the same instance.

    python compare.py [N] [SEEDS] [--effort E] [pipeline ...]

The 'gap' column is mean HPWL / planted reference layout (<1.0 = better than the layout
the generator hid in the netlist); 'xLB' is mean HPWL / trivial lower bound.
"""
import argparse
import statistics as st

from cellplace import HPWLCost, Netlist, build_pipeline, grid_for

DEFAULT = ["random", "spectral", "quadratic", "mincut", "mincut-q",
           "random+sa", "random+eo", "random+eo-classic",
           "spectral+fdp+greedy", "spectral+hybrid+greedy",
           "quadratic+greedy", "quadratic+ism+greedy", "quadratic+eo+ism",
           "quadratic+hybrid+ism+greedy", "mincut-q+hybrid+ism+greedy"]

ap = argparse.ArgumentParser()
ap.add_argument("n", nargs="?", type=int, default=300)
ap.add_argument("seeds", nargs="?", type=int, default=3)
ap.add_argument("specs", nargs="*")
ap.add_argument("--effort", type=float, default=1.0)
ap.add_argument("--netlist-seed", type=int, default=123)
a = ap.parse_args()

nl = Netlist.random_local(a.n, seed=a.netlist_seed)
rows, cols = grid_for(a.n)
cost = HPWLCost(nl)
lb = cost.lower_bound(rows, cols)
ref_pl = nl.reference_placement(rows, cols)
ref = cost.full(ref_pl) if ref_pl else float("nan")
print(f"{a.n} cells, {nl.num_nets} nets, grid {rows}x{cols}, {a.seeds} seeds, effort {a.effort}")
print(f"lower bound {lb:.0f}, planted reference {ref:.0f}")
print(f"{'pipeline':<32}{'mean HPWL':>10}{'std':>8}{'best':>8}{'gap':>7}{'xLB':>6}{'time(s)':>9}")
for spec in a.specs or DEFAULT:
    runs = [build_pipeline(spec, a.effort).run(nl, rows, cols, seed=s) for s in range(a.seeds)]
    c = [r.cost for r in runs]
    m = st.mean(c)
    print(f"{spec:<32}{m:>10.1f}{st.pstdev(c):>8.1f}{min(c):>8.0f}{m / ref:>7.3f}{m / lb:>6.2f}"
          f"{st.mean(r.seconds for r in runs):>9.2f}", flush=True)
