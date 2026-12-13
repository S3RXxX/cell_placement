from __future__ import annotations

import argparse
import logging

from .cost import HPWLCost
from .netlist import Netlist
from .placement import grid_for
from .registry import build_pipeline


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="cellplace", description="Cell placement (HPWL minimisation)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--netlist", help="netlist file (see Netlist.from_file) or Bookshelf .aux")
    src.add_argument("--generate", type=int, default=400, metavar="N",
                     help="generate a synthetic netlist with N cells (default 400)")
    ap.add_argument("--rows", type=int); ap.add_argument("--cols", type=int)
    ap.add_argument("--slack", type=float, default=0.1, help="spare slots fraction if grid is auto")
    ap.add_argument("--pipeline", default="quadratic+hybrid+ism+greedy",
                    help="init+stage+stage..., e.g. random+sa | quadratic+eo+ism | mincut+hybrid")
    ap.add_argument("--list", action="store_true", help="list initializers and stages")
    ap.add_argument("--effort", type=float, default=1.0, help="scales moves per stage")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--plot", help="save placement picture to this file")
    ap.add_argument("--output", help="write the placement ('cell x y' per line) to this file")
    ap.add_argument("--save-netlist", help="write the (generated) netlist to this file")
    ap.add_argument("--history", help="save cost-vs-moves plot to this file")
    ap.add_argument("-v", "--verbose", action="count", default=0)
    a = ap.parse_args(argv)
    if a.list:
        from .registry import available
        inits, stages = available()
        print("initializers:", ", ".join(inits)); print("stages:      ", ", ".join(stages))
        return
    if (a.rows is None) != (a.cols is None):
        ap.error("--rows and --cols must be given together")
    logging.basicConfig(level=[logging.WARNING, logging.INFO, logging.DEBUG][min(a.verbose, 2)],
                        format="%(message)s")

    nl = Netlist.from_file(a.netlist) if a.netlist else Netlist.random_local(a.generate, seed=a.seed)
    if a.save_netlist:
        nl.to_file(a.save_netlist)
    rows, cols = (a.rows, a.cols) if a.rows else (nl.grid or grid_for(nl.num_cells, a.slack))
    if rows * cols < nl.num_cells:
        ap.error(f"grid {rows}x{cols} has fewer slots than the {nl.num_cells} cells")
    print(f"{nl.num_cells} cells, {nl.num_nets} nets, grid {rows}x{cols}, pipeline '{a.pipeline}'")
    res = build_pipeline(a.pipeline, a.effort).run(nl, rows, cols, a.seed)
    for r in res.stages:
        print(r)
    cost = HPWLCost(nl)
    lb = cost.lower_bound(rows, cols)
    print(f"FINAL HPWL = {res.cost:.1f}   total time = {res.seconds:.2f}s")
    print(f"  lower bound {lb:.1f} (final is {res.cost / lb:.2f}x)" if lb else "", end="")
    ref = nl.reference_placement(rows, cols)
    print(f"   planted reference {cost.full(ref):.1f}" if ref else "")
    if a.output:
        res.placement.to_file(a.output)
    if a.plot:
        from .viz import plot_placement
        plot_placement(res.placement, nl, a.plot)
    if a.history:
        from .viz import plot_history
        plot_history(res.stages, a.history)
