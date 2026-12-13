"""Tile-parallel detailed placement."""
import random

import pytest

from cellplace import HPWLCost, Netlist, grid_for
from cellplace.initial import QuadraticInitializer
from cellplace.netlist import Netlist as NL
from cellplace.optimizers.tiles import TileParallel, build_tile


@pytest.fixture(scope="module")
def setup():
    nl = Netlist.random_local(900, seed=4)
    r, c = grid_for(900)
    pl = QuadraticInitializer(iters=10).build(nl, r, c, random.Random(0))
    return nl, pl


def test_sub_problem_cost_is_exact(setup):
    nl, pl = setup
    cost = HPWLCost(nl)
    cost.init(pl)
    payload, cells = build_tile(nl, pl, 3, 17, 5, 20)
    n, nets, fixed, weights, rows, cols, slots = payload
    sub = NL(n, nets, weights, fixed)
    from cellplace.placement import Placement
    spl = Placement(rows, cols, n)
    for i, s in enumerate(slots):
        spl.assign(i, s)
    touched = {ni for c in cells for ni in nl.cell_nets[c]}
    assert HPWLCost(sub).full(spl) == pytest.approx(sum(cost.net_len[ni] for ni in touched))


def test_tiling_covers_grid_without_overlap():
    t = TileParallel(workers=8, min_tile=3)
    for shift in (False, True):
        tiles = t._tiling(31, 29, shift)
        seen = set()
        for x0, x1, y0, y1 in tiles:
            for y in range(y0, y1):
                for x in range(x0, x1):
                    assert (x, y) not in seen
                    seen.add((x, y))
        assert len(seen) == 31 * 29


@pytest.mark.parametrize("workers", [1, 2])
def test_tile_parallel_improves_and_stays_legal(setup, workers):
    nl, base = setup
    pl = base.copy()
    cost = HPWLCost(nl)
    res = TileParallel("ism+greedy", rounds=2, workers=workers, min_tile=8).run(
        pl, cost, random.Random(0))
    pl.validate()
    assert res.final_cost == pytest.approx(HPWLCost(nl).full(pl))
    assert res.final_cost < res.initial_cost
