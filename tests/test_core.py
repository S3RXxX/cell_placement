import random

import pytest

from cellplace import HPWLCost, Netlist, build_pipeline, grid_for
from cellplace.initial import RandomInitializer, SpectralInitializer


@pytest.fixture(scope="module")
def nl():
    return Netlist.random_local(80, seed=1)


def test_hpwl_known_value():
    # 3 cells on a 1x3 row, net (0,2) weight 2 -> HPWL 2*2 = 4 ; net (1,2) -> 1
    from cellplace.placement import Placement
    nl = Netlist(3, [(0, 2), (1, 2)], [2.0, 1.0])
    pl = Placement(1, 3, 3)
    for c in range(3):
        pl.assign(c, c)
    assert HPWLCost(nl).full(pl) == 5.0


def test_incremental_matches_full(nl):
    rng = random.Random(0)
    rows, cols = grid_for(nl.num_cells)
    pl = RandomInitializer().build(nl, rows, cols, rng)
    cost = HPWLCost(nl)
    cost.init(pl)
    from cellplace.optimizers.base import try_move
    for _ in range(3000):
        c, s = rng.randrange(nl.num_cells), rng.randrange(pl.num_slots)
        old, d, pend = try_move(pl, cost, c, s)
        if rng.random() < 0.5:
            cost.commit(d, pend)
        else:
            pl.move(c, old)
    pl.validate()
    assert cost.total == pytest.approx(cost.full(pl))


def test_move_is_undoable(nl):
    rng = random.Random(0)
    pl = RandomInitializer().build(nl, *grid_for(nl.num_cells), rng)
    before = pl.snapshot()
    old = pl.slot_of[3]
    pl.move(3, 17)
    pl.move(3, old)
    assert pl.snapshot() == before


def test_spectral_is_legal_and_better_than_random(nl):
    rows, cols = grid_for(nl.num_cells)
    cost = HPWLCost(nl)
    sp = SpectralInitializer().build(nl, rows, cols, random.Random(0))
    sp.validate()
    rn = RandomInitializer().build(nl, rows, cols, random.Random(0))
    assert cost.full(sp) < cost.full(rn)


@pytest.mark.parametrize("spec", ["random+sa", "random+eo", "spectral+fdp+greedy",
                                  "spectral+hybrid+greedy"])
def test_pipelines_improve_and_stay_legal(nl, spec):
    rows, cols = grid_for(nl.num_cells)
    res = build_pipeline(spec, effort=0.2).run(nl, rows, cols, seed=0)  # validates + checks drift
    assert res.cost <= res.stages[0].final_cost + 1e-9
