"""Ruin & recreate (LNS) and randomised best-of-K min-cut."""
import random

import pytest

from cellplace import HPWLCost, Netlist, grid_for
from cellplace.initial import QuadraticInitializer, RandomInitializer
from cellplace.mincut import MinCutInitializer, cut_weight
from cellplace.optimizers import RuinRecreate


@pytest.fixture(scope="module")
def nl():
    return Netlist.random_local(150, seed=11)


def test_place_cells_permutes_a_region():
    from cellplace.placement import Placement
    pl = Placement(2, 3, 4)
    for c in range(4):
        pl.assign(c, c)
    pl.place_cells([0, 1, 3], [5, 0, 1])       # slot 5 empty, 0 and 1 freed by the group
    pl.validate()
    assert (pl.slot_of[0], pl.slot_of[1], pl.slot_of[3]) == (5, 0, 1)
    with pytest.raises(AssertionError):
        pl.place_cells([0], [2])               # slot 2 belongs to cell 2


@pytest.mark.parametrize("mode", ["quad", "greedy", "shuffle", "mix"])
def test_rr_modes_improve_and_keep_cache(nl, mode):
    rows, cols = grid_for(nl.num_cells)
    pl = RandomInitializer().build(nl, rows, cols, random.Random(0))
    cost = HPWLCost(nl)
    start = cost.init(pl)
    r = RuinRecreate(rounds=15, recreate=mode).run(pl, cost, random.Random(1))
    pl.validate()
    assert r.final_cost < start
    assert cost.total == pytest.approx(cost.full(pl))


def test_rr_never_worse_than_its_start(nl):
    rows, cols = grid_for(nl.num_cells)
    pl = QuadraticInitializer().build(nl, rows, cols, random.Random(0))
    cost = HPWLCost(nl)
    start = cost.init(pl)
    r = RuinRecreate(rounds=10, temp0=5.0).run(pl, cost, random.Random(2))  # very hot
    assert r.final_cost <= start + 1e-9           # best-seen is returned
    assert cost.total == pytest.approx(cost.full(pl))


def test_rr_on_tiny_grid():
    nl = Netlist(3, [(0, 1), (1, 2)])
    pl = RandomInitializer().build(nl, 1, 4, random.Random(0))
    cost = HPWLCost(nl)
    cost.init(pl)
    RuinRecreate(rounds=50).run(pl, cost, random.Random(0))
    pl.validate()
    assert cost.total == pytest.approx(2.0)       # optimum: the three in a row


def test_cut_weight_counts_fixed_terminals():
    nl = Netlist(3, [(0, 1), (1, 2)], [1.0, 2.0])
    side = {0: 0, 1: 0, 2: 1}
    assert cut_weight([0, 1, 2], side, nl, {}) == 2.0
    assert cut_weight([0, 1, 2], side, nl, {0: (0, 1)}) == 3.0   # net 0 has a pin on side 1


@pytest.mark.parametrize("seed", ["bfs", "quadratic", "random"])
def test_mincut_trials_legal_and_better(nl, seed):
    rows, cols = grid_for(nl.num_cells)
    cost = HPWLCost(nl)
    one = [cost.full(MinCutInitializer(seed=seed).build(nl, rows, cols, random.Random(s)))
           for s in range(3)]
    many = []
    for s in range(3):
        pl = MinCutInitializer(seed=seed, trials=8).build(nl, rows, cols, random.Random(s))
        pl.validate()
        many.append(cost.full(pl))
    assert sum(many) < sum(one)


def test_annealed_fm_balance_and_better_cuts_from_random():
    from cellplace.mincut import fm_bipartition
    nl = Netlist.random_local(300, seed=4)
    cells = list(range(300))
    classic, annealed = [], []
    for s in range(3):
        rng = random.Random(s)
        order = cells[:]
        rng.shuffle(order)
        start = {c: int(i >= 150) for i, c in enumerate(order)}
        a = fm_bipartition(cells, dict(start), nl, {}, 140, 160, random.Random(s))
        b = fm_bipartition(cells, dict(start), nl, {}, 140, 160, random.Random(s), 20,
                           temp0=2.0, cooling=0.8, anneal_passes=25)
        assert 140 <= sum(1 for c in cells if b[c] == 0) <= 160
        classic.append(cut_weight(cells, a, nl, {}))
        annealed.append(cut_weight(cells, b, nl, {}))
    assert sum(annealed) < sum(classic)


def test_annealed_mincut_placer_is_legal(nl):
    rows, cols = grid_for(nl.num_cells)
    pl = MinCutInitializer(seed="bfs", anneal=1.0).build(nl, rows, cols, random.Random(0))
    pl.validate()


def test_best_tracker_restores_exact_best_across_rebases():
    from cellplace.optimizers.base import BestTracker
    nl = Netlist.random_local(40, seed=3)
    rows, cols = grid_for(40)
    pl = RandomInitializer().build(nl, rows, cols, random.Random(0))
    cost = HPWLCost(nl)
    cost.init(pl)
    tr = BestTracker(pl, cost.total)
    rng = random.Random(5)
    best_val, best_snap = cost.total, pl.snapshot()
    for _ in range(3000):                       # >> 2n + 1000: forces several rebases
        c, s = rng.randrange(40), rng.randrange(pl.num_slots)
        other = pl.cell_at[s]
        pl.move(c, s)
        cost.init(pl)
        tr.moved((c,) if other < 0 else (c, other), cost.total)
        if cost.total < best_val - 1e-9:
            best_val, best_snap = cost.total, pl.snapshot()
    tr.restore_best(cost)
    pl.validate()
    assert cost.total == pytest.approx(best_val)
    assert pl.snapshot() == best_snap
