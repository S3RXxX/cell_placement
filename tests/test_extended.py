"""Tests for the global placers, ISM, EO variants, lower bound and IO."""
import random

import pytest

from cellplace import HPWLCost, Netlist, build_pipeline, grid_for
from cellplace.cli import main as cli_main
from cellplace.initial import (QuadraticInitializer, RandomInitializer, SpectralInitializer,
                               spread_recursive, spread_to_grid)
from cellplace.mincut import MinCutInitializer, fm_bipartition
from cellplace.optimizers import ExtremalOptimization, IndependentSetMatching
from cellplace.placement import Placement
from cellplace.registry import available


@pytest.fixture(scope="module")
def nl():
    return Netlist.random_local(150, seed=7)


def test_lower_bound_values():
    # p=2 -> 1, p=3 -> 2 (1x3 or 2x2), p=4 -> 2 (2x2), p=5 -> 3 (2x3)
    nets = [(0, 1), (0, 1, 2), (0, 1, 2, 3), (0, 1, 2, 3, 4)]
    nl = Netlist(5, nets, [1, 1, 1, 2])
    assert HPWLCost(nl).lower_bound(10, 10) == 1 + 2 + 2 + 2 * 3
    # on a single row every p-pin net needs p-1
    assert HPWLCost(nl).lower_bound(1, 10) == 1 + 2 + 3 + 2 * 4


def test_lower_bound_below_any_placement(nl):
    rows, cols = grid_for(nl.num_cells)
    cost = HPWLCost(nl)
    lb = cost.lower_bound(rows, cols)
    for seed in range(5):
        assert lb <= cost.full(RandomInitializer().build(nl, rows, cols, random.Random(seed)))
    assert lb <= build_pipeline("quadratic+ism+greedy").run(nl, rows, cols, 0).cost


@pytest.mark.parametrize("spread", [spread_to_grid, spread_recursive])
@pytest.mark.parametrize("shape", [(10, 10, 100), (7, 13, 80), (1, 9, 9), (12, 5, 41)])
def test_spreaders_are_legal(spread, shape):
    rows, cols, n = shape
    rng = random.Random(0)
    u = [rng.random() for _ in range(n)]
    v = [rng.random() for _ in range(n)]
    spread(u, v, rows, cols).validate()


def test_spread_recursive_respects_first_cut():
    # 8x8 grid, 64 cells: the 32 with smallest u must fill the left half (x < 4),
    # and inside it the 16 with smallest v the top-left quadrant
    rng = random.Random(1)
    u = [rng.random() for _ in range(64)]
    v = [rng.random() for _ in range(64)]
    pl = spread_recursive(u, v, 8, 8)
    left = sorted(range(64), key=u.__getitem__)[:32]
    assert all(pl.x[c] < 4 for c in left)
    top_left = sorted(left, key=v.__getitem__)[:16]
    assert all(pl.y[c] < 4 for c in top_left)


@pytest.mark.parametrize("init", [SpectralInitializer(), QuadraticInitializer(),
                                  MinCutInitializer(seed="random"), MinCutInitializer(seed="bfs"),
                                  MinCutInitializer(seed="quadratic")])
def test_global_placers_legal_and_beat_random(nl, init):
    rows, cols = grid_for(nl.num_cells)
    cost = HPWLCost(nl)
    pl = init.build(nl, rows, cols, random.Random(0))
    pl.validate()
    rnd = cost.full(RandomInitializer().build(nl, rows, cols, random.Random(0)))
    assert cost.full(pl) < rnd


def test_quadratic_close_to_planted(nl):
    rows, cols = grid_for(nl.num_cells)
    cost = HPWLCost(nl)
    q = cost.full(QuadraticInitializer().build(nl, rows, cols, random.Random(0)))
    assert q < 1.5 * cost.full(nl.reference_placement(rows, cols))


def test_spectral_handles_disconnected_netlist():
    a = Netlist.random_local(60, seed=3)
    nl = Netlist(120, a.nets + [tuple(c + 60 for c in net) for net in a.nets])
    rows, cols = grid_for(120)
    for init in (SpectralInitializer(), QuadraticInitializer()):
        pl = init.build(nl, rows, cols, random.Random(0))
        pl.validate()
        # the two halves must not be squashed: far fewer than 120 distinct positions
        # would show up as a huge HPWL; compare against random
        assert HPWLCost(nl).full(pl) < 0.5 * HPWLCost(nl).full(
            RandomInitializer().build(nl, rows, cols, random.Random(0)))


def test_spectral_sparse_path_matches_dense():
    nl = Netlist.random_local(200, seed=5)
    rows, cols = grid_for(200)
    cost = HPWLCost(nl)
    d = cost.full(SpectralInitializer(dense_limit=10**6).build(nl, rows, cols, random.Random(0)))
    s = cost.full(SpectralInitializer(dense_limit=0).build(nl, rows, cols, random.Random(0)))
    assert s == pytest.approx(d, rel=0.15)  # eigenvector sign/rotation may differ


def test_fm_reduces_cut_and_respects_balance():
    nl = Netlist.random_local(200, seed=2)
    rng = random.Random(0)
    cells = list(range(200))
    order = cells[:]
    rng.shuffle(order)
    side = {c: int(i >= 100) for i, c in enumerate(order)}

    def cut(s):
        return sum(1 for net in nl.nets if len({s[c] for c in net}) > 1)

    before = cut(side)
    out = fm_bipartition(cells, dict(side), nl, {}, 95, 105, rng)
    assert 95 <= sum(1 for c in cells if out[c] == 0) <= 105
    assert cut(out) < 0.5 * before


def test_ism_never_worsens_and_keeps_cache(nl):
    rows, cols = grid_for(nl.num_cells)
    pl = RandomInitializer().build(nl, rows, cols, random.Random(1))
    cost = HPWLCost(nl)
    start = cost.init(pl)
    r = IndependentSetMatching().run(pl, cost, random.Random(0))
    pl.validate()
    assert r.final_cost < start
    assert cost.total == pytest.approx(cost.full(pl))


@pytest.mark.parametrize("dest", ["best", "sample"])
def test_eo_variants_return_best_seen(nl, dest):
    rows, cols = grid_for(nl.num_cells)
    pl = RandomInitializer().build(nl, rows, cols, random.Random(1))
    cost = HPWLCost(nl)
    start = cost.init(pl)
    r = ExtremalOptimization(iters_factor=20, dest=dest).run(pl, cost, random.Random(0))
    pl.validate()
    assert r.final_cost <= start
    assert cost.total == pytest.approx(cost.full(pl))


def test_every_registered_stage_runs(nl):
    inits, stages = available()
    rows, cols = grid_for(nl.num_cells)
    for spec in [*inits, "random+" + "+".join(stages)]:
        res = build_pipeline(spec, effort=0.1).run(nl, rows, cols, seed=0)
        assert res.cost <= res.stages[0].final_cost + 1e-9


def test_unknown_stage_raises():
    with pytest.raises(ValueError):
        build_pipeline("random+nope")


def test_netlist_file_roundtrip(tmp_path):
    nl = Netlist(4, [(0, 1, 2), (2, 3)], [1.0, 2.5])
    f = tmp_path / "x.net"
    nl.to_file(f)
    nl2 = Netlist.from_file(f)
    assert nl2.nets == nl.nets and nl2.weights == nl.weights


def test_reference_placement_only_when_it_fits():
    nl = Netlist.random_local(50, seed=0)  # planted on an 8x8 grid
    assert nl.reference_placement(*grid_for(50)) is not None
    assert nl.reference_placement(5, 10) is None


def test_cli_end_to_end(tmp_path, capsys):
    out = tmp_path / "pl.txt"
    net = tmp_path / "g.net"
    cli_main(["--generate", "60", "--pipeline", "quadratic+ism+greedy", "--output", str(out),
              "--save-netlist", str(net)])
    txt = capsys.readouterr().out
    assert "FINAL HPWL" in txt and "lower bound" in txt
    lines = [ln for ln in out.read_text().splitlines() if not ln.startswith("#")]
    assert len(lines) == 60
    # placement file is legal and consistent with the saved netlist
    nl = Netlist.from_file(net)
    rows, cols = grid_for(60)
    pl = Placement(rows, cols, 60)
    for ln in lines:
        c, x, y = map(int, ln.split())
        pl.assign(c, y * cols + x)
    pl.validate()
    with pytest.raises(SystemExit):
        cli_main(["--rows", "5"])
