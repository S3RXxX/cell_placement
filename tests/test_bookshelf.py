"""Bookshelf reader, fixed pins (pads) and the scalable quadratic solver."""
import gzip
import random

import pytest

from cellplace import HPWLCost, Netlist, build_pipeline, grid_for
from cellplace.bookshelf import read
from cellplace.initial import QuadraticInitializer, net_model
from cellplace.placement import Placement

NODES = """UCLA nodes 1.0
# comment
NumNodes : 6
NumTerminals : 2
   a0  1 1
   a1  1 1
   a2  1 1
   a3  1 1
   p0  1 1 terminal
   p1  1 1 terminal
"""
NETS = """UCLA nets 1.0
NumNets : 3
NumPins : 8
NetDegree : 3   n0
   p0 B
   a0 B : 0.5 0.5
   a1 B
NetDegree : 3
   a1 B
   a2 B
   a3 B
NetDegree : 2
   a3 O
   p1 I
"""
PL = """UCLA pl 1.0
a0 0 0 : N
p0 -1 -1 : N /FIXED
p1 4 4 : N /FIXED
"""
SCL = """UCLA scl 1.0
NumRows : 4
CoreRow Horizontal
 Coordinate : 0
 Height : 1
 Sitewidth : 1
 Sitespacing : 1
 SubrowOrigin : 0 Numsites : 4
End
CoreRow Horizontal
 Coordinate : 3
 Height : 1
 Sitespacing : 1
 SubrowOrigin : 0 Numsites : 4
End
"""


@pytest.fixture(params=["plain", "gz"])
def aux(tmp_path, request):
    files = {"t.nodes": NODES, "t.nets": NETS, "t.pl": PL, "t.scl": SCL, "t.wts": "UCLA wts 1.0\n"}
    for name, text in files.items():
        if request.param == "gz":
            with gzip.open(tmp_path / (name + ".gz"), "wt") as f:
                f.write(text)
        else:
            (tmp_path / name).write_text(text)
    (tmp_path / "t.aux").write_text("RowBasedPlacement : t.nodes t.nets t.wts t.pl t.scl\n")
    return tmp_path / "t.aux"


def test_reader(aux):
    nl = read(aux, slack=0.0)
    assert nl.num_cells == 4 and nl.num_nets == 3 and nl.name == "t"
    assert nl.grid == (2, 2)                           # 4 cells, square 4x4 die
    assert nl.nets[0] == (0, 1) and len(nl.fixed[0]) == 1
    assert nl.nets[2] == (3,) and len(nl.fixed[2]) == 1   # pad-only connection kept
    px, py = nl.fixed[0][0]
    assert px < 0 and py < 0                           # pad at the lower-left, off-grid
    assert nl.fixed[2][0][0] > 1 and nl.fixed[2][0][1] > 1
    assert Netlist.from_file(aux).num_cells == 4       # .aux dispatch


def test_fixed_pins_in_hpwl_and_text_format(tmp_path):
    nl = Netlist(2, [(0, 1), (1,)], fixed_pins=[(), ((5.0, 0.0),)])
    pl = Placement(1, 2, 2)
    pl.assign(0, 0); pl.assign(1, 1)
    assert HPWLCost(nl).full(pl) == pytest.approx(1 + 4)
    p = tmp_path / "n.txt"
    nl.to_file(p)
    back = Netlist.from_file(p)
    assert back.fixed == nl.fixed and back.nets == nl.nets


def test_net_without_enough_pins_dropped():
    nl = Netlist(3, [(0,), (1, 2)], fixed_pins=[(), ()])
    assert nl.num_nets == 1 and not nl.has_fixed


def test_star_model_matches_clique_quadratic_form():
    """Eliminating the star node reproduces the clique's pairwise weights."""
    import numpy as np
    from cellplace.initial import laplacian
    nl = Netlist(6, [tuple(range(6))])
    clique = laplacian(net_model(nl, star_threshold=99)[0]).toarray()
    star = laplacian(net_model(nl, star_threshold=2)[0]).toarray()
    assert star.shape == (7, 7)
    # Schur complement on the star node
    S = star[:6, :6] - np.outer(star[:6, 6], star[6, :6]) / star[6, 6]
    assert np.allclose(S, clique)


def test_pads_pull_cells(tmp_path):
    """With only pads (no spectral start), GORDIAN's first solve puts the cell tied to
    the right pad on the right."""
    nets = [(0, 1), (1, 2), (2, 3)]
    nl = Netlist(4, nets + [(0,), (3,)], fixed_pins=[(), (), (), ((-1.0, 0.0),), ((4.0, 0.0),)])
    pl = QuadraticInitializer(iters=3).build(nl, 1, 4, random.Random(0))
    assert pl.x == [0, 1, 2, 3]


@pytest.mark.parametrize("solver", ["direct", "cg"])
def test_quadratic_solvers_agree_roughly(solver):
    nl = Netlist.random_local(300, seed=2)
    r, c = grid_for(300)
    pl = QuadraticInitializer(solver=solver).build(nl, r, c, random.Random(0))
    pl.validate()
    ref = HPWLCost(nl).full(nl.reference_placement(r, c))
    assert HPWLCost(nl).full(pl) < 1.3 * ref


def test_pipeline_on_bookshelf(aux):
    nl = read(aux)
    rows, cols = nl.grid
    res = build_pipeline("quadratic+ism+greedy+rr+eo", effort=0.2).run(nl, rows, cols, seed=1)
    res.placement.validate()
