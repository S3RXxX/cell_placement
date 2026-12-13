"""Story mode (classroom / camping) and the pipeline observer hook."""
import json
import re

import pytest

from cellplace import HPWLCost, Netlist, build_pipeline, grid_for
from cellplace.placement import Placement
from cellplace.stories import camping, classroom, main, run_story, write_html


@pytest.mark.parametrize("sc", [classroom(28), classroom(45, classes=3, seed=4), camping(60),
                                camping(17, seed=2)])
def test_scenarios_are_valid(sc):
    n = len(sc.people)
    assert len(sc.group_of) == n and sc.rows * sc.cols >= n
    nl = sc.netlist()
    covered = {c for net in nl.nets for c in net}
    assert covered == set(range(n)), "everybody has at least one friend/family link"
    assert len(set(sc.people)) == n, "names are unique"
    if sc.rooms:
        assert sc.rooms[0]["x0"] == 0 and sc.rooms[-1]["x1"] == sc.cols


def test_family_links_are_whole_families():
    sc = camping(40, seed=1)
    fam = [l for l in sc.links if l.kind == "family"]
    for l in fam:
        assert len({sc.group_of[m] for m in l.members}) == 1
    assert sum(len(l.members) for l in fam) == 40


def test_run_story_frames_are_consistent():
    sc = classroom(24, seed=3)
    st = run_story(sc, effort=0.5)
    nl, cost = sc.netlist(), HPWLCost(sc.netlist())
    assert st["frames"][0]["stage"] == "init:random"
    assert st["frames"][-1]["cost"] == pytest.approx(st["final_cost"])
    assert st["final_cost"] < st["frames"][0]["cost"]
    assert st["lower_bound"] <= st["final_cost"]
    for fr in st["frames"][:: max(1, len(st["frames"]) // 10)]:
        pl = Placement(sc.rows, sc.cols, nl.num_cells)
        for c, s in enumerate(fr["slots"]):
            pl.assign(c, s)
        pl.validate()
        assert cost.full(pl) == pytest.approx(fr["cost"], abs=1e-3)


def test_write_html_embeds_valid_json(tmp_path):
    sc = camping(20, seed=5)
    sc.people[0] = "</script><b>x"              # must not break out of the data block
    out = write_html(run_story(sc, effort=0.3), tmp_path / "c.html")
    html = out.read_text(encoding="utf-8")
    assert "__DATA__" not in html and "__TITLE__" not in html
    blob = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)
    data = json.loads(blob.group(1))
    assert data["people"][0] == "</script><b>x" and data["kind"] == "camping"


def test_story_cli(tmp_path, capsys):
    out = tmp_path / "k.html"
    main(["classroom", "--kids", "20", "--classes", "2", "--effort", "0.3", "--out", str(out)])
    assert out.exists() and "wrote" in capsys.readouterr().out


def test_pipeline_observer_sees_every_stage():
    nl = Netlist.random_local(60, seed=0)
    seen = []
    build_pipeline("quadratic+sa+eo+ism+greedy", effort=0.2).run(
        nl, *grid_for(60), seed=0, observer=lambda st, pl, c: seen.append(st))
    assert seen[0] == "init:quadratic"
    for stage in ("sa", "eo", "ism", "greedy"):
        assert stage in seen
    assert seen.count("sa") > 2            # SA reports once per temperature as well
