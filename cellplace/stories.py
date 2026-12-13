"""Story mode: the same placement engine, told with people instead of logic cells.

* ``classroom`` - kids are the cells, desks are the slots, friend groups are the nets.
  With ``classes > 1`` the grid is split into several classrooms side by side.
* ``camping``   - campers are the cells, pitches are the slots, families and friendships
  between families are the nets.

``run_story`` runs a normal pipeline (default ``random+sa+greedy``: start from a chaotic
seating, anneal, polish) and records snapshots through the pipeline observer. The result
is written as one self-contained HTML page (no internet needed) that animates the
search and lets the viewer try to beat the computer by swapping people.

    python story.py classroom --kids 28
    python story.py classroom --kids 48 --classes 2 --out two_classes.html
    python story.py camping --people 60
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

from .cost import HPWLCost
from .netlist import Netlist
from .registry import build_pipeline

PALETTE = ["#e8553e", "#2f7ed8", "#f2b134", "#3aa676", "#9b59b6", "#ef7fb0",
           "#1abc9c", "#8d6e63", "#5c6bc0", "#c0ca33", "#ff8a3d", "#00897b",
           "#ad1457", "#546e7a", "#7cb342", "#6d4c41"]

FIRST_NAMES = [
    "Aisha", "Biel", "Carla", "Dani", "Emma", "Farid", "Gala", "Hugo", "Inés", "Jan",
    "Kira", "Leo", "Maya", "Nil", "Olivia", "Pau", "Queralt", "Rayan", "Sara", "Tomás",
    "Uma", "Víctor", "Wen", "Xènia", "Yusuf", "Zoe", "Abril", "Bruno", "Clara", "Diego",
    "Elsa", "Fèlix", "Greta", "Héctor", "Ivet", "Joel", "Lucía", "Marc", "Nora", "Óscar",
    "Paula", "Roc", "Sofía", "Teo", "Valèria", "Arnau", "Berta", "Cesc", "Duna", "Eric",
    "Frida", "Gerard", "Hana", "Iker", "Júlia", "Kai", "Laia", "Mateo", "Noa", "Pol",
    "Rita", "Salma", "Tariq", "Vera", "Yara", "Àlex", "Blanca", "Chen", "Dalia", "Enzo",
    "Fátima", "Guillem", "Irene", "Jordi", "Lina", "Martí", "Nadia", "Omar", "Priya", "Ramon",
]
HOBBIES = ["Football", "Drawing", "Chess", "Music", "Dance", "Video games", "Reading",
           "Science", "Basketball", "Theatre", "Skating", "Animals"]
FAMILIES = ["Garcia", "Smith", "Kim", "Okafor", "Rossi", "Novak", "Silva", "Müller",
            "Haddad", "Tanaka", "Dubois", "Jensen", "Patel", "Ivanova", "Moreno", "O'Brien",
            "Nguyen", "Costa", "Larsen", "Mendes", "Yilmaz", "Kowalski", "Ahmed", "Fischer"]


@dataclass
class Link:
    members: list[int]
    weight: float
    kind: str


@dataclass
class Scenario:
    kind: str                      # "classroom" | "camping"
    title: str
    people: list[str]
    group_of: list[int]
    groups: list[str]
    links: list[Link]
    rows: int
    cols: int
    rooms: list[dict] = field(default_factory=list)   # [{"name", "x0", "x1"}] column ranges

    def netlist(self) -> Netlist:
        return Netlist(len(self.people), [tuple(l.members) for l in self.links],
                       [l.weight for l in self.links])


def _names(n: int, rng: random.Random) -> list[str]:
    pool = FIRST_NAMES[:]
    rng.shuffle(pool)
    out = []
    for i in range(n):
        base = pool[i % len(pool)]
        out.append(base if i < len(pool) else f"{base} {chr(66 + i // len(pool) - 1)}.")
    return out


def _split_groups(members: list[int], rng: random.Random, lo: int = 2, hi: int = 4):
    members = members[:]
    rng.shuffle(members)
    out = []
    while members:
        k = min(len(members), rng.randint(lo, hi))
        if len(members) - k == 1:  # never leave someone alone
            k += 1
        out.append(members[:k])
        members = members[k:]
    return out


def classroom(kids: int = 28, classes: int = 1, seed: Optional[int] = 0) -> Scenario:
    """Kids belong to hobby circles; inside a circle they form friend groups of 2-4 and
    have best friends; a few friendships cross circles; the whole circle is a weak link."""
    rng = random.Random(seed)
    per_class = math.ceil(kids / classes)
    desks = math.ceil(per_class * 1.12)            # a few free desks per classroom
    rcols = max(2, math.ceil(math.sqrt(desks * 1.25)))
    rrows = math.ceil(desks / rcols)
    rows, cols = rrows, rcols * classes
    n_circles = max(2, min(len(HOBBIES), round(kids / 5)))
    hobbies = rng.sample(HOBBIES, n_circles)
    group_of = [i % n_circles for i in range(kids)]
    rng.shuffle(group_of)
    links: list[Link] = []
    for g in range(n_circles):
        members = [k for k in range(kids) if group_of[k] == g]
        if len(members) >= 2:
            links.append(Link(members, 0.3, f"{hobbies[g]} club"))
        for grp in _split_groups(members, rng):
            if len(grp) >= 2:
                links.append(Link(grp, 1.0, "friend group"))
        for _ in range(len(members) // 3):
            if len(members) >= 2:
                links.append(Link(rng.sample(members, 2), 2.0, "best friends"))
    for _ in range(max(1, kids // 6)):           # friendships across hobby circles
        a, b = rng.sample(range(kids), 2)
        if group_of[a] != group_of[b]:
            links.append(Link([a, b], 1.0, "friends from another club"))
    names = ["Class " + chr(65 + i) for i in range(classes)]
    rooms = [{"name": names[i], "x0": i * rcols, "x1": (i + 1) * rcols} for i in range(classes)]
    title = (f"Seating {kids} kids so friends sit together" if classes == 1 else
             f"Sharing {kids} kids between {classes} classrooms")
    return Scenario("classroom", title, _names(kids, rng), group_of, hobbies, links,
                    rows, cols, rooms)


def camping(people: int = 60, seed: Optional[int] = 0) -> Scenario:
    """Families (2-6 people) want adjacent pitches; some families came together as
    friends and want to be near each other too."""
    rng = random.Random(seed)
    sizes = []
    while sum(sizes) < people:
        sizes.append(min(rng.choice([2, 3, 3, 4, 4, 5, 6]), people - sum(sizes)))
    if sizes[-1] == 1:
        sizes[-2] += 1
        sizes.pop()
    fams = rng.sample(FAMILIES, len(sizes)) if len(sizes) <= len(FAMILIES) else \
        [FAMILIES[i % len(FAMILIES)] + f" {i // len(FAMILIES) + 1}" for i in range(len(sizes))]
    group_of, links, start = [], [], 0
    members_of = []
    for f, s in enumerate(sizes):
        m = list(range(start, start + s))
        start += s
        group_of += [f] * s
        members_of.append(m)
        links.append(Link(m, 2.0, "family"))
    order = list(range(len(sizes)))
    rng.shuffle(order)
    i = 0
    while i < len(order) - 1:                      # families travelling together
        k = rng.choice([2, 2, 3])
        trip = order[i:i + k]
        if len(trip) >= 2:
            links.append(Link([rng.choice(members_of[f]) for f in trip], 1.0, "friends' trip"))
        i += k
    for _ in range(max(1, len(sizes) // 3)):       # kids who made friends at the pool
        a, b = rng.sample(range(len(sizes)), 2)
        links.append(Link([rng.choice(members_of[a]), rng.choice(members_of[b])], 0.5,
                          "new friends"))
    pitches = math.ceil(people * 1.15)
    cols = math.ceil(math.sqrt(pitches * 1.4))
    rows = math.ceil(pitches / cols)
    names = _names(people, rng)
    return Scenario("camping", f"Pitching {people} campers' tents at the campsite",
                    names, group_of, fams, links, rows, cols, [])


SCENARIOS = {"classroom": classroom, "camping": camping}


def run_story(sc: Scenario, pipeline: str = "random+sa+greedy", effort: float = 2.0,
              seed: int = 0, max_frames: int = 160) -> dict:
    """Run the placer on the scenario and return the JSON-ready story (scenario + frames)."""
    nl = sc.netlist()
    frames: list[dict] = []

    def observer(stage: str, pl, cost: float) -> None:
        frames.append({"stage": stage, "cost": round(cost, 3), "slots": pl.slot_of[:]})

    res = build_pipeline(pipeline, effort).run(nl, sc.rows, sc.cols, seed, observer=observer)
    if len(frames) > max_frames:                   # keep first, last and an even spread
        idx = sorted({round(i * (len(frames) - 1) / (max_frames - 1)) for i in range(max_frames)})
        frames = [frames[i] for i in idx]
    data = asdict(sc)
    data.update(frames=frames, pipeline=pipeline,
                lower_bound=HPWLCost(nl).lower_bound(sc.rows, sc.cols),
                final_cost=res.cost)
    return data


def write_html(story: dict, path: str | Path) -> Path:
    tpl = (Path(__file__).with_name("story_template.html")).read_text(encoding="utf-8")
    payload = json.dumps(story, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    import html as _html
    title = _html.escape(story["title"])
    html = tpl.replace("__TITLE__", title).replace("__DATA__", payload)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return path


def main(argv=None) -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="story", description=__doc__.split("\n\n")[0])
    ap.add_argument("kind", choices=sorted(SCENARIOS))
    ap.add_argument("--kids", type=int, default=28, help="classroom: number of kids")
    ap.add_argument("--classes", type=int, default=1, help="classroom: number of classrooms")
    ap.add_argument("--people", type=int, default=60, help="camping: number of campers")
    ap.add_argument("--pipeline", default="random+sa+greedy")
    ap.add_argument("--effort", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", help="output .html (default: <kind>.html)")
    a = ap.parse_args(argv)
    sc = (classroom(a.kids, a.classes, a.seed) if a.kind == "classroom"
          else camping(a.people, a.seed))
    story = run_story(sc, a.pipeline, a.effort, a.seed)
    out = write_html(story, a.out or f"{a.kind}.html")
    f0, f1 = story["frames"][0]["cost"], story["final_cost"]
    print(f"{sc.title}: friend distance {f0:g} -> {f1:g} "
          f"(best imaginable >= {story['lower_bound']:g}); wrote {out}")


if __name__ == "__main__":
    main()
