# cellplace – cell placement framework

Minimise total (weighted) HPWL of a netlist on an n×m grid, one cell per slot
(AVLSI project 5: cell placement with meta-heuristics).

```
python main.py --list                                      # what can be combined
python main.py --generate 400 --pipeline quadratic+eo+ism --plot out.png
python main.py --netlist my.net --rows 20 --cols 20 --pipeline random+sa --output pl.txt
python compare.py 400 3                                    # benchmark many pipelines
python compare.py 1000 2 random+sa quadratic+hybrid+ism    # ... or chosen ones
python bench.py data/ispd02/ibm01/ibm01.aux --budget 60    # real benchmark (see below)
python main.py --netlist data/ispd02/ibm01/ibm01.aux --pipeline quadratic+ism+greedy
python -m pytest tests
```

A pipeline is `initializer+stage+stage+...`. Every run reports the final HPWL, a
trivial **lower bound** (each net alone in its smallest box) and, for generated
netlists, the HPWL of the **planted reference** layout hidden by the generator.

## Story mode (for non-technical audiences)

The same engine, told with people: kids are cells, desks are slots, friend groups are
nets (or campers, pitches and families). It writes one self-contained HTML page that
animates the real run (random seating → simulated annealing → polish), shows a live
score, happy/sad faces, and lets the viewer swap people to try to beat the computer.

```
python story.py classroom --kids 28                         # -> classroom.html
python story.py classroom --kids 48 --classes 2 --out two_classes.html
python story.py camping --people 60 --pipeline quadratic+sa+greedy
```
Ready-made pages are in `examples/`. Any pipeline works (`--pipeline`); progress is
captured through the generic `observer` argument of `Pipeline.run`. Note that the
classrooms are only distance on the grid: the optimiser has no extra penalty for
splitting a friend group across rooms (the page reports how many get split).

## Algorithms

**Initializers (global placement)**
| name | idea |
|---|---|
| `random` | uniform random legal placement |
| `spectral` | 2nd/3rd Laplacian eigenvectors [Kor05], legalized by spreading |
| `quadratic` | analytical placement (GORDIAN [KGJA91] / SimPL): quadratic wirelength + pseudo-anchors to the spread copy, iterated with growing anchor weight. Clique model for nets ≤ 24 pins, star model above; pads anchor the system; warm-started CG above 2000 nodes |
| `mincut` | recursive bisection [Bre77], FM hypergraph partitioning with terminal propagation, BFS-seeded cuts |
| `mincut-q` | same, but every cut is seeded by the `quadratic` solution and refined by FM |
| `mincut-r`, `mincut-qr` | randomised best-of-8 versions of `mincut` / `mincut-q` |
| `mincut-a` | `mincut` with annealed FM: Boltzmann move choice (Gumbel-max on the gain heap) and Boltzmann choice of the kept prefix, cooled over 40 passes |

Spreading/legalization (`initial.py`): `bands` (rows by y-rank, columns by x-rank) or
`recursive` (median cuts along the longer side, proportional to slot capacity – default).

**Stages (improvement)**
| name | idea |
|---|---|
| `sa` | simulated annealing [KGV83], VPR schedule: adaptive α, range limiter tuned to 44 % acceptance, exit at T < 0.005·cost/nets |
| `hybrid` | SA for refinement: cool start, 50 % τ-EO-ranked cells, 40 % ZFT targets |
| `eo` | τ-EO [BP03]: power-law pick of a badly placed cell (rank by distance to its zero-force target), moved to the *best* slot around its ZFT, always accepted |
| `eo-classic` | same but the destination is sampled (ZFT±1 / random): textbook EO, much weaker here |
| `fdp` | force-directed: move cells to (the best slot near) their zero-force target |
| `ism` | independent-set matching: cells in a window sharing no net are re-assigned optimally with the Hungarian algorithm |
| `greedy` | detailed placement: improving swaps/slides with 4-neighbours |
| `rr` | ruin & recreate (LNS): a random 2–5 window is emptied and rebuilt by a local quadratic solve (outside pins fixed) or greedy insertion, polished, and accepted by a Metropolis test with a temperature falling to 0 |
| `t-rr`, `t-fdp`, `t-ism`, `t-sa` | **tile-parallel** versions of `rr+ism+greedy`, `fdp+ism+greedy`, `ism+greedy`, `hybrid+ism`: the grid is cut into disjoint tiles, each tile becomes an exact sub-problem (outside pins → fixed pins), solved in a process pool; the tile grid shifts by half a tile every round, a round that got worse is undone |

**Stochastic versions of deterministic methods**
* `mincut-r` / `mincut-qr`: every bisection is tried K=8 times from perturbed seeds
  (random BFS root / Gaussian noise on the quadratic coordinates); the smallest cut wins.
* `rr` turns the deterministic constructive placers into a local-search move: the
  randomness is in *where* they are applied (random windows) and in the acceptance.
  Finding from tuning: noise *inside* the rebuild is about neutral, small windows win.
* Annealed FM (`anneal=` in `MinCutInitializer` / `fm_bipartition`): on a single
  bisection from a random split it finds far smaller cuts than classic FM (about 70
  vs 104 on 1000 cells, best run 51 below the planted 59). Inside the placer, where the
  BFS / quadratic seeds are already good, it improves `mincut` by only 5-12 % and is
  beaten by best-of-K restarts at equal time; on the quadratic seed it hurts.
  Diversity of starting points beats a temperature here.

## Real benchmarks and scaling

Public placement benchmarks in GSRC **Bookshelf** format (download into `data/`, which is
git-ignored):
* ISPD 2002 IBM suite, ibm01–ibm18 (12k–210k cells, 35 MB):
  <http://vlsicad.eecs.umich.edu/BK/ISPD02bench/>
* ISPD 2005 contest, adaptec1–bigblue4 (211k–2.2M objects, with pads/macros, nets up to
  thousands of pins): <https://www.ispd.cc/contests/05/contest.htm>
* ISPD 2006 contest: <https://www.ispd.cc/contests/06/contest.html>

Mapping to this project's model: movable objects become unit cells on a grid with the
die's aspect ratio and 10 % spare slots; pads/fixed objects become **fixed pins**
(possibly just outside the grid). HPWL is therefore in slot units and *not* comparable
with published numbers, only between our algorithms.

```
python bench.py "data/ispd02/ibm0[1-5]/*.aux" --budget 60 --csv results/ladder.csv
python plot_bench.py results/ladder.csv results          # results/bench_scaling.png
python plot_layout.py data/ispd02/ibm01/ibm01.aux quadratic+fdp+ism+greedy results/ibm01_layout.png
```

Size ladder (single core, effort 0.5, every stage capped at 60 s; HPWL / time):

| circuit | cells | quadratic | mincut-q | q+ism+greedy | q+fdp+ism+greedy | q+rr+ism+greedy |
|---|---|---|---|---|---|---|
| ibm01 | 12.5k | 181k / 2.7s | 165k / 5s | 146k / 5s | 140k / 10s | **133k** / 35s |
| ibm05 | 28k | 1.07M / 4.8s | 998k / 14s | 925k / 14s | 869k / 31s | **864k** / 72s |
| ibm10 | 69k | 1.82M / 12s | 1.63M / 44s | 1.50M / 41s | 1.44M / 78s | **1.43M** / 93s |
| ibm14 | 147k | 4.05M / 27s | 4.15M / 136s | 3.32M / 106s | **3.18M** / 208s | 3.24M / 167s |
| ibm18 | 210k | 5.32M / 42s | 4.92M / 175s | 4.37M / 195s | **4.14M** / 358s | 4.31M / 242s |
| adaptec1 | 211k | 6.45M / 33s | 5.80M / 172s | 5.44M / 192s | **5.11M** / 390s | 5.36M / 258s |

Findings:
* `quadratic` scales ≈ n log n (42 s at 210k) after three fixes: warm-started CG instead
  of a sparse LU per iteration (49 s → 2.7 s on ibm01), star model for nets > 24 pins,
  numpy selection in the spreader, and a min-cut / pad-driven seed instead of the
  spectral eigensolve (154 s at 128k cells).
* Plain `mincut` is 1.6–3.3× worse than quadratic on real circuits and ≈ n^1.5 in
  time (pure-Python FM); `mincut-q` beats quadratic by about 10 %.
* Detailed placement gains 15–25 % on top of the initial placement. `rr` is the best
  stage up to 69k cells, but with a fixed time budget it covers too little of a 200k
  design; `fdp` then wins but is superlinear.
* EO / ruin & recreate keep the best solution with an undo journal (`BestTracker`)
  instead of O(n) copies; `greedy` stops when a pass gains < 0.2 %.
* Everything except the `t-*` stages is single-threaded (Python + scipy sparse).

**Tile-parallel detailed placement** (`t-*` stages, 20 worker processes, after
`quadratic`; HPWL / stage time; `python plot_tiles.py results/ladder.csv results/tiles.csv out.png`):

| circuit | serial best of fdp/rr pipelines | `t-ism` | `t-fdp` | `t-rr` |
|---|---|---|---|---|
| ibm10 (69k) | 1.430M / 81s | 1.475M / 7s | 1.435M / 17s | **1.353M** / 120s |
| ibm18 (210k) | 4.137M / 296s | 4.285M / 13s | 4.127M / 60s | **3.835M** / 397s |
| adaptec1 (211k) | 5.110M / 358s | 5.321M / 15s | 5.108M / 74s | **4.797M** / 443s |

* Same quality as serial `fdp+ism+greedy` 5× faster (`t-fdp`); `t-ism` beats serial
  `ism+greedy` while being ~10× faster (part of that is greedy's new early stop).
* `t-rr` is the best placer we have at 200k cells: 6–7 % below the best serial result.
  Serially, `rr` with a time cap only covers a fraction of a big design; with tiles every
  region of the chip gets rebuilt.
* Costs of the decomposition: nets crossing tile borders are optimised against stale
  positions, so smaller tiles lose a little quality (ibm01: 4 tiles beat 49 tiles by
  about 1–2 %). On small designs more workers are not worth it; on 200k-cell designs
  tiles are still ~4k cells each and the effect is negligible.

## Layout
| file | role |
|---|---|
| `netlist.py` | hypergraph with optional fixed pins (pads), file IO (`c1 c2 x,y @weight`), synthetic generator with a planted 2D layout (`reference`) |
| `bookshelf.py` | reader for GSRC Bookshelf benchmarks (`.aux`, plain or `.gz`) |
| `placement.py` | grid state; `move(cell, slot)` is a swap and is its own undo; `to_file` |
| `cost.py` | incremental HPWL (only touched nets are re-evaluated), lower bound |
| `forces.py` | zero-force target (ZFT) |
| `initial.py` | random / spectral / quadratic initializers, spreading legalizers |
| `mincut.py` | FM bipartitioning + recursive-bisection placer |
| `proposers.py` | move = **cell selector × slot selector** (uniform / τ-EO ranked / mixed × random / window / ZFT / mixed) |
| `optimizers/` | `sa.py`, `eo.py`, `local_search.py` (fdp, greedy), `ism.py`, `lns.py` (rr), `tiles.py` (tile-parallel wrapper) |
| `bench.py`, `plot_bench.py`, `plot_layout.py` | benchmark runner, scaling / quality plots, placement heat maps |
| `pipeline.py`, `registry.py` | chain initializer + stages from `"quadratic+hybrid+ism"` strings; `observer` hook for progress snapshots |
| `stories.py`, `story_template.html` | classroom / camping scenarios and the animated HTML page (`story.py`) |

## Where to put your own ideas
* **New move policy** → subclass `CellSelector` / `SlotSelector`.
* **New acceptance / schedule** → subclass `Optimizer` (reuse `try_move`).
* **New initial placer** → subclass `Initializer`, add to `registry.INITIALIZERS`.
* **New stage** → add a factory to `registry.stage_factories`.

Invariant: after `run`, `cost` must describe `pl` (call `cost.init(pl)` after
`pl.restore(snapshot)` or after editing `cell_at`/`assign` directly, as ISM does).
