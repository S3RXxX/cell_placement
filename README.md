# cellplace – cell placement framework

Minimise total (weighted) HPWL of a netlist on an n×m grid, one cell per slot
(AVLSI project 5: cell placement with meta-heuristics).

```
python main.py --list                                      # what can be combined
python main.py --generate 400 --pipeline quadratic+eo+ism --plot out.png
python main.py --netlist my.net --rows 20 --cols 20 --pipeline random+sa --output pl.txt
python compare.py 400 3                                    # benchmark many pipelines
python compare.py 1000 2 random+sa quadratic+hybrid+ism    # ... or chosen ones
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
| `quadratic` | analytical placement (GORDIAN [KGJA91] / SimPL): quadratic wirelength + pseudo-anchors to the spread copy, iterated with growing anchor weight |
| `mincut` | recursive bisection [Bre77], FM hypergraph partitioning with terminal propagation, BFS-seeded cuts |
| `mincut-q` | same, but every cut is seeded by the `quadratic` solution and refined by FM |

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

## Layout
| file | role |
|---|---|
| `netlist.py` | hypergraph, file IO (`c1 c2 c3 @weight`), synthetic generator with a planted 2D layout (`reference`) |
| `placement.py` | grid state; `move(cell, slot)` is a swap and is its own undo; `to_file` |
| `cost.py` | incremental HPWL (only touched nets are re-evaluated), lower bound |
| `forces.py` | zero-force target (ZFT) |
| `initial.py` | random / spectral / quadratic initializers, spreading legalizers |
| `mincut.py` | FM bipartitioning + recursive-bisection placer |
| `proposers.py` | move = **cell selector × slot selector** (uniform / τ-EO ranked / mixed × random / window / ZFT / mixed) |
| `optimizers/` | `sa.py`, `eo.py`, `local_search.py` (fdp, greedy), `ism.py` |
| `pipeline.py`, `registry.py` | chain initializer + stages from `"quadratic+hybrid+ism"` strings; `observer` hook for progress snapshots |
| `stories.py`, `story_template.html` | classroom / camping scenarios and the animated HTML page (`story.py`) |

## Where to put your own ideas
* **New move policy** → subclass `CellSelector` / `SlotSelector`.
* **New acceptance / schedule** → subclass `Optimizer` (reuse `try_move`).
* **New initial placer** → subclass `Initializer`, add to `registry.INITIALIZERS`.
* **New stage** → add a factory to `registry.stage_factories`.

Invariant: after `run`, `cost` must describe `pl` (call `cost.init(pl)` after
`pl.restore(snapshot)` or after editing `cell_at`/`assign` directly, as ISM does).
