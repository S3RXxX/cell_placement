"""Build pipelines from a short spec string, e.g. ``"quadratic+hybrid+ism+greedy"``.

The first token may be an initializer; the rest are stages, run in order.
Add your own algorithm by writing an Optimizer and registering a factory below."""
from __future__ import annotations

from .initial import QuadraticInitializer, RandomInitializer, SpectralInitializer
from .mincut import MinCutInitializer
from .optimizers import (ExtremalOptimization, ForceDirected, GreedyNeighborSwap,
                         IndependentSetMatching, RuinRecreate, SimulatedAnnealing,
                         TileParallel)
from .pipeline import Pipeline
from .proposers import (EORankedCell, MixedCell, MixedSlot, Proposer, UniformCell, WindowSlot,
                        ZFTSlot)

INITIALIZERS = {
    "random": RandomInitializer,
    "spectral": SpectralInitializer,
    "quadratic": QuadraticInitializer,                       # analytical (SimPL-like)
    "mincut": lambda: MinCutInitializer(seed="bfs"),         # recursive bisection + FM
    "mincut-q": lambda: MinCutInitializer(seed="quadratic"), # min-cut seeded by analytical
    # randomised best-of-K cuts (stochastic versions of the two above)
    "mincut-r": lambda: MinCutInitializer(seed="bfs", trials=8),
    "mincut-qr": lambda: MinCutInitializer(seed="quadratic", trials=8),
    # annealed FM (stochastic move choice + stochastic prefix acceptance)
    "mincut-a": lambda: MinCutInitializer(seed="bfs", anneal=0.5, cooling=0.9, anneal_passes=40),
}


def hybrid_proposer(tau: float = 1.4) -> Proposer:
    """EO-flavoured cell choice + window/ZFT target choice, for use inside SA."""
    return Proposer(
        MixedCell([(UniformCell(), 0.5), (EORankedCell(tau), 0.5)]),
        MixedSlot([(WindowSlot(max_radius_frac=0.3), 0.6), (ZFTSlot(jitter=1), 0.4)]),
    )


def stage_factories(effort: float = 1.0) -> dict:
    return {
        # classic SA from a hot start (slide 55)
        "sa": lambda: SimulatedAnnealing(moves_factor=5 * effort, init_accept=0.9, name="sa"),
        # SA that *refines* an existing placement: cooler start, guided proposals
        "hybrid": lambda: SimulatedAnnealing(hybrid_proposer(), moves_factor=5 * effort,
                                             init_accept=0.3, init_radius_frac=0.3,
                                             name="hybrid"),
        # tau-EO; "eo" = greedy landing spot near the ZFT, "eo-classic" = sampled one
        "eo": lambda: ExtremalOptimization(iters_factor=100 * effort, name="eo"),
        "eo-classic": lambda: ExtremalOptimization(iters_factor=200 * effort, dest="sample",
                                                   name="eo-classic"),
        "fdp": lambda: ForceDirected(name="fdp"),
        "greedy": lambda: GreedyNeighborSwap(name="greedy"),
        "ism": lambda: IndependentSetMatching(name="ism"),
        # ruin & recreate (LNS): random windows rebuilt by local quadratic / greedy
        "rr": lambda: RuinRecreate(rounds=100 * effort, name="rr"),
        # tile-parallel versions (disjoint tiles in worker processes, see tiles.py)
        "t-rr": lambda: TileParallel("rr+ism+greedy", effort=effort, name="t-rr"),
        "t-fdp": lambda: TileParallel("fdp+ism+greedy", effort=effort, name="t-fdp"),
        "t-ism": lambda: TileParallel("ism+greedy", rounds=2, effort=effort, name="t-ism"),
        "t-sa": lambda: TileParallel("hybrid+ism", effort=effort, name="t-sa"),
    }


def available() -> tuple[list[str], list[str]]:
    return sorted(INITIALIZERS), sorted(stage_factories())


def build_pipeline(spec: str, effort: float = 1.0) -> Pipeline:
    tokens = [t.strip() for t in spec.split("+") if t.strip()]
    init = RandomInitializer()
    if tokens and tokens[0] in INITIALIZERS:
        init = INITIALIZERS[tokens.pop(0)]()
    factories = stage_factories(effort)
    stages = []
    for t in tokens:
        if t not in factories:
            raise ValueError(f"unknown stage {t!r}; initializers: {sorted(INITIALIZERS)} "
                             f"(first token only), stages: {sorted(factories)}")
        stages.append(factories[t]())
    return Pipeline(init, stages)
