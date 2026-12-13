"""Pipeline = initializer + ordered list of optimizer stages."""
from __future__ import annotations

import logging
import random
from dataclasses import dataclass, field
from typing import Callable, Optional

from .cost import HPWLCost
from .initial import Initializer
from .netlist import Netlist
from .optimizers.base import Optimizer, RunResult
from .placement import Placement

log = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    placement: Placement
    cost: float                       # recomputed from scratch, not the incremental cache
    stages: list[RunResult] = field(default_factory=list)
    seconds: float = 0.0


@dataclass
class Pipeline:
    initializer: Initializer
    stages: list[Optimizer]

    def run(self, nl: Netlist, rows: int, cols: int, seed: Optional[int] = None,
            observer: Optional[Callable[[str, Placement, float], None]] = None) -> PipelineResult:
        """``observer(stage_name, placement, cost)`` is called after the initializer,
        during the stages (as often as each optimizer reports) and after every stage."""
        import time

        t0 = time.perf_counter()
        rng = random.Random(seed)
        pl = self.initializer.build(nl, rows, cols, rng)
        cost = HPWLCost(nl)
        init_cost = cost.init(pl)
        out = PipelineResult(pl, init_cost)
        out.stages.append(RunResult(f"init:{self.initializer.name}", init_cost, init_cost,
                                    seconds=time.perf_counter() - t0))
        if observer:
            observer(f"init:{self.initializer.name}", pl, init_cost)
        for stage in self.stages:
            stage.observer = observer
            try:
                r = stage.run(pl, cost, rng)
            finally:
                stage.observer = None
            if observer:
                observer(stage.name, pl, cost.total)
            log.info("%s", r)
            out.stages.append(r)
        pl.validate()
        out.cost = cost.full(pl)
        assert abs(out.cost - cost.total) < 1e-6 * max(1.0, out.cost), "incremental cost drifted"
        out.seconds = time.perf_counter() - t0
        return out
