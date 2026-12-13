"""Initial (global) placers: produce a legal starting placement.

* ``RandomInitializer``     – uniform random legal placement.
* ``SpectralInitializer``   – 2nd/3rd Laplacian eigenvectors + rank spreading.
* ``QuadraticInitializer``  – analytical placement (GORDIAN / SimPL flavour): quadratic
                              wirelength + pseudo-anchors to a spread copy, iterated.
* ``MinCutInitializer``     – recursive bisection with FM (see ``mincut.py``).
"""
from __future__ import annotations

import random
from abc import ABC, abstractmethod

from .netlist import Netlist
from .placement import Placement


class Initializer(ABC):
    name = "init"

    @abstractmethod
    def build(self, nl: Netlist, rows: int, cols: int, rng: random.Random) -> Placement: ...


class RandomInitializer(Initializer):
    name = "random"

    def build(self, nl, rows, cols, rng):
        pl = Placement(rows, cols, nl.num_cells)
        slots = rng.sample(range(rows * cols), nl.num_cells)
        for c, s in enumerate(slots):
            pl.assign(c, s)
        return pl


# ----------------------------------------------------------------- helpers
def clique_adjacency(nl: Netlist, connect_components: bool = True):
    """Sparse symmetric weight matrix of the clique net model (w/(p-1) per pin pair).

    A disconnected netlist has one zero Laplacian eigenvalue per component, so the
    spectral '2nd/3rd' eigenvectors would be component indicators (a whole component
    collapses onto one point), and anchor-free quadratic systems are singular. With
    ``connect_components`` the components are tied together by very weak springs."""
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = nl.num_cells
    rows, cols, vals = [], [], []
    for pins, w in zip(nl.nets, nl.weights):
        p = len(pins)
        a = w / (p - 1)
        for i in range(p):
            for j in range(i + 1, p):
                rows += (pins[i], pins[j]); cols += (pins[j], pins[i]); vals += (a, a)
    A = coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()  # duplicates are summed
    if connect_components:
        ncomp, label = connected_components(A, directed=False)
        if ncomp > 1:
            reps = [int(np.flatnonzero(label == k)[0]) for k in range(ncomp)]
            eps = 1e-3 * (float(np.mean(vals)) if vals else 1.0)
            a_, b_ = reps[:-1], reps[1:]
            A = A + coo_matrix(([eps] * (2 * len(a_)), (a_ + b_, b_ + a_)), shape=(n, n)).tocsr()
    return A


def laplacian(A):
    import numpy as np
    from scipy.sparse import diags

    return (diags(np.asarray(A.sum(axis=1)).ravel()) - A).tocsc()


def spread_to_grid(u, v, rows: int, cols: int) -> Placement:
    """Rank-based spreading legalization (slides 36-37): sort by v and cut into ``rows``
    equal bands, then sort each band by u and spread it evenly over the columns.
    Preserves the relative order of the continuous solution, ignores its absolute scale."""
    import numpy as np

    n = len(u)
    order = list(np.argsort(v, kind="stable"))
    pl = Placement(rows, cols, n)
    base, extra = divmod(n, rows)
    start = 0
    for r in range(rows):
        k = base + (1 if r < extra else 0)
        if k == 0:
            continue
        band = order[start:start + k]
        start += k
        band.sort(key=lambda c: u[c])
        xs = np.floor(np.linspace(0, cols - 1, k) + 0.5).astype(int)  # no banker's rounding
        for c, x in zip(band, xs):
            pl.assign(int(c), r * cols + int(x))
    return pl


def spread_recursive(u, v, rows: int, cols: int) -> Placement:
    """2D spreading legalization by recursive median cuts: split the current region along
    its longer side, send the cells with the smallest coordinate along that axis to the
    first half (in proportion to its slot capacity), recurse. Keeps the 2D neighbourhood
    structure much better than row bands. O(n log^2 n)."""
    n = len(u)
    pl = Placement(rows, cols, n)
    coord = (u, v)
    stack = [(list(range(n)), 0, cols, 0, rows)]  # cells, x0, x1, y0, y1 (half-open)
    while stack:
        cells, x0, x1, y0, y1 = stack.pop()
        if not cells:
            continue
        w, h = x1 - x0, y1 - y0
        if w * h == 1:
            pl.assign(cells[0], y0 * cols + x0)
            continue
        if w >= h:  # cut vertically
            m = x0 + w // 2
            cap_a, cap_b = (m - x0) * h, (x1 - m) * h
            a, b, c = (x0, m, y0, y1), (m, x1, y0, y1), coord[0]
        else:       # cut horizontally
            m = y0 + h // 2
            cap_a, cap_b = w * (m - y0), w * (y1 - m)
            a, b, c = (x0, x1, y0, m), (x0, x1, m, y1), coord[1]
        k = round(len(cells) * cap_a / (cap_a + cap_b))
        k = min(cap_a, max(len(cells) - cap_b, k))
        cells.sort(key=lambda i: c[i])
        stack.append((cells[:k], *a))
        stack.append((cells[k:], *b))
    return pl


SPREADERS = {"bands": spread_to_grid, "recursive": spread_recursive}


# ----------------------------------------------------------------- spectral
class SpectralInitializer(Initializer):
    """Quadratic placement without fixed pads == spectral placement.

    Minimizing sum c_ij (x_i - x_j)^2 with a clique net model and no fixed cells has
    the trivial solution 'all cells at one point', so we take the 2nd and 3rd smallest
    eigenvectors of the Laplacian (x and y coordinates), then *spread* the cells onto
    the grid by rank (``spread='bands'`` or ``'recursive'``)."""

    name = "spectral"

    def __init__(self, dense_limit: int = 2500, spread: str = "recursive") -> None:
        self.dense_limit = dense_limit
        self.spread = SPREADERS[spread]

    def embedding(self, nl: Netlist):
        import numpy as np

        L = laplacian(clique_adjacency(nl))
        if nl.num_cells <= self.dense_limit:
            _, vecs = np.linalg.eigh(L.toarray())
            return vecs[:, 1], vecs[:, 2]
        from scipy.sparse.linalg import eigsh

        ev, vecs = eigsh(L, k=3, sigma=-1e-3, which="LM")
        order = ev.argsort()
        return vecs[:, order[1]], vecs[:, order[2]]

    def build(self, nl, rows, cols, rng):
        u, v = self.embedding(nl)
        return self.spread(u, v, rows, cols)


# ---------------------------------------------------------------- quadratic
class QuadraticInitializer(Initializer):
    """Analytical global placement, SimPL-style (Kim, Lee, Markov 2010), on top of the
    GORDIAN quadratic formulation [KGJA91].

    Pure quadratic placement collapses cells together, so we alternate:
      1. *lower bound*: minimise  x^T L x + alpha_k * |x - x_anchor|^2  (linear system,
         one per axis, solved by sparse factorization);
      2. *upper bound*: legalize that solution by rank spreading; the legal positions
         become the anchors for the next iteration and alpha_k grows.
    The two converge towards each other; the best legal placement seen is returned.
    Start: spectral embedding (if ``start='spectral'``) or random anchors."""

    name = "quadratic"

    def __init__(self, iters: int = 40, alpha0: float = 0.01, growth: float = 1.1,
                 start: str = "spectral", spread: str = "recursive") -> None:
        self.iters, self.alpha0, self.growth, self.start = iters, alpha0, growth, start
        self.spread_name = spread
        self.spread = SPREADERS[spread]

    def build(self, nl, rows, cols, rng):
        import numpy as np
        from scipy.sparse import identity
        from scipy.sparse.linalg import splu

        from .cost import HPWLCost

        n = nl.num_cells
        if self.start == "spectral":
            pl = SpectralInitializer(spread=self.spread_name).build(nl, rows, cols, rng)
        else:
            pl = RandomInitializer().build(nl, rows, cols, rng)
        cost = HPWLCost(nl)
        best, best_pl = cost.full(pl), pl
        L = laplacian(clique_adjacency(nl, connect_components=False))
        mean_deg = float(L.diagonal().mean()) or 1.0
        I = identity(n, format="csc")
        alpha = self.alpha0 * mean_deg
        for _ in range(self.iters):
            ax, ay = np.array(pl.x, float), np.array(pl.y, float)
            lu = splu((L + alpha * I).tocsc())
            x, y = lu.solve(alpha * ax), lu.solve(alpha * ay)
            pl = self.spread(x, y, rows, cols)
            c = cost.full(pl)
            if c < best:
                best, best_pl = c, pl
            alpha *= self.growth
        return best_pl


def __getattr__(name):  # lazy re-export, avoids a circular import
    if name == "MinCutInitializer":
        from .mincut import MinCutInitializer
        return MinCutInitializer
    raise AttributeError(name)
