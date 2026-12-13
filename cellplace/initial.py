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
def net_model(nl: Netlist, star_threshold: int = 24, connect_components: bool = True):
    """Quadratic net model as a weighted graph, with fixed pins as anchors.

    * nets with <= ``star_threshold`` pins: clique, weight w/(p-1) per pin pair;
    * larger nets: star (an extra auxiliary node joined to every pin with weight
      w*p/(p-1), which reproduces the clique's pairwise weight w/(p-1) when the star
      node is eliminated) -> O(p) instead of O(p^2) entries, essential for big nets;
    * a fixed pin at (fx, fy) joined to a node with weight g adds g to that node's
      diagonal ``d`` and g*fx, g*fy to the right-hand sides ``bx``, ``by``.

    Returns (A, d, bx, by, N): A is the N x N symmetric adjacency (N = cells + star
    nodes; cells come first). With ``connect_components`` components are tied together
    by very weak springs (keeps spectral / anchor-free systems well-posed).
    """
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = nl.num_cells
    rows, cols, vals = [], [], []
    d, bx, by = [0.0] * n, [0.0] * n, [0.0] * n
    N = n
    for pins, w, (sx, sy, kf) in zip(nl.nets, nl.weights, nl.fsum):
        p = len(pins) + kf
        if p > star_threshold:
            s = N
            N += 1
            g = w * p / (p - 1)
            for c in pins:
                rows += (c, s); cols += (s, c); vals += (g, g)
            d.append(g * kf); bx.append(g * sx); by.append(g * sy)
            continue
        g = w / (p - 1)
        for i in range(len(pins)):
            for j in range(i + 1, len(pins)):
                rows += (pins[i], pins[j]); cols += (pins[j], pins[i]); vals += (g, g)
        if kf:
            for c in pins:
                d[c] += g * kf; bx[c] += g * sx; by[c] += g * sy
    A = coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsr()  # duplicates are summed
    if connect_components and N > 1:
        ncomp, label = connected_components(A, directed=False)
        if ncomp > 1:
            reps = [int(np.flatnonzero(label == k)[0]) for k in range(ncomp)]
            eps = 1e-3 * (float(np.mean(vals)) if vals else 1.0)
            a_, b_ = reps[:-1], reps[1:]
            A = A + coo_matrix(([eps] * (2 * len(a_)), (a_ + b_, b_ + a_)), shape=(N, N)).tocsr()
    return A, np.array(d), np.array(bx), np.array(by), N


def clique_adjacency(nl: Netlist, connect_components: bool = True):
    """Adjacency of :func:`net_model` (kept for backwards compatibility)."""
    return net_model(nl, connect_components=connect_components)[0]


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
    structure much better than row bands.

    Uses ``numpy.argpartition`` (linear-time selection) rather than sorting, so the
    whole spreading is O(n log n)."""
    import numpy as np

    n = len(u)
    coord = (np.asarray(u, dtype=float), np.asarray(v, dtype=float))
    slot = np.empty(n, dtype=np.int64)
    stack = [(np.arange(n), 0, cols, 0, rows)]  # cells, x0, x1, y0, y1 (half-open)
    while stack:
        cells, x0, x1, y0, y1 = stack.pop()
        m_ = len(cells)
        if m_ == 0:
            continue
        w, h = x1 - x0, y1 - y0
        if w * h == 1:
            slot[cells[0]] = y0 * cols + x0
            continue
        if w >= h:  # cut vertically
            m = x0 + w // 2
            cap_a, cap_b = (m - x0) * h, (x1 - m) * h
            a, b, c = (x0, m, y0, y1), (m, x1, y0, y1), coord[0]
        else:       # cut horizontally
            m = y0 + h // 2
            cap_a, cap_b = w * (m - y0), w * (y1 - m)
            a, b, c = (x0, x1, y0, m), (x0, x1, m, y1), coord[1]
        k = round(m_ * cap_a / (cap_a + cap_b))
        k = min(cap_a, max(m_ - cap_b, k))
        if 0 < k < m_:
            order = cells[np.argpartition(c[cells], k - 1, kind="introselect")]
            stack.append((order[:k], *a))
            stack.append((order[k:], *b))
        elif k == 0:
            stack.append((cells, *b))
        else:
            stack.append((cells, *a))
    pl = Placement(rows, cols, n)
    for cell, s_ in enumerate(slot.tolist()):
        pl.assign(cell, s_)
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

        n = nl.num_cells
        L = laplacian(net_model(nl)[0])
        if L.shape[0] <= self.dense_limit:
            _, vecs = np.linalg.eigh(L.toarray())
            return vecs[:n, 1], vecs[:n, 2]
        from scipy.sparse.linalg import eigsh

        ev, vecs = eigsh(L, k=3, sigma=-1e-3, which="LM")
        order = ev.argsort()
        return vecs[:n, order[1]], vecs[:n, order[2]]

    def build(self, nl, rows, cols, rng):
        u, v = self.embedding(nl)
        return self.spread(u, v, rows, cols)


# ---------------------------------------------------------------- quadratic
class QuadraticInitializer(Initializer):
    """Analytical global placement, SimPL-style (Kim, Lee, Markov 2010), on top of the
    GORDIAN quadratic formulation [KGJA91].

    Pure quadratic placement collapses cells together, so we alternate:
      1. *lower bound*: minimise  x^T L x + fixed-pin terms + alpha_k |x - x_anchor|^2
         (a sparse SPD linear system per axis);
      2. *upper bound*: legalize that solution by spreading; the legal positions
         become the anchors for the next iteration and alpha_k grows.
    The best legal placement seen is returned.

    start  : "auto" (pure quadratic solve if the netlist has fixed pins, i.e. GORDIAN's
             first step; else spectral up to ``spectral_limit`` cells and min-cut above:
             the shift-invert eigensolve grows superlinearly, ~150 s at 128k cells, and
             a min-cut seed also gives a better final result at that scale),
             "spectral", "mincut", "quadratic" or "random".
    solver : "auto" (direct factorization up to ``direct_limit`` nodes, warm-started
             Jacobi-preconditioned conjugate gradients above), "direct" or "cg".
             CG reuses the previous solution as its start, so each of the ``iters``
             solves only needs a few iterations: O(pins) per solve instead of a new
             sparse factorization (which fills in superlinearly)."""

    name = "quadratic"

    def __init__(self, iters: int = 40, alpha0: float = 0.01, growth: float = 1.1,
                 start: str = "auto", spread: str = "recursive", solver: str = "auto",
                 direct_limit: int = 2000, cg_tol: float = 1e-3, cg_maxiter: int = 200,
                 spectral_limit: int = 5000) -> None:
        self.spectral_limit = spectral_limit
        self.iters, self.alpha0, self.growth, self.start = iters, alpha0, growth, start
        self.spread_name = spread
        self.spread = SPREADERS[spread]
        self.solver, self.direct_limit = solver, direct_limit
        self.cg_tol, self.cg_maxiter = cg_tol, cg_maxiter

    def _solver(self, M, N):
        from scipy.sparse.linalg import cg, splu

        if self.solver == "direct" or (self.solver == "auto" and N <= self.direct_limit):
            lu = splu(M.tocsc())
            return lambda b, x0: lu.solve(b)
        import numpy as np
        from scipy.sparse.linalg import LinearOperator

        inv = 1.0 / M.diagonal()
        pre = LinearOperator(M.shape, matvec=lambda v: inv * v)

        def solve(b, x0):
            x, _ = cg(M, b, x0=x0, rtol=self.cg_tol, maxiter=self.cg_maxiter, M=pre)
            return x
        return solve

    def build(self, nl, rows, cols, rng):
        import numpy as np
        from scipy.sparse import diags

        from .cost import HPWLCost

        n = nl.num_cells
        A, d, bx, by, N = net_model(nl, connect_components=False)
        L = (laplacian(A) + diags(d)).tocsr()
        mean_deg = float(L.diagonal()[:n].mean()) or 1.0
        start = self.start
        if start == "auto":
            start = ("quadratic" if nl.has_fixed else
                     "spectral" if n <= self.spectral_limit else "mincut")
        if start == "spectral":
            pl = SpectralInitializer(spread=self.spread_name).build(nl, rows, cols, rng)
        elif start == "mincut":
            from .mincut import MinCutInitializer
            pl = MinCutInitializer(seed="bfs").build(nl, rows, cols, rng)
        elif start == "random":
            pl = RandomInitializer().build(nl, rows, cols, rng)
        else:  # GORDIAN: the fixed pins alone pull the cells apart
            eps = np.zeros(N); eps[:n] = 1e-4 * mean_deg   # cells not reaching any pad
            solve = self._solver(L + diags(eps), N)
            cx, cy = (cols - 1) / 2.0, (rows - 1) / 2.0
            x = solve(bx + eps * cx, np.full(N, cx))
            y = solve(by + eps * cy, np.full(N, cy))
            pl = self.spread(x[:n], y[:n], rows, cols)
        cost = HPWLCost(nl)
        best, best_pl = cost.full(pl), pl
        alpha = self.alpha0 * mean_deg
        xs = ys = None
        for _ in range(self.iters):
            av = np.zeros(N); av[:n] = alpha
            ax = np.zeros(N); ax[:n] = pl.x
            ay = np.zeros(N); ay[:n] = pl.y
            solve = self._solver(L + diags(av), N)
            xs = solve(bx + av * ax, ax if xs is None else xs)
            ys = solve(by + av * ay, ay if ys is None else ys)
            pl = self.spread(xs[:n], ys[:n], rows, cols)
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
