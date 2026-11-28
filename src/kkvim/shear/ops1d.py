"""One-dimensional grid operators of the R8/R9 discrete energies (level Б: review R8 6.1-6.2, review R9 5.1).

Nodes x_i = i h (i = 0..n), cells = midpoints (c = 0..n-1). Node operators: V (value), D0 (central difference), K (second
difference); cell operators: A (average of the two nodes), Dp (difference). Weights: trapezoid at nodes, h on cells.
The ghost rule of an end decides D0 and K there (review R9 5.1):

- ``odd``:  f_g = 2 f_e - f_in (linear extrapolation; odd reflection when f_e = 0) -> D0 one-sided, K = 0;
- ``even``: f_g = f_in -> D0 = 0, K = 2 (f_in - f_e) / h^2.

A Dirichlet end removes the end node from the unknowns (columns); all four edges carry the same condition (review R8 3.6).
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

NODE_OPS = frozenset({"V", "D0", "K"})
CELL_OPS = frozenset({"A", "Dp"})
GHOSTS = ("odd", "even")


@dataclass(frozen=True)
class Axis:
    n: int
    length: float
    h: float
    x: np.ndarray        # node coordinates (n + 1)
    free: np.ndarray     # bool (n + 1): node is an unknown
    full: dict           # operators on all n + 1 nodes (csr)
    ops: dict            # the same operators restricted to the free nodes (columns)
    wn: np.ndarray       # trapezoid weights of the nodes
    wc: np.ndarray       # weights of the cells

    @property
    def m(self) -> int:
        return int(self.free.sum())

    def weights(self, op: str) -> np.ndarray:
        return self.wn if op in NODE_OPS else self.wc

    def expand(self, values: np.ndarray) -> np.ndarray:
        """Free-node values (m, ...) -> all nodes (n + 1, ...), zero at Dirichlet nodes."""
        out = np.zeros((self.n + 1,) + values.shape[1:])
        out[self.free] = values
        return out


def axis(n: int, length: float, dirichlet: bool, ghost: str) -> Axis:
    if ghost not in GHOSTS:
        raise ValueError(f"ghost rule {ghost!r}")
    h = length / n
    N = n + 1
    V = sp.identity(N, format="lil")
    A = sp.lil_matrix((n, N))
    Dp = sp.lil_matrix((n, N))
    for c in range(n):
        A[c, c] = A[c, c + 1] = 0.5
        Dp[c, c], Dp[c, c + 1] = -1.0 / h, 1.0 / h
    D0 = sp.lil_matrix((N, N))
    K = sp.lil_matrix((N, N))
    for i in range(1, n):
        D0[i, i - 1], D0[i, i + 1] = -0.5 / h, 0.5 / h
        K[i, i - 1], K[i, i], K[i, i + 1] = 1.0 / h ** 2, -2.0 / h ** 2, 1.0 / h ** 2
    for e, i1, s in ((0, 1, 1.0), (n, n - 1, -1.0)):
        if ghost == "odd":
            D0[e, e], D0[e, i1] = -s / h, s / h
        else:
            K[e, e], K[e, i1] = -2.0 / h ** 2, 2.0 / h ** 2
    free = np.ones(N, bool)
    free[0] = free[n] = not dirichlet
    full = {k: sp.csr_matrix(M) for k, M in (("V", V), ("A", A), ("Dp", Dp), ("D0", D0), ("K", K))}
    ops = {k: M[:, free].tocsr() for k, M in full.items()}
    wn = np.full(N, h)
    wn[0] = wn[-1] = h / 2
    return Axis(n, float(length), h, np.linspace(0.0, length, N), free, full, ops, wn, np.full(n, h))


def cells_to_nodes(values: np.ndarray, ax: int) -> np.ndarray:
    """Transfer cell values to nodes along one array axis (post-processing only, level В): the mean of the two neighbouring
    cells inside, linear extrapolation 1.5 c_0 - 0.5 c_1 at the ends (second order)."""
    v = np.moveaxis(np.asarray(values, float), ax, 0)
    out = np.empty((v.shape[0] + 1,) + v.shape[1:])
    out[1:-1] = 0.5 * (v[:-1] + v[1:])
    if v.shape[0] >= 2:
        out[0] = 1.5 * v[0] - 0.5 * v[1]
        out[-1] = 1.5 * v[-1] - 0.5 * v[-2]
    else:
        out[0] = out[-1] = v[0]
    return np.moveaxis(out, 0, ax)
