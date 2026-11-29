"""One-dimensional difference operators of variant E on a CCCC axis (review R11, 5.2). Level B (project discretization).

Axis [0, l] with n intervals, h = l / n; unknowns: the m = n - 1 inner nodes (w_0 = w_n = 0).

- K (n+1 x m): hat-L at the nodes 0..n — inner rows (f_{i-1} - 2 f_i + f_{i+1}) / h^2, boundary rows (hat-L f)_0 = 2 f_1 / h^2,
  (hat-L f)_n = 2 f_{n-1} / h^2 (the reflection f_{-1} = f_1 of the clamped edge; the same operator as ``kkvim.cccc_n1``, variant A of R6);
- S (n+1 x m): embedding of the inner values into the nodes (zero at the boundary);
- Dp (n x m): forward differences on the cells, (f_{c+1} - f_c) / h, c = 0..n-1;
- W (n+1): trapezoid weights h (h/2 at the two boundary nodes).

With J = const the frozen energy built from these operators is the energy of the accepted CCCC problem (review 5.2: 0.0 against
``r5_cccc_d2.energy_hessian``; NL-3).
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp


@dataclass(frozen=True)
class Axis:
    length: float
    n: int
    h: float
    K: sp.csr_matrix
    S: sp.csr_matrix
    Dp: sp.csr_matrix
    W: np.ndarray

    @property
    def m(self) -> int:
        return self.n - 1

    def nodes(self) -> np.ndarray:
        return np.arange(self.n + 1) * self.h

    def with_boundary(self, v: np.ndarray) -> np.ndarray:
        out = np.zeros(self.n + 1)
        out[1:-1] = v
        return out


def axis(length: float, n: int) -> Axis:
    h = length / n
    m = n - 1
    rows, cols, vals = [], [], []
    inv = 1.0 / (h * h)
    for i in range(1, n):  # node i, inner index i - 1
        for j, v in ((i - 2, inv), (i - 1, -2.0 * inv), (i, inv)):
            if 0 <= j < m:
                rows.append(i)
                cols.append(j)
                vals.append(v)
    rows += [0, n]
    cols += [0, m - 1]
    vals += [2.0 * inv, 2.0 * inv]
    K = sp.csr_matrix((vals, (rows, cols)), shape=(n + 1, m))
    S = sp.csr_matrix((np.ones(m), (np.arange(1, n), np.arange(m))), shape=(n + 1, m))
    r, c, v = [], [], []
    for cell in range(n):
        if cell < m:
            r.append(cell)
            c.append(cell)
            v.append(1.0 / h)
        if cell - 1 >= 0:
            r.append(cell)
            c.append(cell - 1)
            v.append(-1.0 / h)
    Dp = sp.csr_matrix((v, (r, c)), shape=(n, m))
    W = np.full(n + 1, h)
    W[0] = W[-1] = h / 2.0
    return Axis(float(length), int(n), h, K, S, Dp, W)
