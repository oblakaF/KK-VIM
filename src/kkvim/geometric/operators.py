"""Discrete operators of the nodal energy scheme J_h (R10 proposal 4.1-4.3, confirmed by R10r 4; level B).

Scaling (R10r 2.1): a = t = E = 1, x in [0, 1], y in [0, b/a], D = 1/(12 (1 - nu^2)), w = w/t, F = F/(E t^3), q = q a^4/(E t^4).
Unknowns: values of w and F at the interior nodes, stored as (n_x - 1, n_y - 1) arrays (x index first).

1D operators on an axis with n intervals (matrices (n + 1) x (n - 1), interior -> all nodes):
- K: second difference with the ghost rule: odd f_{-1} = -f_1 (SS / M1), even f_{-1} = f_1, (K f)_0 = 2 f_1 / h^2 (CC / M2);
- D0: central difference with the same ghost rule; at an edge node it is f_1/h (odd) or 0 (even). In the coupling term it is
  multiplied by F = 0 there and has no effect (R10r 4, contract refinement);
- E: embedding (zero at the edge nodes); W: trapezoid weights (h/2 at the ends).

2D operators are Kronecker products: P = K_x (x) E_y, Q = E_x (x) K_y, R = D0_x (x) D0_y, E = E_x (x) E_y; W = W_x (x) W_y.

J_h = D/2 sum_W (L_w w)^2 - 1/2 sum_W (L_F F)^2 - sum_W (E F) [(P w)(Q w) - (R w)^2] - q sum_W E w            (R10-3)

with L = P + Q (the ghost of w for w, of F for F). Everything below is written with 1D factors only: an operator of the form
sum_k A_k (x) B_k acts on an interior array Z as sum_k A_k Z B_k^T. The coupling term uses only interior F, so the ghost of w does
not enter it through F (proposal 4.2).
"""

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

GHOST_SIGN = {"odd": -1.0, "even": 1.0}


@dataclass(frozen=True)
class Axis:
    n: int
    length: float
    ghost: str
    h: float
    K: sp.csr_matrix
    D0: sp.csr_matrix
    E: sp.csr_matrix
    W: np.ndarray

    @property
    def m(self):
        return self.n - 1

    def interior(self):
        return np.arange(1, self.n) * self.h

    def nodes(self):
        return np.arange(self.n + 1) * self.h


def axis(n: int, length: float, ghost: str) -> Axis:
    if ghost not in GHOST_SIGN:
        raise ValueError(f"ghost must be odd or even, got {ghost!r}")
    h = length / n
    m = n - 1
    rows, cols, kv, dv = [], [], [], []
    for j in range(m):              # interior unknown j <-> node j + 1
        node = j + 1
        for r, ck, cd in ((node - 1, 1.0, 0.5), (node, -2.0, 0.0), (node + 1, 1.0, -0.5)):
            # (K f)_r gets f_node / h^2 * ck; (D0 f)_r = (f_{r+1} - f_{r-1}) / (2h): node = r + 1 -> +1/2h, node = r - 1 -> -1/2h
            rows.append(r)
            cols.append(j)
            kv.append(ck / h**2)
            dv.append(cd / h)
    s = GHOST_SIGN[ghost]
    # ghost f_{-1} = s f_1 enters (K f)_0 and (D0 f)_0; f_{n+1} = s f_{n-1} enters (K f)_n and (D0 f)_n
    rows += [0, n]
    cols += [0, m - 1]
    kv += [s / h**2, s / h**2]
    dv += [-0.5 * s / h, 0.5 * s / h]
    K = sp.csr_matrix((kv, (rows, cols)), shape=(n + 1, m))
    D0 = sp.csr_matrix((dv, (rows, cols)), shape=(n + 1, m))
    D0.eliminate_zeros()
    E = sp.csr_matrix((np.ones(m), (np.arange(1, n), np.arange(m))), shape=(n + 1, m))
    W = np.full(n + 1, h)
    W[0] = W[-1] = h / 2
    return Axis(n, length, ghost, h, K, D0, E, W)


def default_shape(s: np.ndarray, ghost: str) -> np.ndarray:
    """Default factor of a field on the interior points s in (0, 1) of an axis: sin(pi s) for the odd ghost (SS / M1),
    sin(pi s) sin(pi s) for the even ghost (CC / M2) — the starting factors of `main` (proposal 4.4, A3); the same forms are used
    for Phi by its own membrane condition (project choice, P81-S does not give them)."""
    v = np.sin(np.pi * s)
    return v if ghost == "odd" else v * v


def apply(A, B, Z):
    """(A (x) B) vec(Z) as the array A Z B^T (A, B sparse or dense)."""
    left = A @ Z
    return np.asarray((B @ np.asarray(left).T).T)


class KronSum:
    """sum_k c_k A_k (x) B_k (a 2D operator given by 1D factors)."""

    def __init__(self, terms=()):
        self.terms = list(terms)

    def add(self, c, A, B):
        if c != 0.0:
            self.terms.append((float(c), A, B))
        return self

    def __add__(self, other):
        return KronSum(self.terms + other.terms)

    def scaled(self, c):
        return KronSum([(c * k, A, B) for k, A, B in self.terms])

    def matvec(self, Z):
        out = None
        for c, A, B in self.terms:
            term = c * apply(A, B, Z)
            out = term if out is None else out + term
        return out

    def project_y(self, u, v):
        """Y half-step block: sum_k c_k (u^T A_k v) B_k — the exact restriction (u (x) I)^T (A (x) B) (v (x) I)."""
        out = None
        for c, A, B in self.terms:
            term = c * float(u @ (A @ v)) * B
            out = term if out is None else out + term
        return _dense(out)

    def project_x(self, u, v):
        """X half-step block: sum_k c_k (u^T B_k v) A_k — the exact restriction (I (x) u)^T (A (x) B) (I (x) v)."""
        out = None
        for c, A, B in self.terms:
            term = c * float(u @ (B @ v)) * A
            out = term if out is None else out + term
        return _dense(out)

    def sparse(self):
        """The 2D matrix (x-major vectorisation); for tests and diagnostics only."""
        out = None
        for c, A, B in self.terms:
            term = c * sp.kron(sp.csr_matrix(A), sp.csr_matrix(B))
            out = term if out is None else out + term
        return out.tocsr()


def _dense(M):
    return M.toarray() if sp.issparse(M) else np.asarray(M)


def _diag(v):
    return sp.diags(np.asarray(v, float))


class Plate:
    """The discrete problem J_h on a rectangle 1 x lam (scaled), for the boundary pair (w ghost, F ghost)."""

    def __init__(self, nx: int, ny: int, lam: float, nu: float, w_ghost: str, F_ghost: str):
        self.nx, self.ny, self.lam, self.nu = nx, ny, lam, nu
        self.D = 1.0 / (12.0 * (1.0 - nu * nu))
        self.wx, self.wy = axis(nx, 1.0, w_ghost), axis(ny, lam, w_ghost)
        self.Fx, self.Fy = axis(nx, 1.0, F_ghost), axis(ny, lam, F_ghost)
        self.mx, self.my = nx - 1, ny - 1
        x, y = self.wx, self.wy
        Wx, Wy = _diag(x.W), _diag(y.W)
        # bending form B = L_w^T W L_w, L_w = P + Q (4 Kronecker terms)
        self.B = KronSum().add(1.0, x.K.T @ Wx @ x.K, y.E.T @ Wy @ y.E).add(1.0, x.K.T @ Wx @ x.E, y.E.T @ Wy @ y.K) \
            .add(1.0, x.E.T @ Wx @ x.K, y.K.T @ Wy @ y.E).add(1.0, x.E.T @ Wx @ x.E, y.K.T @ Wy @ y.K)
        Fx, Fy = self.Fx, self.Fy
        self.A = KronSum().add(1.0, Fx.K.T @ Wx @ Fx.K, Fy.E.T @ Wy @ Fy.E).add(1.0, Fx.K.T @ Wx @ Fx.E, Fy.E.T @ Wy @ Fy.K) \
            .add(1.0, Fx.E.T @ Wx @ Fx.K, Fy.K.T @ Wy @ Fy.E).add(1.0, Fx.E.T @ Wx @ Fx.E, Fy.K.T @ Wy @ Fy.K)
        self.fx, self.fy = x.E.T @ x.W, y.E.T @ y.W          # load vector per unit q: f = fx (x) fy
        self.sx, self.sy = x.interior(), y.interior() / lam  # interior points in (0, 1)

    # --- nodal arrays of an interior field ---------------------------------------------------------------------------
    def nodal(self, Z, which):
        """{"P": K_x Z, "Q": K_y Z, "R": D0_x D0_y Z, "E": E Z} of a w-field (which = "w") or the E-embedding of an F-field."""
        x, y = (self.wx, self.wy) if which == "w" else (self.Fx, self.Fy)
        return {"P": apply(x.K, y.E, Z), "Q": apply(x.E, y.K, Z), "R": apply(x.D0, y.D0, Z), "E": apply(x.E, y.E, Z)}

    @property
    def Wn(self):
        return np.outer(self.wx.W, self.wy.W)

    def energy(self, Zw, ZF, q):
        """J_h (R10-3)."""
        n, f = self.nodal(Zw, "w"), self.nodal(ZF, "F")
        Wn = self.Wn
        c = n["P"] * n["Q"] - n["R"] ** 2
        return float(0.5 * self.D * np.sum(Wn * (n["P"] + n["Q"]) ** 2) - 0.5 * np.sum(Wn * (f["P"] + f["Q"]) ** 2)
                     - np.sum(Wn * f["E"] * c) - q * np.sum(Wn * n["E"]))

    def gradient(self, Zw, ZF, q):
        """(g_w, g_F) of J_h (proposal 4.3): g_w = D B w - M(F) w - q f, g_F = -A F - E^T W [(P w)(Q w) - (R w)^2]."""
        x, y = self.wx, self.wy
        n = self.nodal(Zw, "w")
        Wn = self.Wn
        WF = Wn * apply(self.Fx.E, self.Fy.E, ZF)
        Mw = apply(x.K.T, y.E.T, WF * n["Q"]) + apply(x.E.T, y.K.T, WF * n["P"]) - 2.0 * apply(x.D0.T, y.D0.T, WF * n["R"])
        gw = self.D * self.B.matvec(Zw) - Mw - q * np.outer(self.fx, self.fy)
        c = n["P"] * n["Q"] - n["R"] ** 2
        gF = -self.A.matvec(ZF) - apply(self.Fx.E.T, self.Fy.E.T, Wn * c)
        return gw, gF

    # --- the Jacobian at a separated state, as Kronecker sums -----------------------------------------------------------
    def jacobian(self, X, Y, Phi, Psi):
        """H(z) at z = (X (x) Y, Phi (x) Psi) (N = 1), blocks as Kronecker sums (proposal 4.3, R10r 5.1):
        H_ww = D B - M(F), H_wF = -G(w), H_FF = -A (E t = 1)."""
        x, y = self.wx, self.wy
        fxv, fyv = x.W * (self.Fx.E @ Phi), y.W * (self.Fy.E @ Psi)      # W (E F) = fx (x) fy
        M = KronSum().add(1.0, x.K.T @ _diag(fxv) @ x.E, y.E.T @ _diag(fyv) @ y.K) \
            .add(1.0, x.E.T @ _diag(fxv) @ x.K, y.K.T @ _diag(fyv) @ y.E) \
            .add(-2.0, x.D0.T @ _diag(fxv) @ x.D0, y.D0.T @ _diag(fyv) @ y.D0)
        Hww = self.B.scaled(self.D) + M.scaled(-1.0)
        # G(w) = [P^T diag(Q w) + Q^T diag(P w) - 2 R^T diag(R w)] W E with w = X (x) Y
        EX, KX, DX = x.E @ X, x.K @ X, x.D0 @ X
        EY, KY, DY = y.E @ Y, y.K @ Y, y.D0 @ Y
        Ex, Ey = self.Fx.E, self.Fy.E
        G = KronSum().add(1.0, x.K.T @ _diag(x.W * EX) @ Ex, y.E.T @ _diag(y.W * KY) @ Ey) \
            .add(1.0, x.E.T @ _diag(x.W * KX) @ Ex, y.K.T @ _diag(y.W * EY) @ Ey) \
            .add(-2.0, x.D0.T @ _diag(x.W * DX) @ Ex, y.D0.T @ _diag(y.W * DY) @ Ey)
        return {"ww": Hww, "wF": G.scaled(-1.0), "Fw": KronSum([(c, A.T, B.T) for c, A, B in G.scaled(-1.0).terms]),
                "FF": self.A.scaled(-1.0)}

    def jacobian_matvec(self, H, Zw, ZF):
        return H["ww"].matvec(Zw) + H["wF"].matvec(ZF), H["Fw"].matvec(Zw) + H["FF"].matvec(ZF)

    # --- general (non-separated) Hessian: for the tests and the diagnostics -------------------------------------------
    def hessian_sparse(self, Zw, ZF):
        x, y = self.wx, self.wy
        P, Q = sp.kron(x.K, y.E).tocsr(), sp.kron(x.E, y.K).tocsr()
        R, E = sp.kron(x.D0, y.D0).tocsr(), sp.kron(self.Fx.E, self.Fy.E).tocsr()
        Wv = np.kron(x.W, y.W)
        WF = _diag(Wv * (E @ ZF.ravel()))
        M = P.T @ WF @ Q + Q.T @ WF @ P - 2.0 * R.T @ WF @ R
        w = Zw.ravel()
        G = (P.T @ _diag(Q @ w) + Q.T @ _diag(P @ w) - 2.0 * R.T @ _diag(R @ w)) @ _diag(Wv) @ E
        Hww = self.D * self.B.sparse() - M
        return sp.bmat([[Hww, -G], [-G.T, -self.A.sparse()]]).tocsr()

    def load_vector(self):
        return np.outer(self.fx, self.fy)
