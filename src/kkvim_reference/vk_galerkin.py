"""Independent continuum reference for R10: mixed Bubnov-Galerkin of the von Karman system (R10-1) in the weak form of the mixed
functional (R10-2) (D-073, OD-R10-10 (a)). Does not import kkvim.

Provenance: the Reviewer's independent script ``rv10_galerkin.py`` of the review package r10_r12_nonlinear_review_01 (manifest
a1bee940...), reused as authorised by the task (reuse of the reviewed independent research implementations); restructured without
module-level state. Scaling a = t = E = 1, y in [0, lam]. Bases per field and condition:
- polynomial (default reference; R10r 6.2): SS / M1: r P_j, CC / M2: r^2 P_j, r = s (1 - s), P_j Legendre (even degrees for the
  doubly symmetric problem);
- trigonometric: SS / M1: sin(k pi s), CC / M2: sin(pi s) sin(k pi s) (slow algebraic convergence; observation).
Newton with continuation; CONVERGED at ||r|| / (q ||f||) <= 1e-13, CONVERGED_FLOOR when the step is below 1e-15 of the solution.
"""

import numpy as np
from numpy.polynomial import legendre as Lg

TRIG = {"SS": "sin", "M1": "sin", "CC": "clamp", "M2": "clamp"}
POLY = {"SS": "psin", "M1": "psin", "CC": "pcl", "M2": "pcl"}
PAIRS = {"SS-M1": ("SS", "M1"), "CC-M2": ("CC", "M2"), "SS-M2": ("SS", "M2"), "CC-M1": ("CC", "M1")}


def basis1d(kind, ks, s, L):
    """values, first and second derivatives, shape (len(ks), len(s))."""
    if kind in ("psin", "pcl"):
        r = (s / L) * (1 - s / L)
        r1 = (1 - 2 * s / L) / L
        r2 = -2.0 / L**2 * np.ones_like(s)
        g, g1, g2 = (r, r1, r2) if kind == "psin" else (r * r, 2 * r * r1, 2 * r1 * r1 + 2 * r * r2)
        xi = 2 * s / L - 1
        F0, F1, F2 = [], [], []
        for kk in ks:
            c = np.zeros(int(kk))
            c[-1] = 1.0
            P = Lg.legval(xi, c)
            P1 = Lg.legval(xi, Lg.legder(c, 1)) * (2 / L)
            P2 = Lg.legval(xi, Lg.legder(c, 2)) * (2 / L) ** 2
            F0.append(g * P)
            F1.append(g1 * P + g * P1)
            F2.append(g2 * P + 2 * g1 * P1 + g * P2)
        return np.array(F0), np.array(F1), np.array(F2)
    a = np.pi / L
    k = np.asarray(ks, float)[:, None]
    S = s[None, :]
    if kind == "sin":
        f = np.sin(k * a * S)
        return f, k * a * np.cos(k * a * S), -(k * a) ** 2 * f
    u, u1, u2 = np.sin(a * S), a * np.cos(a * S), -a * a * np.sin(a * S)
    v, v1, v2 = np.sin(k * a * S), k * a * np.cos(k * a * S), -(k * a) ** 2 * np.sin(k * a * S)
    return u * v, u1 * v + u * v1, u2 * v + 2 * u1 * v1 + u * v2


class Galerkin:
    def __init__(self, K, lam=1.0, nu=0.3, boundary="SS-M1", family="poly", symmetric=True, nq=None):
        bw, bF = PAIRS[boundary]
        kinds = POLY if family == "poly" else TRIG
        ks = list(range(1, 2 * K, 2)) if symmetric else list(range(1, K + 1))
        nq = nq or max(48, 6 * len(ks) + 8)
        gx, wx = np.polynomial.legendre.leggauss(nq)
        x, y = 0.5 * (gx + 1), 0.5 * lam * (gx + 1)
        self.wq = np.kron(0.5 * wx, 0.5 * lam * wx)
        self.D = 1.0 / (12 * (1 - nu**2))
        self.K, self.family, self.boundary = K, family, boundary

        def tens(kind):
            fx, fx1, fx2 = basis1d(kind, ks, x, 1.0)
            fy, fy1, fy2 = basis1d(kind, ks, y, lam)
            B = {"v": np.kron(fx, fy), "xx": np.kron(fx2, fy), "yy": np.kron(fx, fy2), "xy": np.kron(fx1, fy1)}
            B["lap"] = B["xx"] + B["yy"]
            return B
        self.Bw, self.BF = tens(kinds[bw]), tens(kinds[bF])
        self.fload = self.Bw["v"] @ self.wq
        self.Kw = (self.Bw["lap"] * self.wq) @ self.Bw["lap"].T
        self.KF = (self.BF["lap"] * self.wq) @ self.BF["lap"].T
        self.n = len(ks) ** 2
        cx = basis1d(kinds[bw], ks, np.array([0.5]), 1.0)[0][:, 0]
        cy = basis1d(kinds[bw], ks, np.array([0.5 * lam]), lam)[0][:, 0]
        self.ec = np.kron(cx, cy)

    def residual_jacobian(self, a, b, q):
        Bw, BF, wq = self.Bw, self.BF, self.wq
        wxx, wyy, wxy, F = a @ Bw["xx"], a @ Bw["yy"], a @ Bw["xy"], b @ BF["v"]
        LW = Bw["yy"] * wxx + Bw["xx"] * wyy - 2 * Bw["xy"] * wxy
        Rw = self.D * (self.Kw @ a) - LW @ (wq * F) - q * self.fload
        RF = -(self.KF @ b) - BF["v"] @ (wq * (wxx * wyy - wxy**2))
        wF = wq * F
        Jww = self.D * self.Kw - ((Bw["xx"] * wF) @ Bw["yy"].T + (Bw["yy"] * wF) @ Bw["xx"].T - 2 * (Bw["xy"] * wF) @ Bw["xy"].T)
        JwF = -(LW * wq) @ BF["v"].T
        return np.r_[Rw, RF], np.block([[Jww, JwF], [JwF.T, -self.KF]])

    def solve(self, qs, tol=1e-13, maxit=60):
        z = np.zeros(2 * self.n)
        out = []
        for q in qs:
            status, rel = "MAX_IT", np.nan
            for _ in range(maxit):
                r, J = self.residual_jacobian(z[: self.n], z[self.n:], q)
                rel = float(np.linalg.norm(r) / (abs(q) * np.linalg.norm(self.fload)))
                if rel <= tol:
                    status = "CONVERGED"
                    break
                dz = np.linalg.solve(J, -r)
                z = z + dz
                if np.linalg.norm(dz) <= 1e-15 * np.linalg.norm(z):
                    status = "CONVERGED_FLOOR"
                    break
            out.append({"q_bar": q, "w_bar_centre": float(self.ec @ z[: self.n]), "status": status, "residual": rel})
        return out


def reference_curve(boundary, qs, lam=1.0, nu=0.3, K=(12, 14)):
    """w_bar at the centre with two polynomial bases (K-convergence recorded); the larger K is the reference value."""
    lo = Galerkin(K[0], lam, nu, boundary).solve(qs)
    hi = Galerkin(K[1], lam, nu, boundary).solve(qs)
    return [{"q_bar": q, "w_bar_centre": h["w_bar_centre"], "status": h["status"],
             "K_convergence": abs(lv["w_bar_centre"] / h["w_bar_centre"] - 1.0)} for q, lv, h in zip(qs, lo, hi)]
