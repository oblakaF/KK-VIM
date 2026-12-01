"""Continuum reference for R10 in DISPLACEMENTS (u, v, w): von Karman plate, Galerkin with polynomial bases (D-073, OD-R10-7 â€”
reference direction; OD-R10-10 (d)). Does not import kkvim.

Potential (R10 proposal 3.5): Pi = int [1/2 eps0^T A eps0 + 1/2 kappa^T Dm kappa - q w] dA,
eps0 = (u_x + w_x^2/2, v_y + w_y^2/2, u_y + v_x + w_x w_y), kappa = (w_xx, w_yy, 2 w_xy), A = E t C, Dm = E t^3/12 C,
C = [[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu)/2]] / (1 - nu^2). Scaling a = t = E = 1, y in [0, lam]; q_bar = q a^4/(E t^4).

Membrane conditions (pairs u_n <-> N_n, u_t <-> N_nt; R10r 3.1, 3.3):
- IMM: u = v = 0 on every edge (Zhang SSSS-3; CC-IMM);
- NRM: u_n = 0, N_nt = 0 (Levy TN 847: clamped "against displacements normal to the edge", parallel displacement free);
- M1S: u_t = 0, N_n = 0 â€” the displacement form of M1 ONLY for a doubly mirror-symmetric problem (R10r 3.1: in general M1 gives
  u_t = c_e = const; the edge mode vanishes by symmetry); uniform load on a rectangle is doubly symmetric.
Bending: SS (w = 0, natural M_n = 0) or CC (w = w_n = 0). Bases: Legendre polynomials P_j(2s - 1) times s(1 - s) where a
displacement vanishes (r^2 for a clamped w), restricted to the parity of the doubly symmetric solution. Newton with continuation.
"""

import numpy as np
from numpy.polynomial import legendre as Lg


def _basis(kind, degrees, s, L):
    """kind: free | zero (r P) | clamp (r^2 P), r = (s/L)(1 - s/L). Returns f, f', f'' (len(degrees) x len(s))."""
    xi = 2 * s / L - 1
    r = (s / L) * (1 - s / L)
    r1 = (1 - 2 * s / L) / L
    r2 = -2.0 / L**2 * np.ones_like(s)
    if kind == "free":
        g, g1, g2 = np.ones_like(s), np.zeros_like(s), np.zeros_like(s)
    elif kind == "zero":
        g, g1, g2 = r, r1, r2
    else:
        g, g1, g2 = r * r, 2 * r * r1, 2 * r1 * r1 + 2 * r * r2
    F0, F1, F2 = [], [], []
    for d in degrees:
        c = np.zeros(d + 1)
        c[-1] = 1.0
        P = Lg.legval(xi, c)
        P1 = Lg.legval(xi, Lg.legder(c, 1)) * (2 / L) if d >= 1 else np.zeros_like(s)
        P2 = Lg.legval(xi, Lg.legder(c, 2)) * (2 / L) ** 2 if d >= 2 else np.zeros_like(s)
        F0.append(g * P)
        F1.append(g1 * P + g * P1)
        F2.append(g2 * P + 2 * g1 * P1 + g * P2)
    return np.array(F0), np.array(F1), np.array(F2)


def _degrees(K, parity):
    return [2 * k + parity for k in range(K)]


# membrane condition -> (kind of u in x, kind of u in y); v is the mirror (y, x)
U_KINDS = {"IMM": ("zero", "zero"), "NRM": ("zero", "free"), "M1S": ("free", "zero")}


class Displacement:
    def __init__(self, K, lam=1.0, nu=0.3, bending="SS", membrane="IMM", Ku=None, nq=None):
        Ku = Ku or K + 2
        nq = nq or 4 * max(K, Ku) + 24
        g, wg = np.polynomial.legendre.leggauss(nq)
        x, y = 0.5 * (g + 1), 0.5 * lam * (g + 1)
        self.wq = np.kron(0.5 * wg, 0.5 * lam * wg)
        self.nu, self.lam = nu, lam
        C = np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]) / (1 - nu * nu)
        self.A, self.Dm = C, C / 12.0
        wk = "zero" if bending == "SS" else "clamp"
        wx = _basis(wk, _degrees(K, 0), x, 1.0)
        wy = _basis(wk, _degrees(K, 0), y, lam)
        ux_k, uy_k = U_KINDS[membrane]
        ux = _basis(ux_k, _degrees(Ku, 1), x, 1.0)      # u antisymmetric in x
        uy = _basis(uy_k, _degrees(Ku, 0), y, lam)
        vx = _basis(uy_k, _degrees(Ku, 0), x, 1.0)      # v: mirror of u
        vy = _basis(ux_k, _degrees(Ku, 1), y, lam)
        k = np.kron
        self.W = {"v": k(wx[0], wy[0]), "x": k(wx[1], wy[0]), "y": k(wx[0], wy[1]), "xx": k(wx[2], wy[0]), "yy": k(wx[0], wy[2]),
                  "xy": k(wx[1], wy[1])}
        self.U = {"x": k(ux[1], uy[0]), "y": k(ux[0], uy[1])}
        self.V = {"x": k(vx[1], vy[0]), "y": k(vx[0], vy[1])}
        self.nw, self.nu_, self.nv = self.W["v"].shape[0], self.U["x"].shape[0], self.V["x"].shape[0]
        self.fload = self.W["v"] @ self.wq
        cx = _basis(wk, _degrees(K, 0), np.array([0.5]), 1.0)[0][:, 0]
        cy = _basis(wk, _degrees(K, 0), np.array([0.5 * lam]), lam)[0][:, 0]
        self.ec = k(cx, cy)
        # bending Hessian (constant)
        kap = [self.W["xx"], self.W["yy"], 2 * self.W["xy"]]
        self.Kb = sum(self.Dm[c, d] * (kap[c] * self.wq) @ kap[d].T for c in range(3) for d in range(3))

    def split(self, z):
        return z[: self.nu_], z[self.nu_: self.nu_ + self.nv], z[self.nu_ + self.nv:]

    def residual_jacobian(self, z, q):
        a_u, a_v, a_w = self.split(z)
        W, U, V, wq = self.W, self.U, self.V, self.wq
        wx, wy = a_w @ W["x"], a_w @ W["y"]
        e = np.array([a_u @ U["x"] + 0.5 * wx**2, a_v @ V["y"] + 0.5 * wy**2, a_u @ U["y"] + a_v @ V["x"] + wx * wy])
        N = self.A @ e
        nU, nV = self.nu_, self.nv
        zu, zv = np.zeros((nU, wq.size)), np.zeros((nV, wq.size))
        B = [np.vstack([U["x"], zv, wx * W["x"]]), np.vstack([zu, V["y"], wy * W["y"]]),
             np.vstack([U["y"], V["x"], wx * W["y"] + wy * W["x"]])]
        r = sum(B[c] @ (wq * N[c]) for c in range(3))
        r[nU + nV:] += self.Kb @ a_w - q * self.fload
        J = sum(self.A[c, d] * (B[c] * wq) @ B[d].T for c in range(3) for d in range(3))
        Gw = ((W["x"] * (wq * N[0])) @ W["x"].T + (W["y"] * (wq * N[1])) @ W["y"].T
              + (W["x"] * (wq * N[2])) @ W["y"].T + (W["y"] * (wq * N[2])) @ W["x"].T)
        J[nU + nV:, nU + nV:] += self.Kb + Gw
        return r, J

    def solve(self, qs, tol=1e-12, maxit=60):
        z = np.zeros(self.nu_ + self.nv + self.nw)
        out = []
        for q in qs:
            status, rel = "MAX_IT", np.nan
            for _ in range(maxit):
                r, J = self.residual_jacobian(z, q)
                rel = float(np.linalg.norm(r) / (abs(q) * np.linalg.norm(self.fload)))
                if rel <= tol:
                    status = "CONVERGED"
                    break
                dz = np.linalg.solve(J, -r)
                z = z + dz
                if np.linalg.norm(dz) <= 1e-15 * np.linalg.norm(z):
                    status = "CONVERGED_FLOOR"
                    break
            out.append({"q_bar": q, "w_bar_centre": float(self.ec @ self.split(z)[2]), "status": status, "residual": rel})
        return out
