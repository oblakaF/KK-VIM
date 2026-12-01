"""The discrete potential Pi_h of R12 (R12r 4; proposal 4 — level B) and its separated (N = 1) evaluation.

Scaling (level V): lengths / a (x in [0, 1], y in [0, lam]; u, v, w, z, t divided by a), stresses / E_0 (E_0 = sigma_s / e_s), energy
/ (E_0 a^3), load q / E_0. The law in these units: sigma_i = e_s (1 - exp(-e/e_s)), E_s = secant_ratio(e/e_s) (R11 ExpLaw, reused),
W_I(e) = e_s^2 (x + expm1(-x)), x = e/e_s. Then q_bar = q a^4/(E_0 t^4) = q_hat / t_hat^4 and w/t = w_hat / t_hat.

Discrete scheme (all strain components at the same points, positive weights — condition C2):
- 2 x 2 Gauss points per cell, weight h_x h_y / 4;
- u, v: Q1 from their nodal values; node sets — IMM: interior nodes for both; M1: u on x-nodes 0..n_x (normal displacement free
  at x = 0, a), y-nodes 1..n_y-1 (u_t = 0 at y = 0, b); v transposed;
- w: interior nodes; w_x, w_y from its Q1 interpolant; kappa_x, kappa_y — Q1 interpolation of the nodal second differences K_x w,
  K_y w with the ghost rule of the bending condition (odd SS, even CC; R10 4.1); w_xy — the cell difference D+x D+y w;
- thickness: composite Gauss-Legendre, 2 layers (split at z = 0) x n_z points;
- load: trapezoid weights at the interior w nodes.

With N = 1 every Gauss-point quantity is an outer product of an x-vector and a y-vector: q = (A_x X)_i (B_y Y)_j. A half-step
fixes one factor of every field; the derivatives of every strain component with respect to the free factors are then
"coefficient array (gp) x 1D operator", so the restricted gradient and Hessian are assembled with 1D operators only (the exact
restriction of the 2D derivatives: checked against the 2D reference in the tests).
"""

import math

import numpy as np
import scipy.sparse as sp

from kkvim.nonlinear.material import secant_ratio

C = (4.0 / 3.0) * np.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 0.25]])  # R12-1
SERIES_W = 1e-3   # below x = 1e-3 the potential uses its series (truncation x^6/720 relative to x^2/2 < 1e-15; level V)
G = 0.5 / math.sqrt(3.0)

# gp quantity -> (x kind, y kind): the x-part and the y-part of its outer product
QTY = {"u_x": ("der", "val"), "u_y": ("val", "der"), "v_x": ("der", "val"), "v_y": ("val", "der"),
       "w_x": ("der", "val"), "w_y": ("val", "der"), "kx": ("kk", "val"), "ky": ("val", "kk"), "kxy": ("cc", "cc")}
FIELD_OF = {"u_x": "u", "u_y": "u", "v_x": "v", "v_y": "v", "w_x": "w", "w_y": "w", "kx": "w", "ky": "w", "kxy": "w"}


def law_W(e, e_s):
    """W_I(e) in the scaled units: e_s^2 (x + expm1(-x)), series below SERIES_W."""
    x = np.asarray(e, dtype=float) / e_s
    out = np.empty_like(x)
    small = x < SERIES_W
    xs = x[small]
    out[small] = xs * xs * (0.5 - xs * (1.0 / 6.0 - xs * (1.0 / 24.0 - xs / 120.0)))
    xl = x[~small]
    out[~small] = xl + np.expm1(-xl)
    return e_s * e_s * out


def law_sigma(e, e_s):
    return e_s * -np.expm1(-np.asarray(e, dtype=float) / e_s)


def thickness_rule(t, n_z, layers=2):
    zq, wz = np.polynomial.legendre.leggauss(n_z)
    edges = np.linspace(-0.5 * t, 0.5 * t, layers + 1)
    z = np.concatenate([0.5 * (hi - lo) * zq + 0.5 * (hi + lo) for lo, hi in zip(edges[:-1], edges[1:])])
    w = np.concatenate([0.5 * (hi - lo) * wz for lo, hi in zip(edges[:-1], edges[1:])])
    return z, w


def _q1(n, h):
    V = np.zeros((2 * n, n + 1))
    D = np.zeros((2 * n, n + 1))
    Cc = np.zeros((2 * n, n + 1))
    for c in range(n):
        for k, xi in enumerate((0.5 - G, 0.5 + G)):
            r = 2 * c + k
            V[r, c], V[r, c + 1] = 1 - xi, xi
            D[r, c], D[r, c + 1] = -1.0 / h, 1.0 / h
            Cc[r, c], Cc[r, c + 1] = -1.0 / h, 1.0 / h
    return V, D, Cc


def _second(n, h, ghost):
    """(n + 1) x (n - 1): second difference at all nodes of a field that vanishes at the ends; ghost odd (SS) / even (CC)."""
    K = np.zeros((n + 1, n - 1))
    for i in range(1, n):
        K[i, i - 1] = -2.0 / h**2
        if i - 2 >= 0:
            K[i, i - 2] = 1.0 / h**2
        if i <= n - 2:
            K[i, i] = 1.0 / h**2
    if ghost == "even":
        K[0, 0] = 2.0 / h**2
        K[n, n - 2] = 2.0 / h**2
    return K


def _select(n, idx):
    S = np.zeros((n + 1, len(idx)))
    S[idx, np.arange(len(idx))] = 1.0
    return S


class Discrete:
    def __init__(self, nx, ny, lam, t, e_s, w_ghost, membrane, n_z=6, layers=2, elastic=False, geometric=True):
        self.nx, self.ny, self.lam, self.t, self.e_s = nx, ny, lam, t, e_s
        self.hx, self.hy = 1.0 / nx, lam / ny
        self.w_ghost, self.membrane, self.n_z, self.layers = w_ghost, membrane, n_z, layers
        self.elastic, self.geometric = elastic, geometric
        self.z, self.wz = thickness_rule(t, n_z, layers)
        if membrane == "M1":
            sets = {"u": (np.arange(0, nx + 1), np.arange(1, ny)), "v": (np.arange(1, nx), np.arange(0, ny + 1))}
        elif membrane == "IMM":
            sets = {"u": (np.arange(1, nx), np.arange(1, ny)), "v": (np.arange(1, nx), np.arange(1, ny))}
        else:
            raise ValueError(f"membrane condition {membrane!r}")
        sets["w"] = (np.arange(1, nx), np.arange(1, ny))
        self.sets = sets
        Vx, Dx, Cx = _q1(nx, self.hx)
        Vy, Dy, Cy = _q1(ny, self.hy)
        Kx, Ky = _second(nx, self.hx, w_ghost), _second(ny, self.hy, w_ghost)
        self.ops = {}
        for f, (ix, iy) in sets.items():
            Sx, Sy = _select(nx, ix), _select(ny, iy)
            self.ops[f] = {"x": {"val": Vx @ Sx, "der": Dx @ Sx}, "y": {"val": Vy @ Sy, "der": Dy @ Sy}}
        self.ops["w"]["x"].update({"kk": Vx @ Kx, "cc": Cx @ _select(nx, sets["w"][0])})
        self.ops["w"]["y"].update({"kk": Vy @ Ky, "cc": Cy @ _select(ny, sets["w"][1])})
        for f in self.ops:
            for ax in ("x", "y"):
                self.ops[f][ax] = {k: sp.csr_matrix(v) for k, v in self.ops[f][ax].items()}
        self.omega = (self.hx / 2) * (self.hy / 2)        # every Gauss point (C2: positive)
        self.fx, self.fy = np.full(nx - 1, self.hx), np.full(ny - 1, self.hy)
        self.sizes = {f: (len(ix), len(iy)) for f, (ix, iy) in sets.items()}
        self.xg = np.repeat(np.arange(nx) * self.hx, 2) + np.tile((0.5 - G, 0.5 + G), nx) * self.hx
        self.yg = np.repeat(np.arange(ny) * self.hy, 2) + np.tile((0.5 - G, 0.5 + G), ny) * self.hy

    # ------------------------------------------------------------------------------------------------- gp quantities
    def parts(self, fac, which, axis):
        """{kind: vector} of the 1D parts of a field along ``axis`` from its factor on that axis."""
        f = fac[which][0 if axis == "x" else 1]
        return {k: op @ f for k, op in self.ops[which][axis].items()}

    def quantities(self, fac):
        """All gp quantities (2 n_x x 2 n_y arrays) of a separated state."""
        px = {f: self.parts(fac, f, "x") for f in fac}
        py = {f: self.parts(fac, f, "y") for f in fac}
        return {q: np.outer(px[FIELD_OF[q]][kx], py[FIELD_OF[q]][ky]) for q, (kx, ky) in QTY.items()}

    def strains(self, Q):
        wx, wy = (Q["w_x"], Q["w_y"]) if self.geometric else (0 * Q["w_x"], 0 * Q["w_y"])
        e0 = (Q["u_x"] + 0.5 * wx * wx, Q["v_y"] + 0.5 * wy * wy, Q["u_y"] + Q["v_x"] + wx * wy)
        ka = (-Q["kx"], -Q["ky"], -2.0 * Q["kxy"])
        return e0, ka

    def eps_z(self, e0, ka):
        """eps at every (gp, z): array (3, 2nx, 2ny, nz)."""
        z = self.z
        return np.stack([e0[c][..., None] + z * ka[c][..., None] for c in range(3)])

    def intensity(self, eps):
        q = (C[0, 0] * eps[0] * eps[0] + 2 * C[0, 1] * eps[0] * eps[1] + C[1, 1] * eps[1] * eps[1] + C[2, 2] * eps[2] * eps[2])
        return np.sqrt(np.maximum(q, 0.0))

    def secant(self, fac):
        """Ebar(gp, z) = E_s(e_i)/E_0 at the current state (C3: exactly at the same points, no relaxation)."""
        if self.elastic:
            return np.ones((2 * self.nx, 2 * self.ny, len(self.z)))
        e0, ka = self.strains(self.quantities(fac))
        return secant_ratio(self.intensity(self.eps_z(e0, ka)) / self.e_s)

    def through(self, Ebar):
        """A, B, D (gp arrays) of the frozen secant problem: sum_z w_z Ebar (1, z, z^2)."""
        return Ebar @ self.wz, Ebar @ (self.wz * self.z), Ebar @ (self.wz * self.z * self.z)

    def load_work(self, fac, q):
        X, Y = fac["w"]
        return q * float(self.fx @ X) * float(self.fy @ Y)

    def frozen_energy(self, fac, q, ABD, with_bound=False):
        """Pi_s(z; Ebar) = sum omega [A/2 e0'Ce0 + B e0'Ck + D/2 k'Ck] - q f'w (R12r 5.1); and the sum of |terms| (rounding model)."""
        A, B, D = ABD
        e0, ka = self.strains(self.quantities(fac))
        dens = 0.5 * A * _quad(e0, e0) + B * _quad(e0, ka) + 0.5 * D * _quad(ka, ka)
        load = self.load_work(fac, q)
        val = float(self.omega * dens.sum() - load)
        if with_bound:
            return val, float(self.omega * np.abs(dens).sum() + abs(load))
        return val

    def true_energy(self, fac, q, with_bound=False):
        """Pi_h = sum omega sum_z w_z W_I(e_i) - q f'w (R12-2 discrete); W_I >= 0."""
        e0, ka = self.strains(self.quantities(fac))
        e = self.intensity(self.eps_z(e0, ka))
        W = 0.5 * e * e if self.elastic else law_W(e, self.e_s)
        inner = float(self.omega * (W @ self.wz).sum())
        load = self.load_work(fac, q)
        if with_bound:
            return inner - load, inner + abs(load)
        return inner - load

    def resultants(self, fac, ABD):
        """N, M (3 tuples of gp arrays) of the frozen secant problem: N = C (A e0 + B k), M = C (B e0 + D k)."""
        A, B, D = ABD
        e0, ka = self.strains(self.quantities(fac))
        a = [A * e0[c] + B * ka[c] for c in range(3)]
        b = [B * e0[c] + D * ka[c] for c in range(3)]
        N = tuple(sum(C[c, d] * a[d] for d in range(3)) for c in range(3))
        M = tuple(sum(C[c, d] * b[d] for d in range(3)) for c in range(3))
        return N, M, e0, ka

    # ------------------------------------------------------------------------------------------------- half-step pieces
    def derivative_terms(self, fac, direction):
        """For each strain component c (0..5: e0 x, y, xy; kappa x, y, xy) the list of (field, coef, op): d s_c / d Y_f (direction
        Y) or d s_c / d X_f (direction X) = coef (gp array, oriented with the FIXED axis first) x op (sparse, along the free axis)."""
        fixed_axis, free_axis = ("x", "y") if direction == "Y" else ("y", "x")
        Q = self.quantities(fac)
        if direction == "X":
            Q = {k: v.T for k, v in Q.items()}
        fixed = {f: self.parts(fac, f, fixed_axis) for f in fac}
        ops = self.ops
        geo = 1.0 if self.geometric else 0.0

        def part(q):
            kx, ky = QTY[q]
            fk, ok = (kx, ky) if direction == "Y" else (ky, kx)
            f = FIELD_OF[q]
            return f, fixed[f][fk], ops[f][free_axis][ok]
        T = {c: [] for c in range(6)}
        for c, q in ((0, "u_x"), (1, "v_y"), (2, "u_y"), (2, "v_x")):
            f, vec, op = part(q)
            T[c].append((f, vec[:, None], op))
        f, vx, opx = part("w_x")
        _, vy, opy = part("w_y")
        T[0].append(("w", geo * Q["w_x"] * vx[:, None], opx))
        T[1].append(("w", geo * Q["w_y"] * vy[:, None], opy))
        T[2].append(("w", geo * Q["w_y"] * vx[:, None], opx))
        T[2].append(("w", geo * Q["w_x"] * vy[:, None], opy))
        for c, q, s in ((3, "kx", -1.0), (4, "ky", -1.0), (5, "kxy", -2.0)):
            _, vec, op = part(q)
            T[c].append(("w", s * vec[:, None], op))
        return T, Q, (vx, opx, vy, opy)

    def restricted(self, fac, direction, q, ABD, hessian=True):
        """Gradient (dict field -> vector) and Hessian (dict (f, g) -> matrix) of Pi_s restricted to the free factors of
        ``direction``; exact derivatives of the discrete potential (1D assembly)."""
        A, B, D = ABD
        if direction == "X":
            A, B, D = A.T, B.T, D.T
        T, Q, (vx, opx, vy, opy) = self.derivative_terms(fac, direction)
        e0, ka = self.strains(Q)
        s = list(e0) + list(ka)
        Cs = [[C[c % 3, d % 3] * (A if c < 3 and d < 3 else (D if c >= 3 and d >= 3 else B)) for d in range(6)] for c in range(6)]
        R = [self.omega * sum(Cs[c][d] * s[d] for d in range(6)) for c in range(6)]   # omega (N, M)
        grad = {f: 0.0 for f in fac}
        for c in range(6):
            for f, coef, op in T[c]:
                grad[f] = grad[f] + op.T @ (R[c] * coef).sum(axis=0)
        Xw, Yw = fac["w"]
        if direction == "Y":
            grad["w"] = grad["w"] - q * float(self.fx @ Xw) * self.fy
        else:
            grad["w"] = grad["w"] - q * float(self.fy @ Yw) * self.fx
        if not hessian:
            return grad, None
        # group the terms by their 1D operator: weight vectors of every operator pair, then one sparse product per pair
        flat = [(c, f, coef, op) for c in range(6) for f, coef, op in T[c]]
        keys, opindex = [], {}
        for _, f, _, op in flat:
            if id(op) not in opindex:
                opindex[id(op)] = len(keys)
                keys.append((f, op))
        n_free = self.ny * 2 if direction == "Y" else self.nx * 2
        Wp = {}
        for i, (ca, _, cfa, opa) in enumerate(flat):
            for j in range(i, len(flat)):
                cb, _, cfb, opb = flat[j]
                w = (self.omega * Cs[ca][cb] * cfa * cfb).sum(axis=0)
                ka, kb = opindex[id(opa)], opindex[id(opb)]
                Wp[(ka, kb)] = Wp.get((ka, kb), np.zeros(n_free)) + w
                if j != i:
                    Wp[(kb, ka)] = Wp.get((kb, ka), np.zeros(n_free)) + w
        if self.geometric:
            N = R[:3]     # omega N
            kx_, ky_ = opindex[id(opx)], opindex[id(opy)]
            for (ca, ka), (cb, kb), Nk in (((vx, kx_), (vx, kx_), N[0]), ((vy, ky_), (vy, ky_), N[1]), ((vx, kx_), (vy, ky_), N[2]),
                                           ((vy, ky_), (vx, kx_), N[2])):
                w = (Nk * ca[:, None] * cb[:, None]).sum(axis=0)
                Wp[(ka, kb)] = Wp.get((ka, kb), np.zeros(n_free)) + w
        H = {(f, g): 0 for f in fac for g in fac}
        for (ka, kb), w in Wp.items():
            (fa, opa), (fb, opb) = keys[ka], keys[kb]
            H[(fa, fb)] = H[(fa, fb)] + opa.T @ sp.diags(w) @ opb
        for k, v in H.items():
            if isinstance(v, int):
                H[k] = sp.csr_matrix((len(grad[k[0]]), len(grad[k[1]])))
        return grad, H

    def full_gradient(self, fac, q, ABD):
        """The 2D gradient of Pi_s(.; Ebar) with respect to all nodal unknowns (arrays per field, x index first); with Ebar = E_s(z)
        it is the gradient of Pi_h (R12r 5.3, consistency). Diagnostic of the N = 1 method error (full 2D residual)."""
        A, B, D = ABD
        Q = self.quantities(fac)
        e0, ka = self.strains(Q)
        s = list(e0) + list(ka)
        Cs = [[C[c % 3, d % 3] * (A if c < 3 and d < 3 else (D if c >= 3 and d >= 3 else B)) for d in range(6)] for c in range(6)]
        R = [self.omega * sum(Cs[c][d] * s[d] for d in range(6)) for c in range(6)]
        geo = 1.0 if self.geometric else 0.0
        terms = {0: [("u", "der", "val", 1.0), ("w", "der", "val", geo * Q["w_x"])], 1: [("v", "val", "der", 1.0), ("w", "val", "der", geo * Q["w_y"])],
                 2: [("u", "val", "der", 1.0), ("v", "der", "val", 1.0), ("w", "der", "val", geo * Q["w_y"]), ("w", "val", "der", geo * Q["w_x"])],
                 3: [("w", "kk", "val", -1.0)], 4: [("w", "val", "kk", -1.0)], 5: [("w", "cc", "cc", -2.0)]}
        g = {f: np.zeros(self.sizes[f]) for f in FIELD_OF.values()}
        for c, lst in terms.items():
            for f, kx, ky, coef in lst:
                g[f] += self.ops[f]["x"][kx].T @ ((R[c] * coef) @ self.ops[f]["y"][ky].toarray())
        g["w"] -= q * np.outer(self.fx, self.fy)
        return g

    def default_factor(self, field, axis):
        """Admissible nonzero default factor of a field on an axis (start and zero-factor replacement): compatible with the essential
        conditions of the field and with the double mirror symmetry (u odd in x, even in y; v the mirror; w even in both)."""
        idx = self.sets[field][0 if axis == "x" else 1]
        n, L = (self.nx, 1.0) if axis == "x" else (self.ny, self.lam)
        s = idx / n
        if field == "w":
            v = np.sin(np.pi * s)
            return v * v if self.w_ghost == "even" else v
        odd_axis = "x" if field == "u" else "y"
        if axis == odd_axis:   # the displacement component along this axis: odd about the middle
            return np.cos(np.pi * s) if self.membrane == "M1" else np.sin(2 * np.pi * s)
        return np.sin(np.pi * s)


def _quad(a, b):
    return (C[0, 0] * a[0] * b[0] + C[0, 1] * (a[0] * b[1] + a[1] * b[0]) + C[1, 1] * a[1] * b[1] + C[2, 2] * a[2] * b[2])
