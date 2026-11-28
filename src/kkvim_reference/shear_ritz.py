"""Independent Ritz references of the clamped (CC) plate for R8 (FSDT), R9 (TSDT) and Kirchhoff (D-072). Does not import kkvim.

Continuous energies (review R8 3.3, R9 3.4; Kirchhoff MATH_SPEC): the same models, another discretization. Basis per direction
on (0, L): Legendre polynomials P_k(2 xi - 1) times a boundary factor — xi(1 - xi) for a field with value zero at the edge
(FSDT w, psi; TSDT psi), xi^2 (1 - xi)^2 for a field with zero value and normal derivative (TSDT w, Kirchhoff w) — review R9 6
R9-E3 (``w: x^2 (1 - x)^2 P_k``). The load is uniform and symmetric, so only the parity-matched polynomials are used (w even in
x and y; psi_x odd in x, even in y; psi_y even in x, odd in y); p is the number of polynomials per direction before the parity
selection. Each 1D basis is orthonormalised by the Cholesky factor of its Gram matrix (same span, better conditioning).
Integrals: Gauss–Legendre on (0, L), exact for these polynomial integrands.

Reviewed values: FSDT CC (kappa^2 = 5/6, nu = 0.3) 100 w D/(q a^4) = 0.2172 / 0.1505 / 0.1327 (L-045; a/t = 5, 10, 20);
TSDT CC a/t = 10, p = 40: w D/(q a^4) = 1.4979452e-3 (Literature T2; p = 30/40 within 5e-6).
"""

import numpy as np
import scipy.linalg as sla
from numpy.polynomial import legendre as L

K11, K1W, KWW, KS = 17 / 315, -8 / 315, 1 / 252, 8 / 15


def basis(length, p, parity, power, nq):
    """Values and derivatives 0..2 of the orthonormalised 1D basis at the Gauss points, at the centre, weights."""
    xg, wg = L.leggauss(nq)
    x = 0.5 * length * (xg + 1)
    w = 0.5 * length * wg
    ks = [k for k in range(p) if k % 2 == parity]

    def raw(xv):
        s = 2 * xv / length - 1
        out = []
        for k in ks:
            c = np.zeros(k + 1)
            c[k] = 1
            pk = L.legval(s, c)
            d1 = L.legval(s, L.legder(c, 1)) * 2 / length
            d2 = L.legval(s, L.legder(c, 2)) * 4 / length ** 2
            out.append((pk, d1, d2))
        u = xv / length
        g0 = (u * (1 - u)) ** power
        if power == 1:
            g1 = (1 - 2 * u) / length
            g2 = -2 / length ** 2 + 0 * u
        else:
            g1 = 2 * u * (1 - u) * (1 - 2 * u) / length
            g2 = (2 * (1 - 2 * u) ** 2 - 4 * u * (1 - u)) / length ** 2
        B = [np.array([g0 * pk for pk, _, _ in out]), np.array([g1 * pk + g0 * d1 for pk, d1, _ in out]),
             np.array([g2 * pk + 2 * g1 * d1 + g0 * d2 for pk, d1, d2 in out])]
        return B

    B = raw(x)
    gram = sum((Bd * w) @ Bd.T for Bd in B[:power + 1])
    Lc = np.linalg.cholesky(gram)
    T = np.linalg.inv(Lc)
    Bc = raw(np.array([length / 2]))
    return {"d": [T @ Bd for Bd in B], "centre": T @ Bc[0][:, 0], "w": w, "size": len(ks)}


def energy_terms(theory, t, E, nu, kappa2):
    G, Eb, D = E / (2 * (1 + nu)), E / (1 - nu ** 2), E * t ** 3 / (12 * (1 - nu ** 2))
    if theory == "kirch":
        kxx = [("w", 2, 0, 1.0)]
        kyy = [("w", 0, 2, 1.0)]
        kxy = [("w", 1, 1, 1.0)]
        return [(D, kxx, kxx), (D, kyy, kyy), (2 * nu * D, kxx, kyy), (2 * (1 - nu) * D, kxy, kxy)]
    k1 = {"xx": [("px", 1, 0, 1.0)], "yy": [("py", 0, 1, 1.0)], "xy": [("px", 0, 1, 1.0), ("py", 1, 0, 1.0)]}
    gx = [("px", 0, 0, 1.0), ("w", 1, 0, 1.0)]
    gy = [("py", 0, 0, 1.0), ("w", 0, 1, 1.0)]
    if theory == "fsdt":
        S = kappa2 * G * t
        return [(D, k1["xx"], k1["xx"]), (D, k1["yy"], k1["yy"]), (2 * nu * D, k1["xx"], k1["yy"]),
                (D * (1 - nu) / 2, k1["xy"], k1["xy"]), (S, gx, gx), (S, gy, gy)]
    kw = {"xx": [("w", 2, 0, 1.0)], "yy": [("w", 0, 2, 1.0)], "xy": [("w", 1, 1, 2.0)]}
    out = []
    for c, P, Q in ((K11, k1, k1), (K1W, k1, kw), (KWW, kw, kw)):
        s = t ** 3 * c * Eb
        out += [(s, P["xx"], Q["xx"]), (s, P["yy"], Q["yy"]), (s * nu, P["xx"], Q["yy"]), (s * nu, P["yy"], Q["xx"]),
                (s * (1 - nu) / 2, P["xy"], Q["xy"])]
    S = KS * G * t
    return out + [(S, gx, gx), (S, gy, gy)]


def solve_cc(theory, a=1.0, b=1.0, t=0.1, E=1.0, nu=0.3, q=1.0, kappa2=5 / 6, p=30):
    fields = ["w"] if theory == "kirch" else ["w", "px", "py"]
    power_w = 2 if theory in ("tsdt", "kirch") else 1
    nq = p + 8
    par = {"w": (0, 0), "px": (1, 0), "py": (0, 1)}
    bx = {f: basis(a, p, par[f][0], power_w if f == "w" else 1, nq) for f in fields}
    by = {f: basis(b, p, par[f][1], power_w if f == "w" else 1, nq) for f in fields}
    size = {f: bx[f]["size"] * by[f]["size"] for f in fields}
    off, o = {}, 0
    for f in fields:
        off[f] = o
        o += size[f]
    K = np.zeros((o, o))
    for c, P, Q in energy_terms(theory, t, E, nu, kappa2):
        for f, dxa, dya, ca in P:
            for g, dxb, dyb, cb in Q:
                Mx = (bx[f]["d"][dxa] * bx[f]["w"]) @ bx[g]["d"][dxb].T
                My = (by[f]["d"][dya] * by[f]["w"]) @ by[g]["d"][dyb].T
                blk = 0.5 * c * ca * cb * np.kron(Mx, My)
                K[off[f]:off[f] + size[f], off[g]:off[g] + size[g]] += blk
                K[off[g]:off[g] + size[g], off[f]:off[f] + size[f]] += blk.T
    F = np.zeros(o)
    F[off["w"]:off["w"] + size["w"]] = q * np.kron(bx["w"]["d"][0] @ bx["w"]["w"], by["w"]["d"][0] @ by["w"]["w"])
    cf = sla.cho_factor(0.5 * (K + K.T), lower=True)
    u = sla.cho_solve(cf, F)
    wc = float(np.kron(bx["w"]["centre"], by["w"]["centre"]) @ u[off["w"]:off["w"] + size["w"]])
    D = E * t ** 3 / (12 * (1 - nu ** 2))
    return {"w": wc, "w_bar": wc * D / (q * a ** 4), "energy": 0.5 * float(u @ K @ u) - float(F @ u), "dofs": o,
            "meta": {"theory": theory, "bc": "CC", "load": "uniform", "p": p, "kappa2": kappa2 if theory == "fsdt" else None,
                     "point": [a / 2, b / 2], "source": "own Ritz (Legendre x boundary factor)", "normalisation": "w_bar = w D/(q a^4)"}}


def converged_cc(theory, p_pair=(30, 40), **kw):
    """Two values of p and their relative difference (the self-consistency of this reference; no tolerance is applied here)."""
    r1, r2 = solve_cc(theory, p=p_pair[0], **kw), solve_cc(theory, p=p_pair[1], **kw)
    return {"w": r2["w"], "w_bar": r2["w_bar"], "p": list(p_pair), "w_bar_low_p": r1["w_bar"],
            "p_difference": abs(r2["w"] - r1["w"]) / abs(r2["w"]), "meta": r2["meta"]}

