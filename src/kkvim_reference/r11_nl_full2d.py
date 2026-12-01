"""Full two-dimensional MPPU of the same discrete nonlinear problem as R11 CCCC N = 1 (review R11, 8.4; QA role "Reference").
Does not import kkvim (D-028); own code: own difference operators, own 2D assembly, J(P) by Gauss-Legendre quadrature over the
thickness (not the closed form of the solver), sparse LU of the full frozen operator.

Discrete problem (review 5.2-5.3, variant E): R(w) = H_{J(w)} w - F = 0, H_J the Hessian of
    Pi_J(w) = 1/2 sum_nodes Wx Wy J_n [(Kx w)^2 + (Ky w)^2 + (Kx w)(Ky w)] + 1/2 sum_cells hx hy J_c (Dx+ Dy+ w)^2 - q hx hy sum w,
J_n, J_c = c_J int E_s(e_i(z)) z^2 dz at P_n (nodes, kxy averaged over the adjacent cells), P_c (cells, kx, ky averaged over the
corner nodes), e_i = (2|z|/sqrt 3) sqrt(P), law sigma_s (1 - exp(-e/e_s)), c_J = 4/3.

Outer iteration w^(k+1) = H_{J(w^(k))}^{-1} F (the secant MPPU of Birger 2°) with warm starts over the load levels. Agreement of the
N = 1 solver with this reference checks the implementation of the same discrete equations (and measures the N = 1 method error);
it does not check the continuum accuracy (D-025; review 8.3, PR-4).

``evaluate`` recomputes, from the saved factors X, Y of the solver, the quantities of the stop 6.1-8b (projected residuals with J(w))
and the full 2D residual, independently of the solver.

    python -m kkvim_reference.r11_nl_full2d --package DIR [--out FILE]   (reads a saved R11 package; writes a JSON comparison)
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

C_J = 4.0 / 3.0
_GZ, _GW = np.polynomial.legendre.leggauss(64)
CONTRACT = "kkvim-r11-full2d/1"


# --- material and thickness --------------------------------------------------------------------------------------------------

def secant(e, sigma_s, e_s):
    x = np.asarray(e, dtype=float) / e_s
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(x < 1e-6, 1.0 - x / 2.0 + x * x / 6.0, -np.expm1(-x) / np.where(x == 0.0, 1.0, x))
    return sigma_s / e_s * r


def stiffness_quadrature(P, t, sigma_s, e_s, c_J=C_J):
    """c_J * 2 int_0^{t/2} E_s(2 z sqrt(P)/sqrt 3) z^2 dz by 64-point Gauss-Legendre (the integrand is smooth in z)."""
    P = np.asarray(P, dtype=float)
    z = 0.25 * t * (_GZ + 1.0)
    wz = 0.25 * t * _GW
    c = 2.0 * np.sqrt(np.maximum(P, 0.0)) / math.sqrt(3.0)
    e = c[..., None] * z
    return c_J * 2.0 * np.sum(wz * secant(e, sigma_s, e_s) * z * z, axis=-1)


# --- operators ----------------------------------------------------------------------------------------------------------------

def operators(length, n):
    """hat-L (nodes 0..n, reflection), embedding, cell differences, trapezoid weights; unknowns: inner nodes 1..n-1."""
    h = length / n
    m = n - 1
    K = sp.lil_matrix((n + 1, m))
    E = sp.lil_matrix((n + 1, m))
    for node in range(1, n):
        col = node - 1
        E[node, col] = 1.0
        K[node, col] = -2.0 / h**2
        if col - 1 >= 0:
            K[node, col - 1] = 1.0 / h**2
        if col + 1 < m:
            K[node, col + 1] = 1.0 / h**2
    K[0, 0] = 2.0 / h**2
    K[n, m - 1] = 2.0 / h**2
    D = sp.lil_matrix((n, m))
    for cell in range(n):
        if cell < m:
            D[cell, cell] = 1.0 / h
        if cell >= 1:
            D[cell, cell - 1] = -1.0 / h
    W = np.full(n + 1, h)
    W[[0, n]] = h / 2.0
    return {"K": K.tocsr(), "E": E.tocsr(), "D": D.tocsr(), "W": W, "h": h, "n": n}


class Plate:
    def __init__(self, a, b, t, sigma_s, e_s, n_x, n_y, c_J=C_J):
        self.a, self.b, self.t, self.sigma_s, self.e_s, self.c_J = float(a), float(b), float(t), float(sigma_s), float(e_s), c_J
        self.ox, self.oy = operators(a, n_x), operators(b, n_y)
        ox, oy = self.ox, self.oy
        self.Kx, self.Ky = sp.kron(ox["K"], oy["E"]).tocsr(), sp.kron(ox["E"], oy["K"]).tocsr()
        self.Dxy = sp.kron(ox["D"], oy["D"]).tocsr()
        self.Wn = np.outer(ox["W"], oy["W"]).ravel()
        self.hxhy = ox["h"] * oy["h"]
        self.J0 = c_J * sigma_s / e_s * t**3 / 12.0
        self.shape_n = (n_x + 1, n_y + 1)
        self.shape_c = (n_x, n_y)
        self.m = (n_x - 1) * (n_y - 1)

    def hessian(self, Jn, Jc):
        Wn = sp.diags(self.Wn * Jn.ravel())
        Wc = sp.diags(self.hxhy * Jc.ravel())
        Kx, Ky = self.Kx, self.Ky
        return (Kx.T @ Wn @ Kx + Ky.T @ Wn @ Ky + 0.5 * (Kx.T @ Wn @ Ky + Ky.T @ Wn @ Kx) + self.Dxy.T @ Wc @ self.Dxy).tocsc()

    def load(self, q):
        return np.full(self.m, q * self.hxhy)

    def invariants(self, w):
        kx = (self.Kx @ w).reshape(self.shape_n)
        ky = (self.Ky @ w).reshape(self.shape_n)
        kc = (self.Dxy @ w).reshape(self.shape_c)
        nx, ny = self.shape_c
        acc, cnt = np.zeros(self.shape_n), np.zeros(self.shape_n)
        for di in (0, 1):
            for dj in (0, 1):
                acc[di:di + nx, dj:dj + ny] += kc
                cnt[di:di + nx, dj:dj + ny] += 1.0
        kn = acc / cnt
        Pn = kx**2 + kx * ky + ky**2 + kn**2

        def av(f):
            return 0.25 * (f[:-1, :-1] + f[1:, :-1] + f[:-1, 1:] + f[1:, 1:])

        Pc = av(kx) ** 2 + av(kx) * av(ky) + av(ky) ** 2 + kc**2
        return Pn, Pc

    def stiffness(self, w):
        Pn, Pc = self.invariants(w)
        return (stiffness_quadrature(Pn, self.t, self.sigma_s, self.e_s, self.c_J),
                stiffness_quadrature(Pc, self.t, self.sigma_s, self.e_s, self.c_J), Pn, Pc)


def solve_level(plate: Plate, q, Jn, Jc, w_start=None, tol=1e-11, k_max=2000):
    """Secant MPPU at one load: until the contraction estimate delta rho/(1 - rho) <= tol (rho: median of the last three ratios)."""
    F = plate.load(q)
    w_prev = w_start
    deltas = []
    for k in range(1, k_max + 1):
        w = spla.splu(plate.hessian(Jn, Jc)).solve(F)
        Jn, Jc, Pn, Pc = plate.stiffness(w)
        if w_prev is not None:
            deltas.append(float(np.max(np.abs(w - w_prev)) / np.max(np.abs(w))))
            ratios = [deltas[i] / deltas[i - 1] for i in range(1, len(deltas)) if deltas[i - 1] > 0]
            rho = float(np.median(ratios[-3:])) if len(ratios) >= 3 else None
            if rho is not None and rho < 1 and deltas[-1] * rho / (1 - rho) <= tol:
                break
            if deltas[-1] == 0.0:
                break
        w_prev = w
    r = plate.hessian(Jn, Jc) @ w - F
    return {"w": w, "Jn": Jn, "Jc": Jc, "Pn": Pn, "Pc": Pc, "iterations": k, "deltas": deltas,
            "residual": float(np.linalg.norm(r) / np.linalg.norm(F)), "converged": k < k_max}


def load_path(a, b, t, sigma_s, e_s, q_levels, n_x, n_y, tol=1e-11):
    """All levels with warm starts (variant B); centre deflection and fields per level."""
    plate = Plate(a, b, t, sigma_s, e_s, n_x, n_y)
    Jn, Jc = np.full(plate.shape_n, plate.J0), np.full(plate.shape_c, plate.J0)
    w = None
    out = []
    for q in q_levels:
        level = solve_level(plate, q, Jn, Jc, w, tol)
        w, Jn, Jc = level["w"], level["Jn"], level["Jc"]
        full = np.zeros(plate.shape_n)
        full[1:-1, 1:-1] = w.reshape(n_x - 1, n_y - 1)
        level["field"] = full
        level["w_centre"] = float(full[n_x // 2, n_y // 2]) if n_x % 2 == 0 and n_y % 2 == 0 else None
        level["q"] = q
        out.append(level)
    return plate, out


def evaluate(plate: Plate, q, X, Y):
    """Independent stop quantities of a saved N = 1 result w = X ⊗ Y: projected residuals with J(w) and the full 2D residual."""
    w = np.outer(X, Y).ravel()
    Jn, Jc, Pn, Pc = plate.stiffness(w)
    H = plate.hessian(Jn, Jc)
    F = plate.load(q)
    r = (H @ w - F).reshape(X.size, Y.size)
    Fm = F.reshape(X.size, Y.size)
    rY = float(np.linalg.norm(X @ r) / np.linalg.norm(X @ Fm))
    rX = float(np.linalg.norm(r @ Y) / np.linalg.norm(Fm @ Y))
    return {"residual_Y": rY, "residual_X": rX, "full_residual": float(np.linalg.norm(r) / np.linalg.norm(F)),
            "J_nodes": Jn, "J_cells": Jc, "P_nodes": Pn,
            "e_max_over_e_s": plate.t / math.sqrt(3.0) * math.sqrt(max(Pn.max(), Pc.max())) / plate.e_s}


# --- comparison with a saved package (command line) ---------------------------------------------------------------------------

def read_factors(path: Path):
    """(X, Y) of a factors_<level>.csv of an R11 package (columns factor, index, value; '#' comment lines)."""
    values = {"X": {}, "Y": {}}
    with open(path, encoding="utf-8") as f:
        rows = list(csv.reader(line for line in f if not line.startswith("#")))
    for factor, index, value in rows[1:]:
        values[factor][int(index)] = float(value)
    return np.array([values["X"][k] for k in sorted(values["X"])]), np.array([values["Y"][k] for k in sorted(values["Y"])])


def compare_package(folder, tol=1e-11) -> dict:
    """Read result.json and factors_<l>.csv of an R11 package; compute the full 2D reference and the independent N = 1 quantities."""
    folder = Path(folder)
    doc = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    inp = {k: doc["input"][k]["value"] if isinstance(doc["input"][k], dict) else doc["input"][k] for k in doc["input"]}
    levels = [lv for lv in doc["levels"] if lv["accepted"]]
    qs = [lv["q"] for lv in levels]
    plate, ref = load_path(inp["a"], inp["b"], inp["t"], inp["sigma_s"], inp["e_s"], qs, inp["n_x"], inp["n_y"], tol)
    rows = []
    for lv, rl in zip(levels, ref):
        X, Y = read_factors(folder / lv["files"]["factors"])
        ev = evaluate(plate, lv["q"], X, Y)
        w1 = np.zeros(plate.shape_n)
        w1[1:-1, 1:-1] = np.outer(X, Y)
        diff = float(np.max(np.abs(w1 - rl["field"])) / np.max(np.abs(rl["field"])))
        rows.append({"level": lv["level"], "q": lv["q"], "w_centre_full2d": rl["w_centre"], "w_centre_n1": lv["w_centre"],
                     "centre_relative_difference": None if rl["w_centre"] is None or lv["w_centre"] is None
                     else abs(lv["w_centre"] - rl["w_centre"]) / abs(rl["w_centre"]),
                     "field_max_relative_difference": diff, "full2d_iterations": rl["iterations"], "full2d_residual": rl["residual"],
                     "full2d_converged": rl["converged"],
                     "n1_residual_Y_reference": ev["residual_Y"], "n1_residual_X_reference": ev["residual_X"],
                     "n1_residual_Y_solver": lv.get("residual_Y"), "n1_residual_X_solver": lv.get("residual_X"),
                     "n1_full_residual_reference": ev["full_residual"], "n1_full_residual_solver": lv.get("full_residual"),
                     "n1_e_max_ratio_reference": ev["e_max_over_e_s"], "n1_e_max_ratio_solver": lv.get("e_max_over_e_s")})
    return {"contract": CONTRACT, "package": str(folder), "reference": "kkvim_reference.r11_nl_full2d", "tol": tol, "levels": rows,
            "role": "та же дискретная задача: согласие проверяет реализацию и измеряет ошибку метода N = 1, а не точность модели (D-025)"}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m kkvim_reference.r11_nl_full2d")
    parser.add_argument("--package", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--tol", type=float, default=1e-11)
    args = parser.parse_args(argv)
    text = json.dumps(compare_package(args.package, args.tol), ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
