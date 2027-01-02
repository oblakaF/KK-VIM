"""R10 references on the SAME discrete problem J_h (D-073; R10r 4, 5.5, 8: GN-5, GN-7). Does not import kkvim.

Independence: written from the text of the R10 proposal 4.1-4.3 and R10r 5.1 with its own assembly — every 2D operator is built
node by node from the stencils with the ghost value mirrored explicitly (f_{-1} = s f_1), not from Kronecker products of 1D
matrices as in ``kkvim.geometric``. It is an independent implementation of the same discrete equations, not an independent
continuum reference (for that see ``vk_galerkin`` and ``vk_displacement``).

- ``Plate2D``: J_h, gradient, Hessian (sparse), scaling a = t = E = 1, y in [0, lam];
- ``newton``: full 2D Newton with load continuation (Reference role);
- ``l109_variant``: the L-109-type KK-VIM with NONLINEAR half-steps, N = 1 (Reference role, R10r 5.5, 6.2 of the proposal): each
  half-step solves T^T g(T c) = 0 by Newton started from the current factors; the stagnation rule at the rounding floor
  r <= c_floor tau_hs and r > r_prev / 2 with tau_hs = 1e-12, c_floor = 1e3 (PROPOSED in the reviewed L-109 reference contract,
  R10r 5.4, 5.7) — it is used only here;
- ``compare(folder)``: reads a saved R10 package (kkvim.cli.r10_vk/1) and solves the 2D problem of the same grid and conditions at
  its accepted levels; the difference is the method error of N = 1 (D-025), not a criterion.

    python -m kkvim_reference.vk_full2d --package DIR --out FILE.json
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

CONTRACT = "kkvim-r10-full2d/1"
GHOST = {"SS-M1": ("odd", "odd"), "CC-M2": ("even", "even"), "SS-M2": ("odd", "even"), "CC-M1": ("even", "odd")}


class Plate2D:
    def __init__(self, nx, ny, lam, nu, boundary):
        self.nx, self.ny, self.lam, self.nu = nx, ny, lam, nu
        self.hx, self.hy = 1.0 / nx, lam / ny
        self.D = 1.0 / (12.0 * (1.0 - nu * nu))
        gw, gF = GHOST[boundary]
        self.mx, self.my = nx - 1, ny - 1
        self.m = self.mx * self.my
        self.P, self.Q, self.R = self._ops(gw)
        PF, QF, _ = self._ops(gF)
        self.E = self._embed()
        self.Wv = np.array([(self.hx / (2 if i in (0, nx) else 1)) * (self.hy / (2 if j in (0, ny) else 1))
                            for i in range(nx + 1) for j in range(ny + 1)])
        Wd = sp.diags(self.Wv)
        Lw, LF = (self.P + self.Q).tocsr(), (PF + QF).tocsr()
        self.Bw = (Lw.T @ Wd @ Lw).tocsr()
        self.AF = (LF.T @ Wd @ LF).tocsr()
        self.f = self.E.T @ self.Wv

    def _k(self, i, j):
        """interior unknown index of node (i, j) or None on the edge."""
        if 1 <= i <= self.nx - 1 and 1 <= j <= self.ny - 1:
            return (i - 1) * self.my + (j - 1)
        return None

    def _ops(self, ghost):
        s = -1.0 if ghost == "odd" else 1.0
        nx, ny, hx, hy = self.nx, self.ny, self.hx, self.hy

        def mirror(i, n):
            """(index, sign) of a node index with the ghost rule; None outside."""
            if i == -1:
                return 1, s
            if i == n + 1:
                return n - 1, s
            return i, 1.0
        rows = {"P": [], "Q": [], "R": []}
        cols = {"P": [], "Q": [], "R": []}
        vals = {"P": [], "Q": [], "R": []}
        for i in range(nx + 1):
            for j in range(ny + 1):
                r = i * (ny + 1) + j
                for di, c in ((-1, 1.0), (0, -2.0), (1, 1.0)):
                    ii, sg = mirror(i + di, nx)
                    k = self._k(ii, j)
                    if k is not None:
                        rows["P"].append(r)
                        cols["P"].append(k)
                        vals["P"].append(sg * c / hx**2)
                for dj, c in ((-1, 1.0), (0, -2.0), (1, 1.0)):
                    jj, sg = mirror(j + dj, ny)
                    k = self._k(i, jj)
                    if k is not None:
                        rows["Q"].append(r)
                        cols["Q"].append(k)
                        vals["Q"].append(sg * c / hy**2)
                for di, ci in ((-1, -0.5), (1, 0.5)):
                    for dj, cj in ((-1, -0.5), (1, 0.5)):
                        ii, si = mirror(i + di, nx)
                        jj, sj = mirror(j + dj, ny)
                        k = self._k(ii, jj)
                        if k is not None:
                            rows["R"].append(r)
                            cols["R"].append(k)
                            vals["R"].append(si * sj * ci * cj / (hx * hy))
        shape = ((nx + 1) * (ny + 1), self.m)
        return tuple(sp.csr_matrix((vals[n], (rows[n], cols[n])), shape=shape) for n in ("P", "Q", "R"))

    def _embed(self):
        rows, cols = [], []
        for i in range(1, self.nx):
            for j in range(1, self.ny):
                rows.append(i * (self.ny + 1) + j)
                cols.append(self._k(i, j))
        return sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=((self.nx + 1) * (self.ny + 1), self.m))

    def functional(self, w, F, q):
        c = (self.P @ w) * (self.Q @ w) - (self.R @ w) ** 2
        return 0.5 * self.D * w @ (self.Bw @ w) - 0.5 * F @ (self.AF @ F) - self.Wv @ ((self.E @ F) * c) - q * self.f @ w

    def gradient(self, w, F, q):
        Pw, Qw, Rw, EF = self.P @ w, self.Q @ w, self.R @ w, self.E @ F
        WEF = self.Wv * EF
        gw = self.D * (self.Bw @ w) - (self.P.T @ (WEF * Qw) + self.Q.T @ (WEF * Pw) - 2.0 * self.R.T @ (WEF * Rw)) - q * self.f
        gF = -(self.AF @ F) - self.E.T @ (self.Wv * (Pw * Qw - Rw**2))
        return np.concatenate([gw, gF])

    def hessian(self, w, F):
        Pw, Qw, Rw = self.P @ w, self.Q @ w, self.R @ w
        d = sp.diags(self.Wv * (self.E @ F))
        M = self.P.T @ d @ self.Q + self.Q.T @ d @ self.P - 2.0 * self.R.T @ d @ self.R
        G = (self.P.T @ sp.diags(self.Wv * Qw) + self.Q.T @ sp.diags(self.Wv * Pw) - 2.0 * self.R.T @ sp.diags(self.Wv * Rw)) @ self.E
        return sp.bmat([[self.D * self.Bw - M, -G], [-G.T, -self.AF]]).tocsc()

    def centre(self):
        return self._k(self.nx // 2, self.ny // 2)


def newton(pl: Plate2D, qs, tol=1e-12, maxit=60, floor=1e-8):
    """Full 2D Newton with continuation; CONVERGED at ||g|| / (q ||f||) <= tol; CONVERGED_FLOOR at the rounding floor (relative
    residual <= floor and it no longer halves); MAX_IT otherwise. Criteria fixed here before any comparison."""
    z = np.zeros(2 * pl.m)
    out = []
    for q in qs:
        status, prev, rel = "MAX_IT", math.inf, math.nan
        for it in range(maxit):
            g = pl.gradient(z[: pl.m], z[pl.m:], q)
            rel = float(np.linalg.norm(g) / (q * np.linalg.norm(pl.f)))
            if rel <= tol:
                status = "CONVERGED"
                break
            if rel <= floor and rel > 0.5 * prev:
                status = "CONVERGED_FLOOR"
                break
            prev = rel
            z = z + spla.spsolve(pl.hessian(z[: pl.m], z[pl.m:]), -g)
        out.append({"q_bar": q, "z": z.copy(), "status": status, "iterations": it, "residual": rel, "w_bar_centre": float(z[pl.centre()])})
    return out


def _default(s, ghost):
    v = np.sin(np.pi * s)
    return v if ghost == "odd" else v * v


def l109_variant(pl: Plate2D, boundary, qs, tau=1e-10, s_max=400, tau_hs=1e-12, c_floor=1e3, newton_max=40):
    """KK-VIM with nonlinear half-steps (L-109 type), N_w = N_F = 1, continuation with warm start. Statuses: CONVERGED (after s >= 2:
    the nonlinear projected residuals of both directions and |dw_c|/|w_c| <= tau), HALFSTEP_NEWTON_FAIL, S_MAX."""
    gw, gF = GHOST[boundary]
    sx = np.arange(1, pl.nx) / pl.nx
    sy = np.arange(1, pl.ny) / pl.ny
    fac = {"X": _default(sx, gw), "Y": np.zeros(pl.my), "Phi": _default(sx, gF), "Psi": np.zeros(pl.my)}
    dflt = {"X": _default(sx, gw), "Y": _default(sy, gw), "Phi": _default(sx, gF), "Psi": _default(sy, gF)}
    Ix, Iy = sp.identity(pl.mx), sp.identity(pl.my)

    def basis(d):
        """T_d with unit fixed factors (zero -> default form of the condition)."""
        out = {}
        for fixed in (("X", "Phi") if d == "Y" else ("Y", "Psi")):
            u = fac[fixed]
            nu_ = np.linalg.norm(u)
            out[fixed] = (u / nu_) if nu_ > 0 else dflt[fixed] / np.linalg.norm(dflt[fixed])
        if d == "Y":
            Tw = sp.kron(sp.csr_matrix(out["X"][:, None]), Iy)
            TF = sp.kron(sp.csr_matrix(out["Phi"][:, None]), Iy)
        else:
            Tw = sp.kron(Ix, sp.csr_matrix(out["Y"][:, None]))
            TF = sp.kron(Ix, sp.csr_matrix(out["Psi"][:, None]))
        return sp.block_diag([Tw, TF]).tocsr(), Tw, out

    def z_of():
        return np.concatenate([np.outer(fac["X"], fac["Y"]).ravel(), np.outer(fac["Phi"], fac["Psi"]).ravel()])

    def proj_res(q, d, z):
        T, Tw, _ = basis(d)
        g = pl.gradient(z[: pl.m], z[pl.m:], q)
        return float(np.linalg.norm(T.T @ g) / np.linalg.norm(Tw.T @ (q * pl.f)))

    results = []
    direction, s_total = "Y", 0
    for q in qs:
        status, wc_prev, hist = "S_MAX", None, []
        for s in range(1, s_max + 1):
            T, Tw, unit = basis(direction)
            free = ("Y", "Psi") if direction == "Y" else ("X", "Phi")
            z0 = z_of()
            c = T.T @ z0           # coordinates of the current field in the half-step subspace (unit fixed factors)
            fn = np.linalg.norm(Tw.T @ (q * pl.f))
            ok, prev = False, math.inf
            for _ in range(newton_max):
                z = T @ c
                rg = T.T @ pl.gradient(z[: pl.m], z[pl.m:], q)
                r = float(np.linalg.norm(rg) / fn)
                if r <= tau_hs or (r <= c_floor * tau_hs and r > 0.5 * prev):
                    ok = True
                    break
                prev = r
                c = c + np.linalg.solve((T.T @ pl.hessian(z[: pl.m], z[pl.m:]) @ T).toarray(), -rg)
            n = pl.my if direction == "Y" else pl.mx
            fixed = ("X", "Phi") if direction == "Y" else ("Y", "Psi")
            fac[fixed[0]], fac[fixed[1]] = unit[fixed[0]], unit[fixed[1]]
            fac[free[0]], fac[free[1]] = c[:n].copy(), c[n:].copy()
            s_total += 1
            direction = "X" if direction == "Y" else "Y"
            if not ok:
                status = "HALFSTEP_NEWTON_FAIL"
                break
            z = z_of()
            wc = float(z[pl.centre()])
            dw = abs(wc - wc_prev) / abs(wc) if wc_prev is not None else 1.0
            wc_prev = wc
            res = max(proj_res(q, "X", z), proj_res(q, "Y", z))
            hist.append({"s": s, "residual": res, "dw": dw, "w_bar_centre": wc})
            if s >= 2 and res <= tau and dw <= tau:
                status = "CONVERGED"
                break
        results.append({"q_bar": q, "status": status, "w_bar_centre": wc_prev, "half_steps": len(hist), "history": hist})
        if status != "CONVERGED":
            break
    return results


# --- comparison with a saved package -----------------------------------------------------------------------------------------

def compare(folder) -> dict:
    folder = Path(folder)
    doc = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    if doc.get("schema") not in ("kkvim.cli.r10_vk/1", "kkvim.cli.r10_vk/2"):  # /2 = /1 + the integrity record (QA F-2)
        raise ValueError(f"not an R10 package: {doc.get('schema')!r}")
    inp = doc["input"]
    a, b = inp["a"]["value"], inp["b"]["value"]
    nu, boundary = inp["nu"]["value"], inp["boundary"]
    pl = Plate2D(inp["n_x"], inp["n_y"], b / a, nu, boundary)
    levels = [lv for lv in doc["levels"] if lv["accepted"]]
    t0 = time.perf_counter()
    ref = newton(pl, [lv["q_bar"] for lv in levels]) if levels else []
    from kkvim_reference.vk_galerkin import reference_curve
    cont = reference_curve(boundary, [lv["q_bar"] for lv in levels], lam=b / a, nu=nu) if levels else []
    rows = []
    for lv, r, c in zip(levels, ref, cont):
        k = lv["w_bar_centre"]
        ok2d = r["status"] != "MAX_IT"
        rows.append({"level": lv["level"], "q_bar": lv["q_bar"], "kkvim_N1_w_bar_centre": k, "full2d_w_bar_centre": r["w_bar_centre"],
                     "full2d_status": r["status"], "full2d_residual": r["residual"],
                     "relative_difference": k / r["w_bar_centre"] - 1.0 if ok2d else None,
                     "continuum_w_bar_centre": c["w_bar_centre"], "continuum_status": c["status"], "continuum_K_convergence": c["K_convergence"],
                     "mesh_error_2d_vs_continuum": r["w_bar_centre"] / c["w_bar_centre"] - 1.0 if ok2d else None,
                     "total_kkvim_vs_continuum": k / c["w_bar_centre"] - 1.0})
    return {"contract": CONTRACT, "package": str(folder), "package_status": doc["status"], "boundary": boundary, "grid": [pl.nx, pl.ny],
            "independence": "full 2D: same discrete equations J_h, own node-by-node assembly (no kkvim import) — NOT an independent continuum "
                            "reference; continuum: mixed Galerkin (kkvim_reference.vk_galerkin, polynomial K = 12/14) — independent of the scheme",
            "role": "error separation (D-016, D-025): method error of N = 1 = N = 1 vs 2D of the same grid; mesh error = 2D vs continuum; "
                    "observations, not criteria",
            "newton_criteria": "||g||/(q||f||) <= 1e-12, or rounding floor <= 1e-8 without halving (fixed before comparison)",
            "levels": rows, "wall_s": time.perf_counter() - t0}


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="python -m kkvim_reference.vk_full2d", description=__doc__.split("\n")[0])
    p.add_argument("--package", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args(argv)
    try:
        data = compare(args.package)
    except (OSError, ValueError, KeyError) as exc:
        print(f"сравнение не выполнено: {exc}", file=sys.stderr)
        return 3
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for r in data["levels"]:
        print(f"q̄ = {r['q_bar']:.6g}: N = 1 {r['kkvim_N1_w_bar_centre']:.10g}, 2D {r['full2d_w_bar_centre']:.10g} ({r['full2d_status']}), "
              f"rel {r['relative_difference']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
