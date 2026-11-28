"""Full 2D discrete reference of R8/R9 and the comparison of a saved R8/R9 package with all references (D-072).

Does not import kkvim. ``Plate2D`` assembles the same discrete energy as the solver directly from the reviewed text (R8: review
R8 6.2 staggered scheme; R9: review R9 5.1 scheme B, ghost rules of 5.1) with its own operators: full-grid operators and a
selection of the free nodes, strains assembled per term, sparse direct solve. Agreement with the KK-VIM package tests the
implementation and measures the KK-VIM error of N terms on the same grid (R8-E5 «not independent of the scheme»); it is not a
check of the model.

``compare`` separates (review R8 7, R9 6; OD-C7):
- kkvim_error   = KK-VIM (N, s) vs the 2D discrete solution of the same grid;
- mesh_error    = 2D discrete vs the continuum solution of the same theory (Navier for SSH, Ritz for CC);
- model_error   = continuum theory vs 3D elasticity (SSH only, a/t in the domain of ``shear_3d``);
- shear_effect  = continuum theory vs Kirchhoff (SSSS / CCCC);
- for a two-grid result: the Richardson value vs the continuum solution.

    python -m kkvim_reference.shear_full2d --package DIR --out FILE.json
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

from kkvim_reference import shear_3d, shear_navier, shear_ritz

SCHEMA = "kkvim.reference.shear/1"


def _ops(n, L, ghost):
    """Full-grid operators on n + 1 nodes: V, A, Dp (cells), D0, K with the ghost rule (odd: f_g = 2 f_e - f_in; even: f_g = f_in)."""
    h = L / n
    e = np.ones(n + 1)
    V = sp.identity(n + 1, format="csr")
    A = sp.diags([0.5 * e[:n], 0.5 * e[:n]], [0, 1], shape=(n, n + 1), format="lil")
    Dp = sp.diags([-e[:n] / h, e[:n] / h], [0, 1], shape=(n, n + 1), format="lil")
    D0 = sp.diags([-0.5 * e[:n] / h, 0.5 * e[:n] / h], [-1, 1], shape=(n + 1, n + 1), format="lil")
    K = sp.diags([e[:n] / h ** 2, -2 * e / h ** 2, e[:n] / h ** 2], [-1, 0, 1], shape=(n + 1, n + 1), format="lil")
    for row in (0, n):
        D0[row, :] = 0
        K[row, :] = 0
    if ghost == "odd":
        D0[0, 0], D0[0, 1] = -1 / h, 1 / h
        D0[n, n], D0[n, n - 1] = 1 / h, -1 / h
    else:
        K[0, 0], K[0, 1] = -2 / h ** 2, 2 / h ** 2
        K[n, n], K[n, n - 1] = -2 / h ** 2, 2 / h ** 2
    wn = np.full(n + 1, h)
    wn[[0, n]] = h / 2
    return {"V": V, "A": A.tocsr(), "Dp": Dp.tocsr(), "D0": D0.tocsr(), "K": K.tocsr()}, wn, np.full(n, h)


# (Dirichlet, ghost) per field role; roles: w; n = normal rotation; s = tangential rotation (review R8 3.6, R9 3.6, 5.1)
ROLES = {("fsdt", "SSH"): {"w": (1, "odd"), "n": (0, "odd"), "s": (1, "odd")},
         ("fsdt", "CC"): {"w": (1, "odd"), "n": (1, "odd"), "s": (1, "odd")},
         ("tsdt", "SSH"): {"w": (1, "odd"), "n": (0, "even"), "s": (1, "odd")},
         ("tsdt", "CC"): {"w": (1, "even"), "n": (1, "odd"), "s": (1, "odd")}}


class Plate2D:
    def __init__(self, theory, bc, nx, ny, a, b, t, E, nu, q, kappa2=5 / 6):
        self.theory, self.nx, self.ny = theory, nx, ny
        roles = ROLES[(theory, bc)]
        role_of = {"w": ("w", "w"), "px": ("n", "s"), "py": ("s", "n")}
        self.op, self.sel, self.loc = {}, {}, {}
        cols = []
        for f in ("w", "px", "py"):
            rx, ry = role_of[f]
            (dx, gx), (dy, gy) = roles[rx], roles[ry]
            ox, wnx, wcx = _ops(nx, a, gx)
            oy, wny, wcy = _ops(ny, b, gy)
            fx = np.ones(nx + 1, bool)
            fy = np.ones(ny + 1, bool)
            if dx:
                fx[[0, nx]] = False
            if dy:
                fy[[0, ny]] = False
            self.op[f] = (ox, oy, (wnx, wcx), (wny, wcy))
            mask = np.outer(fx, fy).ravel()
            self.sel[f] = mask
            cols.append(int(mask.sum()))
        self.n = sum(cols)
        self.start = dict(zip(("w", "px", "py"), np.cumsum([0] + cols[:-1])))
        G, Eb = E / (2 * (1 + nu)), E / (1 - nu ** 2)
        self.D = E * t ** 3 / (12 * (1 - nu ** 2))

        def S(*comps):
            """Strain = sum of factor * (op_x ⊗ op_y) field, restricted to the free nodes; returns (matrix, weights)."""
            mats = {f: None for f in ("w", "px", "py")}
            W = None
            for f, kx, ky, c in comps:
                ox, oy, (wnx, wcx), (wny, wcy) = self.op[f]
                T = c * sp.kron(ox[kx], oy[ky], format="csc")[:, self.sel[f]]
                mats[f] = T if mats[f] is None else mats[f] + T
                W = np.kron(wcx if kx in ("A", "Dp") else wnx, wcy if ky in ("A", "Dp") else wny)
            rows = W.size
            return sp.hstack([mats[f] if mats[f] is not None else sp.csc_matrix((rows, int(self.sel[f].sum())))
                              for f in ("w", "px", "py")], format="csr"), W

        terms = []
        if theory == "fsdt":
            D, Sh = self.D, kappa2 * G * t
            exx, eyy = S(("px", "Dp", "V", 1)), S(("py", "V", "Dp", 1))
            exxc, eyyc = S(("px", "Dp", "A", 1)), S(("py", "A", "Dp", 1))
            exy = S(("px", "A", "Dp", 1), ("py", "Dp", "A", 1))
            gx = S(("px", "A", "V", 1), ("w", "Dp", "V", 1))
            gy = S(("py", "V", "A", 1), ("w", "V", "Dp", 1))
            terms = [(D, exx, exx), (D, eyy, eyy), (2 * nu * D, exxc, eyyc), (D * (1 - nu) / 2, exy, exy), (Sh, gx, gx), (Sh, gy, gy)]
        else:
            k1 = {"xx": S(("px", "D0", "V", 1)), "yy": S(("py", "V", "D0", 1)), "xy": S(("px", "A", "Dp", 1), ("py", "Dp", "A", 1))}
            kw = {"xx": S(("w", "K", "V", 1)), "yy": S(("w", "V", "K", 1)), "xy": S(("w", "Dp", "Dp", 2))}
            for c, P, Q in ((17 / 315, k1, k1), (-8 / 315, k1, kw), (1 / 252, kw, kw)):
                s = t ** 3 * c * Eb
                terms += [(s, P["xx"], Q["xx"]), (s, P["yy"], Q["yy"]), (s * nu, P["xx"], Q["yy"]), (s * nu, P["yy"], Q["xx"]),
                          (s * (1 - nu) / 2, P["xy"], Q["xy"])]
            Sh = 8 / 15 * G * t
            gx = S(("px", "V", "V", 1), ("w", "D0", "V", 1))
            gy = S(("py", "V", "V", 1), ("w", "V", "D0", 1))
            terms += [(Sh, gx, gx), (Sh, gy, gy)]
        Kmat = sp.csr_matrix((self.n, self.n))
        for c, (Ba, W), (Bb, _) in terms:
            M = Ba.T @ sp.diags(W) @ Bb
            Kmat = Kmat + 0.5 * c * (M + M.T)
        self.K = Kmat.tocsc()
        _, _, (wnx, _), (wny, _) = self.op["w"]
        self.F = np.zeros(self.n)
        lw = np.kron(wnx, wny)[self.sel["w"]]
        self.F[self.start["w"]:self.start["w"] + lw.size] = q * lw

    def solve(self):
        u = spla.spsolve(self.K, self.F)
        r = self.F - self.K @ u
        return u, float(np.max(np.abs(r)) / np.max(np.abs(self.F)))

    def field(self, u, f="w"):
        full = np.zeros((self.nx + 1) * (self.ny + 1))
        m = int(self.sel[f].sum())
        full[self.sel[f]] = u[self.start[f]:self.start[f] + m]
        return full.reshape(self.nx + 1, self.ny + 1)


def full2d(theory, bc, nx, ny, a, b, t, E, nu, q, kappa2=5 / 6):
    """2D discrete solution in dimensionless form (lengths / a, E = 1, q = 1) -> w_bar field and centre."""
    p = Plate2D(theory, bc, nx, ny, 1.0, b / a, t / a, 1.0, nu, 1.0, kappa2)
    u, res = p.solve()
    w = p.field(u) * p.D
    return {"w_bar_field": w, "w_bar_centre": float(w[nx // 2, ny // 2]), "residual": res}


def continuum(theory, bc, a, b, t, nu, kappa2):
    if bc == "SSH":
        r = shear_navier.solve(theory, a=1.0, b=b / a, t=t / a, nu=nu, kappa2=kappa2)
        return {"w_bar_centre": r["w_bar"], "M_bar_x_centre": r["M_bar_x"], "source": "Navier series (shear_navier)", "meta": r["meta"]}
    r = shear_ritz.converged_cc(theory, a=1.0, b=b / a, t=t / a, nu=nu, kappa2=kappa2)
    return {"w_bar_centre": r["w_bar"], "p": r["p"], "p_difference": r["p_difference"], "source": "Ritz (shear_ritz)", "meta": r["meta"]}


def kirchhoff(bc, a, b, t, nu):
    if bc == "SSH":
        r = shear_navier.solve("kirch", a=1.0, b=b / a, t=t / a, nu=nu)
        return {"w_bar_centre": r["w_bar"], "source": "Kirchhoff Navier (SSSS)"}
    r = shear_ritz.converged_cc("kirch", a=1.0, b=b / a, t=t / a, nu=nu)
    return {"w_bar_centre": r["w_bar"], "source": "Kirchhoff Ritz (CCCC)", "p_difference": r["p_difference"]}


def compare(folder: Path) -> dict:
    folder = Path(folder)
    doc = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    if doc.get("result") is None:
        raise ValueError(f"the package has no numerical result (status {doc.get('status')}): nothing to compare")
    inp = doc["input"]
    theory, bc = doc["theory"], inp["bc"]
    a, b, t, E, nu, q = (inp[k]["value"] for k in ("a", "b", "t", "E", "nu", "q"))
    k2 = inp["kappa2"]["value"] if theory == "fsdt" else 5 / 6
    nx, ny = inp["nx"], inp["ny"]
    D = E * t ** 3 / (12 * (1 - nu ** 2))
    with np.load(folder / "fields.npz") as z:
        w_pkg = z["w"] * D / (q * a ** 4)
    t0 = time.monotonic()
    f2 = full2d(theory, bc, nx, ny, a, b, t, E, nu, q, k2)
    cont = continuum(theory, bc, a, b, t, nu, k2)
    kir = kirchhoff(bc, a, b, t, nu)
    ratio = a / t
    if bc == "SSH" and shear_3d.A_OVER_T_MIN <= min(a, b) / t <= shear_3d.A_OVER_T_MAX:
        r3 = shear_3d.centre_deflection(a=1.0, b=b / a, t=t / a, nu=nu)
        three = {"w_bar_centre": r3["w_bar"], "source": "3D elasticity (shear_3d)", "meta": r3["meta"]}
    else:
        three = {"w_bar_centre": None, "reason": ("no 3D reference of CC under uniform load in the library (review R8 10)" if bc == "CC"
                                                   else f"min(a, b)/t = {min(a, b) / t:g} outside the domain [{shear_3d.A_OVER_T_MIN:g}, "
                                                        f"{shear_3d.A_OVER_T_MAX:g}] of shear_3d")}
    wk = doc["result"]["w_bar_centre"]
    w2 = f2["w_bar_centre"]
    wc = cont["w_bar_centre"]

    def rel(x, y):
        return None if x is None or y is None else (x - y) / y

    out = {"schema": SCHEMA, "package": str(folder), "theory": theory, "bc": bc, "a_over_t": ratio, "b_over_a": b / a,
           "nx": nx, "ny": ny, "N": inp["N"], "s": doc["s"], "status": doc["status"],
           "kkvim": {"w_bar_centre": wk},
           "full2d": {"w_bar_centre": w2, "residual": f2["residual"],
                      "field_max_relative_difference": float(np.abs(w_pkg - f2["w_bar_field"]).max() / np.abs(f2["w_bar_field"]).max())},
           "continuum": cont, "three_d": three, "kirchhoff": kir,
           "separation": {"kkvim_error": rel(wk, w2), "mesh_error": rel(w2, wc), "model_error": rel(wc, three["w_bar_centre"]),
                          "shear_effect": rel(wc, kir["w_bar_centre"])},
           "notes": ["full2d solves the same discrete energy (not independent of the scheme, R8-E5); it measures the KK-VIM error.",
                     "Continuum and 3D values are independent of the scheme; L-040 and L-042 are informative only (OD-C7).",
                     "No tolerance is applied here: the numbers are recorded, the comparison criteria of OD-C10 are not approved."]}
    sg = doc.get("second_grid")
    if sg and sg.get("richardson_w_bar_centre") is not None:
        out["two_grid"] = {"w_bar_centre_2n": sg["w_bar_centre"], "richardson_w_bar_centre": sg["richardson_w_bar_centre"],
                           "estimate_relative": sg["estimate_relative"],
                           "richardson_vs_continuum": rel(sg["richardson_w_bar_centre"], wc),
                           "coarse_vs_continuum": rel(wk, wc)}
    out["seconds"] = round(time.monotonic() - t0, 3)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m kkvim_reference.shear_full2d", description=__doc__.splitlines()[0])
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        out = compare(args.package)
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=_json), encoding="utf-8")
    tmp.replace(args.out)
    print(json.dumps(out["separation"], default=_json))
    return 0


def _json(v):
    if isinstance(v, (np.floating, np.integer)):
        return v.item()
    if isinstance(v, float) and not math.isfinite(v):
        return None
    raise TypeError(type(v))


if __name__ == "__main__":
    sys.exit(main())
