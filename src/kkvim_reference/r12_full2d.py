"""R12 references on the SAME discrete potential Pi_h (D-074; R12r 4, 5, 9: CN-2, CN-5; OD-R12-4). Does not import kkvim.

Provenance: the sparse 2D assembly of the Literature prototype ``r12_lib.DPlate`` (r10_r12_nonlinear_prep_01, manifest 2c6f68a4...),
reused as authorised (reuse of the reviewed research implementations) and restructured; the production solver
``kkvim.combined`` uses its own separated 1D assembly. Same discrete equations — NOT an independent continuum reference (no published
benchmark of the combined problem exists, BK-R12-1).

- ``Plate``: Pi_h, its gradient and the tangent Hessian (all nodal unknowns of u, v, w), and the frozen secant problem Pi_s;
- ``tangent_newton``: full 2D Newton with backtracking on Pi_h (V-3; Reference / diagnostic role);
- ``mppu_2d``: the MPPU with the full 2D frozen problem (Birger 2deg without separation), energy history;
- ``compare(folder)``: reads a saved R12 package and solves the 2D problem at its accepted levels (continuation, warm start); the
  difference is the method error of N = 1 (D-025), an observation.

Scaled units: lengths / a, stresses / E_0 (law sigma_i = e_s (1 - exp(-e/e_s))), q_hat = q / E_0.

    python -m kkvim_reference.r12_full2d --package DIR --out FILE.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

CONTRACT = "kkvim-r12-full2d/1"
C_INC = (4.0 / 3.0) * np.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 0.25]])
BOUNDARY = {"CC-IMM": ("CC", "IMM"), "SS-M1": ("SS", "M1")}


class Law:
    def __init__(self, e_s, elastic=False):
        self.es, self.elastic = e_s, elastic

    def Es(self, e):
        if self.elastic:
            return np.ones_like(e)
        x = e / self.es
        out = np.empty_like(x)
        small = x < 1e-8
        out[small] = 1 - x[small] / 2
        out[~small] = -np.expm1(-x[~small]) / x[~small]
        return out

    def Et(self, e):
        return np.ones_like(e) if self.elastic else np.exp(-e / self.es)

    def W(self, e):
        if self.elastic:
            return 0.5 * e * e
        x = e / self.es
        return self.es * self.es * np.where(x < 1e-3, x * x * (0.5 - x * (1 / 6 - x * (1 / 24 - x / 120))), x + np.expm1(-x))

    def eval(self, eps):
        e = np.sqrt(np.maximum(np.einsum("...i,ij,...j->...", eps, C_INC, eps), 0.0))
        Es, Et = self.Es(e), self.Et(e)
        Ce = eps @ C_INC.T
        sig = Es[..., None] * Ce
        with np.errstate(invalid="ignore", divide="ignore"):
            fac = np.where(e > 1e-300, (Et - Es) / np.maximum(e, 1e-300) ** 2, 0.0)
        Ct = Es[..., None, None] * C_INC + fac[..., None, None] * Ce[..., :, None] * Ce[..., None, :]
        return sig, Ct, self.W(e), e


def _second(n, h, ghost):
    K = sp.lil_matrix((n + 1, n - 1))
    for i in range(1, n):
        K[i, i - 1] = -2.0 / h**2
        if i - 2 >= 0:
            K[i, i - 2] = 1.0 / h**2
        if i <= n - 2:
            K[i, i] = 1.0 / h**2
    if ghost == "even":
        K[0, 0] = 2.0 / h**2
        K[n, n - 2] = 2.0 / h**2
    return K.tocsr()


class Plate:
    def __init__(self, nx, ny, lam, t, e_s, boundary, n_z=6, layers=2, elastic=False):
        self.nx, self.ny, self.lam, self.t = nx, ny, lam, t
        self.hx, self.hy = 1.0 / nx, lam / ny
        self.bc_w, self.bc_m = BOUNDARY[boundary]
        self.law = Law(e_s, elastic)
        zq, wz = np.polynomial.legendre.leggauss(n_z)
        edges = np.linspace(-0.5 * t, 0.5 * t, layers + 1)
        self.z = np.concatenate([0.5 * (hi - lo) * zq + 0.5 * (hi + lo) for lo, hi in zip(edges[:-1], edges[1:])])
        self.wz = np.concatenate([0.5 * (hi - lo) * wz for lo, hi in zip(edges[:-1], edges[1:])])
        self._build()

    def _build(self):
        nx, ny, hx, hy = self.nx, self.ny, self.hx, self.hy
        if self.bc_m == "M1":
            sets = {"u": (np.arange(0, nx + 1), np.arange(1, ny)), "v": (np.arange(1, nx), np.arange(0, ny + 1))}
        else:
            sets = {"u": (np.arange(1, nx), np.arange(1, ny)), "v": (np.arange(1, nx), np.arange(1, ny))}
        sets["w"] = (np.arange(1, nx), np.arange(1, ny))
        self.sets = sets
        self.sizes = {k: len(s[0]) * len(s[1]) for k, s in sets.items()}
        self.off = {"u": 0, "v": self.sizes["u"], "w": self.sizes["u"] + self.sizes["v"]}
        self.ndof = sum(self.sizes.values())
        g = 0.5 / np.sqrt(3.0)

        def q1(n, h):
            V, D, Cc = sp.lil_matrix((2 * n, n + 1)), sp.lil_matrix((2 * n, n + 1)), sp.lil_matrix((2 * n, n + 1))
            for c in range(n):
                for k, xi in enumerate((0.5 - g, 0.5 + g)):
                    V[2 * c + k, c], V[2 * c + k, c + 1] = 1 - xi, xi
                    D[2 * c + k, c], D[2 * c + k, c + 1] = -1.0 / h, 1.0 / h
                    Cc[2 * c + k, c], Cc[2 * c + k, c + 1] = -1.0 / h, 1.0 / h
            return V.tocsr(), D.tocsr(), Cc.tocsr()

        def sel(n, idx):
            return sp.csr_matrix((np.ones(len(idx)), (idx, np.arange(len(idx)))), shape=(n + 1, len(idx)))
        Vx, Dx, Cx = q1(nx, hx)
        Vy, Dy, Cy = q1(ny, hy)

        def emb(field, M):
            Mc = M.tocoo()
            return sp.csr_matrix((Mc.data, (Mc.row, Mc.col + self.off[field])), shape=(M.shape[0], self.ndof))

        def ops(field):
            ix, iy = sets[field]
            Sx, Sy = sel(nx, ix), sel(ny, iy)
            return emb(field, sp.kron(Dx @ Sx, Vy @ Sy)), emb(field, sp.kron(Vx @ Sx, Dy @ Sy))
        self.Ux, self.Uy = ops("u")
        self.Vx, self.Vy = ops("v")
        self.Wx, self.Wy = ops("w")
        ghost = "odd" if self.bc_w == "SS" else "even"
        Ex, Ey = sel(nx, sets["w"][0]), sel(ny, sets["w"][1])
        self.Kx = emb("w", sp.kron(Vx @ _second(nx, hx, ghost), Vy @ Ey))
        self.Ky = emb("w", sp.kron(Vx @ Ex, Vy @ _second(ny, hy, ghost)))
        self.Kxy = emb("w", sp.kron(Cx @ Ex, Cy @ Ey))
        self.om = np.full(4 * nx * ny, hx * hy / 4)
        self.load = np.zeros(self.ndof)
        self.load[self.off["w"]:] = np.kron(np.full(nx - 1, hx), np.full(ny - 1, hy))
        self.centre = self.off["w"] + (nx // 2 - 1) * (ny - 1) + (ny // 2 - 1)

    def strains(self, z):
        wx, wy = self.Wx @ z, self.Wy @ z
        e0 = np.stack([self.Ux @ z + 0.5 * wx**2, self.Vy @ z + 0.5 * wy**2, self.Uy @ z + self.Vx @ z + wx * wy], axis=-1)
        ka = np.stack([-(self.Kx @ z), -(self.Ky @ z), -2.0 * (self.Kxy @ z)], axis=-1)
        return e0, ka, wx, wy

    def _through(self, e0, ka, frozen=None):
        eps = e0[:, None, :] + self.z[None, :, None] * ka[:, None, :]
        if frozen is None:
            sig, Ct, Wd, _ = self.law.eval(eps)
        else:
            sig = frozen[..., None] * (eps @ C_INC.T)
            Ct = frozen[..., None, None] * C_INC
            Wd = 0.5 * np.einsum("...i,...i->...", sig, eps)
        wz, z = self.wz[None, :], self.z[None, :]
        N = np.einsum("gz,gzi->gi", wz, sig)
        M = np.einsum("gz,gzi->gi", wz * z, sig)
        A = np.einsum("gz,gzij->gij", wz, Ct)
        B = np.einsum("gz,gzij->gij", wz * z, Ct)
        D = np.einsum("gz,gzij->gij", wz * z * z, Ct)
        return N, M, A, B, D, np.einsum("gz,gz->g", wz, Wd), eps

    def energy(self, z, q, frozen=None):
        e0, ka, *_ = self.strains(z)
        U = self._through(e0, ka, frozen)[5]
        return float(self.om @ U - q * self.load @ z)

    def gradient_hessian(self, z, q, frozen=None, want_H=True):
        e0, ka, wx, wy = self.strains(z)
        N, M, A, B, D, _, _ = self._through(e0, ka, frozen)
        S = [self.Ux + sp.diags(wx) @ self.Wx, self.Vy + sp.diags(wy) @ self.Wy, self.Uy + self.Vx + sp.diags(wy) @ self.Wx + sp.diags(wx) @ self.Wy,
             -self.Kx, -self.Ky, -2.0 * self.Kxy]
        R = np.concatenate([N, M], axis=1) * self.om[:, None]
        g = sum(S[k].T @ R[:, k] for k in range(6)) - q * self.load
        if not want_H:
            return g, None
        T6 = np.zeros((len(self.om), 6, 6))
        T6[:, :3, :3], T6[:, :3, 3:], T6[:, 3:, :3], T6[:, 3:, 3:] = A, B, np.transpose(B, (0, 2, 1)), D
        T6 *= self.om[:, None, None]
        Sst = sp.vstack(S).tocsr()
        H = Sst.T @ sp.bmat([[sp.diags(T6[:, i, j]) for j in range(6)] for i in range(6)]).tocsr() @ Sst
        om = self.om
        Hg = (self.Wx.T @ sp.diags(om * N[:, 0]) @ self.Wx + self.Wy.T @ sp.diags(om * N[:, 1]) @ self.Wy
              + self.Wx.T @ sp.diags(om * N[:, 2]) @ self.Wy + self.Wy.T @ sp.diags(om * N[:, 2]) @ self.Wx)
        return g, (H + Hg).tocsc()

    def secant(self, z):
        e0, ka, *_ = self.strains(z)
        eps = e0[:, None, :] + self.z[None, :, None] * ka[:, None, :]
        return self.law.Es(np.sqrt(np.maximum(np.einsum("...i,ij,...j->...", eps, C_INC, eps), 0.0)))


def newton_min(pl, q, z0, frozen=None, tol=1e-11, maxit=80):
    """Newton with backtracking on Pi_h (or Pi_s): CONVERGED at ||g||/(q||f||) <= tol; MAX_IT otherwise (fixed before comparison)."""
    z = z0.copy()
    sc = abs(q) * np.linalg.norm(pl.load)
    E = pl.energy(z, q, frozen)
    for it in range(maxit):
        g, H = pl.gradient_hessian(z, q, frozen)
        r = float(np.linalg.norm(g) / sc)
        if r <= tol:
            return z, {"status": "CONVERGED", "iterations": it, "residual": r}
        dz = spla.spsolve(H, -g)
        if g @ dz >= 0:
            dz = spla.spsolve(H + sp.identity(pl.ndof) * (1e-8 * abs(H).max()), -g)
        al = 1.0
        while al > 1e-10:
            En = pl.energy(z + al * dz, q, frozen)
            if En <= E + 1e-4 * al * (g @ dz) or abs(En - E) <= 1e-15 * abs(E):
                break
            al *= 0.5
        z = z + al * dz
        E = pl.energy(z, q, frozen)
    g, _ = pl.gradient_hessian(z, q, frozen, want_H=False)
    return z, {"status": "MAX_IT", "iterations": maxit, "residual": float(np.linalg.norm(g) / sc)}


def tangent_newton(pl, qs):
    z, out = np.zeros(pl.ndof), []
    for q in qs:
        z, info = newton_min(pl, q, z)
        out.append({"q_hat": q, "z": z.copy(), **info, "w_hat_centre": float(z[pl.centre])})
    return out


def mppu_2d(pl, q, z0, n_max=500, tol=1e-10):
    """Full 2D MPPU (Birger 2deg) from z0: Pi_h history; stop when the relative change of w_c and the true residual are small."""
    z, fr = z0.copy(), pl.secant(z0)
    hist = [pl.energy(z, q)]
    for n in range(1, n_max + 1):
        z_new, _ = newton_min(pl, q, z, frozen=fr, tol=1e-12)
        fr = pl.secant(z_new)
        hist.append(pl.energy(z_new, q))
        g, _ = pl.gradient_hessian(z_new, q, want_H=False)
        r = float(np.linalg.norm(g) / (q * np.linalg.norm(pl.load)))
        dw = abs(z_new[pl.centre] - z[pl.centre]) / abs(z_new[pl.centre])
        z = z_new
        if r <= tol and dw <= tol:
            return z, {"status": "CONVERGED", "n": n, "energies": hist, "residual": r}
    return z, {"status": "MAX_OUTER", "n": n_max, "energies": hist, "residual": r}


def compare(folder) -> dict:
    folder = Path(folder)
    doc = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    if doc.get("schema") not in ("kkvim.cli.r12_combined/1", "kkvim.cli.r12_combined/2"):  # /2 = /1 + the integrity record (QA F-2)
        raise ValueError(f"not an R12 package: {doc.get('schema')!r}")
    inp = doc["input"]
    a, b, t = inp["a"]["value"], inp["b"]["value"], inp["t"]["value"]
    ss, es = inp["sigma_s"]["value"], inp["e_s"]["value"]
    n_z = doc["numerical_policy"]["n_z"]["value"]
    pl = Plate(inp["n_x"], inp["n_y"], b / a, t / a, es, inp["boundary"], n_z=n_z)
    E0 = ss / es
    levels = [lv for lv in doc["levels"] if lv["accepted"]]
    t0 = time.perf_counter()
    ref = tangent_newton(pl, [lv["q"] / E0 for lv in levels]) if levels else []
    rows = []
    for lv, r in zip(levels, ref):
        w2 = r["w_hat_centre"] / (t / a)
        ok = r["status"] == "CONVERGED"
        rows.append({"level": lv["level"], "q_bar": lv["q_bar"], "kkvim_N1_w_bar_centre": lv["w_bar_centre"], "full2d_w_bar_centre": w2,
                     "full2d_status": r["status"], "full2d_residual": r["residual"], "full2d_iterations": r["iterations"],
                     "relative_difference": lv["w_bar_centre"] / w2 - 1.0 if ok else None})
    return {"contract": CONTRACT, "package": str(folder), "package_status": doc["status"], "boundary": inp["boundary"], "grid": [pl.nx, pl.ny],
            "independence": "same discrete potential Pi_h (sparse 2D assembly reused from the Literature prototype, no kkvim import); NOT an "
                            "independent continuum reference — no published benchmark of the combined problem exists (BK-R12-1)",
            "role": "full tangent Newton (V-3, OD-R12-4) of the same discrete problem: the difference is the method error of N = 1 (D-025); "
                    "an observation, not a criterion",
            "newton_criteria": "||grad Pi_h||/(q||f||) <= 1e-11 with backtracking (fixed before comparison)",
            "levels": rows, "wall_s": time.perf_counter() - t0}


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="python -m kkvim_reference.r12_full2d")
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
