"""FEM worker of the GUI: one isolated process solves a linear Kirchhoff-Love plate with the Morley triangle (scikit-fem).

Independence. This package imports only the standard library, NumPy, SciPy and scikit-fem. It never imports ``kkvim`` (the
KK-VIM solver), ``kkvim_reference`` or ``kkvim_gui`` (tests/test_gui_independence.py): it receives only the physical
input of the plate, the supports and its OWN mesh resolution (independent of the finite-difference grid) and never sees a
KK-VIM or D2 matrix, factor or field. The GUI starts ``python -I -m kkvim_fem_worker`` (``kkvim_gui.backend.fem_job``) and
exchanges JSON only.

Basis (engineering numerical choice of the project, level V of AGENTS.md; D-015 lists FEM as an independent check and
leaves the library to a later decision, D-028 "Не входит"; the owner's task GUI-VIM-N16-COMPARISON-01 FEM extension, 2026-12-02,
names scikit-fem 12.0.2 with the Morley element):

- scikit-fem 12.0.2, docs/examples/ex02.py "Kirchhoff plate bending problem"
  (https://scikit-fem.readthedocs.io/en/stable/listofexamples.html, Example 2): the bilinear form
  ``t^3/12 * ddot(C(dd(u)), dd(v))`` with ``C(T) = E/(1+nu) (T + nu/(1-nu) tr(T) I)`` and the load form ``q v``, copied
  unchanged (the same forms as scratch/published_plate_fem_comparison_01/run_fem.py, which produced the stored FEM values of
  benchmarks_v1.json).
- Correspondence with the accepted plate model (own derivation, checkable): E t^3/(12 (1+nu)) = D (1-nu) and
  D (1-nu) nu/(1-nu) = D nu with D = E t^3/(12 (1-nu^2)), so the form equals
  a(w, v) = ∫ D [(1-nu) w_,ij v_,ij + nu Δw Δv] dΩ — the Kirchhoff-Love bending energy with the Poisson terms
  (Timoshenko, Woinowsky-Krieger, L-107; the strain energy whose Euler equation is D ΔΔw = q). The weak problem is
  a(w, v) = ∫ q v dΩ for all admissible v. ``checks`` reports the energy of exactly representable quadratics
  (x², xy, y²) against 4 D|Ω|, 2 D (1-nu)|Ω|, 4 D|Ω| as an executed consistency check of the form.

Element and boundary conditions (Morley: piecewise quadratic, nonconforming; DOFs = w at the vertices ("u") and the
normal derivative dw/dn at the edge midpoints ("u_n")):

- SSSS: w = 0 at every boundary vertex (essential); the normal moment M_n = 0 is the natural condition of the weak form
  (the boundary "u_n" DOFs stay free).
- CCCC: w = 0 at every boundary vertex and dw/dn = 0 at every boundary edge midpoint (all boundary DOFs).
These are DISCRETE constraints on the Morley DOFs: the continuous conditions w = 0 or dw/dn = 0 along the whole edge are
not enforced pointwise (the element is nonconforming); nothing more is claimed.

Mesh: ``MeshTri.init_tensor`` on (0, a) × (0, b) with m_x × m_y rectangular cells, two triangles per cell (the diagonal of
scikit-fem's tensor mesh). With even m_x and m_y the centre (a/2, b/2) is a mesh vertex and w_c is its vertex DOF; otherwise
no centre value is given (nothing is interpolated).

Moments and stresses (R6 conventions, docs/R6_MOMENTS_IMPLEMENTATION.md, 3; L-107 (101), (102), pp. 97-98):
M_x = -D (w_xx + nu w_yy), M_y = -D (w_yy + nu w_xx), M_xy = D (1-nu) w_xy (vector convention of L-107);
sigma_x = 12 M_x z/t^3, sigma_y = 12 M_y z/t^3, tau_xy = -12 M_xy z/t^3 with z downward, bottom surface z = +t/2, top
z = -t/2. The Morley w is quadratic in every triangle, so its curvature and therefore M and sigma are CONSTANT PER ELEMENT:
these "element" values are the FEM quantities. "Recovered" vertex values are the area-weighted average of the element
constants of the triangles sharing the vertex — a post-processing choice of this worker, not FEM unknowns, and labelled so.

Contract ``kkvim-fem-worker/1`` (one request per process):

    stdin  {"contract", "supports": "SSSS" | "CCCC", "a", "b", "t", "E", "nu", "q", "m_x", "m_y"}           SI: m, Pa
    stdout {"contract", "state": "ok" | "out_of_scope" | "rejected" | "error", "reason", "inputs" (echo), "method",
            "source", "D", "mesh", "boundary", "result", "checks", "timing", "runtime", "versions"}

Timing (seconds, ``time.perf_counter`` of this process; one execution, an observation): ``import_s`` — NumPy, SciPy and
scikit-fem; ``mesh_s`` — mesh and basis; ``assemble_s`` — stiffness matrix and load vector; ``solve_s`` — boundary DOFs,
condensation and the sparse direct solve (scipy.sparse.linalg.spsolve through skfem.solve); ``post_s`` — residual, vertex
field, curvatures, moments, stresses, checks and conversion to lists; ``worker_s`` — from the entry of ``main`` to the end
of the computation. Interpreter start, serialization and transfer are outside these timers (the GUI measures the wall time).
"""

import time

CONTRACT = "kkvim-fem-worker/1"
INPUT_KEYS = ("a", "b", "t", "E", "nu", "q")
MESH_KEYS = ("m_x", "m_y")
SUPPORTS = ("SSSS", "CCCC")
MAX_CELLS = 256 * 256  # engineering limit of the GUI (not a scientific limit): 131 072 triangles
SKFEM_VERSION = "12.0.2"
METHOD = ("scikit-fem 12.0.2, nonconforming Morley triangle (ElementTriMorley), ex02 bilinear form "
          "t^3/12 ddot(C(dd(u)), dd(v)), load q v; MeshTri.init_tensor, two triangles per cell; skfem.condense + skfem.solve "
          "(scipy.sparse.linalg.spsolve)")
SOURCE = ("Independent FEM of the linear Kirchhoff-Love plate (D-015): a DIFFERENT discretization of the same plate model "
          "(not the discrete problem of KK-VIM or D2); scikit-fem docs Example 2 (ex02.py)")
BC_TEXT = {"SSSS": "w = 0 at boundary vertices (essential); M_n = 0 natural; boundary u_n DOFs free",
           "CCCC": "w = 0 at boundary vertices and dw/dn = 0 at boundary edge midpoints (all boundary DOFs)"}
ELEMENT_ROLE = "element: constant per triangle (Morley curvature), the FEM quantity"
RECOVERED_ROLE = "recovered: area-weighted vertex average of element constants (post-processing, not an FEM unknown)"


def _float(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {value!r}")
    return float(value)


def _int(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    return value


def runtime() -> dict:
    import os
    import platform

    return {"python": platform.python_version(), "implementation": platform.python_implementation(),
            "platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
            "cpu_count": os.cpu_count()}


def flexural_rigidity(E, t, nu):
    """D = E t^3 / (12 (1 - nu^2)) (L-107); computed here, never imported from the reference package."""
    return E * t ** 3 / (12.0 * (1.0 - nu ** 2))


def _validate(request):
    if not isinstance(request, dict) or request.get("contract") != CONTRACT:
        raise TypeError(f"unknown contract {request.get('contract') if isinstance(request, dict) else request!r}")
    a, b, t, E, nu, q = (_float(request[key], key) for key in INPUT_KEYS)
    m_x, m_y = (_int(request[key], key) for key in MESH_KEYS)
    supports = request.get("supports")
    return supports, a, b, t, E, nu, q, m_x, m_y


def _domain(supports, a, b, t, E, nu, q, m_x, m_y):
    """A reason the input is not accepted, or ''."""
    import math

    if supports not in SUPPORTS:
        return f"supports {supports!r}: the live FEM covers SSSS and CCCC (linear Kirchhoff-Love) only"
    if not all(math.isfinite(v) for v in (a, b, t, E, nu, q)):
        return "all inputs must be finite"
    if a <= 0 or b <= 0 or t <= 0 or E <= 0:
        return "a, b, t and E must be positive"
    if not 0.0 <= nu < 0.5:
        return "nu must satisfy 0 <= nu < 0.5"
    if m_x < 2 or m_y < 2:
        return "the mesh needs at least 2 x 2 cells"
    return ""


def solve(supports, a, b, t, E, nu, q, m_x, m_y, timing=None):
    """The FEM solution of one plate; returns (D, mesh, boundary, result, checks). Pure computation, no I/O."""
    timing = {} if timing is None else timing
    t0 = time.perf_counter()
    import numpy as np
    from skfem import Basis, BilinearForm, ElementTriMorley, LinearForm, MeshTri, condense, solve as sk_solve
    from skfem.helpers import dd, ddot, eye, trace

    t1 = time.perf_counter()
    timing["import_s"] = t1 - t0
    D = flexural_rigidity(E, t, nu)

    def C(T):  # ex02, unchanged
        return E / (1 + nu) * (T + nu / (1 - nu) * eye(trace(T), 2))

    @BilinearForm
    def bilinf(u, v, _):  # ex02, unchanged
        return t ** 3 / 12.0 * ddot(C(dd(u)), dd(v))

    @LinearForm
    def load(v, _):  # ex02 with the load q
        return q * v

    xs = a * np.arange(m_x + 1) / m_x
    ys = b * np.arange(m_y + 1) / m_y
    mesh = MeshTri.init_tensor(xs, ys)
    basis = Basis(mesh, ElementTriMorley())
    t2 = time.perf_counter()
    K = bilinf.assemble(basis)
    f = load.assemble(basis)
    t3 = time.perf_counter()
    view = basis.get_dofs()
    if supports == "CCCC":
        dofs = np.unique(view.all())
    else:
        dofs = np.unique(view.all("u"))
    bn, bf = mesh.boundary_nodes(), mesh.boundary_facets()
    w_dofs = np.unique(basis.nodal_dofs[0, bn])
    wn_dofs = np.unique(basis.facet_dofs[0, bf])
    Ac, fc, x0, I = condense(K, f, D=dofs)
    x = sk_solve(Ac, fc, x0, I)
    t4 = time.perf_counter()

    p, tri = mesh.p, mesh.t
    xI = x[I]
    res_vec = Ac @ xI - fc
    rel_res = float(np.linalg.norm(res_vec) / np.linalg.norm(fc)) if np.linalg.norm(fc) else float(np.linalg.norm(res_vec))
    asym = float(abs(K - K.T).max() / abs(K).max())
    # vertex field on the (m_x + 1) x (m_y + 1) lattice, axis 0 = x (the layout of the GUI fields)
    iv = np.rint(p[0] / (a / m_x)).astype(int)
    jv = np.rint(p[1] / (b / m_y)).astype(int)
    w_vertex = x[basis.nodal_dofs[0]]
    field = np.full((m_x + 1, m_y + 1), np.nan)
    field[iv, jv] = w_vertex
    centre = None
    if m_x % 2 == 0 and m_y % 2 == 0:
        k = np.where((iv == m_x // 2) & (jv == m_y // 2))[0]
        centre = int(k[0]) if len(k) == 1 else None
    w_c = None if centre is None else float(w_vertex[centre])
    kmax = int(np.argmax(np.abs(w_vertex)))
    # element curvature (constant in a Morley triangle): mean of the quadrature values; the spread is reported
    hess = basis.interpolate(x).hess  # (2, 2, n_elements, n_qp)
    kxx, kyy, kxy = hess[0, 0].mean(axis=1), hess[1, 1].mean(axis=1), hess[0, 1].mean(axis=1)
    spread = float(max(np.ptp(hess[0, 0], axis=1).max(), np.ptp(hess[1, 1], axis=1).max(), np.ptp(hess[0, 1], axis=1).max()))
    Mx = -D * (kxx + nu * kyy)
    My = -D * (kyy + nu * kxx)
    Mxy = D * (1.0 - nu) * kxy
    z = t / 2.0  # bottom surface (z downward); the top surface has the opposite sign
    sx, sy, txy = 12.0 * Mx * z / t ** 3, 12.0 * My * z / t ** 3, -12.0 * Mxy * z / t ** 3
    # element areas, centroids
    P = p[:, tri]  # (2, 3, ne)
    signed = 0.5 * ((P[0, 1] - P[0, 0]) * (P[1, 2] - P[1, 0]) - (P[0, 2] - P[0, 0]) * (P[1, 1] - P[1, 0]))
    area = np.abs(signed)  # scikit-fem's tensor mesh lists triangles in both orientations
    centroid = P.mean(axis=1)

    def recovered(values):
        num = np.zeros(p.shape[1])
        den = np.zeros(p.shape[1])
        for c in range(3):
            np.add.at(num, tri[c], values * area)
            np.add.at(den, tri[c], area)
        out = np.full((m_x + 1, m_y + 1), np.nan)
        out[iv, jv] = num / den
        return out

    rec = {name: recovered(v) for name, v in (("Mx", Mx), ("My", My), ("Mxy", Mxy))}

    def extreme(values, where):
        k = int(np.argmax(np.abs(values)))
        return {"value": float(values[k]), "x": float(where[0][k]), "y": float(where[1][k]), "index": k}

    euler = p.shape[1] - mesh.facets.shape[1] + tri.shape[1]
    one = basis.project(lambda xx: 1.0 + 0.0 * xx[0])
    checks = {
        "all_finite": bool(np.isfinite(x).all()),
        "rel_residual_condensed": rel_res,
        "K_rel_asymmetry": asym,
        "total_load_rel_err": float(abs(f @ one - q * a * b) / abs(q * a * b)) if q else None,
        "mesh_min_area_m2": float(area.min()),
        "mesh_area_rel_err": float(abs(area.sum() - a * b) / (a * b)),
        "mesh_nondegenerate": bool((area > 0).all()),
        "mesh_orientation_counts": {"counterclockwise": int((signed > 0).sum()), "clockwise": int((signed < 0).sum())},
        "mesh_euler_characteristic": int(euler),
        "boundary_w_dofs_zero": bool(np.all(x[w_dofs] == 0.0)),
        "boundary_wn_dofs_zero": bool(np.all(x[wn_dofs] == 0.0)),
        "curvature_spread_in_element": spread,
    }
    for name, fun, ref in (("x2", lambda xx: xx[0] ** 2, 4 * D * a * b), ("xy", lambda xx: xx[0] * xx[1], 2 * D * (1 - nu) * a * b),
                           ("y2", lambda xx: xx[1] ** 2, 4 * D * a * b)):
        u = basis.project(fun)
        checks[f"energy_{name}_rel_err"] = float(abs(u @ (K @ u) - ref) / ref)
    t5 = time.perf_counter()
    timing.update(mesh_s=t2 - t1, assemble_s=t3 - t2, solve_s=t4 - t3, post_s=t5 - t4)
    mesh_info = {"m_x": m_x, "m_y": m_y, "cells": m_x * m_y, "triangles": int(tri.shape[1]), "vertices": int(p.shape[1]),
                 "edges": int(mesh.facets.shape[1]), "ndofs": int(K.shape[0]), "free_dofs": int(len(I)), "nnz_K": int(K.nnz),
                 "h_x_m": a / m_x, "h_y_m": b / m_y, "diagonals": "scikit-fem MeshTri.init_tensor (two triangles per cell)",
                 "p": p.tolist(), "t": tri.tolist()}
    boundary = {"supports": supports, "text": BC_TEXT[supports], "boundary_vertices": int(len(bn)), "boundary_edges": int(len(bf)),
                "constrained_w": int(len(w_dofs)), "constrained_w_n": int(len(wn_dofs)) if supports == "CCCC" else 0,
                "free_boundary_w_n": 0 if supports == "CCCC" else int(len(wn_dofs)), "constrained_total": int(len(dofs)),
                "note": "discrete constraints on the Morley DOFs; the continuous boundary conditions are not enforced pointwise"}
    result = {
        "w_centre_m": w_c,
        "centre_reason": "" if w_c is not None else "the centre (a/2, b/2) is not a mesh vertex (odd m_x or m_y): no value",
        # beta = w_c D/(q a^4) is normalized by the load: undefined for q = 0 (the field is then exactly zero: K w = 0)
        "beta_a": None if w_c is None or q == 0 else w_c * D / (q * a ** 4),
        "beta_reason": ("" if w_c is not None and q != 0 else
                        "q = 0: the load-normalized coefficient beta = w_c D/(q a^4) is undefined" if w_c is not None else
                        "no centre value"),
        "w_max_abs_vertex": {"w_m": float(w_vertex[kmax]), "x": float(p[0, kmax]), "y": float(p[1, kmax]),
                             "definition": "largest |w| over the vertex DOFs (not the maximum of the piecewise quadratic)"},
        "field_m": field.tolist(),
        "element": {"role": ELEMENT_ROLE, "area_m2": area.tolist(), "cx": centroid[0].tolist(), "cy": centroid[1].tolist(),
                    "kxx": kxx.tolist(), "kyy": kyy.tolist(), "kxy": kxy.tolist(),
                    "Mx": Mx.tolist(), "My": My.tolist(), "Mxy": Mxy.tolist(),
                    "sigma_x_bottom": sx.tolist(), "sigma_y_bottom": sy.tolist(), "tau_xy_bottom": txy.tolist()},
        "element_extrema": {name: extreme(v, centroid) for name, v in (("Mx", Mx), ("My", My), ("Mxy", Mxy),
                                                                      ("sigma_x_bottom", sx), ("sigma_y_bottom", sy),
                                                                      ("tau_xy_bottom", txy))},
        "recovered": {"role": RECOVERED_ROLE, **{k: v.tolist() for k, v in rec.items()}},
        "conventions": "M_x = -D(w_xx + nu w_yy), M_y = -D(w_yy + nu w_xx), M_xy = D(1-nu) w_xy (L-107 vector convention); "
                       "sigma = 12 M z/t^3, tau_xy = -12 M_xy z/t^3; z downward, bottom z = +t/2 (top: opposite sign)",
        "units": {"w": "m", "M": "N*m/m", "sigma": "Pa", "kappa": "1/m"},
    }
    return D, mesh_info, boundary, result, checks


def compute(request: dict, t_entry: float | None = None) -> dict:
    """Run the FEM for one request of the contract; never raises (the state names the outcome)."""
    t_entry = time.perf_counter() if t_entry is None else t_entry
    out = {"contract": CONTRACT, "state": "error", "reason": "", "inputs": request, "method": METHOD, "source": SOURCE,
           "D": None, "mesh": None, "boundary": None, "result": None, "checks": None, "timing": {}, "runtime": runtime(),
           "versions": {}}
    try:
        supports, a, b, t, E, nu, q, m_x, m_y = _validate(request)
    except (KeyError, TypeError) as exc:
        out.update(state="rejected", reason=f"invalid request: {exc}")
        return out
    reason = _domain(supports, a, b, t, E, nu, q, m_x, m_y)
    if reason:
        out.update(state="rejected", reason=reason)
        return out
    if m_x * m_y > MAX_CELLS:
        out.update(state="out_of_scope", reason=f"mesh {m_x} x {m_y}: {m_x * m_y} cells exceed the engineering limit "
                                                f"{MAX_CELLS} of the GUI; not computed")
        return out
    try:
        D, mesh, boundary, result, checks = solve(supports, a, b, t, E, nu, q, m_x, m_y, out["timing"])
    except ImportError as exc:
        out.update(state="error", reason=f"scikit-fem not available: {exc}")
        return out
    except Exception as exc:  # noqa: BLE001 - reported to the GUI as a failed reference, never as a value
        out.update(state="error", reason=f"{type(exc).__name__}: {exc}")
        return out
    out["timing"]["worker_s"] = time.perf_counter() - t_entry
    if not checks["all_finite"]:
        out.update(state="error", reason="the FEM solution is not finite", D=D, mesh=mesh, boundary=boundary, checks=checks)
        return out
    out.update(state="ok", D=D, mesh=mesh, boundary=boundary, result=result, checks=checks)
    try:
        from importlib import metadata

        out["versions"] = {name: metadata.version(name) for name in ("scikit-fem", "numpy", "scipy")}
    except Exception:  # noqa: BLE001 - versions are informative only
        pass
    return out


def summary(answer: dict) -> dict:
    """The answer without the arrays (CLI, logs)."""
    res = answer.get("result") or {}
    mesh = answer.get("mesh") or {}
    return {k: v for k, v in answer.items() if k not in ("result", "mesh")} | {
        "mesh": {k: v for k, v in mesh.items() if k not in ("p", "t")},
        "result": {k: v for k, v in res.items() if k not in ("field_m", "element", "recovered")}}


def cli(argv) -> int:
    """``python -m kkvim_fem_worker --supports CCCC --a 1 --b 1 --t 0.01 --E 2.1e11 --nu 0.3 --q 1000 --mesh 32 32
    [--out answer.json]``: one FEM calculation from the command line; prints the summary (no arrays)."""
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(prog="python -m kkvim_fem_worker", description="Live independent FEM (Morley, scikit-fem)")
    ap.add_argument("--supports", choices=SUPPORTS, required=True)
    for key in INPUT_KEYS:
        ap.add_argument(f"--{key}", type=float, required=True)
    ap.add_argument("--mesh", type=int, nargs=2, metavar=("M_X", "M_Y"), required=True)
    ap.add_argument("--out", help="write the complete JSON answer (fields included) to this file")
    ns = ap.parse_args(argv)
    request = {"contract": CONTRACT, "supports": ns.supports, **{k: getattr(ns, k) for k in INPUT_KEYS},
               "m_x": ns.mesh[0], "m_y": ns.mesh[1]}
    answer = compute(request)
    if ns.out:
        Path(ns.out).write_text(json.dumps(answer), encoding="utf-8")
    print(json.dumps(summary(answer), indent=1))
    return 0 if answer["state"] == "ok" else 1


def main(argv=None) -> int:
    import json
    import sys

    argv = sys.argv[1:] if argv is None else argv
    if argv:
        return cli(argv)
    t_entry = time.perf_counter()
    try:
        request = json.loads(sys.stdin.read())
    except ValueError as exc:
        request = {"contract": None, "error": str(exc)}
    answer = compute(request, t_entry)
    sys.stdout.write(json.dumps(answer, ensure_ascii=True))
    sys.stdout.flush()
    return 0
