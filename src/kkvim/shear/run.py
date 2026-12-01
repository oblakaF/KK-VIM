"""One R8/R9 calculation: input checks, the KK-VIM run in dimensionless form, post-processing, SI values (D-072).

The problem is solved with lengths divided by a, E = 1 and q = 1 (review R8 6.4): x' = x/a, t' = t/a, w' = w E/(q a), so
w_bar = w D/(q a^4) = w' D'. SI values: w = w' q a/E, psi = psi' q/E, M = M' q a^2, Q = Q' q a, sigma = sigma' q.
A CC calculation of R9 is repeated on the grid 2n (review R9 5.3) and carries the two-grid estimate with label
DISCRETIZATION_ERROR_ESTIMATE; for the other cases the second grid is optional (an observation, not a requirement).
"""

import math
import time
from dataclasses import dataclass, field

import numpy as np

from kkvim.shear import APPLICATION_STATUS, DECISION, SPECS, THEORIES, models, policy, post
from kkvim.shear import kkvim_system as ks
from kkvim.shear.energy import Discretization

RESULT_STATUSES = ("CONVERGED", "MAX_HALFSTEPS")
ERROR_STATUSES = ("ERROR_INADMISSIBLE_START", "ERROR_DEGENERATE_FACTOR", "ERROR_NOT_SPD", "ERROR_SOLVE_ACCURACY",
                  "ERROR_ENERGY_INCREASE", "ERROR_NONFINITE")


class InputError(ValueError):
    pass


@dataclass
class Request:
    theory: str
    a: float
    b: float
    t: float
    E: float
    nu: float
    q: float
    bc: str
    nx: int
    ny: int
    N: int = 1
    s_max: int = policy.S_MAX_DEFAULT
    kappa2: float | None = None
    eps_E: float | None = None
    eps_w: float | None = None
    m_eval: float = policy.M_EVAL_DEFAULT
    rank_rtol: float | None = None
    tau_solve: float | None = None
    start: str = "compatible"
    mode: str = "standard"
    second_grid: bool | None = None
    user: frozenset = frozenset()
    start_factors: dict | None = None


@dataclass
class Result:
    doc: dict
    arrays: dict = field(default_factory=dict)
    factors: dict = field(default_factory=dict)
    history: list = field(default_factory=list)
    second_history: list = field(default_factory=list)


def _finite_positive(name, v):
    if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
        raise InputError(f"{name} must be a finite positive number (got {v!r})")


def check(req: Request) -> Request:
    if req.theory not in THEORIES:
        raise InputError(f"theory must be one of {sorted(THEORIES)}")
    for name in ("a", "b", "t", "E", "q"):
        _finite_positive(name, getattr(req, name))
    if not (isinstance(req.nu, (int, float)) and math.isfinite(req.nu) and -1.0 < req.nu < 0.5):
        raise InputError("nu must satisfy -1 < nu < 1/2 (review R8 3.2)")
    if req.t >= min(req.a, req.b):
        raise InputError("t must be smaller than min(a, b)")
    if req.bc not in models.BCS:
        raise InputError(f"bc must be SSH or CC (SSS and CC' are not in the first implementation: review R8 3.6, R9 3.6); got {req.bc!r}")
    if req.theory == "fsdt":
        if req.kappa2 is None:
            req.kappa2 = policy.KAPPA2_DEFAULT
        _finite_positive("kappa2", req.kappa2)
        if req.kappa2 > 1.0:
            raise InputError("kappa2 must lie in (0, 1]")
    elif req.kappa2 is not None:
        raise InputError("kappa2 is not an input of R9 (TSDT has no shear coefficient, OD-R9-2)")
    for name in ("nx", "ny"):
        n = getattr(req, name)
        if not (isinstance(n, int) and policy.GRID_MIN <= n <= policy.GRID_MAX and n % 2 == 0):
            raise InputError(f"{name} must be an even integer in [{policy.GRID_MIN}, {policy.GRID_MAX}] (a node at the centre)")
    if req.mode not in ("standard", "research"):
        raise InputError("mode must be standard or research")
    allowed = policy.N_RESEARCH if req.mode == "research" else policy.N_STANDARD
    if req.N not in allowed:
        raise InputError(f"N = {req.N} is not available in {req.mode} mode (allowed {allowed}; N = 4-6 is the documented path, "
                         "not authorised: OD-C8)")
    if not (isinstance(req.s_max, int) and 1 <= req.s_max <= policy.S_MAX_LIMIT):
        raise InputError(f"s_max must be an integer in [1, {policy.S_MAX_LIMIT}]")
    for name in ("eps_E", "eps_w", "rank_rtol", "tau_solve"):
        v = getattr(req, name)
        if v is not None:
            _finite_positive(name, v)
    _finite_positive("m_eval", req.m_eval)
    if req.start not in ("compatible", "incompatible", "given"):
        raise InputError("start must be compatible, incompatible (research) or given")
    if req.start == "incompatible" and req.mode != "research":
        raise InputError("the incompatible start is a research start (review R8 5.2): use mode research")
    if req.start == "given" and req.start_factors is None:
        raise InputError("start = given needs start_factors")
    required = req.theory == "tsdt" and req.bc == "CC"
    if required and req.second_grid is False:
        raise InputError("an R9 CC result is always computed on n and 2n with the two-grid estimate (review R9 5.3)")
    two = req.second_grid if req.second_grid is not None else required
    if two and 2 * max(req.nx, req.ny) > policy.GRID_MAX:
        raise InputError(f"the second grid 2n must not exceed {policy.GRID_MAX} (R9 CC is always computed on n and 2n)")
    req.second_grid = bool(two)
    return req


def _disc(req, nx, ny):
    a = req.a
    return Discretization(req.theory, req.bc, nx, ny, 1.0, req.b / a, req.t / a, 1.0, req.nu, req.kappa2, 1.0)


def _settings(req):
    return ks.Settings(N=req.N, s_max=req.s_max, eps_E=req.eps_E, eps_w=req.eps_w, m_eval=req.m_eval, rank_rtol=req.rank_rtol,
                       tau_solve=req.tau_solve, start=req.start, mode=req.mode, start_factors=req.start_factors)


def _hist_rows(history, Dp, phase):
    rows = []
    for r in history:
        rows.append({"phase": phase, **r, "w_bar_centre": r["w_centre"] * Dp})
    return rows


def run(req: Request, progress=None, should_stop=None) -> Result:
    req = check(req)
    t0 = time.monotonic()
    a, q, E = req.a, req.q, req.E
    disc = _disc(req, req.nx, req.ny)
    Dp = disc.const["D"]
    D = models.constants(E, req.nu, req.t, req.kappa2)["D"]

    def step(phase):
        if progress is None:
            return None
        return lambda row: progress({"phase": phase, "s": row["s"], "direction": row["direction"], "Pi": row["Pi"],
                                     "w_bar_centre": row["w_centre"] * Dp, "rel_dPi_cycle": row["rel_dPi_cycle"],
                                     "rel_dw_cycle": row["rel_dw_cycle"], "cond_orth": row["cond_orth"], "s_max": req.s_max})

    out = ks.run(disc, _settings(req), step("main"), should_stop)
    doc = base_doc(req, D)
    doc["start"] = out.start_info
    doc["warnings"] = list(out.warnings)
    if min(req.a, req.b) / req.t < 5 and req.theory == "fsdt":
        doc["warnings"].append("OUT_OF_THEORY_RANGE")
    doc["status"], doc["s"], doc["detail"] = out.status, out.s, out.detail
    res = Result(doc, history=_hist_rows(out.history, Dp, "main"))
    if not out.has_result:
        doc["result"] = None
        doc["seconds"] = round(time.monotonic() - t0, 3)
        return res
    f = post.fields(disc, out.u)
    ic, jc = disc.nx // 2, disc.ny // 2
    arrays = {}
    for k, v in f.items():
        arrays[k] = np.asarray(v) * post.scale_of(k, q, a, E)
    res.arrays = arrays
    res.factors = {f"X_{fl}": out.X[fl] for fl in models.FIELDS} | {f"Y_{fl}": out.Y[fl] for fl in models.FIELDS}
    res.factors["x_free_w"], res.factors["y_free_w"] = disc.ax["w"].x[disc.ax["w"].free] * a, disc.ay["w"].x[disc.ay["w"].free] * a
    last = out.history[-1]
    wc = float(arrays["w"][ic, jc])
    pi_scale = q * q * a ** 3 / E
    doc["result"] = {
        "w_centre": float(wc), "w_bar_centre": float(wc * D / (q * a ** 4)), "w_max_abs": float(np.abs(arrays["w"]).max()),
        "w_bar_max_abs": float(np.abs(arrays["w"]).max() * D / (q * a ** 4)),
        "Mx_centre": float(arrays["Mx"][ic, jc]), "My_centre": float(arrays["My"][ic, jc]),
        "M_bar_x_centre": float(arrays["Mx"][ic, jc] / (q * a ** 2)),
        "sigma_x_bottom_centre": float(arrays["sigma_x_bottom"][ic, jc]),
        "Qx_max_abs": float(np.abs(arrays["Qx"]).max()), "Q_bar_x_max_abs": float(np.abs(arrays["Qx"]).max() / (q * a)),
        "Pi": last["Pi"] * pi_scale, "Pi_dimensionless": last["Pi"], "rel_dPi_cycle": last["rel_dPi_cycle"],
        "rel_dw_cycle": last["rel_dw_cycle"], "max_cond_orth": max(r["cond_orth"] for r in out.history),
        "transfer_note": "cell quantities moved to nodes by ops1d.cells_to_nodes (mean inside, linear extrapolation at the ends)",
        "stress_note": ("tau_*_kinematic and tau_*_equilibrium are two different quantities (review R8 3.7, R9-13), both labelled; "
                        "sigma on z = -t/2 (top) and z = +t/2 (bottom), z downward"),
    }
    if out.status == "MAX_HALFSTEPS":
        doc["result"]["label"] = ("MAX_HALFSTEPS: s_max half-steps made; the stopping tolerances eps_E, eps_w are "
                                  + ("given but not met" if req.eps_E is not None and req.eps_w is not None else "NOT_SET (NUMERICAL_SPEC)"))
    if req.second_grid:
        r2 = Request(**{**req.__dict__, "nx": 2 * req.nx, "ny": 2 * req.ny, "second_grid": False, "start_factors": None,
                        "start": "compatible" if req.start == "given" else req.start})
        d2 = _disc(r2, r2.nx, r2.ny)
        o2 = ks.run(d2, _settings(r2), step("second_grid"), should_stop)
        res.second_history = _hist_rows(o2.history, Dp, "second_grid")
        second = {"nx": r2.nx, "ny": r2.ny, "status": o2.status, "s": o2.s, "detail": o2.detail}
        if o2.status == "CANCELLED":
            doc["status"], doc["detail"] = "CANCELLED", "stopped by the user during the second grid"
            doc["result"] = None
            res.arrays, res.factors = {}, {}
        elif o2.has_result:
            g2 = d2.grid(o2.u, "w")
            w2 = float(g2[r2.nx // 2, r2.ny // 2] * q * a / E)
            m2 = float(np.abs(g2).max() * q * a / E)
            rich = w2 + (w2 - wc) / 3.0
            second.update(w_centre=w2, w_bar_centre=w2 * D / (q * a ** 4), w_max_abs=m2,
                          richardson_w_centre=rich, richardson_w_bar_centre=rich * D / (q * a ** 4),
                          estimate_relative=abs(w2 - wc) / 3.0 / abs(rich),
                          estimate_relative_coarse=abs(rich - wc) / abs(rich),
                          note="two-grid Richardson with the assumed order 2 (review R9 5.3); an estimate, not a bound")
            if req.theory == "tsdt" and req.bc == "CC":
                doc["warnings"].append("DISCRETIZATION_ERROR_ESTIMATE")
        else:
            second["note"] = "no result on the second grid: the estimate is not available"
            if req.theory == "tsdt" and req.bc == "CC":
                doc["warnings"].append("DISCRETIZATION_ERROR_ESTIMATE_NOT_AVAILABLE")
        doc["second_grid"] = second
    doc["seconds"] = round(time.monotonic() - t0, 3)
    return res


def base_doc(req, D):
    spec_file, spec_sha = SPECS[req.theory]
    inp = {"a": {"value": req.a, "unit": "m"}, "b": {"value": req.b, "unit": "m"}, "t": {"value": req.t, "unit": "m"},
           "E": {"value": req.E, "unit": "Pa"}, "nu": {"value": req.nu, "unit": "1"}, "q": {"value": req.q, "unit": "Pa"},
           "bc": req.bc, "nx": req.nx, "ny": req.ny, "N": req.N, "mode": req.mode, "start": req.start}
    if req.theory == "fsdt":
        inp["kappa2"] = {"value": req.kappa2, "unit": "1"}
    k = models.constants(req.E, req.nu, req.t, req.kappa2)
    derived = {"D": {"value": D, "unit": "N·m", "definition": "E t^3 / (12 (1 - nu^2))"},
               "G": {"value": k["G"], "unit": "Pa", "definition": "E / (2 (1 + nu))"},
               "a_over_t": {"value": req.a / req.t, "unit": "1", "definition": "a / t"},
               "b_over_a": {"value": req.b / req.a, "unit": "1", "definition": "b / a"}}
    if req.theory == "fsdt":
        derived["S"] = {"value": k["S"], "unit": "N/m", "definition": "kappa^2 G t"}
    else:
        derived["thickness_coefficients"] = {"value": "17/315, -8/315, 1/252, 8/15", "unit": "1",
                                             "definition": "TSDT energy, review R9 3.4"}
    return {
        "core_schema": "kkvim.shear/1", "application_status": APPLICATION_STATUS, "decision": DECISION, "theory": req.theory,
        "theory_name": THEORIES[req.theory], "specification": {"file": spec_file, "sha256": spec_sha,
                                                              "owner_decisions": SPECS["owner"][0], "owner_decisions_sha256": SPECS["owner"][1]},
        "model": model_text(req.theory), "input": inp, "derived": derived,
        "numerical_policy": policy.record(req.theory, req.kappa2, req.s_max, req.eps_E, req.eps_w, req.m_eval, req.rank_rtol,
                                          req.tau_solve, set(req.user)),
        "scheme": ("FSDT staggered scheme (review R8 6.2)" if req.theory == "fsdt" else "TSDT scheme B (review R9 5.1)"),
        "method": ("KK-VIM, three fields with separate factors, coupled half-step (OD-C1, OD-C2; Q-R89-1 open), order Y1, X2, ... "
                   "(D-030), half-step = exact restriction P^T K_h P (OD-C4)"),
        "levels": {"A_author": "half-step condition, order of half-steps", "B_project": "multi-field extension, discrete energy",
                   "C_engineering": "QR, Cholesky, sparse products, transfer of cell values to nodes"},
        "limits": limits(req.theory, req.bc),
    }


def model_text(theory):
    if theory == "fsdt":
        return ("R8: static FSDT of Uflyand–Mindlin in displacements w, psi_x, psi_y (L-063 [10]-[12], [19]; L-100 (III.54)-(III.58)); "
                "not Reissner 1945; S = kappa^2 G t")
    return ("R9: linear static isotropic TSDT of Reddy (L-068 (5), (18)-(21); L-069 (12)); energy coefficients 17/315, -8/315, 1/252, "
            "8/15; no shear coefficient")


def limits(theory, bc):
    out = ["RESEARCH_ONLY / NOT_QUALIFIED: no acceptance of R7, R8 or R9; no claim of convergence in s or N (review R8 4.8).",
           "The author's definition of the KK-VIM for a vector of unknowns with separate factors is not established (Q-R89-1); "
           "the three-field form is a project extension (OD-C1).",
           "Stopping tolerances, rank cut-off and minimum grids of NUMERICAL_SPEC are not approved (PROPOSED / NOT_SET).",
           "Kirchhoff rank certificates are not transferred to the three-field system."]
    if theory == "tsdt" and bc == "CC":
        out.append("TSDT CC: large discretization error on practical grids (review R9 5.3); the edge zone is proven for cylindrical "
                   "bending and consistent with the 2D error; the full 2D mechanism (corners) is not established (Q-R9-4).")
    if theory == "fsdt":
        out.append("FSDT: kappa^2 is a model parameter; the primary source of 5/6 (Reissner 1947) is not in the library (OD-R8-2).")
    out.append("No 3D reference of CCCC under uniform load: the theory error of CC is not assessed.")
    return out
