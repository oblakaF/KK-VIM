"""Monotonic loading of R12 (D-013; D-074): levels 0 < q_1 < q_2 < ..., warm start by the factors AND Ebar of the accepted level
(R11 OD-3 variant B; C3 holds at the start: Ebar = E_s(z) of that level). The first level starts from z = 0 with Ebar = 1 (Birger 1deg,
= E_s(0)/E_0). Only CONVERGED is accepted; then UNLOADING_DETECTED (deformation theory needs simple loading; R12r 8) is checked
against the previous accepted level: a level with unloading is not accepted (diagnostic) and the loading stops. NEAR_LIMIT_LOAD is a
warning of an accepted level, never a statement about the load capacity. Subdivision (minimum increment dq / 2^k) only from a warm
start. Physical SI input; solved in the scaled units of ``discrete``.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from kkvim.combined import BOUNDARY, FIELDS
from kkvim.combined import solver as sv
from kkvim.combined.discrete import C, Discrete
from kkvim.combined.policy import Policy
from kkvim.nonlinear.material import secant_ratio

N_MIN, N_MAX = 8, 96
COMPLETED_ALL_LEVELS = "COMPLETED_ALL_LEVELS"
STOPPED = "STOPPED_AT_LEVEL"
NOT_EXECUTED_OUTSIDE_DOMAIN = "NOT_EXECUTED_OUTSIDE_DOMAIN"
ERROR_INPUT = "ERROR_INPUT"
LOAD_STEP_TOO_LARGE = "LOAD_STEP_TOO_LARGE"
SUBDIVIDABLE = (sv.DIVERGING, sv.ERROR_NONFINITE, sv.INNER_NOT_CONVERGED, sv.MAX_OUTER, sv.SLOW_CONTRACTION)


@dataclass
class Level:
    index: int
    q: float
    q_bar: float
    role: str
    status: str
    accepted: bool
    detail: str
    outcome: sv.LevelOutcome
    fac: dict | None = None
    Ebar: np.ndarray | None = None
    warnings: list = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)


@dataclass
class Attempt:
    target_q: float
    from_q: float
    warm: bool
    status: str
    detail: str
    n: int
    s: int


@dataclass
class Result:
    status: str
    reason: str
    a: float
    b: float
    t: float
    sigma_s: float
    e_s: float
    boundary: str
    q_levels: tuple
    nx: int
    ny: int
    policy: Policy
    disc: Discrete | None = None
    levels: list = field(default_factory=list)
    attempts: list = field(default_factory=list)
    not_run: list = field(default_factory=list)
    start: dict = field(default_factory=dict)
    conditions: dict = field(default_factory=dict)

    @property
    def E0(self):
        return self.sigma_s / self.e_s

    @property
    def accepted(self):
        return [lv for lv in self.levels if lv.accepted]

    @property
    def failed(self):
        return next((lv for lv in self.levels if not lv.accepted), None)

    def qbar(self, q):
        return q * self.a**4 / (self.E0 * self.t**4)

    def qhat(self, q):
        return q / self.E0


def domain_refusal(nx, ny):
    for name, n in (("n_x", nx), ("n_y", ny)):
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
            return f"{name} должно быть целым"
        if not N_MIN <= n <= N_MAX or n % 2:
            return f"{name} = {n}: допустимы чётные {N_MIN}…{N_MAX} (центральный узел; область исследования)"
    return None


def input_error(a, b, t, sigma_s, e_s, boundary, q_levels, n_z):
    for name, v in (("a", a), ("b", b), ("t", t), ("sigma_s", sigma_s), ("e_s", e_s)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            return f"{name} должно быть конечным и положительным, получено {v!r}"
    if boundary not in BOUNDARY:
        return f"граничные условия {boundary!r} не входят в разрешённые D-074: {', '.join(BOUNDARY)}"
    if not q_levels:
        return "нужен хотя бы один уровень нагрузки"
    prev = 0.0
    for q in q_levels:
        if isinstance(q, bool) or not isinstance(q, (int, float)) or not math.isfinite(q) or q <= prev:
            return f"уровни нагрузки должны быть конечными, положительными и строго возрастать (D-013), получено {list(q_levels)!r}"
        prev = q
    if t > 0.25 * min(a, b):
        return f"t/min(a, b) = {t / min(a, b):.3g} > 0,25: вне области теории Кирхгофа"
    if e_s >= 0.1:
        return f"e_s = {e_s!r} ≥ 0,1: вне области малых деформаций модели"
    if not isinstance(n_z, int) or not 2 <= n_z <= 16:
        return f"n_z = {n_z!r}: допустимо 2…16 точек на слой"
    return None


def conditions_record(disc):
    """C1-C7 of R12r 5.2: mathematical preconditions (checked once) and runtime-verified safeguards."""
    x = np.concatenate([[0.0], np.logspace(-8, 3, 400)])
    Es = secant_ratio(x)
    c1 = bool(np.all(Es > 0) and np.all(np.diff(Es) <= 0))
    c4 = float(np.linalg.eigvalsh(C).min())
    return {
        "C1": {"kind": "precondition", "holds": c1, "check": "E_s(e) = σ_i/e > 0, non-increasing (A12; checked on x = e/e_s in [0, 1e3])"},
        "C2": {"kind": "precondition", "holds": disc.omega > 0 and bool(np.all(disc.wz > 0)),
               "check": "all strain components at the same (gp, z) points; Gauss weights > 0; the same linear load"},
        "C3": {"kind": "precondition (by construction)", "holds": True,
               "check": "Ebar^{n+1} = E_s(e_i(z^{n+1}))/E_0 exactly at the same (gp, z); no relaxation, smoothing or transfer"},
        "C4": {"kind": "precondition", "holds": c4 >= 0, "check": f"C ⪰ 0 (min eigenvalue {c4:.6g})"},
        "C5": {"kind": "runtime", "check": "every half-step and every inner solve: Pi_s(after) <= Pi_s(before) + c_round u sum|terms|; "
                                           "KK-VIM starts from the factors of z^n; Newton with Armijo; otherwise INNER_DESCENT_FAIL"},
        "C6": {"kind": "precondition (by construction)", "holds": True, "check": "q is fixed within an MPPU step (levels change only between solves)"},
        "C7": {"kind": "runtime", "check": "growth of Pi_h by n judged against c_round u (sum|terms| of both states); ERROR_ENERGY_INCREASE "
                                           "only with C1-C6 holding and C5 verified"},
        "exact_vs_floating_point": "the descent Pi_h(z^{n+1}) <= Pi_h(z^n) is proved in exact arithmetic under C1-C7 (R12r 5.1-5.2); in "
                                   "floating point it is verified per step up to the recorded rounding model",
    }


def default_start(disc):
    fac = {f: (disc.default_factor(f, "x"), np.zeros(disc.sizes[f][1])) for f in FIELDS}
    return fac


def start_record(disc, fac):
    """Provenance and compatibility of the starting factors (essential conditions are built into the node sets; symmetry checked)."""
    rec = {}
    for f in FIELDS:
        X = fac[f][0]
        mirror = X[::-1]
        odd = f == "u"
        sym = float(np.abs(X + mirror).max() if odd else np.abs(X - mirror).max())
        rec[f] = {"X0": {"u": "cos(πx/a) (M1: u free at x = 0, a)" if disc.membrane == "M1" else "sin(2πx/a) (IMM)",
                         "v": "sin(πx/a)", "w": "sin²(πx/a) (CC)" if disc.w_ghost == "even" else "sin(πx/a) (SS)"}[f],
                  "Y0": "0 (first half-step Y; Y¹, X², … D-030)", "nodes_x": int(len(X)), "symmetry": "odd about x = a/2" if odd else "even about x = a/2",
                  "symmetry_defect": sym, "nonzero": bool(np.any(X))}
    rec["provenance"] = ("project choice (R12 proposal 6.2: u odd, v even, w as R10); replacement of a zero factor: the default form of "
                         "its own condition with zero amplitude")
    return rec


def unloading(disc, fac_prev, fac_new, policy):
    """Max relative decrease of e_i at the (gp, z) points where e_i of the previous accepted level >= unl_strain e_s."""
    def e_of(fac):
        e0, ka = disc.strains(disc.quantities(fac))
        return disc.intensity(disc.eps_z(e0, ka))
    ep, en = e_of(fac_prev), e_of(fac_new)
    mask = ep >= policy.unl_strain * disc.e_s
    if not np.any(mask):
        return 0.0, 0
    rel = (ep[mask] - en[mask]) / ep[mask]
    return float(rel.max()), int((rel > policy.tau_unl).sum())


def diagnostics(disc, fac, Ebar, qh, t):
    ABD = disc.through(Ebar)
    g = disc.full_gradient(fac, qh, ABD)
    full = float(np.sqrt(sum(np.sum(v * v) for v in g.values())) / (qh * np.linalg.norm(np.outer(disc.fx, disc.fy))))
    e0, ka = disc.strains(disc.quantities(fac))
    e = disc.intensity(disc.eps_z(e0, ka))
    X, Y = fac["w"]
    wc = float(X[len(X) // 2] * Y[len(Y) // 2])
    return {"full_2d_residual": full, "w_bar_centre": wc / t, "w_hat_centre": wc, "e_max_over_e_s": float(e.max() / disc.e_s),
            "Ebar_min": float(Ebar.min()), "Pi_h_scaled": disc.true_energy(fac, qh), "n_z": len(disc.z) // disc.layers, "layers": disc.layers}


def run_r12(a, b, t, sigma_s, e_s, boundary, q_levels, nx, ny, policy: Policy | None = None, progress=None, elastic=False) -> Result:
    policy = policy or Policy()
    q_levels = tuple(q_levels)
    res = Result(NOT_EXECUTED_OUTSIDE_DOMAIN, "", a, b, t, sigma_s, e_s, boundary, q_levels, nx, ny, policy)
    reason = domain_refusal(nx, ny)
    if reason:
        res.reason = reason
        return res
    reason = input_error(a, b, t, sigma_s, e_s, boundary, q_levels, policy.n_z)
    if reason:
        res.status, res.reason = ERROR_INPUT, reason
        return res
    bc = BOUNDARY[boundary]
    disc = Discrete(nx, ny, b / a, t / a, e_s, bc["w_ghost"], bc["membrane_kind"], n_z=policy.n_z, elastic=elastic)
    res.disc = disc
    res.conditions = conditions_record(disc)
    fac = default_start(disc)
    res.start = start_record(disc, fac)
    Ebar = np.ones((2 * nx, 2 * ny, len(disc.z)))
    accepted_q, index, prev_acc = 0.0, 0, None
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for k, target in enumerate(q_levels):
            pending, span = [target], target - accepted_q
            while pending:
                qt = pending[-1]
                qb, qh = res.qbar(qt), res.qhat(qt)
                warm = accepted_q > 0.0
                index += 1
                role = "requested" if qt == target else "substep"
                if progress:
                    progress({"event": "level_start", "level": index, "q": qt, "q_bar": qb, "role": role})

                def on_outer(row, index=index, qt=qt, qb=qb):
                    if progress:
                        progress({"event": "outer", "level": index, "q": qt, "q_bar": qb, "n": row["n"], "delta": row["delta"],
                                  "rho_X": row["rho_X"], "rho_Y": row["rho_Y"], "Pi_h": row["Pi_h"], "e_max_over_e_s": row["e_max_over_e_s"],
                                  "w_bar_centre": row["w_centre"] / disc.t, "criteria_met": row["criteria_met"]})
                out = sv.solve_level(disc, fac, Ebar, qh, policy, on_outer)
                res.attempts.append(Attempt(qt, accepted_q, warm, out.status, out.detail, len(out.outer), out.s_total))
                status, accepted, detail = out.status, out.status == sv.CONVERGED, out.detail
                if accepted and prev_acc is not None:
                    rel, count = unloading(disc, prev_acc, out.fac, policy)
                    if count:
                        status, accepted = sv.UNLOADING_DETECTED, False
                        detail = (f"e_i decreased at {count} (gp, z) points by up to {rel:.3g} (> tau_unl = {policy.tau_unl:g}) with respect to "
                                  "the previous accepted level: simple loading violated, the deformation theory does not apply (R12r 8)")
                if accepted:
                    fac, Ebar = out.fac, out.Ebar
                    lv = Level(index, qt, qb, role, status, True, detail, out, sv.copy_fac(fac), Ebar.copy(), list(out.warnings),
                               diagnostics(disc, fac, Ebar, qh, disc.t))
                    if prev_acc is not None:
                        lv.diagnostics["unloading_max_relative_decrease"] = unloading(disc, prev_acc, fac, policy)[0]
                    res.levels.append(lv)
                    prev_acc = sv.copy_fac(fac)
                    accepted_q = qt
                    pending.pop()
                    if progress:
                        progress({"event": "level_end", "level": index, "q": qt, "q_bar": qb, "status": status, "accepted": True,
                                  "warnings": lv.warnings})
                    continue
                step = qt - accepted_q
                if status in SUBDIVIDABLE and policy.max_halvings > 0 and warm and step / 2.0 >= span / 2.0**policy.max_halvings:
                    pending.append(accepted_q + step / 2.0)
                    index -= 1
                    if progress:
                        progress({"event": "subdivide", "q": qt, "status": status, "new_q": pending[-1]})
                    continue
                if status in SUBDIVIDABLE and warm and policy.max_halvings > 0:
                    detail = f"{status} после {policy.max_halvings} делений шага; " + detail
                    status = LOAD_STEP_TOO_LARGE
                diag_fac = out.fac if out.fac is not None and sv.finite(out.fac) else None
                lv = Level(index, qt, qb, role, status, False, detail, out, None if diag_fac is None else sv.copy_fac(diag_fac),
                           None if out.Ebar is None else out.Ebar.copy(), list(out.warnings), {})
                if diag_fac is not None and out.Ebar is not None and np.all(np.isfinite(out.Ebar)):
                    lv.diagnostics = diagnostics(disc, diag_fac, out.Ebar, qh, disc.t)
                res.levels.append(lv)
                res.status, res.reason = STOPPED, f"уровень {index} (q = {qt!r} Па): {status}"
                res.not_run = list(q_levels[k + 1:]) if qt == target else list(q_levels[k:])
                if progress:
                    progress({"event": "level_end", "level": index, "q": qt, "q_bar": qb, "status": status, "accepted": False})
                return res
    res.status, res.reason = COMPLETED_ALL_LEVELS, ""
    return res
