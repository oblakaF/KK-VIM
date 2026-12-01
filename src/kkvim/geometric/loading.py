"""Monotonic loading of R10 (D-013; R10r 5.9; OD-R10-6): levels 0 < q_1 < q_2 < ..., warm start from the factors of the accepted level.

Only a level with the status CONVERGED is accepted. Step subdivision (LOAD_STEP_TOO_LARGE) is used only from a warm start (an
accepted level exists) and only for DIVERGING, ERROR_NONFINITE or INNER_NOT_CONVERGED (R10r 5.4): the midpoint of the failed step is
inserted as an intermediate (substep) level; the step may be halved ``max_halvings`` times (h_min = dq / 2^max_halvings, level V).
When it is exhausted the requested level ends LOAD_STEP_TOO_LARGE. The first level starts from z = 0 (no warm start): a failure there
is reported with its actual status (for example ERROR_NONFINITE of MMNK 0 -> 100; R10r 5.8) and the loading stops. Every attempt
(accepted or not) is recorded.

Input is physical (SI): a, b, t, E, nu, q levels in Pa. The solve uses the scaling of R10r 2.1 (a = t = E = 1): q_bar = q a^4 / (E t^4),
lam = b / a; w = t w_bar, F = E t^3 F_bar.
"""

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse.linalg as spla

from kkvim.geometric import BOUNDARY
from kkvim.geometric import halfstep as hs
from kkvim.geometric import newton_kantorovich as nk
from kkvim.geometric.operators import Plate, default_shape
from kkvim.geometric.policy import Policy

N_MIN, N_MAX = 8, 256
COMPLETED_ALL_LEVELS = "COMPLETED_ALL_LEVELS"
STOPPED = "STOPPED_AT_LEVEL"
NOT_EXECUTED_OUTSIDE_DOMAIN = "NOT_EXECUTED_OUTSIDE_DOMAIN"
ERROR_INPUT = "ERROR_INPUT"
LOAD_STEP_TOO_LARGE = "LOAD_STEP_TOO_LARGE"
SUBDIVIDABLE = (nk.DIVERGING, nk.ERROR_NONFINITE, nk.INNER_NOT_CONVERGED)


@dataclass
class Level:
    index: int
    q: float
    q_bar: float
    role: str                      # requested | substep
    status: str
    accepted: bool
    detail: str
    outcome: nk.LevelOutcome
    factors: hs.Factors | None = None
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
    E: float
    nu: float
    boundary: str
    q_levels: tuple
    nx: int
    ny: int
    policy: Policy
    plate: Plate | None = None
    levels: list = field(default_factory=list)
    attempts: list = field(default_factory=list)
    not_run: list = field(default_factory=list)
    linear_centre_per_qbar: float | None = None
    start: dict = field(default_factory=dict)

    @property
    def accepted(self):
        return [lv for lv in self.levels if lv.accepted]

    @property
    def failed(self):
        return next((lv for lv in self.levels if not lv.accepted), None)

    def qbar(self, q):
        return q * self.a**4 / (self.E * self.t**4)


def domain_refusal(nx, ny):
    for name, n in (("n_x", nx), ("n_y", ny)):
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
            return f"{name} должно быть целым"
        if not N_MIN <= n <= N_MAX or n % 2:
            return f"{name} = {n}: допустимы чётные {N_MIN}…{N_MAX} (центральный узел; область исследования)"
    return None


def input_error(a, b, t, E, nu, boundary, q_levels):
    for name, v in (("a", a), ("b", b), ("t", t), ("E", E)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            return f"{name} должно быть конечным и положительным, получено {v!r}"
    if isinstance(nu, bool) or not isinstance(nu, (int, float)) or not math.isfinite(nu) or not 0.0 <= nu < 0.5:
        return f"ν должно быть в [0; 0,5), получено {nu!r}"
    if boundary not in BOUNDARY:
        return f"граничные условия {boundary!r} не входят в разрешённые D-073: {', '.join(BOUNDARY)}"
    if not q_levels:
        return "нужен хотя бы один уровень нагрузки"
    prev = 0.0
    for q in q_levels:
        if isinstance(q, bool) or not isinstance(q, (int, float)) or not math.isfinite(q) or q <= prev:
            return f"уровни нагрузки должны быть конечными, положительными и строго возрастать (D-013), получено {list(q_levels)!r}"
        prev = q
    if t > 0.25 * min(a, b):
        return f"t/min(a, b) = {t / min(a, b):.3g} > 0,25: вне области теории тонких пластин Кирхгофа"
    return None


def default_start(plate):
    """X_w^0, Phi^0: the default forms of the bending and membrane conditions (proposal 4.4); Y, Psi = 0."""
    return hs.Factors(default_shape(plate.sx, plate.wx.ghost), np.zeros(plate.my), default_shape(plate.sx, plate.Fx.ghost), np.zeros(plate.my))


def check_start(plate, fac):
    for name, v, size in (("X_w", fac.X, plate.mx), ("Phi", fac.Phi, plate.mx)):
        v = np.asarray(v, float)
        if v.shape != (size,):
            return f"стартовый множитель {name}: форма {v.shape}, нужна ({size},)"
        if not np.all(np.isfinite(v)):
            return f"стартовый множитель {name} не конечен"
        if not np.any(v):
            return f"стартовый множитель {name} нулевой: rank < N = 1 в фиксированном направлении"
    return None


def _diagnostics(plate, fac, qb, linear_c):
    Zw, ZF = fac.fields()
    g = plate.gradient(Zw, ZF, qb)
    full = float(np.hypot(np.linalg.norm(g[0]), np.linalg.norm(g[1])) / (qb * np.linalg.norm(plate.load_vector())))
    H = plate.jacobian(fac.X, fac.Y, fac.Phi, fac.Psi)
    inertia = {d: hs.restricted_inertia(plate, H, fac, d) for d in ("Y", "X")}
    ic, jc = nk.centre(plate)
    return {"full_2d_residual": full, "energy_J_h": plate.energy(Zw, ZF, qb), "inertia_Y": inertia["Y"], "inertia_X": inertia["X"],
            "n_w": plate.my, "n_F": plate.my, "n_w_X": plate.mx, "w_bar_centre": float(Zw[ic, jc]),
            "w_bar_max": float(np.abs(Zw).max()), "linear_w_bar_centre": None if linear_c is None else linear_c * qb}


def run_r10(a, b, t, E, nu, boundary, q_levels, nx, ny, policy: Policy | None = None, progress=None, start=None) -> Result:
    policy = policy or Policy()
    q_levels = tuple(q_levels)
    res = Result(NOT_EXECUTED_OUTSIDE_DOMAIN, "", a, b, t, E, nu, boundary, q_levels, nx, ny, policy)
    reason = domain_refusal(nx, ny)
    if reason:
        res.reason = reason
        return res
    reason = input_error(a, b, t, E, nu, boundary, q_levels)
    if reason:
        res.status, res.reason = ERROR_INPUT, reason
        return res
    bc = BOUNDARY[boundary]
    plate = Plate(nx, ny, b / a, nu, bc["w_ghost"], bc["F_ghost"])
    res.plate = plate
    fac = default_start(plate) if start is None else start.copy()
    res.start = {"kind": "default" if start is None else "given",
                 "X_w": "sin(πx/a)" if bc["w_ghost"] == "odd" else "sin²(πx/a)",
                 "Phi": "sin(πx/a)" if bc["F_ghost"] == "odd" else "sin²(πx/a)",
                 "Y, Psi": "0 (first half-step Y; Y¹, X², … D-030)", "provenance": "proposal 4.4; Phi — project choice by its own membrane condition"}
    reason = check_start(plate, fac)
    if reason:
        res.status, res.reason = STOPPED, f"{nk.ERROR_INADMISSIBLE_START}: {reason}"
        out = nk.LevelOutcome(q_levels[0] * a**4 / (E * t**4), nk.ERROR_INADMISSIBLE_START, None, reason)
        res.levels.append(Level(1, q_levels[0], res.qbar(q_levels[0]), "requested", nk.ERROR_INADMISSIBLE_START, False, reason, out))
        res.not_run = list(q_levels[1:])
        return res
    try:
        linear = spla.spsolve((plate.D * plate.B.sparse()).tocsc(), plate.load_vector().ravel()).reshape(plate.mx, plate.my)
        ic, jc = nk.centre(plate)
        res.linear_centre_per_qbar = float(linear[ic, jc])
    except Exception:  # noqa: BLE001 - only a diagnostic curve
        res.linear_centre_per_qbar = None
    accepted_q = 0.0
    index = 0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for k, target in enumerate(q_levels):
            pending = [target]
            span = target - accepted_q
            while pending:
                qt = pending[-1]
                qb = res.qbar(qt)
                warm = accepted_q > 0.0
                index += 1
                if progress:
                    progress({"event": "level_start", "level": index, "q": qt, "q_bar": qb, "role": "requested" if qt == target else "substep"})

                def on_outer(row, index=index, qt=qt, qb=qb):
                    if progress:
                        progress({"event": "outer", "level": index, "q": qt, "q_bar": qb, "n": row.n, "s_inner": row.s_inner,
                                  "delta": row.delta, "rho_X": row.rho_X, "rho_Y": row.rho_Y, "rho_in": row.rho_in,
                                  "w_bar_centre": row.w_centre, "criteria_met": row.criteria_met})
                out = nk.solve_level(plate, fac, qb, policy, on_outer)
                res.attempts.append(Attempt(qt, accepted_q, warm, out.status, out.detail, len(out.outer), out.s_total))
                role = "requested" if qt == target else "substep"
                if out.status == nk.CONVERGED:
                    fac = out.factors
                    lv = Level(index, qt, qb, role, out.status, True, out.detail, out, fac.copy(),
                               _diagnostics(plate, fac, qb, res.linear_centre_per_qbar))
                    res.levels.append(lv)
                    accepted_q = qt
                    pending.pop()
                    if progress:
                        progress({"event": "level_end", "level": index, "q": qt, "q_bar": qb, "status": out.status, "accepted": True,
                                  "w_bar_centre": lv.diagnostics["w_bar_centre"]})
                    continue
                can_halve = policy.subdivision and warm and out.status in SUBDIVIDABLE
                step = qt - accepted_q
                if can_halve and step / 2.0 >= span / 2.0**policy.max_halvings:
                    pending.append(accepted_q + step / 2.0)
                    index -= 1   # a rejected attempt is not a level; it stays in ``attempts``
                    if progress:
                        progress({"event": "subdivide", "q": qt, "status": out.status, "new_q": pending[-1]})
                    continue
                status = out.status
                detail = out.detail
                if can_halve:
                    status = LOAD_STEP_TOO_LARGE
                    detail = (f"{out.status} после {policy.max_halvings} делений шага (h_min = {span / 2.0**policy.max_halvings:.6g} Па); "
                              + out.detail)
                diag_fac = out.factors if out.factors is not None and out.factors.finite() else None
                res.levels.append(Level(index, qt, qb, role, status, False, detail, out, diag_fac, {}))
                res.status, res.reason = STOPPED, f"уровень {index} (q = {qt!r} Па): {status}"
                res.not_run = [q for q in q_levels[k + 1:]] if qt == target else [q for q in q_levels[k:]]
                if progress:
                    progress({"event": "level_end", "level": index, "q": qt, "q_bar": qb, "status": status, "accepted": False})
                return res
    res.status, res.reason = COMPLETED_ALL_LEVELS, ""
    return res
