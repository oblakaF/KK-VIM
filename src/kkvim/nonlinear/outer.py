"""Outer MPPU at one load level (review R11, 6.1, items 4-9; Birger 1951, 1°-2°; D-022). Level A (scheme) / B / V.

Outer step n: J^(n) frozen -> inner KK-VIM N = 1 -> w^(n) = X ⊗ Y -> J(w^(n)) by variant E (secant moduli E* = sigma_i/e_i,
mu* = 1/2, Birger 2°) -> the stop of 6.1-8 -> J^(n+1) = J(w^(n)). This is the secant (fixed-point) iteration of R(w) = H_{J(w)} w - F;
its convergence is observed, not proven (review 5.3, BK-2, BK-4). Stopping (all applied criteria together):

- 8a contraction estimate: delta_n = ||w^(n) - w^(n-1)||_inf / ||w^(n)||_inf, rho_hat = median of the last three delta_n/delta_(n-1),
  delta_n rho/(1 - rho) <= tau_out (see ``policy``) — a model-based estimate, not a rigorous bound;
- 8b projected residuals of both directions with J(w^(n)) of the current w (not J^(n)) <= tau_res (if set);
- 8c max|J^(n+1) - J^(n)| / J_0 <= tau_J (if set).
The full 2D residual of N = 1 is recorded as a diagnostic of the method error and is no criterion.

Protective statuses (6.1-9; the level is not accepted, its values are diagnostic only): MAX_OUTER, SLOW_CONTRACTION, DIVERGING,
STAGNATED, ERROR_NONFINITE, ERROR_ENERGY_INCREASE, NEAR_LIMIT_LOAD, STRAIN_LIMIT, INNER_NOT_CONVERGED, PROTECTIVE_STOP_FACTORIZATION
(UNLOADING_DETECTED is checked between levels, ``loading``). A guard whose number is NOT_SET does not fire (``policy``).
"""

import math
import statistics
from dataclasses import dataclass, field

import numpy as np

from kkvim.nonlinear import curvature as cv
from kkvim.nonlinear import inner as inn
from kkvim.nonlinear import operator as op
from kkvim.nonlinear import thickness as th

STOP_CRITERIA_MET = "STOP_CRITERIA_MET"
MAX_OUTER = "MAX_OUTER"
SLOW_CONTRACTION = "SLOW_CONTRACTION"
DIVERGING = "DIVERGING"
STAGNATED = "STAGNATED"
NEAR_LIMIT_LOAD = "NEAR_LIMIT_LOAD"
STRAIN_LIMIT = "STRAIN_LIMIT"
UNLOADING_DETECTED = "UNLOADING_DETECTED"
ERROR_NONFINITE = inn.ERROR_NONFINITE
ERROR_ENERGY_INCREASE = inn.ERROR_ENERGY_INCREASE
INNER_NOT_CONVERGED = inn.INNER_NOT_CONVERGED
PROTECTIVE_STOP_FACTORIZATION = inn.PROTECTIVE_STOP_FACTORIZATION
U = op.U


@dataclass(frozen=True)
class Problem:
    """The frozen data of one plate: axes, thickness, law, c_J, J_0 (and the load of the level is passed separately)."""

    ax: object
    ay: object
    t: float
    law: object
    c_J: float

    @property
    def J0(self) -> float:
        return th.elastic_stiffness(self.t, self.law, self.c_J)

    def stiffness_of(self, c: cv.Curvatures):
        return th.stiffness(c.P_nodes, self.t, self.law, self.c_J), th.stiffness(c.P_cells, self.t, self.law, self.c_J)

    def elastic_fields(self):
        J0 = self.J0
        return np.full((self.ax.n + 1, self.ay.n + 1), J0), np.full((self.ax.n, self.ay.n), J0)


@dataclass
class OuterRow:
    n: int
    delta: float
    rho_hat: float | None
    error_estimate: float | None
    criterion_8a: bool
    dJ_max: float
    residual_Y: float
    residual_X: float
    J_min_ratio: float
    e_max_ratio: float
    lambda_max: float
    s: int
    inner_status: str
    inner_residual: float | None
    tau_in: float
    inner_energy_increase_max: float
    w_centre: float | None
    w_max: float
    relaxed: bool = False


@dataclass
class LevelResult:
    index: int
    q: float
    status: str
    reason: str | None
    X: np.ndarray | None = None
    Y: np.ndarray | None = None
    J_nodes: np.ndarray | None = None  # J(w) of the final w (the stiffness consistent with the result)
    J_cells: np.ndarray | None = None
    J_used_nodes: np.ndarray | None = None  # J^(n) of the last outer step
    J_used_cells: np.ndarray | None = None
    curv: cv.Curvatures | None = None
    outer_rows: list = field(default_factory=list)
    inner_rows: list = field(default_factory=list)  # (n, InnerRow)
    criteria: dict = field(default_factory=dict)
    full_residual: float | None = None
    above_safe_range: bool = False
    theorem_domain: bool | None = None
    unloading_min_ratio: float | None = None

    @property
    def accepted(self) -> bool:
        return self.status == STOP_CRITERIA_MET

    @property
    def has_field(self) -> bool:
        return self.X is not None and self.Y is not None

    @property
    def n(self) -> int:
        return len(self.outer_rows)

    @property
    def half_steps(self) -> int:
        return sum(row.s for row in self.outer_rows)

    def field(self) -> np.ndarray | None:
        """w with the boundary nodes (axis 0 = x)."""
        if not self.has_field:
            return None
        return np.outer(np.concatenate(([0.0], self.X, [0.0])), np.concatenate(([0.0], self.Y, [0.0])))


def rho_estimate(deltas: list) -> float | None:
    ratios = [deltas[k] / deltas[k - 1] for k in range(1, len(deltas)) if deltas[k - 1] > 0.0]
    if len(ratios) < 3:
        return None
    return float(statistics.median(ratios[-3:]))


def centre_value(w: np.ndarray):
    nx, ny = w.shape[0] - 1, w.shape[1] - 1
    if nx % 2 or ny % 2:
        return None
    return float(w[nx // 2, ny // 2])


def run_level(problem: Problem, index: int, q: float, Jn, Jc, X, w_before, policy, on_step=None) -> LevelResult:
    """Outer MPPU at the load q from the stiffness (Jn, Jc) and the factor X; w_before — the field of the previous level (or None)."""
    ax, ay, J0 = problem.ax, problem.ay, problem.J0
    level = LevelResult(index, q, MAX_OUTER, None)
    deltas = []
    w_prev = None if w_before is None else w_before[1:-1, 1:-1]
    Y = None
    growth = 0
    for n in range(1, policy.n_max + 1):
        rho_now = rho_estimate(deltas)
        tau_in = policy.tau_in(rho_now)
        res = inn.run_inner(X, ax, ay, Jn, Jc, q, tau_in, policy.s_max, policy.c_R, Y)
        level.inner_rows.extend((n, row) for row in res.rows)
        level.J_used_nodes, level.J_used_cells = Jn, Jc
        if res.status != inn.INNER_CONVERGED:
            level.status, level.reason = res.status, f"n = {n}: {res.reason}"
            if res.status in (inn.INNER_NOT_CONVERGED, inn.ERROR_ENERGY_INCREASE) and np.all(np.isfinite(res.X)) and res.Y is not None:
                level.X, level.Y = res.X, res.Y  # diagnostic field of the unfinished inner cycle
            return _finish(problem, level, q)
        X, Y = res.X, res.Y
        w = np.outer(X, Y)
        c = cv.curvatures_of_factors(X, Y, ax, ay)
        Jn_new, Jc_new = problem.stiffness_of(c)
        if not (np.all(np.isfinite(Jn_new)) and np.all(np.isfinite(Jc_new))):
            level.X, level.Y, level.status, level.reason = X, Y, ERROR_NONFINITE, f"n = {n}: J(w) не конечно"
            return _finish(problem, level, q)
        w_max = float(np.max(np.abs(w)))
        delta = 1.0 if w_prev is None else float(np.max(np.abs(w - w_prev))) / w_max
        growth = growth + 1 if deltas and delta > deltas[-1] else 0
        deltas.append(delta)
        rho = rho_estimate(deltas)
        estimate = None if rho is None or rho >= 1.0 else delta * rho / (1.0 - rho)
        bound = delta * policy.rho_max / (1.0 - policy.rho_max)
        met_8a = bound <= policy.tau_out or (rho is not None and rho < policy.rho_max and estimate <= policy.tau_out)
        r_y, r_x, _, _ = inn.projected_residuals(X, Y, ax, ay, Jn_new, Jc_new, q)
        dJ = max(float(np.max(np.abs(Jn_new - Jn))), float(np.max(np.abs(Jc_new - Jc)))) / J0
        J_min = min(float(Jn_new.min()), float(Jc_new.min())) / J0
        emax = cv.e_max(c, problem.t)
        lam = problem.law.lambda_he(emax)
        w_full = np.zeros((ax.n + 1, ay.n + 1))
        w_full[1:-1, 1:-1] = w
        level.outer_rows.append(OuterRow(n, delta, rho, estimate, met_8a, dJ, r_y, r_x, J_min, emax / problem.law.e_s, lam, res.s, res.status,
                                         res.residual, tau_in, res.energy_increase_max, centre_value(w_full), w_max))
        level.X, level.Y, level.curv = X, Y, c
        if on_step is not None:
            on_step(level.outer_rows[-1])
        level.J_nodes, level.J_cells = Jn_new, Jc_new
        met_8b = None if policy.tau_res is None else max(r_y, r_x) <= policy.tau_res
        met_8c = None if policy.tau_J is None else dJ <= policy.tau_J
        level.criteria = {"8a": {"met": met_8a, "delta": delta, "rho_hat": rho, "estimate": estimate, "bound_rho_max": bound,
                                 "tau_out": policy.tau_out},
                          "8b": {"met": met_8b, "residual_Y": r_y, "residual_X": r_x, "tau_res": policy.tau_res},
                          "8c": {"met": met_8c, "dJ_max_over_J0": dJ, "tau_J": policy.tau_J}}
        if policy.j_floor is not None and J_min <= policy.j_floor:
            level.status, level.reason = NEAR_LIMIT_LOAD, f"n = {n}: J_min/J_0 = {J_min!r} ≤ j_floor = {policy.j_floor!r}"
            return _finish(problem, level, q)
        if policy.eps_lim is not None and emax / problem.law.e_s > policy.eps_lim:
            level.status, level.reason = STRAIN_LIMIT, f"n = {n}: e_max/e_s = {emax / problem.law.e_s!r} > ε_lim = {policy.eps_lim!r}"
            return _finish(problem, level, q)
        if met_8a and met_8b is not False and met_8c is not False:
            level.status = STOP_CRITERIA_MET
            return _finish(problem, level, q)
        if policy.c_R is not None and delta <= policy.c_R * U and met_8b is False:
            level.status, level.reason = STAGNATED, f"n = {n}: δ_n = {delta!r} на уровне модели округления, 8b не выполнен"
            return _finish(problem, level, q)
        if n == policy.n_max:
            level.status, level.reason = MAX_OUTER, f"n_max = {policy.n_max} достигнуто без выполнения критериев 6.1-8"
            return _finish(problem, level, q)
        relaxed = False
        if rho is not None and rho >= 1.0:
            if not policy.relaxation:
                level.status, level.reason = DIVERGING, f"n = {n}: ρ̂ = {rho!r} ≥ 1 (релаксация выключена)"
                return _finish(problem, level, q)
            relaxed = True
        elif rho is not None and rho >= policy.rho_max:
            level.status, level.reason = SLOW_CONTRACTION, f"n = {n}: ρ̂ = {rho!r} ≥ ρ_max = {policy.rho_max!r}"
            return _finish(problem, level, q)
        if policy.m_diverging is not None and growth >= policy.m_diverging:
            level.status, level.reason = DIVERGING, f"n = {n}: δ_n растёт {growth} раз подряд (m = {policy.m_diverging})"
            return _finish(problem, level, q)
        if relaxed:
            level.outer_rows[-1].relaxed = True
            Jn, Jc = 0.5 * (Jn_new + Jn), 0.5 * (Jc_new + Jc)
        else:
            Jn, Jc = Jn_new, Jc_new
        w_prev = w
    return _finish(problem, level, q)


def _finish(problem: Problem, level: LevelResult, q: float) -> LevelResult:
    if level.has_field:
        if level.curv is None or level.J_nodes is None:
            level.curv = cv.curvatures_of_factors(level.X, level.Y, problem.ax, problem.ay)
            level.J_nodes, level.J_cells = problem.stiffness_of(level.curv)
        with np.errstate(all="ignore"):
            r = op.full_residual(np.outer(level.X, level.Y), problem.ax, problem.ay, level.J_nodes, level.J_cells, q)
        level.full_residual = r if math.isfinite(r) else None
    return level
