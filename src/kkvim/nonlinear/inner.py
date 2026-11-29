"""Inner KK-VIM N = 1 on a frozen stiffness (review R11, 6.1, items 5-6; contract 9.1). Level A (scheme) / B / V.

Half-steps s = 1, 2, ...: odd s solves Y at the given X, even s solves X at the given Y (the order Y1, X2, Y3, X4, ...; D-024,
MATH_SPEC 1.4). All half-steps of one outer step use the same J_n, J_c and the same load q (review 5.4, contract 6.1-5).
Normalization I-4 after each half-step (as ``kkvim.cccc_n1``): c = sign(sum y) max|y|, the solved factor y/c, the given factor
times c (w = X ⊗ Y unchanged).

Stop (6.1, item 6): after each pair of half-steps the projected residual rho_s = max(||H_Y Y - F_Y||/||F_Y||, ||H_X X - F_X||/||F_X||)
with the frozen J; criterion rho_s <= tau_in (1 + tau_floor), tau_floor = c_R u |||H||w|||/||F|| when c_R is set (otherwise 0);
s = s_max without it -> INNER_NOT_CONVERGED. The frozen energy Pi_J is recorded after every half-step; each half-step is an exact
minimization of an SPD form on a subspace, so it does not increase up to rounding (6.1, NL-6). The rounding scale of Pi_J at y is
u (1/2 |y|^T |H| |y| + |F|^T |y|) (``Subproblem.energy_rounding``; level V); an increase above c_R times it is ERROR_ENERGY_INCREASE
only when c_R is set; otherwise the increase is recorded.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from kkvim.nonlinear import operator as op

U = op.U

INNER_CONVERGED = "INNER_STOP_MET"
INNER_NOT_CONVERGED = "INNER_NOT_CONVERGED"
ERROR_NONFINITE = "ERROR_NONFINITE"
ERROR_ENERGY_INCREASE = "ERROR_ENERGY_INCREASE"
PROTECTIVE_STOP_FACTORIZATION = "PROTECTIVE_STOP_FACTORIZATION"


@dataclass
class InnerRow:
    s: int
    direction: str
    energy: float
    dw_inf: float  # max|w(s) - w(s-1)| / max|w(s)|
    energy_rounding: float = 0.0  # u (1/2 |y|^T|H||y| + |F|^T|y|) of this half-step
    residual: float | None = None  # rho_s after an even s
    threshold: float | None = None


@dataclass
class InnerResult:
    status: str
    X: np.ndarray
    Y: np.ndarray
    s: int
    rows: list = field(default_factory=list)
    residual: float | None = None
    energy_increase_max: float = 0.0  # largest relative increase of Pi_J over the half-steps (rounding level expected)
    reason: str | None = None


def normalize(y: np.ndarray, g: np.ndarray):
    sigma = 1.0 if math.fsum(y.tolist()) >= 0 else -1.0
    c = sigma * float(np.max(np.abs(y)))
    return y / c, g * c


def projected_residuals(X, Y, ax, ay, Jn, Jc, q):
    """(rho_Y, rho_X, floor_Y, floor_X): projected residuals of both coordinate directions and their rounding factors."""
    sy = op.y_subproblem(X, ax, ay, Jn, Jc, q)
    sx = op.x_subproblem(Y, ax, ay, Jn, Jc, q)
    return sy.residual(Y), sx.residual(X), sy.rounding_level(Y), sx.rounding_level(X)


def run_inner(X: np.ndarray, ax, ay, Jn, Jc, q: float, tau_in: float, s_max: int, c_R: float | None = None,
              Y: np.ndarray | None = None) -> InnerResult:
    """KK-VIM N = 1 from the given X (the first half-step solves Y)."""
    rows = []
    w_prev = None if Y is None else np.outer(X, Y)
    energy_prev = None
    increase_max = 0.0
    for s in range(1, s_max + 1):
        if s % 2 == 1:
            sub = op.y_subproblem(X, ax, ay, Jn, Jc, q)
        else:
            sub = op.x_subproblem(Y, ax, ay, Jn, Jc, q)
        try:
            y = sub.solve()
        except op.FactorizationError as exc:
            return InnerResult(PROTECTIVE_STOP_FACTORIZATION, X, Y, s - 1, rows, None, increase_max, f"s = {s}: {exc}")
        if not np.all(np.isfinite(y)) or not np.any(y):
            return InnerResult(ERROR_NONFINITE, X, Y, s - 1, rows, None, increase_max, f"s = {s}: решение полушага не конечно или ноль")
        half, load = sub.energy_parts(y)
        energy = half - load
        rounding = sub.energy_rounding(y)
        if s % 2 == 1:
            Y, X = normalize(y, X)
        else:
            X, Y = normalize(y, Y)
        if not (np.all(np.isfinite(X)) and np.all(np.isfinite(Y)) and math.isfinite(energy)):
            return InnerResult(ERROR_NONFINITE, X, Y, s - 1, rows, None, increase_max, f"s = {s}: неконечное значение")
        w = np.outer(X, Y)
        largest = float(np.max(np.abs(w)))
        dw = 1.0 if w_prev is None else float(np.max(np.abs(w - w_prev))) / largest
        row = InnerRow(s, "Y" if s % 2 == 1 else "X", energy, dw, rounding)
        rows.append(row)
        if energy_prev is not None:
            rise = energy - energy_prev
            relative = rise / abs(energy_prev) if energy_prev != 0 else math.inf
            increase_max = max(increase_max, relative)
            if c_R is not None and rise > c_R * rounding:
                return InnerResult(ERROR_ENERGY_INCREASE, X, Y, s, rows, None, increase_max,
                                   f"s = {s}: рост замороженной энергии {rise!r} выше c_R u (½|y|ᵀ|H||y| + |F|ᵀ|y|) = {c_R * rounding!r}")
        energy_prev, w_prev = energy, w
        if s % 2 == 0:
            rho_y, rho_x, fy, fx = projected_residuals(X, Y, ax, ay, Jn, Jc, q)
            rho = max(rho_y, rho_x)
            floor = 0.0 if c_R is None else c_R * max(fy, fx)
            threshold = tau_in * (1.0 + floor)
            row.residual, row.threshold = rho, threshold
            if not math.isfinite(rho):
                return InnerResult(ERROR_NONFINITE, X, Y, s, rows, rho, increase_max, "невязка не конечна")
            if rho <= threshold:
                return InnerResult(INNER_CONVERGED, X, Y, s, rows, rho, increase_max)
    last = rows[-1].residual if rows and rows[-1].residual is not None else None
    return InnerResult(INNER_NOT_CONVERGED, X, Y, s_max, rows, last, increase_max,
                       f"s_max = {s_max} достигнуто без ρ_s ≤ τ_in (последняя ρ_s = {last!r}, τ_in = {tau_in!r})")
