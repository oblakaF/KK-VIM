"""One load level of algorithm II (R10r 5.1-5.4, 5.8; OD-R10-3, OD-R10-8).

Outer loop n (Newton-Kantorovich): J_n = H(z^n) (full NK, default) or J = H(z^{l,0}) for the whole level (MMNK_LEVEL_START, a project
interpretation, R10r 5.8); r^n = J_n z^n - g(z^n). Inner loop: KK-VIM half-steps Y, X, Y, ... of the LINEAR system J_n z = r^n
(``halfstep.solve``), the counter s continues through the level (D-030). Stopping and protection — R10r 5.4:

- inner: after s >= 2, rho_in = ||T_d^T (J_n z - r^n)|| / ||T_{d,w}^T q f|| <= tau_in with d the NEXT direction; s = s_max without
  it -> INNER_NOT_CONVERGED;
- NK step: (a) delta_n = |w_c^n - w_c^{n-1}| / |w_c^n| <= tau_out, or (c) delta_n rho_hat/(1 - rho_hat) <= tau_out instead of (a)
  when rho_hat >= 0.5; AND (b) max(rho_X, rho_Y) <= tau_res, the NONLINEAR projected residuals of both directions,
  rho_d = ||T_d^T g(z)|| / ||T_{d,w}^T q f||; all of it AND the inner loop converged -> CONVERGED;
- DIVERGING: delta_n grows m_diverging times in a row while delta_n > tau_out; ERROR_NONFINITE: a non-finite value;
  RESTRICTED_NOT_SPD: from the half-step (S <= 0); MAX_OUTER: n = n_max;
- energy criteria are not used: the mixed problem has no minimisation structure (R10r 5.3). J_h is recorded as a number only.
"""

import statistics
from dataclasses import dataclass, field

import numpy as np

from kkvim.geometric import halfstep as hs
from kkvim.geometric.policy import CONTRACTION_SWITCH, RATIO_WINDOW, Policy

CONVERGED = "CONVERGED"
MAX_OUTER = "MAX_OUTER"
INNER_NOT_CONVERGED = "INNER_NOT_CONVERGED"
DIVERGING = "DIVERGING"
ERROR_NONFINITE = "ERROR_NONFINITE"
RESTRICTED_NOT_SPD = "RESTRICTED_NOT_SPD"
ERROR_INADMISSIBLE_START = "ERROR_INADMISSIBLE_START"


@dataclass
class OuterRow:
    n: int
    s_inner: int
    rho_in: float | None
    inner_ok: bool
    delta: float | None
    rho_hat: float | None
    estimate: float | None
    rho_X: float | None
    rho_Y: float | None
    w_centre: float | None
    energy: float | None
    criterion: str
    criteria_met: bool


@dataclass
class InnerRow:
    n: int
    s: int
    direction: str
    rho_in: float | None
    schur_min: float
    n_pos: int
    n_neg: int
    solve_residual: float
    w_centre: float


@dataclass
class LevelOutcome:
    q: float
    status: str
    factors: hs.Factors | None
    detail: str = ""
    outer: list = field(default_factory=list)
    inner: list = field(default_factory=list)
    s_total: int = 0


def centre(plate):
    return plate.mx // 2, plate.my // 2


def projected_residual(plate, fac, q, direction, g=None):
    """rho_d = ||T_d^T g(z)|| / ||T_{d,w}^T q f|| with unit fixed factors (policy: residual_normalisation)."""
    f = hs.reparametrise(plate, fac, direction)
    if g is None:
        Zw, ZF = f.fields()
        g = plate.gradient(Zw, ZF, q)
    gw, gF = hs.project(f, direction, *g)
    fw, _ = hs.project(f, direction, q * plate.load_vector(), np.zeros((plate.mx, plate.my)))
    return float(np.hypot(np.linalg.norm(gw), np.linalg.norm(gF)) / np.linalg.norm(fw))


def _rho_hat(deltas):
    ratios = [b / a for a, b in zip(deltas[:-1], deltas[1:]) if a and a > 0 and b is not None]
    if len(ratios) < RATIO_WINDOW:
        return None
    return float(statistics.median(ratios[-RATIO_WINDOW:]))


def _finite(*values):
    return all(v is None or np.isfinite(v) for v in values)


def solve_level(plate, fac: hs.Factors, q: float, policy: Policy, on_outer=None) -> LevelOutcome:
    """Algorithm II at the load q from the factors ``fac`` (warm start or the start of the first level)."""
    out = LevelOutcome(q, "RUNNING", None)
    ic, jc = centre(plate)
    fac = fac.copy()
    direction = "Y"
    s = 0
    deltas = []
    grow = 0
    J_frozen = None
    w_prev = float(np.outer(fac.X, fac.Y)[ic, jc])
    for n in range(1, policy.n_max + 1):
        Zw, ZF = fac.fields()
        g = plate.gradient(Zw, ZF, q)
        if policy.linearisation == "NK" or J_frozen is None:
            H = plate.jacobian(fac.X, fac.Y, fac.Phi, fac.Psi)
            J_frozen = H
        else:
            H = J_frozen
        Jw, JF = plate.jacobian_matvec(H, Zw, ZF)
        rw, rF = Jw - g[0], JF - g[1]
        if not (np.all(np.isfinite(rw)) and np.all(np.isfinite(rF))):
            out.status, out.detail = ERROR_NONFINITE, f"n = {n}: non-finite right-hand side r^n"
            return out
        inner_ok, rho_in = False, None
        for s_in in range(1, policy.s_max + 1):
            try:
                step = hs.solve(plate, H, rw, rF, fac, direction)
            except hs.HalfStepStop as e:
                out.status, out.detail, out.s_total = e.status, f"n = {n}, s = {s + 1}: {e.detail}", s + 1
                return out
            except (np.linalg.LinAlgError, ValueError) as e:
                out.status, out.detail, out.s_total = ERROR_NONFINITE, f"n = {n}, s = {s + 1}: {e}", s + 1
                return out
            s += 1
            fac = step.factors
            if not fac.finite():
                out.status, out.detail, out.s_total = ERROR_NONFINITE, f"n = {n}, s = {s}: non-finite factors", s
                return out
            direction = "X" if direction == "Y" else "Y"
            Zw, ZF = fac.fields()
            if s_in >= 2:
                f_next = hs.reparametrise(plate, fac, direction)
                Aw, AF = plate.jacobian_matvec(H, Zw, ZF)
                pw, pF = hs.project(f_next, direction, Aw - rw, AF - rF)
                fw, _ = hs.project(f_next, direction, q * plate.load_vector(), np.zeros_like(ZF))
                rho_in = float(np.hypot(np.linalg.norm(pw), np.linalg.norm(pF)) / np.linalg.norm(fw))
            out.inner.append(InnerRow(n, s, step.direction, rho_in if s_in >= 2 else None, step.schur_min,
                                      step.inertia[0], step.inertia[1], step.solve_residual, float(Zw[ic, jc])))
            if s_in >= 2 and rho_in is not None and not np.isfinite(rho_in):
                out.status, out.detail, out.s_total = ERROR_NONFINITE, f"n = {n}, s = {s}: non-finite inner residual", s
                return out
            if s_in >= 2 and rho_in <= policy.tau_in:
                inner_ok = True
                break
        out.s_total = s
        Zw, ZF = fac.fields()
        wc = float(Zw[ic, jc])
        delta = abs(wc - w_prev) / abs(wc) if wc != 0.0 else float("inf")
        w_prev = wc
        g = plate.gradient(Zw, ZF, q)
        rho_X = projected_residual(plate, fac, q, "X", g)
        rho_Y = projected_residual(plate, fac, q, "Y", g)
        energy = plate.energy(Zw, ZF, q)
        deltas.append(delta)
        rho_hat = _rho_hat(deltas)
        if rho_hat is not None and rho_hat >= CONTRACTION_SWITCH:
            estimate = delta * rho_hat / (1.0 - rho_hat) if rho_hat < 1.0 else float("inf")
            crit_a, criterion = estimate <= policy.tau_out, "c"
        else:
            estimate, crit_a, criterion = None, delta <= policy.tau_out, "a"
        met = bool(inner_ok and crit_a and max(rho_X, rho_Y) <= policy.tau_res)
        row = OuterRow(n, s_in, rho_in, inner_ok, delta, rho_hat, estimate, rho_X, rho_Y, wc, energy, criterion, met)
        out.outer.append(row)
        if on_outer is not None:
            on_outer(row)
        if not _finite(wc, rho_X, rho_Y, energy) or not fac.finite():
            out.status, out.detail = ERROR_NONFINITE, f"n = {n}: non-finite field, residual or energy"
            return out
        if not inner_ok:
            out.status = INNER_NOT_CONVERGED
            out.detail = f"n = {n}: rho_in = {rho_in:.3e} > tau_in = {policy.tau_in:g} after s_max = {policy.s_max} half-steps"
            out.factors = fac
            return out
        if met:
            out.status, out.factors = CONVERGED, fac
            out.detail = (f"n = {n}: delta = {delta:.3e}" + (f", estimate = {estimate:.3e} (rho_hat = {rho_hat:.3f})" if estimate is not None else "")
                          + f", max(rho_X, rho_Y) = {max(rho_X, rho_Y):.3e}")
            return out
        if len(deltas) >= 2 and delta > deltas[-2] and delta > policy.tau_out:
            grow += 1
        else:
            grow = 0
        if grow >= policy.m_diverging:
            out.status, out.factors = DIVERGING, fac
            out.detail = f"n = {n}: delta grew {grow} times in a row (last {delta:.3e})"
            return out
    out.status, out.factors = MAX_OUTER, fac
    out.detail = f"n_max = {policy.n_max} Newton-Kantorovich steps without the stopping conditions"
    return out
