"""The nesting V-1 of R12 (OD-R12-3; R12r 5.2, 6, 8): load level -> MPPU -> KK-VIM on the frozen problem -> Newton with line search.

Half-step (C5): the free factors of all three fields (Y_u, Y_v, Y_w or X_u, X_v, X_w) minimise Pi_s(.; Ebar) on the subspace by
Newton with an Armijo line search, STARTED FROM THE CURRENT FACTORS (the current field lies in the subspace: the fixed factors are
re-scaled to unit 2-norm and the scale goes into the free factors; the field is unchanged). A zero fixed factor is replaced by the
default form of its own condition with zero amplitude (field unchanged). The restricted Hessian must be positive definite
(Cholesky); otherwise RESTRICTED_NOT_SPD — no descent direction is invented. A half-step that increases Pi_s beyond the rounding
model, or a line search that finds no decrease, ends the level INNER_DESCENT_FAIL (C5 violated).

Inner KK-VIM: half-steps Y, X, Y, ... (D-030) from the factors of z^n; stop after s >= 2 when the frozen projected residual of the
next direction <= tau_in; INNER_NOT_CONVERGED at s_max. The whole inner solve must satisfy Pi_s(z^{n+1}; E^n) <= Pi_s(z^n; E^n)
(within the rounding model) — recorded and checked.

MPPU step n: Ebar^{n+1} = E_s(e_i(z^{n+1})) / E_0 at every (gp, z) exactly (C3, no relaxation). True energy Pi_h(z^{n+1}) must not
exceed Pi_h(z^n) beyond the rounding model (C7): otherwise, with C1-C6 holding and C5 verified, ERROR_ENERGY_INCREASE (a
protective stop indicating a possible implementation error; the allowance c_round is ENGINEERING_DEFAULT / NOT_APPROVED, so not a
definitive proof); if C5 or C3 do not hold, no such conclusion (DESCENT_NOT_GUARANTEED). Stop: (a) contraction estimate,
(b) true projected residuals, (c) max |dEbar| — all with the inner loop converged -> CONVERGED. Protective: STRAIN_LIMIT, DIVERGING,
SLOW_CONTRACTION, MAX_OUTER, ERROR_NONFINITE.
"""

import statistics
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from kkvim.combined import FIELDS
from kkvim.combined.policy import RATIO_WINDOW, Policy

U = float(np.finfo(float).eps)
CONVERGED = "CONVERGED"
MAX_OUTER = "MAX_OUTER"
INNER_NOT_CONVERGED = "INNER_NOT_CONVERGED"
INNER_DESCENT_FAIL = "INNER_DESCENT_FAIL"
RESTRICTED_NOT_SPD = "RESTRICTED_NOT_SPD"
ERROR_ENERGY_INCREASE = "ERROR_ENERGY_INCREASE"
ERROR_NONFINITE = "ERROR_NONFINITE"
STRAIN_LIMIT = "STRAIN_LIMIT"
DIVERGING = "DIVERGING"
SLOW_CONTRACTION = "SLOW_CONTRACTION"
UNLOADING_DETECTED = "UNLOADING_DETECTED"
ERROR_INADMISSIBLE_START = "ERROR_INADMISSIBLE_START"
NEAR_LIMIT_LOAD = "NEAR_LIMIT_LOAD"
DESCENT_NOT_GUARANTEED_C3 = "DESCENT_NOT_GUARANTEED_C3"   # relaxation of Ebar (CN-7 hook): no majorant, no ERROR_ENERGY_INCREASE
DESCENT_NOT_GUARANTEED_C5 = "DESCENT_NOT_GUARANTEED_C5"   # undamped Newton (CN-6 hook)


class Stop(Exception):
    def __init__(self, status, detail):
        super().__init__(detail)
        self.status, self.detail = status, detail


def copy_fac(fac):
    return {f: (X.copy(), Y.copy()) for f, (X, Y) in fac.items()}


def finite(fac):
    return all(np.all(np.isfinite(X)) and np.all(np.isfinite(Y)) for X, Y in fac.values())


def reparametrise(disc, fac, direction):
    """Fixed factors (X for direction Y) to unit 2-norm with a positive largest entry; the scale goes into the free factor."""
    out = {}
    for f, (X, Y) in fac.items():
        fixed, free, axis = (X, Y, "x") if direction == "Y" else (Y, X, "y")
        n = float(np.linalg.norm(fixed))
        if n == 0.0 or not np.isfinite(n):
            d = disc.default_factor(f, axis)
            fixed_n, scale = d / np.linalg.norm(d), 0.0
        else:
            sgn = 1.0 if fixed[int(np.argmax(np.abs(fixed)))] > 0 else -1.0
            fixed_n, scale = fixed * (sgn / n), sgn * n
        out[f] = (fixed_n, free * scale) if direction == "Y" else (free * scale, fixed_n)
    return out


def _free(fac, direction):
    return np.concatenate([fac[f][1] if direction == "Y" else fac[f][0] for f in FIELDS])


def _set_free(disc, fac, direction, c):
    out, k = {}, 0
    for f in FIELDS:
        X, Y = fac[f]
        m = len(Y) if direction == "Y" else len(X)
        part = c[k:k + m].copy()
        k += m
        out[f] = (X, part) if direction == "Y" else (part, Y)
    return out


def _assemble(grad, H):
    g = np.concatenate([np.asarray(grad[f], float) for f in FIELDS])
    Hm = sp.bmat([[H[(f, h)] for h in FIELDS] for f in FIELDS]).toarray()
    return g, 0.5 * (Hm + Hm.T)


def load_norm(disc, fac, direction, q):
    """||T_{d,w}^T q f|| with the (unit) fixed w factor of ``fac``."""
    X, Y = fac["w"]
    return abs(q) * (abs(float(disc.fx @ X)) * np.linalg.norm(disc.fy) if direction == "Y" else abs(float(disc.fy @ Y)) * np.linalg.norm(disc.fx))


def projected_residual(disc, fac, q, ABD, direction):
    f = reparametrise(disc, fac, direction)
    grad, _ = disc.restricted(f, direction, q, ABD, hessian=False)
    g = np.concatenate([np.asarray(grad[k], float) for k in FIELDS])
    return float(np.linalg.norm(g) / max(load_norm(disc, f, direction, q), 1e-300))


@dataclass
class HalfStepInfo:
    direction: str
    newton: int
    residual: float
    energy_before: float
    energy_after: float
    bound: float
    min_eig_lower: float
    floor: bool


def halfstep(disc, fac, direction, q, ABD, policy: Policy) -> tuple:
    """Newton with Armijo on Pi_s restricted to the free factors, from the current ones (C5)."""
    fac = reparametrise(disc, fac, direction)
    E0, B0 = disc.frozen_energy(fac, q, ABD, with_bound=True)
    E = E0
    c = _free(fac, direction)
    fn = max(load_norm(disc, fac, direction, q), 1e-300)
    prev, floor, mine = np.inf, False, np.nan
    for it in range(policy.newton_max + 1):
        grad, H = disc.restricted(fac, direction, q, ABD)
        g, Hm = _assemble(grad, H)
        r = float(np.linalg.norm(g) / fn)
        if not np.isfinite(r):
            raise Stop(ERROR_NONFINITE, f"{direction} half-step: non-finite restricted gradient")
        if r <= policy.tau_hs:
            break
        if r <= policy.c_floor_hs * policy.tau_hs and r > 0.5 * prev:
            floor = True
            break
        if it == policy.newton_max:
            E1, B1 = disc.frozen_energy(fac, q, ABD, with_bound=True)
            if E1 - E0 > policy.c_round * U * (B0 + B1):
                raise Stop(INNER_DESCENT_FAIL, f"{direction} half-step increased Pi_s by {E1 - E0:.3e} > rounding model "
                                               f"{policy.c_round * U * (B0 + B1):.3e} (C5)")
            raise Stop(INNER_NOT_CONVERGED, f"{direction} half-step: Newton did not reach tau_hs in {policy.newton_max} iterations (r = {r:.3e})")
        prev = r
        try:
            L = np.linalg.cholesky(Hm)
        except np.linalg.LinAlgError:
            raise Stop(RESTRICTED_NOT_SPD, f"{direction} half-step: the restricted Hessian of Pi_s is not positive definite "
                                           "(possible loss of stability; branches are outside R12)") from None
        mine = float(np.min(np.diag(L)) ** 2)
        d = -np.linalg.solve(L.T, np.linalg.solve(L, g))
        slope = float(g @ d)
        if not policy.line_search:   # CN-6 hook: an undamped Newton step (C5 not enforced)
            c = c + d
            fac = _set_free(disc, fac, direction, c)
            E = disc.frozen_energy(fac, q, ABD)
            continue
        alpha, ok = 1.0, False
        for _ in range(policy.max_backtracks):
            trial = _set_free(disc, fac, direction, c + alpha * d)
            Et = disc.frozen_energy(trial, q, ABD)
            # Armijo with the rounding model of C7: below the rounding level of Pi_s a decrease cannot be resolved
            if np.isfinite(Et) and Et <= E + policy.armijo * alpha * slope + policy.c_round * U * B0:
                ok = True
                break
            alpha *= 0.5
        if not ok:
            if abs(slope) <= policy.c_round * U * B0:   # at the rounding level: no decrease is possible
                floor = True
                break
            raise Stop(INNER_DESCENT_FAIL, f"{direction} half-step: the line search found no decrease of Pi_s (slope {slope:.3e}; C5)")
        c = c + alpha * d
        fac, E = trial, Et
    E1, B1 = disc.frozen_energy(fac, q, ABD, with_bound=True)
    if E1 - E0 > policy.c_round * U * (B0 + B1):
        raise Stop(INNER_DESCENT_FAIL, f"{direction} half-step increased Pi_s by {E1 - E0:.3e} > rounding model "
                                       f"{policy.c_round * U * (B0 + B1):.3e} (C5)")
    return fac, HalfStepInfo(direction, it, r, E0, E1, B0 + B1, mine, floor)


@dataclass
class InnerResult:
    fac: dict
    s: int
    ok: bool
    rho_in: float | None
    rows: list
    energy_start: float
    energy_end: float
    bound: float


def inner(disc, fac, q, ABD, policy: Policy, s0=0, n=0, direction="Y"):
    """KK-VIM on the frozen problem from the factors of z^n (C5); returns the new factors and the record."""
    E_start, B_start = disc.frozen_energy(fac, q, ABD, with_bound=True)
    rows, rho = [], None
    s = s0
    for s_in in range(1, policy.s_max + 1):
        fac, info = halfstep(disc, fac, direction, q, ABD, policy)
        s += 1
        if not finite(fac):
            raise Stop(ERROR_NONFINITE, f"s = {s}: non-finite factors")
        direction = "X" if direction == "Y" else "Y"
        rho = projected_residual(disc, fac, q, ABD, direction) if s_in >= 2 else None
        Xw, Yw = fac["w"]
        rows.append({"n": n, "s": s, "direction": info.direction, "newton": info.newton, "halfstep_residual": info.residual,
                     "Pi_s_before": info.energy_before, "Pi_s_after": info.energy_after, "dPi_s": info.energy_after - info.energy_before,
                     "rounding": policy.c_round * U * info.bound, "min_chol_pivot2": info.min_eig_lower, "floor": info.floor, "rho_in": rho,
                     "w_centre": float(Xw[len(Xw) // 2] * Yw[len(Yw) // 2])})
        if s_in >= 2 and rho is not None and rho <= policy.tau_in:
            E_end, B_end = disc.frozen_energy(fac, q, ABD, with_bound=True)
            return InnerResult(fac, s, True, rho, rows, E_start, E_end, B_start + B_end), direction
    E_end, B_end = disc.frozen_energy(fac, q, ABD, with_bound=True)
    return InnerResult(fac, s, False, rho, rows, E_start, E_end, B_start + B_end), direction


@dataclass
class LevelOutcome:
    q: float
    status: str
    fac: dict | None
    Ebar: np.ndarray | None
    detail: str = ""
    outer: list = field(default_factory=list)
    inner: list = field(default_factory=list)
    s_total: int = 0
    warnings: list = field(default_factory=list)


def _w_grid(fac):
    X, Y = fac["w"]
    return np.outer(X, Y)


def _rho_hat(deltas):
    ratios = [b / a for a, b in zip(deltas[:-1], deltas[1:]) if a > 0]
    return float(statistics.median(ratios[-RATIO_WINDOW:])) if len(ratios) >= RATIO_WINDOW else None


def solve_level(disc, fac, Ebar, q, policy: Policy, on_outer=None) -> LevelOutcome:
    out = LevelOutcome(q, "RUNNING", None, None)
    fac = copy_fac(fac)
    ABD = disc.through(Ebar)
    Pi, Bt = disc.true_energy(fac, q, with_bound=True)
    w_prev = _w_grid(fac)
    deltas, grow, direction, s = [], 0, "Y", 0
    descent_guaranteed = policy.relaxation_omega == 1.0 and policy.line_search
    if policy.relaxation_omega != 1.0:
        out.warnings.append(DESCENT_NOT_GUARANTEED_C3)
    if not policy.line_search:
        out.warnings.append(DESCENT_NOT_GUARANTEED_C5)
    for n in range(1, policy.n_max + 1):
        try:
            res, direction = inner(disc, fac, q, ABD, policy, s, n, direction)
        except Stop as e:
            out.status, out.detail, out.s_total = e.status, f"n = {n}: {e.detail}", s
            out.fac, out.Ebar = fac, Ebar
            return out
        out.inner.extend(res.rows)
        s = res.s
        fac_new = res.fac
        dPi_s = res.energy_end - res.energy_start
        c5_round = policy.c_round * U * res.bound
        Ebar_new = disc.secant(fac_new)
        if policy.relaxation_omega != 1.0:   # CN-7 hook: C3 violated on purpose
            Ebar_new = (1.0 - policy.relaxation_omega) * Ebar + policy.relaxation_omega * Ebar_new
        Pi_new, Bt_new = disc.true_energy(fac_new, q, with_bound=True)
        w_new = _w_grid(fac_new)
        wmax = float(np.abs(w_new).max())
        delta = float(np.abs(w_new - w_prev).max() / wmax) if wmax > 0 else float("inf")
        dE = float(np.abs(Ebar_new - Ebar).max())
        ABD_new = disc.through(Ebar_new)
        rho_X = projected_residual(disc, fac_new, q, ABD_new, "X")
        rho_Y = projected_residual(disc, fac_new, q, ABD_new, "Y")
        e0, ka = disc.strains(disc.quantities(fac_new))
        e_max = float(disc.intensity(disc.eps_z(e0, ka)).max())
        deltas.append(delta)
        rho = _rho_hat(deltas)
        estimate = delta * rho / (1 - rho) if rho is not None and rho < 1 else None
        crit = {"a": estimate is not None and estimate <= policy.tau_out, "b": max(rho_X, rho_Y) <= policy.tau_res, "c": dE <= policy.tau_E}
        met = bool(res.ok and all(crit.values()))
        dPi_h = Pi_new - Pi
        h_round = policy.c_round * U * (Bt + Bt_new)
        Xw, Yw = fac_new["w"]
        row = {"n": n, "s_inner": len(res.rows), "inner_ok": res.ok, "rho_in": res.rho_in, "delta": delta, "rho_hat": rho, "estimate": estimate,
               "rho_X": rho_X, "rho_Y": rho_Y, "dEbar_max": dE, "Pi_h": Pi_new, "dPi_h": dPi_h, "Pi_h_rounding": h_round,
               "dPi_s_frozen": dPi_s, "Pi_s_rounding": c5_round, "e_max_over_e_s": e_max / disc.e_s, "Ebar_min": float(Ebar_new.min()),
               "w_centre": float(Xw[len(Xw) // 2] * Yw[len(Yw) // 2]), "criteria": crit, "criteria_met": met}
        out.outer.append(row)
        if on_outer:
            on_outer(row)
        if not (finite(fac_new) and np.isfinite(Pi_new) and np.isfinite(delta) and np.isfinite(rho_X) and np.isfinite(rho_Y)):
            out.status, out.detail, out.s_total = ERROR_NONFINITE, f"n = {n}: non-finite state, energy or residual", s
            return out
        if dPi_s > c5_round:
            out.status, out.detail, out.s_total = INNER_DESCENT_FAIL, f"n = {n}: the inner solve increased Pi_s by {dPi_s:.3e} (C5)", s
            out.fac, out.Ebar = fac_new, Ebar_new
            return out
        if dPi_h > h_round and descent_guaranteed:
            out.status, out.s_total = ERROR_ENERGY_INCREASE, s
            out.detail = (f"n = {n}: Pi_h rose by {dPi_h:.3e} > the implemented rounding allowance {h_round:.3e} with C1-C7 holding "
                          f"(C5 verified): protective stop. By R12r 5.2 this indicates a possible implementation error; the allowance "
                          f"(c_round = {policy.c_round:g}) is ENGINEERING_DEFAULT / NOT_APPROVED, not an approved rigorous rounding "
                          "bound, so the stop is not a definitive proof of an implementation defect")
            out.fac, out.Ebar = fac_new, Ebar_new
            return out
        fac, Ebar, ABD, Pi, Bt, w_prev = fac_new, Ebar_new, ABD_new, Pi_new, Bt_new, w_new
        if e_max / disc.e_s > policy.eps_lim:
            out.status, out.detail, out.s_total = STRAIN_LIMIT, f"n = {n}: e_max/e_s = {e_max / disc.e_s:.4g} > eps_lim = {policy.eps_lim:g}", s
            out.fac, out.Ebar = fac, Ebar
            return out
        if not res.ok:
            out.status, out.s_total = INNER_NOT_CONVERGED, s
            out.detail = f"n = {n}: rho_in = {res.rho_in} > tau_in = {policy.tau_in:g} after s_max = {policy.s_max}"
            out.fac, out.Ebar = fac, Ebar
            return out
        if met:
            out.status, out.fac, out.Ebar, out.s_total = CONVERGED, fac, Ebar, s
            out.detail = (f"n = {n}: estimate {estimate:.3e}, max(rho_X, rho_Y) = {max(rho_X, rho_Y):.3e}, max|dEbar| = {dE:.3e}")
            if float(Ebar.min()) <= policy.j_floor:
                out.warnings.append(NEAR_LIMIT_LOAD)
            return out
        if len(deltas) >= 2 and delta > deltas[-2] and delta > policy.tau_out:
            grow += 1
        else:
            grow = 0
        if grow >= policy.m_diverging:
            out.status, out.fac, out.Ebar, out.s_total = DIVERGING, fac, Ebar, s
            out.detail = f"n = {n}: delta grew {grow} times in a row"
            return out
        if rho is not None and rho >= 1.0 and n > 2 * RATIO_WINDOW:
            out.status, out.fac, out.Ebar, out.s_total = SLOW_CONTRACTION, fac, Ebar, s
            out.detail = f"n = {n}: rho_hat = {rho:.4f} >= 1"
            return out
    out.status, out.fac, out.Ebar, out.s_total = MAX_OUTER, fac, Ebar, s
    out.detail = f"n_max = {policy.n_max} MPPU steps without (a)-(c)"
    return out
