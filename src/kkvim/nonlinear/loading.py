"""Monotonic loading of the CCCC plate, N = 1, model ILY-INC-EXP (review R11, 6.1, items 1-3, 10-11; OD-3, OD-7). Level A/B/V.

    run_nonlinear_cccc_n1(a, b, t, sigma_s, e_s, q_levels, n_x, n_y, policy) -> NonlinearResult

- level 1 starts from the elastic state J_n = J_c = J_0 = c_J E_0 t^3 / 12 (Birger 1°) and X^0 = sin^2(pi x / a) (V-32);
- level l >= 2 starts from J and X of the previous accepted level (variant B, warm start; ``Policy.warm_start = False``: variant A,
  elastic J, the same X); the first inner half-step always solves Y (A13, variant a of M-7);
- a level that ends with any status other than STOP_CRITERIA_MET is not accepted: its values are diagnostic, and no further
  level is computed (the loading never continues through a failed level);
- between accepted levels P_n may not fall: P^(l+1) < P^(l) (1 - tau_P) at a node with P^(l) above the noise level is
  UNLOADING_DETECTED (simple loading violated; the deformation theory does not apply). Only with tau_P and the noise level set;
  the smallest ratio is recorded always;
- labels without a stop (review 7): theorem domain e_max < e_s ln 2 (lambda_max < 1/2 under H-E); ABOVE_SAFE_RANGE for
  q > q_c of the clamped strip of span l = min(a, b) (q_c l^2 = 16 M_inf). For the plate q_c(strip) is only a lower bound of the
  limit load by the lower-bound theorem of limit analysis (standard result without a source in the library, BK-3): it bounds the
  safe range, it is not the limit of the plate.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from kkvim.nonlinear import APPLICATION_STATUS, MODEL
from kkvim.nonlinear import grid as gr
from kkvim.nonlinear import outer as ou
from kkvim.nonlinear import thickness as th
from kkvim.nonlinear.material import ExpLaw, MaterialInputError
from kkvim.nonlinear.policy import Policy
from kkvim.physical import PhysicalInputError
from kkvim.r3_input import validate_r3_sides

COMPLETED_ALL_LEVELS = "COMPLETED_ALL_LEVELS"
STOPPED_AT_LEVEL = "STOPPED_AT_LEVEL"
ERROR_INPUT = "ERROR_INPUT"
NOT_EXECUTED_OUTSIDE_DOMAIN = "NOT_EXECUTED_OUTSIDE_DOMAIN"
NOT_RUN_AFTER_FAILED_LEVEL = "NOT_RUN_AFTER_FAILED_LEVEL"
N_MIN, N_MAX = 7, 512  # engineering bounds of this research mode (grid sizes), not tolerances
LEVELS_MAX = 200


@dataclass
class NonlinearResult:
    status: str
    reason: str | None
    inputs: dict
    policy: Policy
    levels: list = field(default_factory=list)  # outer.LevelResult, in loading order
    not_run: list = field(default_factory=list)  # loads not computed after a failed level
    problem: ou.Problem | None = None
    J0: float | None = None
    E0: float | None = None
    q_strip: float | None = None
    model: str = MODEL
    application_status: str = APPLICATION_STATUS

    @property
    def accepted(self) -> list:
        return [level for level in self.levels if level.accepted]

    @property
    def failed(self):
        return next((level for level in self.levels if not level.accepted), None)


def start_factor(n_x: int) -> np.ndarray:
    return np.sin(math.pi * np.arange(1, n_x) / n_x) ** 2


def _number(value) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool) and math.isfinite(value)


def _integer(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def input_refusal(a, b, t, sigma_s, e_s, q_levels, n_x, n_y):
    """(status, reason) of a refused input, or None."""
    for name, value in (("a", a), ("b", b), ("t", t), ("sigma_s", sigma_s), ("e_s", e_s)):
        if not _number(value) or value <= 0:
            return ERROR_INPUT, f"{name} должно быть конечным и положительным, получено {value!r}"
    for name, value in (("n_x", n_x), ("n_y", n_y)):
        if not _integer(value):
            return ERROR_INPUT, f"{name} должно быть целым, получено {value!r}"
        if not N_MIN <= value <= N_MAX:
            return NOT_EXECUTED_OUTSIDE_DOMAIN, f"{name} должно быть от {N_MIN} до {N_MAX}, получено {value!r}"
    try:
        validate_r3_sides(a, b)
    except PhysicalInputError as exc:
        return NOT_EXECUTED_OUTSIDE_DOMAIN, f"вне диапазона 0,2 ≤ b/a ≤ 5: {exc}"
    levels = list(q_levels) if isinstance(q_levels, (list, tuple, np.ndarray)) else None
    if not levels:
        return ERROR_INPUT, "нужен хотя бы один уровень нагрузки"
    if len(levels) > LEVELS_MAX:
        return NOT_EXECUTED_OUTSIDE_DOMAIN, f"не более {LEVELS_MAX} уровней нагрузки, получено {len(levels)}"
    for value in levels:
        if not _number(value) or value <= 0:
            return ERROR_INPUT, f"нагрузка q должна быть конечной и положительной, получено {value!r}"
    if any(levels[k] <= levels[k - 1] for k in range(1, len(levels))):
        return ERROR_INPUT, "уровни нагрузки должны строго возрастать (монотонное нагружение, D-013)"
    return None


def run_nonlinear_cccc_n1(a, b, t, sigma_s, e_s, q_levels, n_x, n_y, policy: Policy | None = None, progress=None) -> NonlinearResult:
    """The complete loading; ``progress(event: dict)`` is called after every outer step and level (optional)."""
    policy = policy or Policy()
    inputs = {"a": a, "b": b, "t": t, "sigma_s": sigma_s, "e_s": e_s, "q_levels": list(q_levels) if q_levels is not None else None,
              "n_x": n_x, "n_y": n_y}
    refusal = input_refusal(a, b, t, sigma_s, e_s, q_levels, n_x, n_y)
    if refusal is not None:
        return NonlinearResult(refusal[0], refusal[1], inputs, policy)
    try:
        law = ExpLaw(sigma_s, e_s)
    except MaterialInputError as exc:
        return NonlinearResult(ERROR_INPUT, str(exc), inputs, policy)
    problem = ou.Problem(gr.axis(float(a), int(n_x)), gr.axis(float(b), int(n_y)), float(t), law, th.C_J)
    result = NonlinearResult(COMPLETED_ALL_LEVELS, None, inputs, policy, problem=problem, J0=problem.J0, E0=law.E0,
                             q_strip=th.strip_limit_load(law.sigma_s, float(t), min(float(a), float(b)), th.C_J))
    Jn, Jc = problem.elastic_fields()
    X = start_factor(int(n_x))
    w_before, P_before = None, None
    levels = [float(q) for q in q_levels]
    for index, q in enumerate(levels, start=1):
        if progress is not None:
            progress({"event": "level_start", "level": index, "levels": len(levels), "q": q})
        level = ou.run_level(problem, index, q, Jn, Jc, X, w_before, policy, _step_reporter(progress, index, q))
        level.above_safe_range = q > result.q_strip
        if level.outer_rows:
            level.theorem_domain = level.outer_rows[-1].e_max_ratio < math.log(2.0)
        if level.accepted and P_before is not None:
            P_now = level.curv.P_nodes
            mask = P_before > 0.0
            ratio = float(np.min(P_now[mask] / P_before[mask])) if np.any(mask) else None
            level.unloading_min_ratio = ratio
            if policy.tau_P is not None and policy.unloading_noise is not None:
                noisy = P_before > policy.unloading_noise * float(np.max(P_before))
                if np.any(noisy) and np.any(P_now[noisy] < P_before[noisy] * (1.0 - policy.tau_P)):
                    level.status = ou.UNLOADING_DETECTED
                    level.reason = (f"P уменьшилось более чем на τ_P = {policy.tau_P!r} в узле с P^(ℓ) > {policy.unloading_noise!r}·max P^(ℓ): "
                                    "простое нагружение нарушено")
        result.levels.append(level)
        if progress is not None:
            progress({"event": "level_end", "level": index, "q": q, "status": level.status, "n": level.n,
                      "w_centre": level.outer_rows[-1].w_centre if level.outer_rows else None})
        if not level.accepted:
            result.status, result.reason = STOPPED_AT_LEVEL, f"уровень {index} (q = {q!r} Па): {level.status}" + (
                f"; {level.reason}" if level.reason else "")
            result.not_run = levels[index:]
            break
        w_before, P_before, X = level.field(), level.curv.P_nodes, level.X
        if policy.warm_start:
            Jn, Jc = level.J_nodes, level.J_cells
        else:
            Jn, Jc = problem.elastic_fields()
    return result


def _step_reporter(progress, index, q):
    if progress is None:
        return None

    def report(row):
        progress({"event": "outer", "level": index, "q": q, "n": row.n, "delta": row.delta, "rho_hat": row.rho_hat,
                  "error_estimate": row.error_estimate, "s": row.s, "w_centre": row.w_centre, "e_max_ratio": row.e_max_ratio})
    return report
