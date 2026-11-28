"""Numerical policy of R8/R9 with the status of every number (D-072.3). Nothing here is an approved NUMERICAL_SPEC value.

Statuses: REVIEWED_DEFAULT — a default fixed by the reviewed contract text; PROPOSED — a value used by the reviewed checks
(rv89) and proposed there, not approved; ENGINEERING_DEFAULT — a standard library rule (level В); NOT_SET — no value, the
quantity is computed and recorded but decides nothing; USER_SUPPLIED — given explicitly by the user for this run.
"""

import math

KAPPA2_DEFAULT = 5.0 / 6.0
KAPPA2_ALLOWED_NOTE = "5/6 (default, OD-R8-2) or pi^2/12 (allowed input, L-063 [51]); any value in (0, 1] is recorded with the result"
S_MAX_DEFAULT = 20
M_EVAL_DEFAULT = 16.0
N_STANDARD = (1,)
N_RESEARCH = (1, 2, 3)
GRID_MIN, GRID_MAX = 8, 256
S_MAX_LIMIT = 400


def entry(value, status, source):
    return {"value": value, "status": status, "source": source}


def record(theory, kappa2, s_max, eps_E, eps_w, m_eval, rank_rtol, tau_solve, user):
    """``user`` = set of the names given explicitly."""
    def st(name, default_status):
        return "USER_SUPPLIED" if name in user else default_status

    out = {
        "note": ("Research policy (D-072.3): the stopping tolerances, the rank cut-off, the solve-accuracy threshold and the minimum "
                 "CC grid of NUMERICAL_SPEC are not approved; PROPOSED values are those of the reviewed checks; no number here is a "
                 "qualification criterion."),
        "s_max": entry(s_max, st("s_max", "PROPOSED"), "half-steps of the reviewed checks rv89 [D1]-[D7] (review R8 6.6: number of NUMERICAL_SPEC)"),
        "eps_E": entry(eps_E, st("eps_E", "NOT_SET"), "relative energy decrease per full cycle (OD-C6); CONVERGED needs eps_E and eps_w"),
        "eps_w": entry(eps_w, st("eps_w", "NOT_SET"), "max|w(s) - w(s-2)| / max|w(s)| (OD-C6)"),
        "m_eval": entry(m_eval, st("m_eval", "PROPOSED"), "factor m of the energy rounding bound m u B (review R8 6.5; rv89 m = 16)"),
        "rank_rule": entry(rank_rtol if rank_rtol is not None else "max(m, N) u (numpy.linalg.matrix_rank default)",
                           st("rank_rtol", "ENGINEERING_DEFAULT"), "cut-off of |R_ii| / max|R_ii| of the QR of each field's factors (review R8 6.3)"),
        "tau_solve": entry(tau_solve, st("tau_solve", "NOT_SET"), "ERROR_SOLVE_ACCURACY if delta_s / |Pi| > tau_solve; without it delta_s is recorded only"),
        "start": entry("compatible (OD-C3)", "REVIEWED_DEFAULT", "review R8 5.1"),
        "cc_min_grid": entry(None, "NOT_SET", "minimum grid of a CC result of R9 (review R9 5.3)"),
    }
    if theory == "fsdt":
        out["kappa2"] = entry(kappa2, st("kappa2", "REVIEWED_DEFAULT"), KAPPA2_ALLOWED_NOTE)
        out["theory_range"] = entry("min(a, b)/t >= 5", "REVIEWED_DEFAULT", "OD-R8-5: outside -> OUT_OF_THEORY_RANGE warning (not a qualification criterion)")
    else:
        out["two_grid_cc"] = entry("n and 2n, Richardson with order 2", "REVIEWED_DEFAULT",
                                   "review R9 5.3: a CC result carries DISCRETIZATION_ERROR_ESTIMATE")
    return out


def is_pi2_12(k2):
    return math.isclose(k2, math.pi ** 2 / 12, rel_tol=0, abs_tol=1e-15)
