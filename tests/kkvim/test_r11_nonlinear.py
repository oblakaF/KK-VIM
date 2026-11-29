"""R11 (D-071): physically nonlinear CCCC N = 1, model ILY-INC-EXP — tests NL-1...NL-8 of the review contract 9.4 (kkvim part).

Bounds are fixed here before the comparisons (AGENTS.md, section 4) and are rounding models of the compared computations, not
qualification thresholds: 100u for the law and J (NL-1, NL-2, as in the contract); 100u times the scale of the compared operators
for NL-3/NL-4; for NL-5 100 u cond(H) — the first-order perturbation bound of two different direct solvers; for NL-6 the energy
rounding scale u (1/2|y|^T|H||y| + |F|^T|y|) of each half-step. The cross tests with kkvim_reference are in
tests/cross/test_r11_cross.py.
"""

import math

import numpy as np
import pytest
from scipy.integrate import quad

import kkvim.cccc_n1 as cn
from kkvim.nonlinear import curvature as cv
from kkvim.nonlinear import grid as gr
from kkvim.nonlinear import inner as inn
from kkvim.nonlinear import loading as ld
from kkvim.nonlinear import operator as op
from kkvim.nonlinear import outer as ou
from kkvim.nonlinear import results as rs
from kkvim.nonlinear import thickness as th
from kkvim.nonlinear.material import ExpLaw, MaterialInputError
from kkvim.nonlinear.policy import NOT_SET, PROPOSED, Policy

U = 2.0**-53
T, SS, ES = 0.02, 1.0, 2e-4  # the benchmark of the review (OD-7): t/a = 0.02, beta = e_s a^2/t^2 = 0.5
E0 = SS / ES
QBAR = E0 * T**4  # q = q_bar E_0 t^4 / a^4 at a = 1


def qbar(*values):
    return [v * QBAR for v in values]


# --- NL-1: the law -----------------------------------------------------------------------------------------------------------

def test_nl1_law_limits_and_ordering():
    law = ExpLaw(SS, ES)
    assert abs(law.tangent(0.0) - law.E0) <= 100 * U * law.E0
    assert abs(float(law.secant(0.0)) - law.E0) <= 100 * U * law.E0
    assert abs(float(law.secant(1e-300)) - law.E0) <= 100 * U * law.E0
    e = ES * np.concatenate(([0.0, 1e-14, 1e-9, 0.99e-4, 1e-4, 1.01e-4], np.geomspace(1e-3, 700, 400)))
    Et, Es_ = law.tangent(e), law.secant(e)
    assert np.all(Et > 0) and np.all(Et <= Es_ * (1 + 100 * U)) and np.all(Es_ <= law.E0 * (1 + 100 * U))
    # secant against the definition sigma/e where it is well conditioned, and across the series switch
    x = np.array([1e-4 * (1 - 1e-9), 1e-4, 2e-4, 1e-2, 1.0, 30.0])
    exact = np.array([-math.expm1(-v) / v for v in x])
    assert np.max(np.abs(law.secant(x * ES) / law.E0 - exact) / exact) <= 100 * U
    assert law.lambda_he(ES * math.log(2)) == pytest.approx(0.5, abs=100 * U)
    assert float(law.omega(0.0)) == 0.0 and abs(float(law.omega_plus(0.0))) <= 100 * U


@pytest.mark.parametrize("bad", [0.0, -1.0, math.inf, math.nan, True, "1"])
def test_nl1_law_refuses_invalid_parameters(bad):
    with pytest.raises(MaterialInputError):
        ExpLaw(bad, ES)
    with pytest.raises(MaterialInputError):
        ExpLaw(SS, bad)


# --- NL-2: thickness integration -------------------------------------------------------------------------------------------

def test_nl2_closed_form_against_quadrature():
    law = ExpLaw(SS, ES)
    J0 = th.elastic_stiffness(T, law)
    assert J0 == pytest.approx(th.C_J * E0 * T**3 / 12, rel=100 * U)
    assert float(th.stiffness(0.0, T, law)) == pytest.approx(J0, rel=100 * U)
    for y in (1e-12, 1e-6, 0.3, 0.999, 1.0, 1.001, 2.0, 10.0, 100.0):
        P = (y * math.sqrt(3) * ES / T) ** 2
        c = 2 / math.sqrt(3) * math.sqrt(P)
        integral = quad(lambda z: float(law.secant(c * z)) * z * z, 0.0, T / 2, epsabs=0, epsrel=1.2e-14, limit=500)[0]
        gz, gw = np.polynomial.legendre.leggauss(200)  # the integrand is analytic on [0, t/2]: Gauss-Legendre converges to rounding
        z = 0.25 * T * (gz + 1.0)
        gauss = float(np.sum(0.25 * T * gw * law.secant(c * z) * z * z))
        assert gauss == pytest.approx(integral, rel=1e-13), y  # two independent quadratures agree
        assert float(th.stiffness(P, T, law)) == pytest.approx(th.C_J * 2 * gauss, rel=100 * U), y


def test_nl2_moment_limits():
    law = ExpLaw(SS, ES)
    kappa = np.geomspace(1e-6, 1e6, 200)
    M = th.stiffness(kappa**2, T, law) * kappa
    assert np.all(np.diff(M) > 0) and M[-1] < th.moment_limit_cylindrical(SS, T)
    assert th.moment_limit_cylindrical(SS, T) == pytest.approx(SS * T**2 / (2 * math.sqrt(3)), rel=1e-15)
    assert th.strip_limit_load(SS, T, 1.0) / QBAR == pytest.approx(2 * math.sqrt(3) * th.C_J * 0.5, rel=1e-14)


# --- NL-3, NL-4: operators -------------------------------------------------------------------------------------------------

def test_nl3_constant_stiffness_half_step_equals_cccc_n1_system():
    """J = D: H_Y = h_y D [A D4 - 2 B L + C I] and F_Y = h_y F of kkvim.cccc_n1 (the half-step of the accepted CCCC N = 1 problem)."""
    rng = np.random.default_rng(3)
    for a, b, nx, ny in ((1.0, 1.0, 12, 12), (1.0, 0.6, 16, 10), (2.0, 1.0, 9, 14)):
        ax, ay = gr.axis(a, nx), gr.axis(b, ny)
        D, q = 1.7, 0.9
        Jn, Jc = np.full((nx + 1, ny + 1), D), np.full((nx, ny), D)
        X = rng.uniform(0.2, 1.0, nx - 1)
        sub = op.y_subproblem(X, ax, ay, Jn, Jc, q)
        parts = cn.assemble(X, a, nx, q)
        m = ny - 1
        eye = np.eye(m)
        ref = np.column_stack([ay.h * D * (parts["A"] * cn.d4_apply(eye[:, k], ay.h) - 2 * parts["B"] * cn.second_difference(eye[:, k], ay.h)
                                            + parts["C"] * eye[:, k]) for k in range(m)])
        H = sub.H.toarray()
        assert np.max(np.abs(H - ref)) <= 100 * U * np.max(np.abs(ref))
        assert np.max(np.abs(sub.F - ay.h * parts["F"])) <= 100 * U * abs(ay.h * parts["F"])


def test_nl4_half_step_is_the_projection_of_the_2d_hessian():
    rng = np.random.default_rng(7)
    nx, ny = 11, 8
    ax, ay = gr.axis(1.3, nx), gr.axis(0.8, ny)
    Jn, Jc = rng.uniform(0.2, 2.0, (nx + 1, ny + 1)), rng.uniform(0.2, 2.0, (nx, ny))
    H = op.hessian_2d(ax, ay, Jn, Jc).toarray()
    assert np.max(np.abs(H - H.T)) <= 100 * U * np.max(np.abs(H)) and np.linalg.eigvalsh(H).min() > 0
    X, Y = rng.uniform(-1, 1, nx - 1), rng.uniform(-1, 1, ny - 1)
    PX, PY = np.kron(X[:, None], np.eye(ny - 1)), np.kron(np.eye(nx - 1), Y[:, None])
    for sub, proj in ((op.y_subproblem(X, ax, ay, Jn, Jc, 1.0), PX), (op.x_subproblem(Y, ax, ay, Jn, Jc, 1.0), PY)):
        ref = proj.T @ H @ proj
        assert np.max(np.abs(sub.H.toarray() - ref)) <= 100 * U * np.max(np.abs(ref))
        assert np.allclose(sub.F, proj.T @ np.full(H.shape[0], ax.h * ay.h), rtol=100 * U, atol=0)
    w = np.outer(X, Y)
    g = op.apply_full(w, ax, ay, Jn, Jc).ravel()
    assert np.max(np.abs(g - H @ w.ravel())) <= 100 * U * np.max(np.abs(H) @ np.abs(w.ravel()))
    energy = op.frozen_energy(X, Y, ax, ay, Jn, Jc, 0.7)
    assert energy == pytest.approx(0.5 * w.ravel() @ H @ w.ravel() - 0.7 * ax.h * ay.h * w.sum(), rel=1e-12)


def test_curvatures_of_factors_equal_the_general_ones():
    rng = np.random.default_rng(1)
    ax, ay = gr.axis(1.0, 9), gr.axis(1.5, 12)
    X, Y = rng.uniform(-1, 1, 8), rng.uniform(-1, 1, 11)
    a, b = cv.curvatures_of_factors(X, Y, ax, ay), cv.curvatures(np.outer(X, Y), ax, ay)
    for name in ("kx", "ky", "kxy_cells", "kxy", "P_nodes", "P_cells"):
        assert np.allclose(getattr(a, name), getattr(b, name), rtol=1e-13, atol=1e-13 * np.max(np.abs(getattr(b, name))))


# --- NL-5: constant material recovery ---------------------------------------------------------------------------------------

def test_nl5_constant_material_recovers_the_linear_cccc_n1_half_steps():
    """e_s -> infinity (J = J_0): the first 8 half-steps of the inner cycle equal run_cccc_n1 at D = J_0 within 100 u cond(H)."""
    a, b, nx, ny, t = 1.0, 0.8, 16, 12, 0.01
    law = ExpLaw(2.1e11 * 1e30, 1e30)  # E_0 = 2.1e11, e_s = 1e30: y ~ 1e-33, J = J_0 to the last bit
    problem = ou.Problem(gr.axis(a, nx), gr.axis(b, ny), t, law, th.C_J)
    J0 = problem.J0
    Jn, Jc = problem.elastic_fields()
    q = 1000.0
    res = inn.run_inner(ld.start_factor(nx), problem.ax, problem.ay, Jn, Jc, q, tau_in=0.0, s_max=8)
    assert res.status == inn.INNER_NOT_CONVERGED and res.s == 8
    lin = cn.run_cccc_n1(a, b, J0, q, nx, ny, 8)
    assert lin.status == cn.COMPLETED_FIXED_HALF_STEPS
    w_lin = lin.field()[1:-1, 1:-1]
    w = np.outer(res.X, res.Y)
    cond = np.linalg.cond(op.x_subproblem(res.Y, problem.ax, problem.ay, Jn, Jc, q).H.toarray())
    assert np.max(np.abs(w - w_lin)) / np.max(np.abs(w_lin)) <= 100 * U * cond


def test_nl5_constant_material_load_deflection_is_linear():
    law_es = 1e30
    r = ld.run_nonlinear_cccc_n1(1.0, 1.0, 0.01, 2.1e11 * law_es, law_es, [1000.0, 2000.0, 3000.0], 16, 16)
    assert r.status == ld.COMPLETED_ALL_LEVELS
    w = [level.outer_rows[-1].w_centre for level in r.levels]
    assert w[1] / w[0] == pytest.approx(2.0, rel=1e-8) and w[2] / w[0] == pytest.approx(3.0, rel=1e-8)
    assert all(level.outer_rows[-1].J_min_ratio == pytest.approx(1.0, abs=1e-15) for level in r.levels)


# --- NL-6: energy and loading ---------------------------------------------------------------------------------------------

def test_nl6_frozen_energy_does_not_increase_and_no_unloading():
    r = ld.run_nonlinear_cccc_n1(1.0, 1.0, T, SS, ES, qbar(0.5, 1.0, 2.0), 16, 16)
    assert r.status == ld.COMPLETED_ALL_LEVELS
    for level in r.levels:
        rows = level.inner_rows
        for (n0, a), (n1, b) in zip(rows[:-1], rows[1:]):
            if n0 == n1:
                assert b.energy - a.energy <= b.energy_rounding, (level.index, n1, b.s)
    assert all(level.unloading_min_ratio is None or level.unloading_min_ratio >= 1.0 for level in r.levels)


def test_reviewer_load_deflection_values_are_reproduced():
    """The N = 1 column of r11_load_deflection.csv of the review (24 x 24, its own stop 1e-11): within the 8a estimate tau_out = 1e-8,
    widened by 10 for the stop of the review (both are estimates, not bounds)."""
    csv = {0.5: 0.006098675124111013, 1.0: 0.012967414800078486, 2.0: 0.030061940612869775, 3.0: 0.05557560929475298,
           4.0: 0.10787629044540653}
    r = ld.run_nonlinear_cccc_n1(1.0, 1.0, T, SS, ES, qbar(*csv), 24, 24)
    assert r.status == ld.COMPLETED_ALL_LEVELS
    for level, (qb, ref) in zip(r.levels, csv.items()):
        assert level.outer_rows[-1].w_centre / T == pytest.approx(ref, rel=1e-7), qb
    assert [round(level.outer_rows[-1].e_max_ratio, 2) for level in r.levels] == [0.29, 0.64, 1.64, 3.58, 9.40]


# --- NL-8: statuses --------------------------------------------------------------------------------------------------------

def test_nl8_max_outer():
    r = ld.run_nonlinear_cccc_n1(1.0, 1.0, T, SS, ES, qbar(2.0, 3.0), 12, 12, Policy(n_max=3, user_set=("n_max",)))
    assert r.status == ld.STOPPED_AT_LEVEL and r.levels[0].status == ou.MAX_OUTER and r.not_run == qbar(3.0)
    assert len(r.levels) == 1 and not r.levels[0].accepted and r.levels[0].has_field


def test_nl8_near_limit_load_and_strain_limit():
    r = ld.run_nonlinear_cccc_n1(1.0, 1.0, T, SS, ES, qbar(1.0), 12, 12, Policy(j_floor=0.9))
    assert r.levels[0].status == ou.NEAR_LIMIT_LOAD
    r = ld.run_nonlinear_cccc_n1(1.0, 1.0, T, SS, ES, qbar(0.5, 2.0), 12, 12, Policy(eps_lim=1.0))
    assert [level.status for level in r.levels] == [ou.STOP_CRITERIA_MET, ou.STRAIN_LIMIT]


def test_nl8_unloading_detected(monkeypatch):
    """Artificial scenario: the P field of the second level is scaled down before the check (simple loading violated)."""
    original = ou.run_level

    def shrinking(problem, index, q, *args, **kwargs):
        level = original(problem, index, q, *args, **kwargs)
        if index == 2:
            c = level.curv
            level.curv = cv.Curvatures(c.kx, c.ky, c.kxy_cells, c.kxy, 0.1 * c.P_nodes, c.P_cells)
        return level

    monkeypatch.setattr(ou, "run_level", shrinking)
    r = ld.run_nonlinear_cccc_n1(1.0, 1.0, T, SS, ES, qbar(0.5, 1.0, 2.0), 12, 12, Policy(tau_P=1e-3, unloading_noise=1e-6))
    assert [level.status for level in r.levels] == [ou.STOP_CRITERIA_MET, ou.UNLOADING_DETECTED] and r.status == ld.STOPPED_AT_LEVEL
    assert r.levels[1].unloading_min_ratio < 1.0 and len(r.levels) == 2


def test_nl8_error_nonfinite(monkeypatch):
    monkeypatch.setattr(op.Subproblem, "solve", lambda self: np.full(self.F.size, np.nan))
    r = ld.run_nonlinear_cccc_n1(1.0, 1.0, T, SS, ES, qbar(1.0), 12, 12)
    assert r.levels[0].status == ou.ERROR_NONFINITE and not r.levels[0].has_field


def test_nl8_slow_contraction_above_the_strip_limit():
    """q_bar = 6 > q_c-bar(strip) = 2.31 (ABOVE_SAFE_RANGE): the proposed rho_max = 0.95 stops the level (observation of 24 x 24)."""
    r = ld.run_nonlinear_cccc_n1(1.0, 1.0, T, SS, ES, qbar(1.0, 2.0, 4.0, 6.0), 24, 24)
    assert [level.status for level in r.levels] == [ou.STOP_CRITERIA_MET] * 3 + [ou.SLOW_CONTRACTION]
    assert [level.above_safe_range for level in r.levels] == [False, False, True, True]
    assert [level.theorem_domain for level in r.levels][:2] == [True, False]


def test_inner_not_converged_and_energy_guard():
    problem = ou.Problem(gr.axis(1.0, 12), gr.axis(1.0, 12), T, ExpLaw(SS, ES), th.C_J)
    Jn, Jc = problem.elastic_fields()
    res = inn.run_inner(ld.start_factor(12), problem.ax, problem.ay, Jn, Jc, QBAR, tau_in=0.0, s_max=6)
    assert res.status == inn.INNER_NOT_CONVERGED and res.s == 6
    res = inn.run_inner(ld.start_factor(12), problem.ax, problem.ay, Jn, Jc, QBAR, tau_in=0.0, s_max=40, c_R=-1.0)
    assert res.status == inn.ERROR_ENERGY_INCREASE  # artificial: a negative c_R turns every non-decrease into an increase


# --- input, policy, fields --------------------------------------------------------------------------------------------------

@pytest.mark.parametrize(("args", "status"), [
    ((0.0, 1.0, T, SS, ES, [1.0], 12, 12), ld.ERROR_INPUT),
    ((1.0, 1.0, T, SS, ES, [1.0, 1.0], 12, 12), ld.ERROR_INPUT),
    ((1.0, 1.0, T, SS, ES, [2.0, 1.0], 12, 12), ld.ERROR_INPUT),
    ((1.0, 1.0, T, SS, ES, [], 12, 12), ld.ERROR_INPUT),
    ((1.0, 1.0, T, SS, ES, [-1.0], 12, 12), ld.ERROR_INPUT),
    ((1.0, 1.0, T, SS, 0.0, [1.0], 12, 12), ld.ERROR_INPUT),
    ((1.0, 6.0, T, SS, ES, [1.0], 12, 12), ld.NOT_EXECUTED_OUTSIDE_DOMAIN),
    ((1.0, 1.0, T, SS, ES, [1.0], 6, 12), ld.NOT_EXECUTED_OUTSIDE_DOMAIN),
    ((1.0, 1.0, T, SS, ES, [1.0], 12.0, 12), ld.ERROR_INPUT),
])
def test_refused_input(args, status):
    r = ld.run_nonlinear_cccc_n1(*args)
    assert r.status == status and not r.levels and r.reason


def test_policy_record_marks_every_number():
    record = Policy().record()
    for name in ("tau_out", "rho_max", "n_max", "s_max"):
        assert record[name]["status"] == PROPOSED
    for name in ("tau_res", "tau_J", "m_diverging", "j_floor", "eps_lim", "tau_P", "unloading_noise", "c_R"):
        assert record[name]["status"] == NOT_SET and record[name]["value"] is None
    assert Policy().tau_in(None) == pytest.approx(1e-9) and Policy().tau_in(0.5) == pytest.approx(5e-10)
    assert Policy().tau_in(0.99) == pytest.approx(1e-8 * 0.05 / 10)


def test_fields_reconstruct_the_moments_and_the_law():
    r = ld.run_nonlinear_cccc_n1(1.0, 1.0, T, SS, ES, qbar(2.0), 16, 16)
    level = r.levels[0]
    fields = rs.level_fields(r.problem, level)
    assert rs.stress_intensity_check(fields) <= 1e-13
    assert rs.moment_from_stress_check(r.problem, level) <= 1e-12
    assert np.max(fields["sigma_i_bottom"]) < SS and np.all(fields["J"] <= r.J0 * (1 + 1e-15))
    assert np.allclose(fields["sigma_x_top"], -fields["sigma_x_bottom"], rtol=0, atol=1e-15 * SS)
