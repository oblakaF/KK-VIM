"""R11 (D-071): the solver kkvim.nonlinear against the independent references of kkvim_reference (review 8, 9.4: NL-3, NL-7, QA).

- NL-3: J = const — the 2D Hessian of the solver's variant E equals r5_cccc_d2.energy_hessian * D * hx * hy (the accepted CCCC problem);
- the full 2D MPPU of the same discrete problem (r11_nl_full2d, own operators, J by quadrature) reproduces the 2D column of the review
  and recomputes the solver's stop quantities from the saved factors; N = 1 vs 2D is the N = 1 method error (review 8.2), not accuracy;
- NL-7: the 1D analog (kkvim.nonlinear.strip) against the quasi-exact strip (r11_strip) — observed order 2 +- 0.1 on n = 32...128 at
  q_bar = 1 (bound of the contract).
Bounds: rounding models of the compared computations (100 u of the operator scale; 100 times the rounding level of the residuals);
the reproduction of the review values uses the estimate tau_out = 1e-8 widened by 10 (both stops are estimates, not bounds).
"""

import math

import numpy as np
import pytest

from kkvim.nonlinear import grid as gr
from kkvim.nonlinear import inner as inn
from kkvim.nonlinear import loading as ld
from kkvim.nonlinear import operator as op
from kkvim.nonlinear.policy import Policy
from kkvim.nonlinear.strip import run_strip
from kkvim_reference import r5_cccc_d2, r11_nl_full2d, r11_strip

U = 2.0**-53
T, SS, ES = 0.02, 1.0, 2e-4
QBAR = SS / ES * T**4


@pytest.mark.parametrize(("a", "b", "nx", "ny"), [(1.0, 1.0, 12, 12), (1.0, 0.7, 10, 14)])
def test_nl3_constant_stiffness_hessian_equals_the_accepted_cccc_problem(a, b, nx, ny):
    D = 2.5
    ax, ay = gr.axis(a, nx), gr.axis(b, ny)
    H = op.hessian_2d(ax, ay, np.full((nx + 1, ny + 1), D), np.full((nx, ny), D)).toarray()
    ref = r5_cccc_d2.energy_hessian(r5_cccc_d2.D2Problem(a, b, nx, ny, D, 1.0)).toarray() * D * ax.h * ay.h
    assert np.max(np.abs(H - ref)) <= 100 * U * np.max(np.abs(ref))


def test_full2d_reference_reproduces_the_review_and_the_solver_stop_quantities():
    review_2d = [0.006108770603250554, 0.012993912289281834, 0.03019165303106463]
    review_diff = [1.65e-3, 2.04e-3, 4.30e-3]  # N = 1 vs 2D at the centre, review 8.2 (three digits printed)
    qs = [x * QBAR for x in (0.5, 1.0, 2.0)]
    plate, ref = r11_nl_full2d.load_path(1.0, 1.0, T, SS, ES, qs, 24, 24)
    r = ld.run_nonlinear_cccc_n1(1.0, 1.0, T, SS, ES, qs, 24, 24)
    assert r.status == ld.COMPLETED_ALL_LEVELS
    for level, rl, w2d, diff in zip(r.levels, ref, review_2d, review_diff):
        assert rl["converged"] and rl["w_centre"] / T == pytest.approx(w2d, rel=1e-10)
        n1 = level.outer_rows[-1].w_centre
        assert abs(n1 - rl["w_centre"]) / rl["w_centre"] == pytest.approx(diff, rel=6e-3)
        ev = r11_nl_full2d.evaluate(plate, level.q, level.X, level.Y)
        _, _, fy, fx = inn.projected_residuals(level.X, level.Y, r.problem.ax, r.problem.ay, level.J_nodes, level.J_cells, level.q)
        row = level.outer_rows[-1]
        assert abs(ev["residual_Y"] - row.residual_Y) <= 100 * fy and abs(ev["residual_X"] - row.residual_X) <= 100 * fx
        assert ev["full_residual"] == pytest.approx(level.full_residual, rel=1e-10)
        assert ev["e_max_over_e_s"] == pytest.approx(row.e_max_ratio, rel=1e-14)
        assert np.max(np.abs(ev["J_nodes"] - level.J_nodes)) <= 100 * U * r.J0


def test_constant_material_full2d_equals_the_linear_d2_reference():
    """e_s -> infinity: the nonlinear 2D reference is the linear CCCC problem D1 = D2 (r5_cccc_d2.solve) at D = J_0."""
    es = 1e30
    plate, ref = r11_nl_full2d.load_path(1.0, 0.8, 0.01, 2.1e11 * es, es, [1000.0], 16, 12)
    lin = r5_cccc_d2.solve(r5_cccc_d2.D2Problem(1.0, 0.8, 16, 12, plate.J0, 1000.0))
    w_lin = lin.x.reshape(15, 11)  # ordering k = (i - 1)(n_y - 1) + (j - 1): x index slow, as the reference
    w = ref[0]["field"][1:-1, 1:-1]
    assert np.max(np.abs(w - w_lin)) <= 1e-12 * np.max(np.abs(w_lin))  # two direct solvers of one SPD system on 16 x 12


def test_nl7_strip_order_against_the_quasi_exact_solution():
    q = 1.0 * QBAR
    exact = r11_strip.centre_deflection(1.0, T, SS, ES, q)["w_centre"]
    assert exact == pytest.approx(r11_strip.centre_deflection(1.0, T, SS, ES, q, points=96)["w_centre"], rel=1e-14)
    errors = []
    for n in (32, 64, 128):
        res = run_strip(1.0, T, SS, ES, q, n, Policy())
        assert res.status == "STOP_CRITERIA_MET"
        errors.append(abs(res.centre - exact) / exact)
    orders = [math.log2(errors[k] / errors[k + 1]) for k in range(2)]
    assert all(abs(p - 2.0) <= 0.1 for p in orders), orders


def test_strip_reference_linear_limit_and_limit_load():
    J0 = 4 / 3 * SS / ES * T**3 / 12
    q = 1e-16
    assert r11_strip.centre_deflection(1.0, T, SS, ES, q)["w_centre"] == pytest.approx(q / (384 * J0), rel=1e-12)
    assert r11_strip.limit_load(1.0, T, SS) / QBAR == pytest.approx(2 * math.sqrt(3) * 4 / 3 * 0.5, rel=1e-14)
    with pytest.raises(ValueError):
        r11_strip.centre_deflection(1.0, T, SS, ES, 2.4 * QBAR)
