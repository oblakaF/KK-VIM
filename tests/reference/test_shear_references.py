"""R8/R9 (D-072): the independent references against the reviewed and published values. Not a qualification.

Tolerances fixed before the comparison: half a unit of the last printed digit of a published or reviewed value; for the
informative tables L-040 and L-042 the accuracy stated by their authors (OD-C7); the four primary Literature FAIL comparisons
(review R8 7.3) are kept as recorded differences, they are not re-qualified here.
"""

import pytest

from kkvim_reference import shear_3d, shear_navier, shear_ritz


@pytest.mark.parametrize("ratio,printed", [(5, 0.4904311), (10, 0.4272842), (20, 0.4114975), (100, 0.4064458)])
def test_fsdt_navier_rv89_b1(ratio, printed):
    r = shear_navier.solve("fsdt", t=1 / ratio)
    assert abs(100 * r["w_bar"] - printed) <= 5e-8
    cf = shear_navier.closed_form_fsdt(1.0, 1.0, 1 / ratio, 1.0, 0.3, 1.0, 5 / 6)
    assert r["w"] == pytest.approx(cf, rel=1e-12)


@pytest.mark.parametrize("ba,ratio,printed", [(1, 5, 0.0535), (1, 10, 0.0467), (1, 100, 0.0444), (2, 5, 0.1248), (2, 10, 0.1142),
                                              (2, 100, 0.1106)])
def test_tsdt_navier_l068_table1(ba, ratio, printed):
    """L-068 table 1 (uniform load, nu = 0.3, m, n <= 19): w h^3 E/(q a^4)."""
    t = 1 / ratio
    r = shear_navier.solve("tsdt", b=ba, t=t, M=19)
    assert abs(r["w"] * t ** 3 - printed) <= 5e-5


def test_tsdt_minus_fsdt_is_fourth_order():
    """Review R8 3.9 / rv89 [A5]: (w_TSDT - w_FSDT(5/6)) / w_K = c (t/a)^4; printed c = -0.37864 at t/a = 0.025 (sin load).
    Rounding of the compared difference: |w_T - w_F| / w_K ~ 1.5e-7, the 3 x 3 solves err ~ 1e-13 relative -> c to ~1e-6."""
    t = 0.025
    wk = shear_navier.solve("kirch", t=t, load="sin")["w"]
    wr = shear_navier.solve("tsdt", t=t, load="sin")["w"]
    wf = shear_navier.solve("fsdt", t=t, load="sin")["w"]
    assert abs((wr - wf) / wk / t ** 4 - (-0.37864)) <= 5e-6 + 2e-6


@pytest.mark.parametrize("ratio,printed", [(5, 0.2172), (10, 0.1505), (20, 0.1327)])
def test_fsdt_ritz_cc_l045(ratio, printed):
    r = shear_ritz.converged_cc("fsdt", t=1 / ratio)
    assert abs(100 * r["w_bar"] - printed) <= 5e-5
    assert r["p_difference"] <= 1e-7


def test_tsdt_ritz_cc_literature_t2():
    """Literature T2 (prep R9): p = 40, a/t = 10: w_bar = 1.4979452e-3; Literature p = 40/46 agree to 1e-7."""
    r = shear_ritz.solve_cc("tsdt", t=0.1, p=40)
    assert abs(r["w_bar"] / 1.4979452e-3 - 1) <= 1e-7


def test_kirchhoff_ritz_cc_classical():
    assert abs(shear_ritz.converged_cc("kirch", t=0.01)["w_bar"] - 0.00126532) <= 5e-9


@pytest.mark.parametrize("ca,printed,half", [(0.05, 5522.5, 0.05), (0.10, 356.9, 0.05), (0.14, 96.801, 0.0005)])
def test_3d_l035_table1(ca, printed, half):
    r = shear_3d.centre_deflection(t=ca, M=59)
    G = 1 / 2.6
    assert abs(G * r["w"] / (ca / 2) - printed) <= half


def test_3d_l040_primary_fail_kept():
    """Review R8 7.3 F2: the project 3D gives 226.344188 and 3492.500732 (two independent methods); L-040 prints 226.35 and
    3493.0. The differences (-2.6e-5, -1.4e-4) are recorded as reference uncertainty (inside the authors' 0.1 %)."""
    G = 1 / 2.6
    for ratio, project, printed, half in ((10, 226.344188, 226.35, 0.005), (20, 3492.500732, 3493.0, 0.05)):
        t = 1 / ratio
        v = G * shear_3d.centre_deflection(t=t, load="sin")["w"] / (t / 2)
        assert abs(v - project) <= 5e-7 * project
        assert abs(v - printed) / printed <= 1e-3
        assert abs(v - printed) > half  # the primary FAIL itself (half a unit of the last printed digit) is reproduced


def test_l042_primary_fail_kept():
    """F4: exact Navier 0.4904311 / 0.4064458 vs printed 0.4905 / 0.4065; within the DC accuracy 0.16 % stated by the authors."""
    for ratio, printed in ((5, 0.4905), (100, 0.4065)):
        v = 100 * shear_navier.solve("fsdt", t=1 / ratio)["w_bar"]
        assert abs(v - printed) > 0.5e-4 and abs(v - printed) / printed <= 1.6e-3


@pytest.mark.parametrize("ratio,printed", [(4, 5.2149730e-3), (5, 4.8034716e-3), (10, 4.2487797e-3), (20, 4.1090311e-3)])
def test_3d_rv89(ratio, printed):
    assert abs(shear_3d.centre_deflection(t=1 / ratio)["w_bar"] - printed) <= 5e-11
