"""R10 continuum references (D-073, OD-R10-10): mixed Galerkin, displacement form, published tables with the prospective rule.

The FAIL of Zhang SSSS-2 at q = 360 and 500 is a retained historical observation (Q-R10-3): the test requires it to be reproduced
and reported, not removed. No tolerance is changed after a comparison.
"""

import pytest

from kkvim_reference import vk_benchmarks as bm
from kkvim_reference.vk_displacement import Displacement
from kkvim_reference.vk_galerkin import Galerkin, reference_curve


@pytest.mark.parametrize("boundary", ["SS-M1", "SS-M2"])
def test_mixed_galerkin_K_convergence(boundary):
    rows = reference_curve(boundary, [25.0, 250.0, 500.0])
    assert all(r["status"] in ("CONVERGED", "CONVERGED_FLOOR") and r["K_convergence"] <= 1e-8 for r in rows)


def test_reviewer_galerkin_values_reproduced():
    """R10r 6.2 (Reviewer, K = 14): 3.2035366 and 3.6644943 at q = 360, 500 (SS-M1)."""
    out = Galerkin(14, 1.0, 0.3, "SS-M1").solve([360.0, 500.0])
    assert [round(x["w_bar_centre"], 7) for x in out] == [3.2035366, 3.6644943]


def test_published_tables_with_the_retained_fail():
    data = bm.run()
    assert data["unexpected_fails"] == []
    assert sorted(tuple(f) for f in data["fails"]) == [("SS-M1", 360), ("SS-M1", 500)]
    assert data["retained_fails_reproduced"]
    ss3 = [r for r in data["displacement"] if r["case"].startswith("SS-IMM")]
    assert all(r["verdict"] == "PASS" for r in ss3)
    levy = [r for r in data["displacement"] if r["case"].startswith("CC-NRM")]
    assert [round(r["relative_difference"], 3) for r in levy] == [-0.004, -0.02]   # observation: author's accuracy < 2 %


def test_displacement_form_of_M1_equals_the_mixed_form_under_double_symmetry():
    """R10r 3.1: M1 = (N_n = 0, u_t = const, int N_nt = 0); for a doubly symmetric problem u_t = 0 and the displacement form equals
    the mixed M1."""
    a = Displacement(12, 1.0, 0.3, "SS", "M1S").solve([25.0, 250.0])
    b = Galerkin(14, 1.0, 0.3, "SS-M1").solve([25.0, 250.0])
    for x, y in zip(a, b):
        assert abs(x["w_bar_centre"] / y["w_bar_centre"] - 1.0) <= 1e-8
