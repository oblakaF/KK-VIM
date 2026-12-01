"""R10 cross checks (D-073): production kkvim.geometric against the independent same-discrete reference kkvim_reference.vk_full2d.

GN-5: the fixed point of algorithm II (full NK) = that of the L-109 variant (nonlinear half-steps), BOTH statuses CONVERGED,
<= 1e-10 relative (R10r 5.5, 5.7). Equal fixed points do not make the algorithms equivalent (R10r 5.6): the first iterates differ.
"""

import numpy as np
import pytest

from kkvim.geometric import loading as ld
from kkvim.geometric.operators import Plate
from kkvim_reference import vk_full2d as ref

T, E = 0.01, 1.0
S = E * T**4


@pytest.mark.parametrize("bc,ghosts", [("SS-M1", ("odd", "odd")), ("CC-M2", ("even", "even"))])
def test_independent_assembly_gives_the_same_discrete_problem(bc, ghosts):
    pl, p2 = Plate(12, 10, 1.4, 0.3, *ghosts), ref.Plate2D(12, 10, 1.4, 0.3, bc)
    rng = np.random.default_rng(5)
    Zw, ZF = rng.standard_normal((11, 9)), rng.standard_normal((11, 9))
    g = np.concatenate([v.ravel() for v in pl.gradient(Zw, ZF, 3.0)])
    g2 = p2.gradient(Zw.ravel(), ZF.ravel(), 3.0)
    assert np.abs(g - g2).max() <= 1e-12 * np.abs(g2).max()
    H, H2 = pl.hessian_sparse(Zw, ZF).toarray(), p2.hessian(Zw.ravel(), ZF.ravel()).toarray()
    assert np.abs(H - H2).max() <= 1e-12 * np.abs(H2).max()
    assert abs(pl.energy(Zw, ZF, 3.0) - p2.functional(Zw.ravel(), ZF.ravel(), 3.0)) <= 1e-12 * abs(p2.functional(Zw.ravel(), ZF.ravel(), 3.0))


@pytest.mark.parametrize("bc,first", [("SS-M1", (0.443105, 0.411946)), ("CC-M2", (0.139135, 0.138353))])
def test_GN5_fixed_point_of_algorithm_II_equals_the_L109_variant(bc, first):
    """``first``: w_c of the first NK iterate of algorithm II and of s = 2 of the variant at q = 10, as printed in R10r 5.5 / the
    Reviewer's check F (6 digits). (A first version of this test demanded a > 1 % difference; that bound was a test-design error —
    R10r itself prints 0.56 % for CC-M2 — and was replaced by the printed values.)"""
    qs = [10.0, 100.0, 250.0]
    r = ld.run_r10(1.0, 1.0, T, E, 0.3, bc, [q * S for q in qs], 32, 32)
    v = ref.l109_variant(ref.Plate2D(32, 32, 1.0, 0.3, bc), bc, qs)
    assert r.status == ld.COMPLETED_ALL_LEVELS and [x["status"] for x in v] == ["CONVERGED"] * 3
    for lv, x in zip(r.levels, v):
        assert abs(lv.diagnostics["w_bar_centre"] / x["w_bar_centre"] - 1.0) <= 1e-10
    first_II = r.levels[0].outcome.outer[0].w_centre
    second_variant = v[0]["history"][1]["w_bar_centre"]
    assert (round(first_II, 6), round(second_variant, 6)) == first and first_II != second_variant


def test_package_comparison_with_the_full_2d_reference(tmp_path):
    import subprocess
    import sys
    out = tmp_path / "pkg"
    code = subprocess.run([sys.executable, "-I", "-m", "kkvim", "run-vk-n1", "--a", "1", "--b", "1", "--t", "0.01", "--E", "1", "--nu", "0.3",
                           "--bc", "SS-M1", "--q-bar", "25", "250", "--nx", "32", "--ny", "32", "--out", str(out)], capture_output=True).returncode
    assert code == 0
    data = ref.compare(out)
    assert data["contract"] == ref.CONTRACT and [round(x["q_bar"], 9) for x in data["levels"]] == [25.0, 250.0]
    rel = [x["relative_difference"] for x in data["levels"]]
    assert [float(f"{v:.2e}") for v in rel] == [-3.21e-03, -3.60e-02]
