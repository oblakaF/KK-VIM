"""R8/R9 (D-072): focused implementation tests of kkvim.shear (review R8 9.8, review R9 7). Not a qualification.

Tolerances are fixed in this text before the comparisons: printed precision of the reviewed numbers (half a unit of the last
printed digit), the rounding model of the compared computation, or the energy bound of review R8 6.5.
"""

from fractions import Fraction

import numpy as np
import pytest
import scipy.sparse.linalg as spla

from kkvim.shear import halfstep, models, policy, post
from kkvim.shear import kkvim_system as ks
from kkvim.shear import run as sr
from kkvim.shear.energy import Discretization

U = np.finfo(float).eps


def disc(theory, bc, n=16, ny=None, t=0.1, b=1.0, nu=0.3):
    return Discretization(theory, bc, n, ny or n, 1.0, b, t, 1.0, nu, 5 / 6 if theory == "fsdt" else None, 1.0)


def direct(d):
    return spla.spsolve(d.K.tocsc(), d.F)


# ----------------------------------------------------------------------------------------------------- R9 thickness
def test_tsdt_thickness_coefficients_exact():
    c = models.thickness_coefficients()
    assert (c["k1k1"], c["k1kw"], c["kwkw"], c["shear"]) == (Fraction(17, 315), Fraction(-8, 315), Fraction(1, 252), Fraction(8, 15))
    assert (models.TSDT_K11, models.TSDT_K1W, models.TSDT_KWW, models.TSDT_SHEAR) == (c["k1k1"], c["k1kw"], c["kwkw"], c["shear"])
    assert c["k1k1"] - c["k1kw"] + c["kwkw"] == Fraction(1, 12)  # psi = -grad w: the Kirchhoff energy
    assert c["k1k1"] * c["kwkw"] - (c["k1kw"] / 2) ** 2 == Fraction(1, 18900)  # positive definite bending form


# ------------------------------------------------------------------------------------------------- energy identities
@pytest.mark.parametrize("theory,bc", [("fsdt", "SSH"), ("fsdt", "CC"), ("tsdt", "SSH"), ("tsdt", "CC")])
def test_energy_by_terms_equals_quadratic_form(theory, bc):
    d = disc(theory, bc, 12, 10, b=1.3)
    rng = np.random.default_rng(1)
    u = rng.standard_normal(d.ndof)
    e, B = d.energy_terms(u)
    assert abs(e - d.energy_quadratic(u)) <= 16 * U * (B + abs(d.energy_quadratic(u)))


@pytest.mark.parametrize("theory,bc", [("fsdt", "SSH"), ("fsdt", "CC"), ("tsdt", "SSH"), ("tsdt", "CC")])
def test_halfstep_is_exact_restriction_and_matrix_spd(theory, bc):
    d = disc(theory, bc, 12, 14, b=1.2)
    rng = np.random.default_rng(2)
    X = {f: rng.standard_normal((d.ax[f].m, 2)) for f in models.FIELDS}
    Q = {f: np.linalg.qr(X[f])[0] for f in models.FIELDS}
    P = halfstep.projector(d, Q, "y")
    Ks = (P.T @ d.K @ P).toarray()
    c = rng.standard_normal(Ks.shape[0])
    u = P @ c
    restricted = 0.5 * c @ Ks @ c - (P.T @ d.F) @ c
    e, B = d.energy_terms(u)
    assert abs(restricted - e) <= 16 * U * (B + abs(e)) * 4
    assert np.linalg.eigvalsh(0.5 * (Ks + Ks.T)).min() > 0
    lam = spla.eigsh(d.K, k=1, sigma=0, which="LM", return_eigenvectors=False)
    assert lam[0] > 0


# ------------------------------------------------------------------------------------- KK-VIM vs the reviewer's numbers
RV89_D1 = {("fsdt", "SSH", 10, 1): (4.326407e-03, 4.263332e-03, 4.262884e-03, 4.268742e-03),
           ("fsdt", "SSH", 10, 3): (4.270056e-03, 4.268734e-03, 4.268705e-03, 4.268742e-03),
           ("fsdt", "CC", 5, 2): (2.024768e-03, 2.166032e-03, 2.167491e-03, 2.167925e-03),
           ("tsdt", "CC", 10, 1): (1.526626e-03, 1.537370e-03, 1.547506e-03, 1.550317e-03),
           ("tsdt", "CC", 10, 2): (1.481827e-03, 1.549809e-03, 1.550258e-03, 1.550317e-03)}


@pytest.mark.parametrize("key", sorted(RV89_D1))
def test_kkvim_reproduces_rv89_d1(key):
    """s = 1, 2, 20 and the 2D minimum of rv89 [D1] (n = 32), printed with 7 digits: |rel| <= 5e-7 / 1e-3 (half a unit of the last
    printed digit relative to values ~1e-3 is 5e-10 absolute, i.e. <= 5e-7 relative)."""
    theory, bc, ratio, N = key
    d = disc(theory, bc, 32, t=1 / ratio)
    o = ks.run(d, ks.Settings(N=N, s_max=20))
    Dp = d.const["D"]
    h = o.history
    mine = (h[0]["w_centre"] * Dp, h[1]["w_centre"] * Dp, h[-1]["w_centre"] * Dp, d.grid(direct(d), "w")[16, 16] * Dp)
    for m, r in zip(mine, RV89_D1[key]):
        assert abs(m - r) <= 5e-10
    assert o.status == "MAX_HALFSTEPS" and o.s == 20


@pytest.mark.parametrize("theory,bc", [("fsdt", "SSH"), ("fsdt", "CC"), ("tsdt", "SSH"), ("tsdt", "CC")])
def test_energy_monotone_and_above_2d_minimum(theory, bc):
    d = disc(theory, bc, 24, t=0.05)
    o = ks.run(d, ks.Settings(N=1, s_max=20))
    for r in o.history[1:]:
        assert r["dPi_prev"] <= r["increase_bound"]
    u2 = direct(d)
    e2, B2 = d.energy_terms(u2)
    last = o.history[-1]
    assert last["Pi"] >= e2 - (last["delta_eval"] + 16 * U * B2)


# ------------------------------------------------------------------------------------------- invariance, normalization
@pytest.mark.parametrize("theory,bc", [("fsdt", "SSH"), ("tsdt", "CC")])
def test_field_invariant_under_gl_n_of_start(theory, bc):
    """Review R8 4.7: the sequence of fields depends only on span{X_f}; a start X G (G invertible) gives the same fields."""
    d = disc(theory, bc, 16, t=0.1)
    st = ks.Settings(N=2, s_max=6, mode="research")
    X0, _ = ks.initial_factors(d, st)
    G = np.array([[2.0, 0.5], [-1.0, 3.0]])
    full = {}
    for f in models.FIELDS:
        arr = np.zeros((d.nx + 1, 2))
        arr[d.ax[f].free] = X0[f] @ G
        full[f] = arr
    o1 = ks.run(d, st)
    o2 = ks.run(d, ks.Settings(N=2, s_max=6, mode="research", start="given", start_factors=full))
    assert o1.status == o2.status == "MAX_HALFSTEPS"
    assert np.abs(o1.u - o2.u).max() <= 1e-10 * np.abs(o1.u).max()


def test_rescale_keeps_field():
    rng = np.random.default_rng(3)
    X = {f: rng.standard_normal((9, 2)) * 7 for f in models.FIELDS}
    Y = {f: rng.standard_normal((11, 2)) for f in models.FIELDS}
    before = {f: X[f] @ Y[f].T for f in models.FIELDS}
    X2, Y2 = ks.rescale({f: X[f].copy() for f in X}, {f: Y[f].copy() for f in Y})
    for f in models.FIELDS:
        assert np.abs(X2[f] @ Y2[f].T - before[f]).max() <= 4 * U * np.abs(before[f]).max()
        assert np.allclose(np.abs(X2[f]).max(axis=0), 1.0, rtol=0, atol=U)


@pytest.mark.parametrize("theory,bc", [("fsdt", "SSH"), ("fsdt", "CC"), ("tsdt", "SSH"), ("tsdt", "CC")])
def test_compatible_start_span_condition(theory, bc):
    """Review R8 5.1: the prescribed starts satisfy span{I X_n} ⊇ span{O X_w} exactly (to rounding)."""
    d = disc(theory, bc, 32, t=1e-3)
    _, info = ks.initial_factors(d, ks.Settings(N=1))
    assert info["span_defect"] <= 1e3 * U
    _, bad = ks.initial_factors(d, ks.Settings(N=1, start="incompatible", mode="research"))
    assert bad["span_defect"] > 1e-3


@pytest.mark.parametrize("theory,bc", [("fsdt", "SSH"), ("tsdt", "CC")])
def test_no_locking_with_compatible_start(theory, bc):
    """rv89 [D3]: compatible start, t/a = 1e-3 and 1e-5: w(s=1)/w_2D the same (5 printed digits); incompatible start locks at s = 1."""
    ratios = []
    for ta in (1e-3, 1e-5):
        d = disc(theory, bc, 32, t=ta)
        w2 = d.grid(direct(d), "w")[16, 16]
        o = ks.run(d, ks.Settings(N=1, s_max=2))
        ratios.append(o.history[0]["w_centre"] / w2)
    assert abs(ratios[0] - ratios[1]) <= 1e-4
    d = disc(theory, bc, 32, t=1e-3)
    w2 = d.grid(direct(d), "w")[16, 16]
    o = ks.run(d, ks.Settings(N=1, s_max=20, start="incompatible", mode="research"))
    assert o.history[0]["w_centre"] / w2 < 1e-3 and not o.history[0]["visible"]
    assert abs(o.history[-1]["w_centre"] / w2 - 1) < 1e-2


def test_thin_limit_ratio_independent_of_t():
    """rv89 [D2] (n = 32): 2D ratio to Kirchhoff of the same grid independent of t; here the ratio of the two thin 2D solutions."""
    for theory, bc, r3, r5 in (("fsdt", "SSH", 0.999147, 0.999127), ("fsdt", "CC", 0.989711, 0.989689),
                               ("tsdt", "SSH", 1.003281, 1.003270), ("tsdt", "CC", 1.028578, 1.028556)):
        w = []
        for ta in (1e-3, 1e-5):
            d = disc(theory, bc, 32, t=ta)
            w.append(d.grid(direct(d), "w")[16, 16] * d.const["D"])
        assert abs(w[1] / w[0] - r5 / r3) <= 2e-6


# ------------------------------------------------------------------------------------------------- protective statuses
def test_status_degenerate_factor_zero_and_dependent():
    d = disc("fsdt", "SSH", 16)
    full = {f: np.zeros((17, 1)) for f in models.FIELDS}
    full["w"][1:-1, 0] = 1.0
    full["px"][:, 0] = 1.0
    o = ks.run(d, ks.Settings(N=1, start="given", start_factors=full))
    assert o.status == "ERROR_DEGENERATE_FACTOR" and o.u is None
    X0, _ = ks.initial_factors(d, ks.Settings(N=1))
    dep = {}
    for f in models.FIELDS:
        a = np.zeros((17, 2))
        a[d.ax[f].free, 0] = X0[f][:, 0]
        a[d.ax[f].free, 1] = 2 * X0[f][:, 0]
        dep[f] = a
    o = ks.run(d, ks.Settings(N=2, mode="research", start="given", start_factors=dep))
    assert o.status == "ERROR_DEGENERATE_FACTOR" and o.u is None


def test_status_inadmissible_and_nonfinite_start():
    d = disc("tsdt", "CC", 16)
    full = {f: np.ones((17, 1)) for f in models.FIELDS}
    o = ks.run(d, ks.Settings(N=1, start="given", start_factors=full))
    assert o.status == "ERROR_INADMISSIBLE_START" and o.u is None
    full = {f: np.zeros((17, 1)) for f in models.FIELDS}
    for f in models.FIELDS:
        full[f][1:-1, 0] = np.nan
    o = ks.run(d, ks.Settings(N=1, start="given", start_factors=full))
    assert o.status == "ERROR_NONFINITE"
    o = ks.run(d, ks.Settings(N=1, start="incompatible"))
    assert o.status == "ERROR_INADMISSIBLE_START"


def test_status_not_spd_solve_accuracy_energy_increase(monkeypatch):
    d = disc("fsdt", "CC", 16)
    o = ks.run(d, ks.Settings(N=1, tau_solve=1e-30))
    assert o.status == "ERROR_SOLVE_ACCURACY" and o.u is None and o.s == 1
    d2 = disc("fsdt", "CC", 16)
    d2.K = -d2.K
    o = ks.run(d2, ks.Settings(N=1))
    assert o.status == "ERROR_NOT_SPD" and o.u is None
    d3 = disc("fsdt", "CC", 16)
    calls = iter(range(100))
    monkeypatch.setattr(d3, "energy_terms", lambda u: (float(next(calls)), 1.0))
    o = ks.run(d3, ks.Settings(N=1))
    assert o.status == "ERROR_ENERGY_INCREASE" and o.s == 2 and o.u is None


def test_converged_only_with_user_tolerances():
    d = disc("fsdt", "SSH", 16)
    assert ks.run(d, ks.Settings(N=1, s_max=40)).status == "MAX_HALFSTEPS"
    o = ks.run(d, ks.Settings(N=1, s_max=40, eps_E=1e-10, eps_w=1e-8))
    assert o.status == "CONVERGED" and o.s < 40


# -------------------------------------------------------------------------------------------------------- run, input
def test_request_checks():
    base = dict(theory="fsdt", a=1.0, b=1.0, t=0.1, E=2e11, nu=0.3, q=1e4, bc="SSH", nx=16, ny=16)
    for bad in ({"nu": 0.5}, {"bc": "SSS"}, {"nx": 15}, {"nx": 4}, {"N": 2}, {"t": 1.0}, {"kappa2": 1.5}, {"q": 0.0},
                {"start": "incompatible"}, {"s_max": 0}):
        with pytest.raises(sr.InputError):
            sr.check(sr.Request(**{**base, **bad}))
    with pytest.raises(sr.InputError):
        sr.check(sr.Request(**{**base, "theory": "tsdt", "kappa2": 5 / 6}))
    with pytest.raises(sr.InputError):
        sr.check(sr.Request(**{**base, "theory": "tsdt", "bc": "CC", "nx": 256, "ny": 256}))
    with pytest.raises(sr.InputError):  # review R9 5.3: no R9 CC result without the two-grid estimate
        sr.check(sr.Request(**{**base, "theory": "tsdt", "bc": "CC", "second_grid": False}))
    r = sr.check(sr.Request(**{**base, "N": 3, "mode": "research"}))
    assert r.kappa2 == policy.KAPPA2_DEFAULT


def test_run_si_scaling_and_labels():
    req = sr.Request("fsdt", 2.0, 1.0, 0.2, 7.0e10, 0.25, 3.0e4, "SSH", 16, 8)
    res = sr.run(req)
    d = Discretization("fsdt", "SSH", 16, 8, 1.0, 0.5, 0.1, 1.0, 0.25, 5 / 6, 1.0)
    o = ks.run(d, ks.Settings(N=1, s_max=20))
    w = d.grid(o.u, "w")[8, 4] * 3.0e4 * 2.0 / 7.0e10
    assert res.doc["result"]["w_centre"] == pytest.approx(w, rel=1e-13)
    assert res.doc["status"] == "MAX_HALFSTEPS" and "NOT_SET" in res.doc["result"]["label"]
    D = 7.0e10 * 0.2 ** 3 / (12 * (1 - 0.25 ** 2))
    assert res.doc["result"]["w_bar_centre"] == pytest.approx(w * D / (3.0e4 * 2.0 ** 4), rel=1e-13)
    assert res.doc["numerical_policy"]["eps_E"]["status"] == "NOT_SET"
    assert res.doc["numerical_policy"]["s_max"]["status"] == "PROPOSED"
    assert res.doc["numerical_policy"]["kappa2"]["status"] == "REVIEWED_DEFAULT"
    assert res.doc["application_status"] == "RESEARCH_ONLY / NOT_QUALIFIED"


def test_tsdt_cc_always_two_grids():
    res = sr.run(sr.Request("tsdt", 1.0, 1.0, 0.1, 1.0, 0.3, 1.0, "CC", 16, 16))
    sg = res.doc["second_grid"]
    assert sg["nx"] == 32 and "DISCRETIZATION_ERROR_ESTIMATE" in res.doc["warnings"]
    assert sg["richardson_w_bar_centre"] == pytest.approx(sg["w_bar_centre"] + (sg["w_bar_centre"] - res.doc["result"]["w_bar_centre"]) / 3,
                                                          rel=1e-12)


def test_error_status_has_no_numbers():
    res = sr.run(sr.Request("fsdt", 1.0, 1.0, 0.1, 1.0, 0.3, 1.0, "CC", 16, 16, tau_solve=1e-30, user=frozenset({"tau_solve"})))
    assert res.doc["status"] == "ERROR_SOLVE_ACCURACY" and res.doc["result"] is None and res.arrays == {} and res.factors == {}
    assert res.doc["numerical_policy"]["tau_solve"]["status"] == "USER_SUPPLIED"


# -------------------------------------------------------------------------------------------------- stresses, fields
def test_tsdt_shear_stress_vanishes_on_faces_and_fsdt_parabola():
    for theory in ("fsdt", "tsdt"):
        d = disc(theory, "SSH", 16)
        f = post.fields(d, direct(d))
        if theory == "tsdt":
            assert np.abs(f["profile_tau_xz_kinematic"][..., [0, -1]]).max() <= 1e-12 * np.abs(f["profile_tau_xz_kinematic"]).max()
        assert np.abs(f["profile_tau_xz_equilibrium"][..., [0, -1]]).max() <= 1e-9 * np.abs(f["profile_tau_xz_equilibrium"]).max()
        if theory == "fsdt":
            z = f["z"]
            assert np.allclose(f["profile_tau_xz_kinematic"][3, 5], f["Qx"][3, 5] / (5 / 6 * d.t), rtol=1e-14)
            assert np.allclose(np.trapezoid(f["profile_tau_xz_equilibrium"][3, 5], z), f["Qx"][3, 5], rtol=3e-3)


@pytest.mark.parametrize("theory", ["fsdt", "tsdt"])
def test_centre_moment_converges_to_navier(theory):
    """M_x at the centre from the 2D discrete field vs Navier (independent series, recomputed here from the closed form of the
    energy per mode would duplicate the reference; the comparison with kkvim_reference is in tests/cross). Here: second-order
    behaviour of the post-processed moment under refinement (error ratio of n = 16/32 vs 32/64 in [3, 5])."""
    vals = []
    for n in (16, 32, 64, 128):
        d = disc(theory, "SSH", n)
        vals.append(post.fields(d, direct(d))["Mx"][n // 2, n // 2])
    e1, e2 = abs(vals[1] - vals[0]), abs(vals[2] - vals[1])
    e3 = abs(vals[3] - vals[2])
    assert 3.0 <= e1 / e2 <= 5.0 and 3.0 <= e2 / e3 <= 5.0
