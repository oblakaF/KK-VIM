"""R12 (D-074): the contract CN-1...CN-7 of R12r 9, the statuses of R12r 8 and the conditions C1-C7. Criteria are those of the contract
(fixed before the comparison). Artificial violations use the verification hooks of the policy (not offered by the CLI / GUI)."""

import numpy as np
import pytest

from kkvim.combined import loading as ld
from kkvim.combined import solver as sv
from kkvim.combined.discrete import C, Discrete, law_sigma, law_W
from kkvim.combined.policy import Policy
from kkvim.nonlinear import thickness as th
from kkvim.nonlinear.material import ExpLaw, secant_ratio

U = np.finfo(float).eps
T, ES = 0.02, 8e-4          # beta = e_s a^2 / t^2 = 2 (R12r 5.4); E_0 = sigma_s / e_s = 1 below (sigma_s = e_s)


def run(bc, qbars, n=10, policy=None):
    return ld.run_r12(1.0, 1.0, T, ES, ES, bc, [q * T**4 for q in qbars], n, n, policy)


def rand_fac(d, rng, scale=1e-2):
    return {f: (rng.standard_normal(d.sizes[f][0]) * scale, rng.standard_normal(d.sizes[f][1]) * scale) for f in ("u", "v", "w")}


# ----------------------------------------------------------------------------------------------------------------- CN-1
def test_CN1_law_tangent_and_majorisation():
    es = 1e-3
    e = np.concatenate([[0.0], np.logspace(-8, 0, 300)])
    Es = secant_ratio(e / es)
    Et = np.exp(-e / es)
    assert np.all(Et <= Es * (1 + 1e-15)) and np.all(Es <= 1.0) and np.all(Es > 0)        # A1 (E_0 = 1)
    h = 1e-7 * np.maximum(e, 1e-6)
    dW = (law_W(e + h, es) - law_W(np.maximum(e - h, 0.0), es)) / (e + h - np.maximum(e - h, 0.0))
    assert np.abs(dW - law_sigma(e, es)).max() <= 1e-6 * es                                  # A2: dW/de = sigma_i
    rng = np.random.default_rng(2)
    a, b = rng.random(20000) * 30 * es, rng.random(20000) * 30 * es
    gap = law_W(a, es) - (law_W(b, es) + 0.5 * secant_ratio(b / es) * (a * a - b * b))
    assert gap.max() <= 8 * U * law_W(a, es).max()                                           # A5: majorisation (C1)
    eps = rng.standard_normal((50, 3)) * es
    Ce = eps @ C.T
    e_i = np.sqrt(np.einsum("ij,ij->i", eps, Ce))
    il = (2 / np.sqrt(3)) * np.sqrt(eps[:, 0] ** 2 + eps[:, 0] * eps[:, 1] + eps[:, 1] ** 2 + eps[:, 2] ** 2 / 4)
    assert np.abs(e_i - il).max() <= 1e-14 * il.max()                                        # A4: Ilyushin (4.125)
    assert np.linalg.eigvalsh(C).min() >= 0                                                   # C4


# ----------------------------------------------------------------------------------------------------------------- CN-2
@pytest.mark.parametrize("ghost,membrane", [("even", "IMM"), ("odd", "M1")])
@pytest.mark.parametrize("direction", ["Y", "X"])
def test_CN2_restricted_derivatives_and_frozen_consistency(ghost, membrane, direction):
    d = Discrete(6, 8, 1.3, 0.05, 1e-3, ghost, membrane, n_z=3)
    rng = np.random.default_rng(1)
    fac = rand_fac(d, rng)
    q = 1e-3
    Ebar = d.secant(fac)          # the frozen modulus of the state itself: grad Pi_s = grad Pi_h (consistency)
    ABD = d.through(Ebar)
    g, H = d.restricted(fac, direction, q, ABD)
    gv, Hm = sv._assemble(g, H)
    c = sv._free(fac, direction)
    e = 1e-7
    gn, gh, Hn = np.zeros(len(c)), np.zeros(len(c)), np.zeros((len(c), len(c)))
    for i in range(len(c)):
        dc = np.zeros(len(c))
        dc[i] = e
        fp, fm = sv._set_free(d, fac, direction, c + dc), sv._set_free(d, fac, direction, c - dc)
        gn[i] = (d.frozen_energy(fp, q, ABD) - d.frozen_energy(fm, q, ABD)) / (2 * e)
        gh[i] = (d.true_energy(fp, q) - d.true_energy(fm, q)) / (2 * e)
        Hn[:, i] = (sv._assemble(*d.restricted(fp, direction, q, ABD))[0] - sv._assemble(*d.restricted(fm, direction, q, ABD))[0]) / (2 * e)
    assert np.abs(gn - gv).max() <= 1e-6 * np.abs(gv).max()
    assert np.abs(gh - gv).max() <= 1e-6 * np.abs(gv).max()       # B1: frozen problem consistent with Pi_h
    assert np.abs(Hn - Hm).max() <= 1e-6 * np.abs(Hm).max()
    assert np.abs(Hm - Hm.T).max() == 0.0


# ----------------------------------------------------------------------------------------------------------------- CN-3
def test_CN3_elastic_limit_is_the_elastic_nu_half_problem_of_the_same_code():
    """e_s -> infinity with sigma_s / e_s = E_0 fixed: the same code with the elastic material (E_s = E_0, nu = 1/2): <= 1e-8."""
    qh = 2.0 * T**4
    out = []
    for elastic, es in ((True, 1e-3), (False, 1e6)):
        d = Discrete(10, 10, 1.0, T, es, "even", "IMM", n_z=6, elastic=elastic)
        lev = sv.solve_level(d, ld.default_start(d), np.ones((20, 20, 12)), qh, Policy())
        assert lev.status == sv.CONVERGED
        X, Y = lev.fac["w"]
        out.append(float(X[4] * Y[4]))
    assert abs(out[1] / out[0] - 1.0) <= 1e-8


# ----------------------------------------------------------------------------------------------------------------- CN-4
@pytest.mark.parametrize("n_z", [4, 6, 8])
def test_CN4_bending_limit_Bs_zero_and_Ds_equals_R11_J_in_the_elastic_range(n_z):
    """eps0 = 0: B_s = 0 (symmetric rule, E_s even in z); D_s c_J = J of R11 (closed form) to 100 u at small curvature. In the plastic
    range the composite Gauss rule converges with n_z (recorded by the campaign, Q-R12-2) — no threshold is set here."""
    es, t = 1e-3, 0.03
    law = ExpLaw(es, es)
    d = Discrete(4, 4, 1.0, t, es, "even", "IMM", n_z=n_z)
    for P in (1e-6, 1e-4, 1.0, 300.0):
        e = (2 * np.abs(d.z) / np.sqrt(3)) * np.sqrt(P)
        Eb = secant_ratio(e / es)
        Ds, Bs = Eb @ (d.wz * d.z * d.z), Eb @ (d.wz * d.z)
        assert abs(Bs) <= 100 * U * Ds / t
        if P <= 1e-6:   # the composite rule is exact to rounding here (E_s varies by < 1e-2 over the thickness)
            J = th.stiffness(np.array([P]), t, law)[0]
            assert abs(4.0 / 3.0 * Ds / J - 1.0) <= 100 * U


def test_CN4_thickness_rule_converges_with_n_z_at_moderate_curvature():
    """The quadrature correction of CN-4 (recorded, Q-R12-2): at P = 1e-4 the error of D_s c_J against J decreases with n_z = 4, 6, 8."""
    es, t = 1e-3, 0.03
    J = th.stiffness(np.array([1e-4]), t, ExpLaw(es, es))[0]
    errs = []
    for n_z in (4, 6, 8):
        d = Discrete(4, 4, 1.0, t, es, "even", "IMM", n_z=n_z)
        Eb = secant_ratio((2 * np.abs(d.z) / np.sqrt(3)) * 1e-2 / es)
        errs.append(abs(4.0 / 3.0 * (Eb @ (d.wz * d.z * d.z)) / J - 1.0))
    assert errs[1] < errs[0] and errs[2] <= max(errs[1], 100 * U)


# ----------------------------------------------------------------------------------------------------------------- CN-5 (own part)
def test_CN5_energy_descent_and_C5_on_every_step():
    r = run("CC-IMM", [5.0, 20.0])
    assert r.status == ld.COMPLETED_ALL_LEVELS
    for lv in r.levels:
        for row in lv.outcome.outer:
            assert row["dPi_s_frozen"] <= row["Pi_s_rounding"]          # C5 (whole inner solve)
            assert row["dPi_h"] <= row["Pi_h_rounding"]                 # Pi_h does not increase (C1-C7)
        for row in lv.outcome.inner:
            assert row["dPi_s"] <= row["rounding"]                       # C5 (every half-step)
    conds = r.conditions
    assert all(conds[c]["holds"] for c in ("C1", "C2", "C3", "C4", "C6")) and conds["C5"]["kind"] == conds["C7"]["kind"] == "runtime"


def test_monotonic_loading_warm_start_and_start_factors():
    r = run("CC-IMM", [1.0, 2.0, 5.0])
    w = [lv.diagnostics["w_bar_centre"] for lv in r.levels]
    assert r.status == ld.COMPLETED_ALL_LEVELS and w == sorted(w) and w[0] > 0
    for f, rec in r.start.items():
        if f in ("u", "v", "w"):
            assert rec["nonzero"] and rec["symmetry_defect"] <= 1e-12
    d = r.disc
    assert np.allclose(d.default_factor("w", "y"), np.sin(np.pi * np.arange(1, 10) / 10) ** 2)   # CC: sin^2 of its own condition


# ----------------------------------------------------------------------------------------------------------------- CN-6, statuses
def test_CN6_inner_descent_fail_artificial(monkeypatch):
    """Artificial C5 violation: an uphill undamped step (gradient sign flipped, line search off) -> INNER_DESCENT_FAIL."""
    orig = Discrete.restricted

    def flipped(self, fac, direction, q, ABD, hessian=True):
        g, H = orig(self, fac, direction, q, ABD, hessian)
        return {k: -v for k, v in g.items()}, H
    monkeypatch.setattr(Discrete, "restricted", flipped)
    r = run("CC-IMM", [5.0], n=8, policy=Policy(line_search=False, newton_max=2, user_set=("newton_max",)))
    assert r.levels[0].status == sv.INNER_DESCENT_FAIL and "C5" in r.levels[0].detail


def test_CN6_error_energy_increase_artificial(monkeypatch):
    """Artificial growth of Pi_h with C1-C7 holding (C5 verified) -> ERROR_ENERGY_INCREASE (an implementation error by R12r 5.2)."""
    orig = Discrete.true_energy
    calls = {"n": 0}

    def growing(self, fac, q, with_bound=False):
        calls["n"] += 1
        out = orig(self, fac, q, with_bound)
        bump = 1e-3 * calls["n"] * abs(out[0] if with_bound else out)
        return (out[0] + bump, out[1]) if with_bound else out + bump
    monkeypatch.setattr(Discrete, "true_energy", growing)
    r = run("CC-IMM", [5.0], n=8)
    assert r.levels[0].status == sv.ERROR_ENERGY_INCREASE
    detail = r.levels[0].detail  # the engineering allowance is not presented as an approved bound or as a proof
    assert "c_round = 16" in detail and "ENGINEERING_DEFAULT / NOT_APPROVED" in detail and "not a definitive proof" in detail


def test_CN7_relaxation_gives_descent_not_guaranteed_and_no_energy_error(monkeypatch):
    orig = Discrete.true_energy
    calls = {"n": 0}

    def growing(self, fac, q, with_bound=False):
        calls["n"] += 1
        out = orig(self, fac, q, with_bound)
        bump = 1e-3 * calls["n"] * abs(out[0] if with_bound else out)
        return (out[0] + bump, out[1]) if with_bound else out + bump
    monkeypatch.setattr(Discrete, "true_energy", growing)
    r = run("CC-IMM", [5.0], n=8, policy=Policy(relaxation_omega=0.5, n_max=6))
    lv = r.levels[0]
    assert sv.DESCENT_NOT_GUARANTEED_C3 in lv.warnings and lv.status != sv.ERROR_ENERGY_INCREASE


def test_unloading_detected_on_SS_M1():
    """SS-M1, beta = 2: from q_bar = 10 to 20 e_i decreases at points of the nonlinear range -> UNLOADING_DETECTED, not accepted, the
    loading stops (deformation theory requires simple loading).

    Fixture: the reviewed monotonic loading q_bar = 1, 2, 5, 10, 20 with warm starts on 12 x 12 (Builder calculation SS-M1_beta2_12,
    R10_R12_IMPLEMENTATION.md 2.3). The former fixture, a cold start 0 -> 10 on 10 x 10, ended its first level with
    INNER_NOT_CONVERGED on GitHub runners (CI 46642005245, 46644456216) and CONVERGED locally: kept as an unresolved observation
    (R10_R12_IMPLEMENTATION.md 2.4); that start is not part of the reviewed contract."""
    r = run("SS-M1", [1.0, 2.0, 5.0, 10.0, 20.0], n=12)
    record = ([(lv.q_bar, lv.status, lv.role, lv.accepted, lv.detail) for lv in r.levels]
              + [(a.from_q, a.target_q, a.warm, a.status, a.n, a.s, a.detail) for a in r.attempts])
    assert [lv.status for lv in r.levels] == [sv.CONVERGED] * 4 + [sv.UNLOADING_DETECTED], record
    assert all(lv.accepted for lv in r.levels[:4]) and not r.levels[4].accepted and r.status == ld.STOPPED, record
    assert "e_i decreased" in r.levels[4].detail, record
    # the detector itself on the accepted q_bar = 10 state: no decrease against itself; a halved w is a decrease above tau_unl
    disc, fac, policy = r.disc, r.levels[3].fac, Policy()
    assert ld.unloading(disc, fac, fac, policy) == (0.0, 0)
    X, Y = fac["w"]
    rel, count = ld.unloading(disc, fac, dict(fac, w=(0.5 * X, Y)), policy)
    assert count > 0 and rel > policy.tau_unl


def test_near_limit_warning_and_strain_limit():
    r = run("CC-IMM", [5.0], n=8, policy=Policy(j_floor=0.9, user_set=("j_floor",)))
    assert r.levels[0].accepted and sv.NEAR_LIMIT_LOAD in r.levels[0].warnings     # a warning, the level stays accepted
    r = run("CC-IMM", [10.0], n=8, policy=Policy(eps_lim=1.0, user_set=("eps_lim",)))
    assert r.levels[0].status == sv.STRAIN_LIMIT and not r.levels[0].accepted


def test_restricted_not_spd_on_a_compressive_state():
    d = Discrete(8, 8, 1.0, T, ES, "odd", "M1", n_z=4)
    s_ux = np.arange(0, 9) / 8
    fac = {"u": (-(s_ux - 0.5), np.sin(np.pi * np.arange(1, 8) / 8)), "v": (d.default_factor("v", "x"), np.zeros(9)),
           "w": (d.default_factor("w", "x"), np.zeros(7))}
    Ebar = d.secant(fac)
    with pytest.raises(sv.Stop) as exc:
        sv.halfstep(d, fac, "Y", 1e-9, d.through(Ebar), Policy())
    assert exc.value.status == sv.RESTRICTED_NOT_SPD


def test_max_outer_and_subdivision_from_warm_start():
    r = run("CC-IMM", [5.0], n=8, policy=Policy(n_max=2, user_set=("n_max",)))
    assert r.levels[0].status == sv.MAX_OUTER and len(r.attempts) == 1          # the first level is not subdivided
    r = run("CC-IMM", [1.0, 20.0], n=8, policy=Policy(n_max=25, max_halvings=2, user_set=("n_max", "max_halvings")))
    assert [a.status for a in r.attempts][:2] == ["CONVERGED", "MAX_OUTER"]
    assert any(lv.role == "substep" for lv in r.levels) or r.levels[-1].status == ld.LOAD_STEP_TOO_LARGE


def test_inputs_refused():
    assert ld.run_r12(1.0, 1.0, T, ES, ES, "CC-M2", [1e-3], 8, 8).status == ld.ERROR_INPUT     # R10's condition is not R12's
    assert ld.run_r12(1.0, 1.0, T, ES, ES, "CC-IMM", [2e-3, 1e-3], 8, 8).status == ld.ERROR_INPUT
    assert ld.run_r12(1.0, 1.0, T, ES, ES, "CC-IMM", [1e-3], 9, 8).status == ld.NOT_EXECUTED_OUTSIDE_DOMAIN
