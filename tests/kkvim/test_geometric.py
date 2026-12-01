"""R10 (D-073): operators, half-step restriction, statuses and the contract GN-1...GN-4, GN-6, GN-8, GN-9 of R10r 8.

Criteria are those of the contract (fixed before the comparison); no tolerance is set from an observed value.
"""

import json
import re

import numpy as np
import pytest
import scipy.sparse as sp

from kkvim.geometric import BOUNDARY
from kkvim.geometric import halfstep as hs
from kkvim.geometric import loading as ld
from kkvim.geometric import newton_kantorovich as nk
from kkvim.geometric.operators import Plate, default_shape
from kkvim.geometric.policy import Policy

U = np.finfo(float).eps
T, E = 0.01, 1.0          # q = q_bar * E t^4 / a^4 with a = 1
S = E * T**4


def plate(bc="SS-M1", nx=16, ny=16, lam=1.0, nu=0.3):
    b = BOUNDARY[bc]
    return Plate(nx, ny, lam, nu, b["w_ghost"], b["F_ghost"])


def run(bc, qbars, nx=32, ny=32, b=1.0, policy=None, start=None):
    return ld.run_r10(1.0, b, T, E, 0.3, bc, [q * S for q in qbars], nx, ny, policy, start=start)


@pytest.mark.parametrize("ghosts", [("odd", "odd"), ("even", "even"), ("odd", "even"), ("even", "odd")])
def test_derivatives_against_central_differences(ghosts):
    """Proposal 4.3 / R10r 4 (check A): gradient and Hessian of J_h, b/a = 1.5, 8 x 10, four pairs of ghost rules."""
    pl = Plate(8, 10, 1.5, 0.3, *ghosts)
    rng = np.random.default_rng(7)
    Zw, ZF, q = 0.3 * rng.standard_normal((7, 9)), 0.1 * rng.standard_normal((7, 9)), 7.0
    g = np.concatenate([v.ravel() for v in pl.gradient(Zw, ZF, q)])
    H = pl.hessian_sparse(Zw, ZF).toarray()
    z = np.concatenate([Zw.ravel(), ZF.ravel()])
    m = Zw.size
    e = 1e-5
    gn, Hn = np.zeros(2 * m), np.zeros((2 * m, 2 * m))
    for i in range(2 * m):
        d = np.zeros(2 * m)
        d[i] = e
        zp, zm = z + d, z - d
        gn[i] = (pl.energy(zp[:m].reshape(7, 9), zp[m:].reshape(7, 9), q) - pl.energy(zm[:m].reshape(7, 9), zm[m:].reshape(7, 9), q)) / (2 * e)
        gp = np.concatenate([v.ravel() for v in pl.gradient(zp[:m].reshape(7, 9), zp[m:].reshape(7, 9), q)])
        gm = np.concatenate([v.ravel() for v in pl.gradient(zm[:m].reshape(7, 9), zm[m:].reshape(7, 9), q)])
        Hn[:, i] = (gp - gm) / (2 * e)
    assert np.abs(gn - g).max() / np.abs(g).max() <= 1e-6
    assert np.abs(Hn - H).max() / np.abs(H).max() <= 1e-6
    assert np.abs(H - H.T).max() <= 1e-12 * np.abs(H).max()


@pytest.mark.parametrize("bc", ["SS-M1", "CC-M2"])
def test_kronecker_jacobian_equals_sparse_hessian(bc):
    pl = plate(bc, 10, 12, 1.3)
    rng = np.random.default_rng(3)
    X, Y, Phi, Psi = (rng.standard_normal(n) for n in (9, 11, 9, 11))
    H = pl.jacobian(X, Y, Phi, Psi)
    K = sp.bmat([[H["ww"].sparse(), H["wF"].sparse()], [H["Fw"].sparse(), H["FF"].sparse()]]).toarray()
    Hs = pl.hessian_sparse(np.outer(X, Y), np.outer(Phi, Psi)).toarray()
    assert np.abs(K - Hs).max() <= 100 * U * np.abs(Hs).max()


@pytest.mark.parametrize("bc", ["SS-M1", "CC-M2"])
@pytest.mark.parametrize("direction", ["Y", "X"])
def test_GN1_one_dimensional_assembly_is_the_exact_restriction(bc, direction):
    """GN-1: the 1D coefficients of the half-step = T^T H T and T^T r of the 2D operators to 100 u (N = 1)."""
    pl = plate(bc, 12, 14, 1.2)
    rng = np.random.default_rng(11)
    fac = hs.Factors(*(rng.standard_normal(n) for n in (11, 13, 11, 13)))
    H = pl.jacobian(fac.X, fac.Y, fac.Phi, fac.Psi)
    f = hs.reparametrise(pl, fac, direction)
    Hww, HwF, HFw, HFF = hs.restricted(H, f, direction)
    Hr = np.block([[Hww, HwF], [HFw, HFF]])
    I_x, I_y = sp.identity(11), sp.identity(13)
    if direction == "Y":
        Tw, TF = sp.kron(sp.csr_matrix(f.X[:, None]), I_y), sp.kron(sp.csr_matrix(f.Phi[:, None]), I_y)
    else:
        Tw, TF = sp.kron(I_x, sp.csr_matrix(f.Y[:, None])), sp.kron(I_x, sp.csr_matrix(f.Psi[:, None]))
    T = sp.block_diag([Tw, TF]).tocsr()
    Hs = pl.hessian_sparse(np.outer(fac.X, fac.Y), np.outer(fac.Phi, fac.Psi))
    ref = (T.T @ Hs @ T).toarray()
    assert np.abs(Hr - ref).max() <= 100 * U * np.abs(ref).max()
    rw, rF = rng.standard_normal((11, 13)), rng.standard_normal((11, 13))
    bw, bF = hs.project(f, direction, rw, rF)
    rref = T.T @ np.concatenate([rw.ravel(), rF.ravel()])
    assert np.abs(np.concatenate([bw, bF]) - rref).max() <= 100 * U * np.abs(rref).max()


def test_GN2_bending_part_of_CC_equals_D1_of_main():
    """GN-2: the bending form of CC-M2 is identical to the control assembly D1 (r5_cccc_d2.energy_hessian): difference 0."""
    from kkvim_reference.r5_cccc_d2 import D2Problem, energy_hessian
    for nx, ny, lam in ((16, 16, 1.0), (16, 24, 1.5)):
        pl = Plate(nx, ny, lam, 0.3, "even", "even")
        diff = abs(pl.B.sparse() / ((1.0 / nx) * (lam / ny)) - energy_hessian(D2Problem(1.0, lam, nx, ny))).max()
        assert diff == 0.0


def _first_linearised_halfsteps(bc, nx, ny, lam, qbar, count):
    """Inner half-steps s = 1..count of the first NK step from z = 0 (the production half-step code)."""
    pl = plate(bc, nx, ny, lam)
    fac = ld.default_start(pl)
    H = pl.jacobian(fac.X, fac.Y, fac.Phi, fac.Psi)
    Zw, ZF = fac.fields()
    g = pl.gradient(Zw, ZF, qbar)
    Jw, JF = pl.jacobian_matvec(H, Zw, ZF)
    rw, rF = Jw - g[0], JF - g[1]
    out, d = [], "Y"
    for _ in range(count):
        fac = hs.solve(pl, H, rw, rF, fac, d).factors
        out.append(fac.fields())
        d = "X" if d == "Y" else "Y"
    return out


@pytest.mark.parametrize("b", [1.0, 1.5])
def test_GN3_small_load_half_steps_equal_linear_R3_SS(b):
    """GN-3 (SS): q_bar = 1e-4, half-steps s = 1..4 = run_r3_halfsteps; <= 1e-8 relative; F stays 0 in the first NK step."""
    from kkvim.rectangle import run_r3_halfsteps
    nx, ny, qbar = 16, int(16 * b), 1e-4
    steps = _first_linearised_halfsteps("SS-M1", nx, ny, b, qbar, 4)
    lin = run_r3_halfsteps(1.0, b, T, E, 0.3, qbar * S, nx, ny, 4)
    for s, (Zw, ZF) in enumerate(steps, start=1):
        w_lin = lin.history.field(s)[1:-1, 1:-1] / T
        assert np.abs(Zw - w_lin).max() <= 1e-8 * np.abs(w_lin).max()
        assert not np.any(ZF)


@pytest.mark.parametrize("b", [1.0, 1.5])
def test_GN3_small_load_half_steps_equal_linear_CCCC_n1(b):
    """GN-3 (CC): q_bar = 1e-4, half-steps s = 1..4 = run_cccc_n1; <= 1e-8 relative."""
    from kkvim.cccc_n1 import run_cccc_n1
    nx, ny, qbar = 16, int(16 * b), 1e-4
    D = E * T**3 / (12 * (1 - 0.09))
    steps = _first_linearised_halfsteps("CC-M2", nx, ny, b, qbar, 4)
    for s, (Zw, ZF) in enumerate(steps, start=1):
        w_lin = run_cccc_n1(1.0, b, D, qbar * S, nx, ny, s).field()[1:-1, 1:-1] / T
        assert np.abs(Zw - w_lin).max() <= 1e-8 * np.abs(w_lin).max()
        assert not np.any(ZF)


@pytest.mark.parametrize("bc", ["SS-M1", "CC-M2"])
def test_GN4_relative_deviation_from_linear_scales_as_q_squared(bc):
    """GN-4 (R10r 6.1): (w_lin - w)/w_lin ~ q^2 with log-slope 2 +- 0.01; w_lin is the N = 1 fixed point at q_bar = 1e-6 (the same
    method; w(q) is odd in q, so the linear limit is reached with an O(q^2) relative error)."""
    qs = [1e-6, 1e-2, 1e-1, 1.0]
    r = run(bc, qs)
    assert r.status == ld.COMPLETED_ALL_LEVELS
    vals = [lv.diagnostics["w_bar_centre"] / lv.q_bar for lv in r.levels]
    rel = [1.0 - v / vals[0] for v in vals[1:]]
    slopes = np.diff(np.log(rel)) / np.diff(np.log(qs[1:]))
    assert all(abs(s - 2.0) <= 0.01 for s in slopes), (rel, slopes)


@pytest.mark.parametrize("bc,expected,nk_steps", [
    ("SS-M1", (-1.03e-03, -3.21e-03, -1.63e-02, -3.60e-02), [4, 6, 6, 6]),
    ("CC-M2", (-1.45e-03, -1.33e-03, -1.14e-03, -4.74e-03), [4, 5, 6, 6])])
def test_method_characteristic_N1_matches_review_table(bc, expected, nk_steps):
    """R10r 6.3 (Reviewer's independent algorithm II, 32 x 32, q = 1/25/100/250): the difference of N = 1 from the 2D solution of the
    same grid is reproduced to the 3 printed digits; the NK step counts are the same. Characteristic of the method (D-025), not a
    criterion. The 2D values come from the independent assembly kkvim_reference.vk_full2d."""
    from kkvim_reference.vk_full2d import Plate2D, newton
    qs = [1.0, 25.0, 100.0, 250.0]
    r = run(bc, qs)
    assert r.status == ld.COMPLETED_ALL_LEVELS
    ref = newton(Plate2D(32, 32, 1.0, 0.3, bc), qs)
    rel = [lv.diagnostics["w_bar_centre"] / x["w_bar_centre"] - 1 for lv, x in zip(r.levels, ref)]
    assert [float(f"{v:.2e}") for v in rel] == list(expected)
    assert [len(lv.outcome.outer) for lv in r.levels] == nk_steps
    for lv in r.levels:
        assert lv.outcome.outer[-1].inner_ok and lv.outcome.outer[-1].criteria_met


def test_GN8_restricted_inertia_at_converged_state():
    """GN-8: inertia of T^T H T at the converged state (eigenvalues) = (n_w, n_F), S > 0 at every half-step."""
    r = run("SS-M1", [250.0])
    lv = r.levels[0]
    assert lv.status == nk.CONVERGED
    assert lv.diagnostics["inertia_Y"] == (31, 31) and lv.diagnostics["inertia_X"] == (31, 31)
    assert all(row.schur_min > 0 and (row.n_pos, row.n_neg) == (31, 31) for row in lv.outcome.inner)


def test_zero_factor_is_replaced_by_the_form_of_its_own_condition():
    """R10r 5.2 (prototype defect corrected): Psi = 0 after the first NK step; for CC-M2 the replacement is sin^2, not sin."""
    pl = plate("CC-M2", 16, 16)
    fac = hs.Factors(default_shape(pl.sx, "even"), np.ones(15), default_shape(pl.sx, "even"), np.zeros(15))
    f = hs.reparametrise(pl, fac, "X")
    d = default_shape(pl.sy, "even")
    assert np.allclose(f.Psi, d / np.linalg.norm(d)) and not np.any(f.Phi)
    assert not np.allclose(f.Psi, np.sin(np.pi * pl.sy) / np.linalg.norm(np.sin(np.pi * pl.sy)))


def test_GN6_restricted_not_spd_on_a_compressive_start():
    """GN-6: a start with a large compressive membrane state (F = +100 sin sin): S <= 0 at the first half-step -> RESTRICTED_NOT_SPD,
    no numerical result."""
    pl = plate("SS-M1", 32, 32)
    start = hs.Factors(default_shape(pl.sx, "odd"), np.zeros(31), default_shape(pl.sx, "odd"), 100.0 * default_shape(pl.sy, "odd"))
    r = run("SS-M1", [10.0], start=start)
    assert r.status == ld.STOPPED and r.levels[0].status == nk.RESTRICTED_NOT_SPD and not r.levels[0].accepted
    assert "min eig S" in r.levels[0].detail


def test_GN6_inadmissible_start():
    pl = plate("SS-M1", 32, 32)
    r = run("SS-M1", [10.0], start=hs.Factors(np.zeros(31), np.zeros(31), default_shape(pl.sx, "odd"), np.zeros(31)))
    assert r.levels[0].status == nk.ERROR_INADMISSIBLE_START and r.status == ld.STOPPED


def test_GN6_inner_not_converged_and_max_outer():
    r = run("SS-M1", [25.0], policy=Policy(s_max=3, user_set=("s_max",)))
    assert r.levels[0].status == nk.INNER_NOT_CONVERGED
    r = run("SS-M1", [25.0], policy=Policy(n_max=2, user_set=("n_max",)))
    assert r.levels[0].status == nk.MAX_OUTER


def test_GN6_mmnk_zero_to_100_actual_status():
    """R10r 5.8 / GN-6: MMNK_LEVEL_START with the single step 0 -> 100 (SS-M1, 32 x 32). The actual protective status of the
    contract implementation is INNER_NOT_CONVERGED at n = 2 (rho_in at its rounding floor above tau_in = 1e-11); the Reviewer's
    ERROR_NONFINITE came from a prototype that ignores the inner status (R10r 5.4). Not forced to DIVERGING."""
    r = run("SS-M1", [100.0], policy=Policy(linearisation="MMNK_LEVEL_START", n_max=300))
    lv = r.levels[0]
    assert lv.status == nk.INNER_NOT_CONVERGED and len(lv.outcome.outer) == 2 and not lv.accepted


def test_GN6_diverging_artificial():
    """Artificial DIVERGING: MMNK 0 -> 100 with a loose user tau_in and m_diverging = 1 (the first growth of delta above tau_out)."""
    r = run("SS-M1", [100.0], policy=Policy(linearisation="MMNK_LEVEL_START", tau_in=1e-7, m_diverging=1, user_set=("tau_in", "m_diverging")))
    assert r.levels[0].status == nk.DIVERGING


def test_GN6_nonfinite():
    r = ld.run_r10(1.0, 1.0, T, E, 0.3, "SS-M1", [1e200], 16, 16)
    assert r.levels[0].status == nk.ERROR_NONFINITE


def test_subdivision_from_warm_start_and_load_step_too_large():
    """Step subdivision only from a warm start (R10r 5.4): MMNK 10 -> 100 inserts 55 (substep); with no halving allowed the level
    ends LOAD_STEP_TOO_LARGE. Every attempt is recorded."""
    r = run("SS-M1", [10.0, 100.0], policy=Policy(linearisation="MMNK_LEVEL_START", n_max=300))
    assert r.status == ld.COMPLETED_ALL_LEVELS
    assert [(round(lv.q_bar, 6), lv.role) for lv in r.levels] == [(10.0, "requested"), (55.0, "substep"), (100.0, "requested")]
    assert [a.status for a in r.attempts] == ["CONVERGED", "INNER_NOT_CONVERGED", "CONVERGED", "CONVERGED"]
    r = run("SS-M1", [10.0, 100.0], policy=Policy(linearisation="MMNK_LEVEL_START", n_max=300, max_halvings=0, user_set=("max_halvings",)))
    assert r.levels[-1].status == ld.LOAD_STEP_TOO_LARGE and r.status == ld.STOPPED


def test_first_level_is_not_subdivided():
    r = run("SS-M1", [100.0], policy=Policy(linearisation="MMNK_LEVEL_START", n_max=300))
    assert len(r.attempts) == 1


def test_mmnk_reaches_the_same_fixed_point_as_full_nk():
    """R10r 5.8 (G): where MMNK converges it reaches the full-NK fixed point (rel <= 1e-9); the iterations differ."""
    a = run("SS-M1", [10.0, 55.0, 100.0])
    b = run("SS-M1", [10.0, 55.0, 100.0], policy=Policy(linearisation="MMNK_LEVEL_START", n_max=300))
    assert a.status == b.status == ld.COMPLETED_ALL_LEVELS
    wa, wb = a.levels[-1].diagnostics["w_bar_centre"], b.levels[-1].diagnostics["w_bar_centre"]
    assert abs(wb / wa - 1) <= 1e-9
    assert len(b.levels[-1].outcome.outer) > len(a.levels[-1].outcome.outer)


def test_rectangle_and_inputs():
    r = run("CC-M2", [25.0], nx=32, ny=64, b=2.0)
    assert r.status == ld.COMPLETED_ALL_LEVELS
    assert ld.run_r10(1.0, 1.0, T, E, 0.3, "SSSS", [1e-8], 16, 16).status == ld.ERROR_INPUT
    assert ld.run_r10(1.0, 1.0, T, E, 0.6, "SS-M1", [1e-8], 16, 16).status == ld.ERROR_INPUT
    assert ld.run_r10(1.0, 1.0, T, E, 0.3, "SS-M1", [2e-8, 1e-8], 16, 16).status == ld.ERROR_INPUT
    assert ld.run_r10(1.0, 1.0, T, E, 0.3, "SS-M1", [1e-8], 15, 16).status == ld.NOT_EXECUTED_OUTSIDE_DOMAIN


def test_GN9_boundary_records_have_the_membrane_part():
    """GN-9: every boundary label carries its membrane part; SS-M1 is u_t = const, not u_t = 0."""
    for key, b in BOUNDARY.items():
        assert key in ("SS-M1", "CC-M2") and b["membrane"] and b["bending"]
    assert "u_t = c_e = const" in BOUNDARY["SS-M1"]["membrane"] and "NOT u_t = 0" in BOUNDARY["SS-M1"]["membrane"]
    text = json.dumps(BOUNDARY, ensure_ascii=False)
    assert not re.search(r"\b(SSSS|CCCC)\b(?!-)", text)
