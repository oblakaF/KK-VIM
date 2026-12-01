"""R12 cross checks (D-074): production kkvim.combined against kkvim_reference.r12_full2d (the same discrete potential, an independent
2D assembly); CN-5: the 2D MPPU fixed point = the tangent Newton point, Pi_h non-increasing; the linear limit against Navier."""

import numpy as np
import pytest

from kkvim.combined import loading as ld
from kkvim.combined.discrete import Discrete
from kkvim_reference import r12_full2d as ref

T, ES = 0.02, 8e-4


@pytest.mark.parametrize("bc,ghost,membrane", [("CC-IMM", "even", "IMM"), ("SS-M1", "odd", "M1")])
def test_production_scheme_is_the_reference_discrete_potential(bc, ghost, membrane):
    d = Discrete(8, 10, 1.2, 0.04, 1e-3, ghost, membrane, n_z=4)
    pl = ref.Plate(8, 10, 1.2, 0.04, 1e-3, bc, n_z=4)
    rng = np.random.default_rng(4)
    fac = {f: (rng.standard_normal(d.sizes[f][0]) * 3e-3, rng.standard_normal(d.sizes[f][1]) * 3e-3) for f in ("u", "v", "w")}
    z = np.concatenate([np.outer(*fac[f]).ravel() for f in ("u", "v", "w")])
    g = d.full_gradient(fac, 1e-4, d.through(d.secant(fac)))
    gr, _ = pl.gradient_hessian(z, 1e-4, want_H=False)
    gp = np.concatenate([g[f].ravel() for f in ("u", "v", "w")])
    assert np.abs(gp - gr).max() <= 1e-12 * np.abs(gr).max()
    assert abs(d.true_energy(fac, 1e-4) / pl.energy(z, 1e-4) - 1) <= 1e-12


def test_method_error_of_N1_against_the_full_2d_problem():
    """N = 1 vs the 2D tangent Newton of the same discrete problem (method characteristic, D-025): recorded, small and negative at
    this grid (Literature 8.3: CC-IMM q = 5, 16 x 16: -2.5e-3). No threshold — the values are asserted only to be finite and < 1."""
    r = ld.run_r12(1.0, 1.0, T, ES, ES, "CC-IMM", [q * T**4 for q in (1.0, 5.0)], 12, 12)
    assert r.status == ld.COMPLETED_ALL_LEVELS
    pl = ref.Plate(12, 12, 1.0, T, ES, "CC-IMM", n_z=6)
    out = ref.tangent_newton(pl, [1.0 * T**4, 5.0 * T**4])
    rel = [lv.diagnostics["w_bar_centre"] / (o["w_hat_centre"] / T) - 1 for lv, o in zip(r.levels, out)]
    assert all(o["status"] == "CONVERGED" for o in out) and all(abs(x) < 1 for x in rel)
    assert [round(x, 4) for x in rel] == [-0.0016, -0.0023]


def test_CN5_2d_mppu_fixed_point_is_the_tangent_newton_point_and_energy_does_not_increase():
    pl = ref.Plate(8, 8, 1.0, T, ES, "CC-IMM", n_z=6)
    q = 10.0 * T**4
    zt = ref.tangent_newton(pl, [q])[0]
    zm, info = ref.mppu_2d(pl, q, np.zeros(pl.ndof))
    assert zt["status"] == "CONVERGED" and info["status"] == "CONVERGED"
    assert abs(zm[pl.centre] / zt["z"][pl.centre] - 1) <= 1e-9
    E = np.array(info["energies"])
    assert np.all(np.diff(E) <= 16 * np.finfo(float).eps * np.abs(E[:-1]).max())


def test_linear_limit_of_the_reference_against_navier():
    """e_s -> infinity (elastic E_0, nu = 1/2), tiny load, SS-M1: the 2D discrete problem of R12 converges to Navier with
    D = E_0 t^3 / 9. Criterion fixed before the run (a first version of this test used an unfounded bound 1e-3 at 24 x 24 and was
    replaced): observed order on 12 / 24 / 48 in [1.8, 2.2] (the PROPOSED grid-order range of R10r 7)."""
    q = 1e-6 * T**4
    D = T**3 / 9.0
    m = np.arange(1, 400, 2, dtype=float)
    M, N = np.meshgrid(m, m, indexing="ij")
    wn = 16 * q / (np.pi**6 * D) * np.sum((-1.0) ** ((M + N) / 2 - 1) / (M * N * (M * M + N * N) ** 2))   # Navier, centre
    errs = []
    for n in (12, 24, 48):
        out = ref.tangent_newton(ref.Plate(n, n, 1.0, T, 1e-3, "SS-M1", n_z=6, elastic=True), [q])[0]
        assert out["status"] == "CONVERGED"
        errs.append(abs(out["w_hat_centre"] / wn - 1))
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all((orders >= 1.8) & (orders <= 2.2)), (errs, orders)
