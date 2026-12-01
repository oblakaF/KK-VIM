"""Coupled half-step of KK-VIM on the linearised system (R10r 5.2-5.3; level B, solver level V).

Y half-step (X, Phi fixed; Y, Psi unknown): T_Y = blockdiag(X (x) I_y, Phi (x) I_y); (T_Y^T J_n T_Y) c = T_Y^T r^n — the Galerkin
condition of the linear saddle problem on the subspace, not a minimisation. The X half-step is the same with x <-> y. N_w = N_F = 1.

- The 1D coefficients are assembled from the Kronecker factors of J_n (``operators.KronSum.project_*``): it is the exact
  restriction T^T J_n T (GN-1 checks it against the 2D matrices to 100 u).
- Before a half-step the fixed factors are re-parametrised (R10r 5.2): a fixed factor is scaled to unit 2-norm with a positive
  largest entry (the paired free factor carries the scale: the field is unchanged); a zero fixed factor (for example Psi = 0 after
  the first linearised step) is replaced by the default form of ITS OWN boundary condition with zero amplitude of the pair (the
  field is unchanged; the Literature prototype used sin for every condition — corrected, R10r 5.2).
- The restricted Jacobian is indefinite (R10r 5.3). Solvability: A_r = T_F^T A T_F > 0 (Cholesky of A_r: the F factor is not
  degenerate) and the Schur complement S = H_ww + H_wF A_r^{-1} H_Fw > 0; then the inertia is (n_w, n_F) (Sylvester). S <= 0 with
  A_r > 0 changes the inertia: RESTRICTED_NOT_SPD, the level stops without a numerical result. The system is solved by the
  symmetric indefinite LAPACK factorisation (sytrf, Bunch-Kaufman pivoting); Cholesky of the mixed matrix is never used.
"""

from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla

from kkvim.geometric.operators import default_shape

FIELDS = ("w", "F")


class HalfStepStop(Exception):
    def __init__(self, status, detail):
        super().__init__(detail)
        self.status, self.detail = status, detail


@dataclass
class Factors:
    """w = X (x) Y, F = Phi (x) Psi on the interior nodes."""
    X: np.ndarray
    Y: np.ndarray
    Phi: np.ndarray
    Psi: np.ndarray

    def copy(self):
        return Factors(self.X.copy(), self.Y.copy(), self.Phi.copy(), self.Psi.copy())

    def fields(self):
        return np.outer(self.X, self.Y), np.outer(self.Phi, self.Psi)

    def finite(self):
        return all(np.all(np.isfinite(v)) for v in (self.X, self.Y, self.Phi, self.Psi))


def _unit(u, default):
    """(unit fixed factor, scale carried to the pair); a zero factor -> the default form, scale 0."""
    norm = float(np.linalg.norm(u))
    if norm == 0.0 or not np.isfinite(norm):
        d = default / np.linalg.norm(default)
        return d, 0.0
    sign = 1.0 if u[int(np.argmax(np.abs(u)))] > 0 else -1.0
    return u * (sign / norm), sign * norm


def reparametrise(plate, fac: Factors, direction: str) -> Factors:
    """Scale the fixed factors of ``direction`` (Y: X, Phi fixed; X: Y, Psi fixed) to unit 2-norm; the field is unchanged."""
    out = fac.copy()
    if direction == "Y":
        out.X, s = _unit(fac.X, default_shape(plate.sx, plate.wx.ghost))
        out.Y = fac.Y * s
        out.Phi, s = _unit(fac.Phi, default_shape(plate.sx, plate.Fx.ghost))
        out.Psi = fac.Psi * s
    else:
        out.Y, s = _unit(fac.Y, default_shape(plate.sy, plate.wy.ghost))
        out.X = fac.X * s
        out.Psi, s = _unit(fac.Psi, default_shape(plate.sy, plate.Fy.ghost))
        out.Phi = fac.Phi * s
    return out


def restricted(H, fac: Factors, direction: str):
    """(H_ww, H_wF, H_Fw, H_FF) of T_d^T H T_d for the fixed factors of ``fac`` (already re-parametrised)."""
    if direction == "Y":
        u, v = fac.X, fac.Phi
        return (H["ww"].project_y(u, u), H["wF"].project_y(u, v), H["Fw"].project_y(v, u), H["FF"].project_y(v, v))
    u, v = fac.Y, fac.Psi
    return (H["ww"].project_x(u, u), H["wF"].project_x(u, v), H["Fw"].project_x(v, u), H["FF"].project_x(v, v))


def project(fac: Factors, direction: str, Zw, ZF):
    """T_d^T (Zw, ZF) for the fixed factors of ``direction``."""
    if direction == "Y":
        return fac.X @ Zw, fac.Phi @ ZF
    return Zw @ fac.Y, ZF @ fac.Psi


@dataclass
class HalfStep:
    direction: str
    factors: Factors          # after the half-step (fixed factors unit, free factors new)
    schur_min: float          # min eig of S
    inertia: tuple            # (n_+, n_-) by Sylvester: inertia(-A_r) + inertia(S)
    solve_residual: float     # ||H_r c - b|| / ||b|| of the dense solve


def solve(plate, H, rhs_w, rhs_F, fac: Factors, direction: str) -> HalfStep:
    """One coupled half-step of the linear system H z = r (r = (rhs_w, rhs_F) arrays) from the factors ``fac``."""
    fac = reparametrise(plate, fac, direction)
    Hww, HwF, HFw, HFF = restricted(H, fac, direction)
    Ar = -HFF
    try:
        La = np.linalg.cholesky(0.5 * (Ar + Ar.T))
    except np.linalg.LinAlgError:
        raise HalfStepStop("RESTRICTED_NOT_SPD", f"{direction} half-step: A_r is not positive definite (degenerate F factor)") from None
    Z = sla.solve_triangular(La, HFw, lower=True)
    S = Hww + Z.T @ Z                       # H_ww + H_wF A_r^{-1} H_Fw (H_wF = H_Fw^T)
    ev = np.linalg.eigvalsh(0.5 * (S + S.T))
    if not np.all(np.isfinite(ev)):
        raise HalfStepStop("ERROR_NONFINITE", f"{direction} half-step: non-finite Schur complement")
    n = Hww.shape[0]
    n_pos, n_neg = int((ev > 0).sum()), n + int((ev < 0).sum())
    if ev[0] <= 0.0:
        raise HalfStepStop("RESTRICTED_NOT_SPD", f"{direction} half-step: min eig S = {ev[0]:.6e} <= 0 with A_r > 0 (inertia "
                                                 f"(+{n_pos}, -{n_neg}) instead of (+{n}, -{n})): loss of stability on the subspace "
                                                 "or a branch point; branches are outside R10")
    bw, bF = project(fac, direction, rhs_w, rhs_F)
    Hr = np.block([[Hww, HwF], [HFw, HFF]])
    b = np.concatenate([bw, bF])
    c = sla.solve(0.5 * (Hr + Hr.T), b, assume_a="sym", check_finite=True)
    res = float(np.linalg.norm(Hr @ c - b) / max(np.linalg.norm(b), 1e-300))
    out = fac.copy()
    if direction == "Y":
        out.Y, out.Psi = c[:n].copy(), c[n:].copy()
    else:
        out.X, out.Phi = c[:n].copy(), c[n:].copy()
    return HalfStep(direction, out, float(ev[0]), (n_pos, n_neg), res)


def restricted_inertia(plate, H, fac: Factors, direction: str):
    """Inertia of T_d^T H T_d from its eigenvalues (diagnostic GN-8, independent of the Sylvester count of ``solve``)."""
    f = reparametrise(plate, fac, direction)
    Hww, HwF, HFw, HFF = restricted(H, f, direction)
    ev = np.linalg.eigvalsh(np.block([[Hww, HwF], [HFw, HFF]]))
    return int((ev > 0).sum()), int((ev < 0).sum())
