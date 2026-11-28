"""Frozen variable-stiffness operator of variant E and the coordinate subproblems of N = 1 (review R11, 5.2-5.4). Level B.

Frozen energy (review 5.2), J_n at the nodes, J_c on the cells, w on the inner nodes:

    Pi_J(w) = 1/2 sum_nodes Wx Wy J_n [(Kx w)^2 + (Ky w)^2 + (Kx w)(Ky w)] + 1/2 sum_cells hx hy J_c (Dx+ Dy+ w)^2 - q hx hy sum w.

Y-subproblem at a given X (review 5.4; the X-subproblem with x <-> y):

    H_Y = S^T diag(Wy a0) S + K^T diag(Wy a2) K + 1/2 [S^T diag(Wy a1) K + K^T diag(Wy a1) S] + Dp^T diag(hy b) Dp,
    a0 = sum_i Wx_i J_n(KX)_i^2,  a2 = sum Wx J_n (SX)^2,  a1 = sum Wx J_n (KX)(SX),  b = sum hx J_c (Dp X)^2,
    F_Y = q hx hy (sum X) 1.

H_Y is pentadiagonal and SPD for J > 0 and X != 0 (projection of the SPD Hessian); it is solved by a banded Cholesky
factorization (``scipy.linalg.solveh_banded``; level V). DST-I, SMW, RN-5, RT-7 and the eta-guard of the constant-coefficient
solvers are not used and not transferred (review 5.4, 5.5).

The discrete nonlinear problem has no potential (review 5.3): it is the fixed point R(w) = H_{J(w)} w - F = 0.
"""

from dataclasses import dataclass

import numpy as np
import scipy.linalg
import scipy.sparse as sp

U = 2.0**-53


class FactorizationError(Exception):
    """The banded Cholesky factorization of a half-step matrix failed (the matrix is not numerically positive definite)."""


@dataclass
class Subproblem:
    """One coordinate subproblem: H (sparse, m x m), F (m), and the parts needed for the rounding model."""

    H: sp.csr_matrix
    F: np.ndarray

    def banded(self) -> np.ndarray:
        """Upper banded storage (3 x m) for solveh_banded."""
        m = self.H.shape[0]
        ab = np.zeros((3, m))
        for k in range(3):
            d = self.H.diagonal(k)
            ab[2 - k, k:] = d
        return ab

    def solve(self) -> np.ndarray:
        try:
            return scipy.linalg.solveh_banded(self.banded(), self.F, lower=False, check_finite=True)
        except (np.linalg.LinAlgError, ValueError) as exc:
            raise FactorizationError(str(exc)) from exc

    def residual(self, y: np.ndarray) -> float:
        """||H y - F||_2 / ||F||_2 (the projected residual of review 6.1, item 6)."""
        return float(np.linalg.norm(self.H @ y - self.F) / np.linalg.norm(self.F))

    def rounding_level(self, y: np.ndarray) -> float:
        """u || |H| |y| ||_2 / ||F||_2: the factor of the rounding model tau_floor = c_R u |||H||w|||/||F|| (review 6.2)."""
        return float(U * np.linalg.norm(abs(self.H) @ np.abs(y)) / np.linalg.norm(self.F))

    def energy_rounding(self, y: np.ndarray) -> float:
        """u (1/2 |y|^T |H| |y| + |F|^T |y|): the scale of the rounding error of Pi_J at y (model of the energy check, level V)."""
        a = np.abs(y)
        return float(U * (0.5 * a @ (abs(self.H) @ a) + np.abs(self.F) @ a))

    def energy_parts(self, y: np.ndarray) -> tuple[float, float]:
        """(1/2 y^T H y, F . y): the frozen energy at w = X ⊗ Y is their difference."""
        return 0.5 * float(y @ (self.H @ y)), float(self.F @ y)


def coefficients(g: np.ndarray, af, Jn_f: np.ndarray, Jc_f: np.ndarray):
    """a0, a1, a2 (over the nodes of the solved axis) and b (over its cells) of the given factor g along axis ``af``.

    Jn_f: (n_f+1, n_s+1), Jc_f: (n_f, n_s) — the given axis first."""
    Kg, Sg, Dg = af.K @ g, af.S @ g, af.Dp @ g
    a0 = (af.W * Kg * Kg) @ Jn_f
    a2 = (af.W * Sg * Sg) @ Jn_f
    a1 = (af.W * Kg * Sg) @ Jn_f
    b = (af.h * Dg * Dg) @ Jc_f
    return a0, a1, a2, b


def subproblem(g: np.ndarray, af, as_, Jn_f: np.ndarray, Jc_f: np.ndarray, q: float) -> Subproblem:
    """The subproblem for the factor along ``as_`` at the given factor g along ``af``."""
    a0, a1, a2, b = coefficients(g, af, Jn_f, Jc_f)
    S, K, Dp, W = as_.S, as_.K, as_.Dp, as_.W
    H = (S.T @ sp.diags(W * a0) @ S + K.T @ sp.diags(W * a2) @ K
         + 0.5 * (S.T @ sp.diags(W * a1) @ K + K.T @ sp.diags(W * a1) @ S) + Dp.T @ sp.diags(as_.h * b) @ Dp)
    F = np.full(as_.m, q * af.h * as_.h * float(g.sum()))
    return Subproblem(H.tocsr(), F)


def y_subproblem(X, ax, ay, Jn, Jc, q) -> Subproblem:
    return subproblem(X, ax, ay, Jn, Jc, q)


def x_subproblem(Y, ax, ay, Jn, Jc, q) -> Subproblem:
    return subproblem(Y, ay, ax, Jn.T, Jc.T, q)


def frozen_energy(X, Y, ax, ay, Jn, Jc, q) -> float:
    """Pi_J(X ⊗ Y) = 1/2 Y^T H_Y Y - F_Y . Y (exact identity of the definitions)."""
    half, load = y_subproblem(X, ax, ay, Jn, Jc, q).energy_parts(Y)
    return half - load


def apply_full(w_inner: np.ndarray, ax, ay, Jn, Jc) -> np.ndarray:
    """H_J w for a general inner field (matrix-free, m_x x m_y): the gradient of the bending part of Pi_J."""
    SyT, KyT, DyT = ay.S.T.toarray(), ay.K.T.toarray(), ay.Dp.T.toarray()
    kx = np.asarray(ax.K @ w_inner @ SyT)
    ky = np.asarray(ax.S @ (ay.K @ w_inner.T).T)
    kxy = np.asarray(ax.Dp @ w_inner @ DyT)
    Wn = np.outer(ax.W, ay.W) * Jn
    Wc = ax.h * ay.h * Jc
    g = ax.K.T @ (Wn * (kx + 0.5 * ky)) @ ay.S.toarray() + ax.S.T @ (Wn * (ky + 0.5 * kx)) @ KyT.T + ax.Dp.T @ (Wc * kxy) @ DyT.T
    return np.asarray(g)


def full_residual(w_inner, ax, ay, Jn, Jc, q) -> float:
    """||H_J w - F||_2 / ||F||_2 of the full two-dimensional problem: for N = 1 a measure of the method error, never a stop measure."""
    F = q * ax.h * ay.h
    r = apply_full(w_inner, ax, ay, Jn, Jc) - F
    return float(np.linalg.norm(r) / (abs(F) * np.sqrt(r.size)))


def hessian_2d(ax, ay, Jn, Jc) -> sp.csr_matrix:
    """The assembled 2D Hessian of Pi_J (x index slow); only for tests (NL-3, NL-4)."""
    Kx, Ky = sp.kron(ax.K, ay.S), sp.kron(ax.S, ay.K)
    Wn = sp.diags((np.outer(ax.W, ay.W) * Jn).ravel())
    Dxy = sp.kron(ax.Dp, ay.Dp)
    Wc = sp.diags((ax.h * ay.h * Jc).ravel())
    return (Kx.T @ Wn @ Kx + Ky.T @ Wn @ Ky + 0.5 * (Kx.T @ Wn @ Ky + Ky.T @ Wn @ Kx) + Dxy.T @ Wc @ Dxy).tocsr()
