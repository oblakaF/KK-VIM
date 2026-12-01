"""One KK-VIM half-step of the three-field system: exact restriction K_s = P^T K_h P of the 2D discrete energy (review R8 6.3).

Given the factors of every field in one direction, the 3N functions of the other direction are found together from the
Galerkin condition a(u_s, v) = (q, v) for all v in M_s (OD-C2): one coupled SPD system (review R8 4.2 — solving field by field
would be another method). Engineering steps (level В): QR of the given factors of each field (the span and hence the field do
not change, review R8 4.7), the rank from the diagonal of R, Cholesky, the residual and the energy excess
delta_s = 1/2 r^T K_s^{-1} r of the computed solution. Kirchhoff rank certificates are not used (review R8 4.5 p. 5).
"""

from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

from kkvim.shear import models

U = float(np.finfo(float).eps)


class HalfStepStop(Exception):
    """A protective stop: ``status`` is one of the ERROR_* statuses of review R8 9.3."""

    def __init__(self, status, detail):
        super().__init__(f"{status}: {detail}")
        self.status, self.detail = status, detail


@dataclass
class HalfStep:
    new: dict        # factors found in the unknown direction (m, N) per field, w.r.t. the orthonormal given factors
    given: dict      # the orthonormal given factors (m, N) per field
    u: np.ndarray    # the field (free-node vector)
    cond: float      # condition number of the orthonormalised half-step matrix (diagnostic, review R8 6.4)
    delta_s: float   # energy excess of the computed half-step solution
    residual: float  # max |F_s - K_s c| / max |F_s|
    rank: dict       # per field: diag |R| / max diag |R|


def rank_tolerance(m, N, rtol=None):
    """Relative cut-off of the diagonal of R. ``rtol`` (USER_SUPPLIED) or the engineering default of numpy.linalg.matrix_rank:
    max(m, N) u (policy ``rank_rule``); not an approved number (NUMERICAL_SPEC)."""
    return rtol if rtol is not None else max(m, N) * U


def orthonormal(G, rtol=None):
    """QR of the given factors of one field; ERROR_DEGENERATE_FACTOR if a factor is zero or the factors are dependent."""
    if not np.all(np.isfinite(G)):
        raise HalfStepStop("ERROR_NONFINITE", "non-finite factor")
    m, N = G.shape
    Q, R = np.linalg.qr(G)
    d = np.abs(np.diag(R))
    top = float(d.max()) if d.size else 0.0
    rel = d / top if top > 0 else np.zeros_like(d)
    if top == 0.0 or np.any(rel <= rank_tolerance(m, N, rtol)):
        raise HalfStepStop("ERROR_DEGENERATE_FACTOR", f"rank of the factors < {N} (|R_ii|/max = {rel.tolist()})")
    return Q, rel


def projector(disc, given, unknown):
    blocks = []
    for f in models.FIELDS:
        G = sp.csr_matrix(given[f])
        if unknown == "y":
            blocks.append(sp.kron(G, sp.identity(disc.ay[f].m), format="csr"))
        else:
            blocks.append(sp.kron(sp.identity(disc.ax[f].m), G, format="csr"))
    return sp.block_diag(blocks, format="csr")


def solve(disc, given, unknown, rtol=None):
    """Half-step with the factors ``given`` (per field, free nodes of the fixed direction × N) -> HalfStep."""
    Q, rank = {}, {}
    for f in models.FIELDS:
        Q[f], rank[f] = orthonormal(np.asarray(given[f], float), rtol)
    P = projector(disc, Q, unknown)
    Ks = (P.T @ disc.K @ P).toarray()
    Fs = P.T @ disc.F
    if not (np.all(np.isfinite(Ks)) and np.all(np.isfinite(Fs))):
        raise HalfStepStop("ERROR_NONFINITE", "non-finite half-step matrix")
    Ks = 0.5 * (Ks + Ks.T)
    try:
        cf = sla.cho_factor(Ks, lower=True, check_finite=True)
    except np.linalg.LinAlgError as exc:
        raise HalfStepStop("ERROR_NOT_SPD", f"Cholesky failed on the orthonormalised half-step matrix: {exc}") from None
    c = sla.cho_solve(cf, Fs)
    r = Fs - Ks @ c
    delta = 0.5 * float(r @ sla.cho_solve(cf, r))
    if not (np.all(np.isfinite(c)) and np.isfinite(delta)):
        raise HalfStepStop("ERROR_NONFINITE", "non-finite half-step solution")
    new, o = {}, 0
    for f in models.FIELDS:
        N = Q[f].shape[1]
        m = disc.ay[f].m if unknown == "y" else disc.ax[f].m
        block = c[o:o + N * m]
        o += N * m
        new[f] = block.reshape(N, m).T if unknown == "y" else block.reshape(m, N)
    u = P @ c
    scale = float(np.max(np.abs(Fs))) or 1.0
    return HalfStep(new, Q, u, float(np.linalg.cond(Ks)), abs(delta), float(np.max(np.abs(r))) / scale, rank)
