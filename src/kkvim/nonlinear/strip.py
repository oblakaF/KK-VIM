"""The 1D analog of the module: clamped strip in cylindrical bending (plane strain), review R11, 8.1; test NL-7. Level B.

w = w(x) only: ky = kxy = 0, P = kx^2, and the frozen energy of variant E per unit width is 1/2 sum_nodes W J (K w)^2 - q h sum w
(the plate energy of ``operator`` with ky = kxy = 0). The outer MPPU is the same secant iteration with the stop 8a of ``policy``;
the frozen problem is solved directly (banded Cholesky): there is no coordinate splitting in 1D.
"""

from dataclasses import dataclass, field

import numpy as np
import scipy.linalg
import scipy.sparse as sp

from kkvim.nonlinear import grid as gr
from kkvim.nonlinear import outer as ou
from kkvim.nonlinear import thickness as th
from kkvim.nonlinear.material import ExpLaw
from kkvim.nonlinear.policy import Policy


@dataclass
class StripResult:
    status: str
    w: np.ndarray  # nodes 0..n
    n_outer: int
    deltas: list = field(default_factory=list)
    rho_hat: float | None = None

    @property
    def centre(self) -> float:
        n = self.w.size - 1
        return float(self.w[n // 2]) if n % 2 == 0 else float("nan")


def run_strip(span, t, sigma_s, e_s, q, n, policy: Policy | None = None, w_start=None, c_J=th.C_J) -> StripResult:
    policy = policy or Policy()
    law = ExpLaw(sigma_s, e_s)
    ax = gr.axis(float(span), int(n))
    J = np.full(ax.n + 1, th.elastic_stiffness(t, law, c_J))
    if w_start is not None:
        J = th.stiffness((ax.K @ w_start[1:-1]) ** 2, t, law, c_J)
    F = np.full(ax.m, q * ax.h)
    w_prev = None if w_start is None else w_start[1:-1]
    deltas = []
    status = ou.MAX_OUTER
    w = None
    for k in range(1, policy.n_max + 1):
        H = (ax.K.T @ sp.diags(ax.W * J) @ ax.K).tocsr()
        ab = np.zeros((3, ax.m))
        for d in range(3):
            ab[2 - d, d:] = H.diagonal(d)
        w = scipy.linalg.solveh_banded(ab, F, lower=False)
        J = th.stiffness((ax.K @ w) ** 2, t, law, c_J)
        delta = 1.0 if w_prev is None else float(np.max(np.abs(w - w_prev)) / np.max(np.abs(w)))
        deltas.append(delta)
        rho = ou.rho_estimate(deltas)
        bound = delta * policy.rho_max / (1.0 - policy.rho_max)
        if bound <= policy.tau_out or (rho is not None and rho < policy.rho_max and delta * rho / (1.0 - rho) <= policy.tau_out):
            status = ou.STOP_CRITERIA_MET
            break
        if rho is not None and rho >= policy.rho_max:
            status = ou.SLOW_CONTRACTION if rho < 1.0 else ou.DIVERGING
            break
        w_prev = w
    return StripResult(status, ax.with_boundary(w), k, deltas, ou.rho_estimate(deltas))
