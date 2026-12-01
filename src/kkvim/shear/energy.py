"""Shared two-dimensional discrete energy of a three-field plate: assembly of K_h, F_h and the energy by terms (level Б/В).

Pi_h(u) = 1/2 sum_k c_k <B_a u, B_b u>_W - F.u (review R8 6.2, 6.5). u stacks the free-node values of w, psi_x, psi_y; the
values of one field are ordered (i_x, i_y) with i_y fastest, so a tensor operator is kron(op_x, op_y). The load work is
q <w>_nodes (trapezoid). The energy of an iterate is evaluated from the strain values, term by term, together with its forward
rounding bound sum |c| <|B_a||u|, |B_b||u|>_W + |F|.|u| (review R8 6.5); the factor m of that bound is a policy number.
"""

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp

from kkvim.shear import models
from kkvim.shear.ops1d import Axis, axis


@dataclass
class Discretization:
    theory: str
    bc: str
    nx: int
    ny: int
    a: float
    b: float
    t: float
    E: float
    nu: float
    kappa2: float | None
    q: float
    ax: dict = field(default_factory=dict)
    ay: dict = field(default_factory=dict)
    size: dict = field(default_factory=dict)
    off: dict = field(default_factory=dict)

    def __post_init__(self):
        roles = models.BC_ROLES[(self.theory, self.bc)]
        for f in models.FIELDS:
            rx, ry = models.ROLE[f]
            self.ax[f] = axis(self.nx, self.a, *roles[rx])
            self.ay[f] = axis(self.ny, self.b, *roles[ry])
        o = 0
        for f in models.FIELDS:
            self.size[f] = self.ax[f].m * self.ay[f].m
            self.off[f] = o
            o += self.size[f]
        self.ndof = o
        self.const = models.constants(self.E, self.nu, self.t, self.kappa2)
        self.terms = []
        K = sp.csr_matrix((self.ndof, self.ndof))
        for c, P, Q in models.terms(self.theory, self.E, self.nu, self.t, self.kappa2):
            Ba, Wa = self.strain(P)
            Bb, Wb = self.strain(Q)
            if not np.array_equal(Wa, Wb):
                raise ValueError("a term pairs values at different grid locations")
            M = Ba.T @ sp.diags(Wa) @ Bb
            K = K + 0.5 * c * (M + M.T)
            self.terms.append((c, Ba, Bb, Wa))
        self.K = K.tocsr()
        F = np.zeros(self.ndof)
        aw, bw = self.ax["w"], self.ay["w"]
        F[self.slice("w")] = self.q * np.kron(aw.ops["V"].T @ aw.wn, bw.ops["V"].T @ bw.wn)
        self.F = F

    def slice(self, f):
        return slice(self.off[f], self.off[f] + self.size[f])

    def strain(self, comps):
        """comps = [(field, op_x, op_y, factor)] -> (operator on all unknowns, weights of its grid location)."""
        blocks, W = [], None
        for f in models.FIELDS:
            M = None
            for g, ox, oy, c in comps:
                if g != f:
                    continue
                T = c * sp.kron(self.ax[f].ops[ox], self.ay[f].ops[oy], format="csr")
                M = T if M is None else M + T
                Wl = np.kron(self.ax[f].weights(ox), self.ay[f].weights(oy))
                if W is not None and not np.array_equal(W, Wl):
                    raise ValueError("components of one strain at different grid locations")
                W = Wl
            blocks.append(M)
        rows = W.size
        blocks = [sp.csr_matrix((rows, self.size[f])) if M is None else M for M, f in zip(blocks, models.FIELDS)]
        return sp.hstack(blocks, format="csr"), W

    # ---------------------------------------------------------------------------------------------------------- energy
    def energy_quadratic(self, u):
        return 0.5 * float(u @ (self.K @ u)) - float(self.F @ u)

    def energy_terms(self, u):
        """(Pi_h by terms from the strain values, its forward rounding sum without the factor m u)."""
        e, bound = 0.0, 0.0
        au = np.abs(u)
        for c, Ba, Bb, W in self.terms:
            e += 0.5 * c * float(np.sum(W * (Ba @ u) * (Bb @ u)))
            bound += 0.5 * abs(c) * float(np.sum(W * (abs(Ba) @ au) * (abs(Bb) @ au)))
        return e - float(self.F @ u), bound + float(np.abs(self.F) @ au)

    # ------------------------------------------------------------------------------------------------------ field access
    def grid(self, u, f):
        """Free-node vector -> full nodal array (nx + 1, ny + 1) of field f (zeros at Dirichlet nodes)."""
        ax, ay = self.ax[f], self.ay[f]
        full = np.zeros((self.nx + 1, self.ny + 1))
        full[np.ix_(ax.free, ay.free)] = u[self.slice(f)].reshape(ax.m, ay.m)
        return full

    def separated(self, X, Y):
        """u of the separated field sum_i X_{f,i} (x) Y_{f,i} (free-node factors (m_x, N) and (m_y, N))."""
        u = np.zeros(self.ndof)
        for f in models.FIELDS:
            u[self.slice(f)] = (X[f] @ Y[f].T).ravel()
        return u

    def axis_of(self, f, direction) -> Axis:
        return self.ax[f] if direction == "x" else self.ay[f]
