"""KK-VIM cycle of the three-field system (shared by R8 and R9).

- order of half-steps Y1, X2, Y3, X4, ... (D-030; author's method, level А); separate factors for each field and the coupled
  half-step — project extension (OD-C1, level Б; Q-R89-1 open);
- start (OD-C3, review R8 5.1): X_w^0 = sin((2i-1) pi x/a) (SSH) or sin(pi x/a) sin((2i-1) pi x/a) (CC), X_n^0 = (X_w^0)',
  X_s^0 = X_w^0 — compatible by construction for both schemes (review R8 5.1 proves the span condition exactly); the deliberately
  incompatible start X_n^0 = sin(pi x/a) only in research mode (WARNING_INCOMPATIBLE_START; no result before the first X
  half-step); a start given as arrays must vanish exactly at the Dirichlet nodes (else ERROR_INADMISSIBLE_START);
- energy of every iterate: the 2D Pi_h by terms; increase check of review R8 6.5:
  Pi(s) - Pi(s-1) > m u (B_s + B_{s-1}) + delta_s + delta_{s-1}  ->  ERROR_ENERGY_INCREASE;
- stopping (OD-C6): per full cycle (s, s-2) the relative energy decrease and max|w(s) - w(s-2)| / max|w(s)|; both tolerances
  must be given (USER_SUPPLIED) for CONVERGED; without them the run makes s_max half-steps and ends MAX_HALFSTEPS (a result
  with a label: the stopping numbers of NUMERICAL_SPEC are NOT_SET);
- scale: each stored pair is rescaled so that max|X_{f,i}| = 1 with the compensation in Y_{f,i} (the field is unchanged; defect
  R8-16 of the Literature prototype is not repeated).
"""

from dataclasses import dataclass, field

import numpy as np

from kkvim.shear import halfstep, models

U = float(np.finfo(float).eps)


@dataclass
class Settings:
    N: int = 1
    s_max: int = 20
    eps_E: float | None = None
    eps_w: float | None = None
    m_eval: float = 16.0
    rank_rtol: float | None = None
    tau_solve: float | None = None
    start: str = "compatible"      # compatible | incompatible (research) | given
    mode: str = "standard"         # standard | research
    start_factors: dict | None = None


@dataclass
class Outcome:
    status: str
    s: int
    X: dict | None = None
    Y: dict | None = None
    u: np.ndarray | None = None
    history: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    detail: str = ""
    start_info: dict = field(default_factory=dict)

    @property
    def has_result(self):
        return self.status in ("CONVERGED", "MAX_HALFSTEPS") and self.u is not None


def start_functions(x, a, bc, N, kind):
    """Sampled X_w^0, X_n^0 on all nodes (OD-C3)."""
    Xw, Xn = [], []
    for i in range(1, N + 1):
        k = 2 * i - 1
        if bc == "SSH":
            Xw.append(np.sin(k * np.pi * x / a))
            Xn.append(k * np.pi / a * np.cos(k * np.pi * x / a))
        else:
            Xw.append(np.sin(np.pi * x / a) * np.sin(k * np.pi * x / a))
            Xn.append(np.pi / a * (np.cos(np.pi * x / a) * np.sin(k * np.pi * x / a)
                                   + k * np.sin(np.pi * x / a) * np.cos(k * np.pi * x / a)))
    Xw, Xn = np.array(Xw).T, np.array(Xn).T
    if kind == "incompatible":
        Xn = np.tile(np.sin(np.pi * x / a)[:, None], (1, N))
    return Xw, Xn


def initial_factors(disc, st: Settings):
    """Starting X factors on the free x-nodes of each field, the start record; raises HalfStepStop for an inadmissible start."""
    info = {"kind": st.start}
    if st.start == "given":
        full = {f: np.asarray(st.start_factors[f], float).reshape(disc.nx + 1, -1) for f in models.FIELDS}
        for f in models.FIELDS:
            if not np.all(np.isfinite(full[f])):
                raise halfstep.HalfStepStop("ERROR_NONFINITE", f"start factor of {f} is not finite")
            if full[f].shape[1] != st.N:
                raise halfstep.HalfStepStop("ERROR_INADMISSIBLE_START", f"start factor of {f} has {full[f].shape[1]} columns, N = {st.N}")
            bad = np.abs(full[f][~disc.ax[f].free]).max(initial=0.0)
            if bad != 0.0:
                raise halfstep.HalfStepStop("ERROR_INADMISSIBLE_START",
                                            f"start factor of {f} is {bad:.3e} at a Dirichlet node (essential condition violated)")
        info["compatibility"] = "not checked (given start)"
        return {f: full[f][disc.ax[f].free] for f in models.FIELDS}, info
    Xw, Xn = start_functions(disc.ax["w"].x, disc.a, disc.bc, st.N, st.start)
    full = {"w": Xw, "px": Xn, "py": Xw}
    for f in models.FIELDS:
        full[f] = full[f].copy()
        full[f][~disc.ax[f].free] = 0.0  # samples of functions that vanish analytically at these nodes
    info["compatibility"] = ("compatible by construction (review R8 5.1)" if st.start == "compatible"
                             else "INCOMPATIBLE (research start, review R8 5.2)")
    info["span_defect"] = span_defect(disc, full)
    return {f: full[f][disc.ax[f].free] for f in models.FIELDS}, info


def span_defect(disc, full):
    """Diagnostic of the span condition span{I_x X_n} ⊇ span{O_x X_w} (review R8 5.1): relative distance of O_x X_w from the
    span of I_x X_n (FSDT: I = A, O = Dp on cells; TSDT: I = V, O = D0 at nodes)."""
    ax = disc.ax["w"]
    if disc.theory == "fsdt":
        carried, shear_w = disc.ax["px"].full["A"] @ full["px"], ax.full["Dp"] @ full["w"]
    else:
        carried, shear_w = full["px"], ax.full["D0"] @ full["w"]
    Q, _ = np.linalg.qr(carried)
    r = shear_w - Q @ (Q.T @ shear_w)
    return float(np.linalg.norm(r) / max(np.linalg.norm(shear_w), 1e-300))


def rescale(X, Y):
    """max|X_{f,i}| = 1 with compensation in Y_{f,i}; the products X_{f,i} Y_{f,i}^T are unchanged."""
    for f in models.FIELDS:
        mx = np.max(np.abs(X[f]), axis=0)
        mx[mx == 0] = 1.0
        X[f] = X[f] / mx
        Y[f] = Y[f] * mx
    return X, Y


def centre_index(disc):
    return disc.nx // 2, disc.ny // 2


def run(disc, st: Settings, on_step=None, should_stop=None) -> Outcome:
    try:
        X, info = initial_factors(disc, st)
    except halfstep.HalfStepStop as e:
        return Outcome(e.status, 0, detail=e.detail)
    warnings = []
    if st.start == "incompatible":
        if st.mode != "research":
            return Outcome("ERROR_INADMISSIBLE_START", 0, detail="incompatible start only in research mode (review R8 5.2)",
                           start_info=info)
        warnings.append("WARNING_INCOMPATIBLE_START")
    out = Outcome("RUNNING", 0, warnings=warnings, start_info=info)
    Y = None
    ic, jc = centre_index(disc)
    prev = []  # (Pi, bound, delta_s, w_grid)
    for s in range(1, st.s_max + 1):
        if should_stop is not None and should_stop():
            out.status, out.detail = "CANCELLED", f"stopped by the user after s = {s - 1}"
            return out
        try:
            if s % 2:
                hs = halfstep.solve(disc, X, "y", st.rank_rtol)
                X, Y = hs.given, hs.new
            else:
                hs = halfstep.solve(disc, Y, "x", st.rank_rtol)
                Y, X = hs.given, hs.new
        except halfstep.HalfStepStop as e:
            out.status, out.s, out.detail = e.status, s, e.detail
            out.X = out.Y = out.u = None
            return out
        X, Y = rescale({f: X[f].copy() for f in models.FIELDS}, {f: Y[f].copy() for f in models.FIELDS})
        u = disc.separated(X, Y)
        Pi, B = disc.energy_terms(u)
        if not (np.isfinite(Pi) and np.all(np.isfinite(u))):
            out.status, out.s, out.detail = "ERROR_NONFINITE", s, "non-finite field or energy"
            out.X = out.Y = out.u = None
            return out
        wg = disc.grid(u, "w")
        row = {"s": s, "direction": "Y" if s % 2 else "X", "Pi": Pi, "delta_eval": st.m_eval * U * B, "delta_s": hs.delta_s,
               "residual": hs.residual, "cond_orth": hs.cond, "w_centre": float(wg[ic, jc]), "w_max_abs": float(np.abs(wg).max()),
               "Pi_quadratic": disc.energy_quadratic(u), "dPi_prev": None, "increase_bound": None, "rel_dPi_cycle": None,
               "rel_dw_cycle": None, "visible": not (st.start == "incompatible" and s == 1),
               "rank_min": float(min(v.min() for v in hs.rank.values()))}
        if prev:
            P0, B0, d0, _ = prev[-1]
            row["dPi_prev"] = Pi - P0
            row["increase_bound"] = st.m_eval * U * (B + B0) + hs.delta_s + d0
        if len(prev) >= 2:
            P2, _, _, w2 = prev[-2]
            row["rel_dPi_cycle"] = abs(Pi - P2) / max(abs(Pi), 1e-300)
            row["rel_dw_cycle"] = float(np.abs(wg - w2).max() / max(np.abs(wg).max(), 1e-300))
        out.history.append(row)
        if on_step is not None:
            on_step(row)
        if row["dPi_prev"] is not None and row["dPi_prev"] > row["increase_bound"]:
            out.status, out.s = "ERROR_ENERGY_INCREASE", s
            out.detail = f"Pi rose by {row['dPi_prev']:.3e} > bound {row['increase_bound']:.3e} (review R8 6.5)"
            out.X = out.Y = out.u = None
            return out
        if st.tau_solve is not None and hs.delta_s > st.tau_solve * max(abs(Pi), 1e-300):
            out.status, out.s = "ERROR_SOLVE_ACCURACY", s
            out.detail = f"delta_s / |Pi| = {hs.delta_s / abs(Pi):.3e} > tau_solve = {st.tau_solve:g}"
            out.X = out.Y = out.u = None
            return out
        prev.append((Pi, B, hs.delta_s, wg))
        out.X, out.Y, out.u, out.s = X, Y, u, s
        if (st.eps_E is not None and st.eps_w is not None and row["rel_dPi_cycle"] is not None and row["visible"]
                and row["rel_dPi_cycle"] <= st.eps_E and row["rel_dw_cycle"] <= st.eps_w):
            out.status = "CONVERGED"
            return out
    if st.start == "incompatible" and out.s < 2:
        out.status, out.detail = "ERROR_INADMISSIBLE_START", "incompatible start: no result before the first X half-step"
        out.X = out.Y = out.u = None
        return out
    out.status = "MAX_HALFSTEPS"
    return out
