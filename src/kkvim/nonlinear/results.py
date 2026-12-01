"""Fields of an accepted (or diagnostic) level: curvatures, J, moments, strain and stress intensities (review R11, 3, 9.3). Level B.

Pointwise at every node (the constitutive reconstruction of the model, not the linear R6 formulas, which do not apply in the
plastic zone):
- kx = w_xx, ky = w_yy (hat-L), kxy = w_xy (cell value averaged to the node), P_n, J_n = J(P_n);
- M_x = -J_n (kx + ky/2), M_y = -J_n (ky + kx/2), M_xy = (J_n / 2) kxy  [N]  (Ilyushin (4.127) with J of (4.127'); M_xy in the sign of
  L-107: M_xy^L107 = -M_12^Il, review 3);
- at z (bottom z = +t/2, top z = -t/2): eps_x = -z kx, eps_y = -z ky, gamma = -2 z kxy, e_i = (2|z|/sqrt 3) sqrt(P_n),
  E_s = sigma_i(e_i)/e_i, sigma_x = 2/3 E_s (2 eps_x + eps_y), sigma_y = 2/3 E_s (2 eps_y + eps_x), tau_xy = 1/3 E_s gamma (review K-7,
  s_ij = 2/3 (sigma_i/e_i) e_ij at sigma_z = 0), sigma_i = sigma_s (1 - exp(-e_i/e_s)) [Pa]. Integrating sigma_x z over the thickness gives
  M_x exactly at c_J = 4/3 (review K-9, K-10).
"""

import math

import numpy as np

from kkvim.nonlinear import thickness as th


def stresses_at(curv, law, z: float) -> dict:
    """sigma_x, sigma_y, tau_xy, sigma_i, e_i at the nodes at height z."""
    e_i = th.strain_intensity(curv.P_nodes, z)
    Es = law.secant(e_i)
    ex, ey, g = -z * curv.kx, -z * curv.ky, -2.0 * z * curv.kxy
    return {"sigma_x": 2.0 / 3.0 * Es * (2.0 * ex + ey), "sigma_y": 2.0 / 3.0 * Es * (2.0 * ey + ex), "tau_xy": Es * g / 3.0,
            "sigma_i": law.sigma(e_i), "e_i": e_i}


def level_fields(problem, level) -> dict:
    """All node fields of a level with a field (arrays (n_x+1, n_y+1), axis 0 = x)."""
    c = level.curv
    Jn = level.J_nodes
    t = problem.t
    w = level.field()
    bottom, top = stresses_at(c, problem.law, t / 2.0), stresses_at(c, problem.law, -t / 2.0)
    out = {"w": w, "J": Jn, "P": c.P_nodes, "kx": c.kx, "ky": c.ky, "kxy": c.kxy,
           "Mx": -Jn * (c.kx + 0.5 * c.ky), "My": -Jn * (c.ky + 0.5 * c.kx), "Mxy": 0.5 * Jn * c.kxy,
           "e_i": bottom["e_i"]}
    for side, values in (("bottom", bottom), ("top", top)):
        for key in ("sigma_x", "sigma_y", "tau_xy", "sigma_i"):
            out[f"{key}_{side}"] = values[key]
    return out


FIELD_COLUMNS = (
    ("w", "m", "прогиб"), ("J", "N·m", "переменная изгибная жёсткость J(P) в узле (вариант E)"),
    ("P", "1/m^2", "инвариант кривизн P = κx² + κxκy + κy² + κxy²"), ("kx", "1/m", "κx = w_xx (Ł)"), ("ky", "1/m", "κy = w_yy (Ł)"),
    ("kxy", "1/m", "κxy = w_xy, среднее по прилегающим ячейкам"), ("Mx", "N", "M_x = −J(κx + κy/2)"), ("My", "N", "M_y = −J(κy + κx/2)"),
    ("Mxy", "N", "M_xy = (J/2)κxy, знак L-107"), ("e_i", "1", "интенсивность деформаций на поверхности z = ±t/2"),
    ("sigma_x_bottom", "Pa", "σx при z = +t/2 (K-7)"), ("sigma_y_bottom", "Pa", "σy при z = +t/2"), ("tau_xy_bottom", "Pa", "τxy при z = +t/2"),
    ("sigma_i_bottom", "Pa", "σi = σ_s(1 − e^(−e_i/e_s)) при z = +t/2"), ("sigma_x_top", "Pa", "σx при z = −t/2"), ("sigma_y_top", "Pa", "σy при z = −t/2"),
    ("tau_xy_top", "Pa", "τxy при z = −t/2"), ("sigma_i_top", "Pa", "σi при z = −t/2"),
)


def stress_intensity_check(fields: dict) -> float:
    """max |sqrt(sx^2 - sx sy + sy^2 + 3 txy^2) - sigma_i| / max sigma_i at the bottom surface (identity of K-7)."""
    sx, sy, txy, si = (fields[f"{k}_bottom"] for k in ("sigma_x", "sigma_y", "tau_xy", "sigma_i"))
    s = np.sqrt(sx * sx - sx * sy + sy * sy + 3.0 * txy * txy)
    top = float(np.max(si))
    return float(np.max(np.abs(s - si)) / top) if top > 0 else 0.0


def moment_from_stress_check(problem, level, points: int = 48) -> float:
    """max relative |int sigma_x z dz - M_x| over the nodes by Gauss-Legendre in z (K-9; only a consistency check)."""
    gz, gw = np.polynomial.legendre.leggauss(points)
    t = problem.t
    z = 0.25 * t * (gz + 1.0)  # [0, t/2]: sigma_x z is even in z, and E_s(c|z|) has a kink at z = 0
    wz = 0.25 * t * gw
    Mx = np.zeros_like(level.curv.kx)
    for zk, wk in zip(z, wz):
        Mx += 2.0 * wk * zk * stresses_at(level.curv, problem.law, float(zk))["sigma_x"]
    ref = -level.J_nodes * (level.curv.kx + 0.5 * level.curv.ky)
    scale = float(np.max(np.abs(ref)))
    return float(np.max(np.abs(Mx - ref)) / scale) if scale > 0 else 0.0


def safe_range_record(problem, q: float, q_strip: float) -> dict:
    return {"q_over_q_strip": q / q_strip, "above_safe_range": q > q_strip, "theorem_domain_e_max_bound": problem.law.e_s * math.log(2.0)}
