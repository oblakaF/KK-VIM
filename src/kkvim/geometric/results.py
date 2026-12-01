"""Physical fields of an R10 level (post-processing of the separated solution; nothing here changes the solution).

From the scaled interior arrays (w_bar, F_bar) with the ghost rules of the boundary conditions, at all (n_x + 1)(n_y + 1) nodes:
- w = t w_bar; F = E t^3 F_bar (stress-resultant function, N·m);
- N_x = F_yy, N_y = F_xx, N_xy = -F_xy (R10r 2.1): F_,xx = (E t^3 / a^2) (K_x F_bar), and so on (D0_x D0_y for the mixed derivative);
- curvatures w_,xx = (t / a^2) K_x w_bar, w_,xy = (t / a^2) D0_x D0_y w_bar; moments M_x = -D (w_xx + nu w_yy),
  M_y = -D (w_yy + nu w_xx), M_xy = -D (1 - nu) w_xy, D = E t^3 / (12 (1 - nu^2));
- stresses (plane stress, Kirchhoff): sigma = N / t + 12 M z / t^3; bottom z = +t/2, top z = -t/2; the membrane part N / t
  separately; von Mises intensity at both faces.
The in-plane displacements are not unknowns of the mixed form and are not exported (R10r 3.1: on SS-M1 u_t = c_e is not given).
All values are those of the discrete scheme at the nodes; derivatives at edge nodes use the ghost rule of the condition.
"""

import numpy as np

from kkvim.geometric.operators import apply

FIELD_COLUMNS = (  # name, unit, description
    ("w", "m", "прогиб"),
    ("F", "N·m", "функция усилий"),
    ("Nx", "N/m", "N_x = F_yy"),
    ("Ny", "N/m", "N_y = F_xx"),
    ("Nxy", "N/m", "N_xy = −F_xy"),
    ("Mx", "N", "M_x = −D(w_xx + ν w_yy)"),
    ("My", "N", "M_y = −D(w_yy + ν w_xx)"),
    ("Mxy", "N", "M_xy = −D(1 − ν) w_xy"),
    ("kx", "1/m", "w_xx"),
    ("ky", "1/m", "w_yy"),
    ("kxy", "1/m", "w_xy"),
    ("sigma_x_membrane", "Pa", "N_x/t"),
    ("sigma_y_membrane", "Pa", "N_y/t"),
    ("tau_xy_membrane", "Pa", "N_xy/t"),
    ("sigma_x_bottom", "Pa", "N_x/t + 6M_x/t² (z = +t/2)"),
    ("sigma_y_bottom", "Pa", "N_y/t + 6M_y/t²"),
    ("tau_xy_bottom", "Pa", "N_xy/t + 6M_xy/t²"),
    ("sigma_x_top", "Pa", "N_x/t − 6M_x/t² (z = −t/2)"),
    ("sigma_y_top", "Pa", "N_y/t − 6M_y/t²"),
    ("tau_xy_top", "Pa", "N_xy/t − 6M_xy/t²"),
    ("sigma_vm_bottom", "Pa", "интенсивность по Мизесу, низ"),
    ("sigma_vm_top", "Pa", "интенсивность по Мизесу, верх"),
)


def level_fields(result, factors) -> dict:
    plate, a, t, E, nu = result.plate, result.a, result.t, result.E, result.nu
    Zw, ZF = factors.fields()
    wx, wy, Fx, Fy = plate.wx, plate.wy, plate.Fx, plate.Fy
    D = E * t**3 / (12.0 * (1.0 - nu * nu))
    sF, sw = E * t**3 / a**2, t / a**2
    out = {"w": t * apply(wx.E, wy.E, Zw), "F": E * t**3 * apply(Fx.E, Fy.E, ZF)}
    out["Nx"] = sF * apply(Fx.E, Fy.K, ZF)
    out["Ny"] = sF * apply(Fx.K, Fy.E, ZF)
    out["Nxy"] = -sF * apply(Fx.D0, Fy.D0, ZF)
    out["kx"] = sw * apply(wx.K, wy.E, Zw)
    out["ky"] = sw * apply(wx.E, wy.K, Zw)
    out["kxy"] = sw * apply(wx.D0, wy.D0, Zw)
    out["Mx"] = -D * (out["kx"] + nu * out["ky"])
    out["My"] = -D * (out["ky"] + nu * out["kx"])
    out["Mxy"] = -D * (1.0 - nu) * out["kxy"]
    for c, N, M in (("sigma_x", "Nx", "Mx"), ("sigma_y", "Ny", "My"), ("tau_xy", "Nxy", "Mxy")):
        out[f"{c}_membrane"] = out[N] / t
        out[f"{c}_bottom"] = out[N] / t + 6.0 * out[M] / t**2
        out[f"{c}_top"] = out[N] / t - 6.0 * out[M] / t**2
    for face in ("bottom", "top"):
        sx, sy, txy = out[f"sigma_x_{face}"], out[f"sigma_y_{face}"], out[f"tau_xy_{face}"]
        out[f"sigma_vm_{face}"] = np.sqrt(np.maximum(sx * sx - sx * sy + sy * sy + 3.0 * txy * txy, 0.0))
    return out


def edge_checks(result, fields) -> dict:
    """Discrete boundary values recorded for GN-9 / the user: max |w|, |F| on the edges (essential, 0 by construction), and the
    resultant of the edge shear integral N_xy over each edge of SS-M1 (zero by R10r 3.1, p. 6, in the continuum) relative to
    max |N| — an observation of the discrete scheme, not a criterion."""
    w, F, Nxy = fields["w"], fields["F"], fields["Nxy"]
    Nmax = max(float(np.abs(fields[k]).max()) for k in ("Nx", "Ny", "Nxy")) or 1.0
    plate = result.plate
    hx, hy = result.a * plate.wx.h, result.a * plate.wy.h

    def trap(v, h):
        return float(h * (v.sum() - 0.5 * (v[0] + v[-1])))
    shear = {"x=0": trap(Nxy[0, :], hy), "x=a": trap(Nxy[-1, :], hy), "y=0": trap(Nxy[:, 0], hx), "y=b": trap(Nxy[:, -1], hx)}
    edges = np.concatenate([w[0, :], w[-1, :], w[:, 0], w[:, -1]])
    edgesF = np.concatenate([F[0, :], F[-1, :], F[:, 0], F[:, -1]])
    return {"w_edge_max_abs": float(np.abs(edges).max()), "F_edge_max_abs": float(np.abs(edgesF).max()),
            "edge_shear_resultant_over_Nmax_b": {k: v / (Nmax * (result.b if k.startswith("x") else result.a)) for k, v in shear.items()}}
