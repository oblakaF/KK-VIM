"""Physical fields of an R12 level (post-processing; the solution is not changed).

Gauss-point quantities of the scheme (the approved points of R12r 4): eps0, kappa, N = sum_z w_z sigma, M = sum_z w_z z sigma (with
Ebar = E_s(z) of the accepted state, i.e. the true law), e_i max over the thickness points, min Ebar over them. Face values at
z = +-t/2 use the exact law at the face: eps = eps0 +- (t/2) kappa, e_i, sigma = E_s(e_i) C eps (bottom z = +t/2, top z = -t/2).
For the colour fields every Gauss-point quantity is shown at the nodes as the mean of the cell means of the adjacent cells (level V,
a display average, recorded); u, v, w are the nodal values themselves. Units: SI (lengths * a, stresses * E_0, N * E_0 a,
M * E_0 a^2, curvature / a).
"""

import numpy as np

from kkvim.combined.discrete import C, law_sigma
from kkvim.nonlinear.material import secant_ratio

FIELD_COLUMNS = (
    ("w", "m"), ("u", "m"), ("v", "m"), ("eps_x0", "1"), ("eps_y0", "1"), ("gamma_xy0", "1"), ("kx", "1/m"), ("ky", "1/m"), ("kxy", "1/m"),
    ("Nx", "N/m"), ("Ny", "N/m"), ("Nxy", "N/m"), ("Mx", "N"), ("My", "N"), ("Mxy", "N"), ("e_i_bottom", "1"), ("e_i_top", "1"),
    ("e_i_max", "1"), ("Es_over_E0_min", "1"), ("sigma_i_bottom", "Pa"), ("sigma_i_top", "Pa"), ("sigma_x_membrane", "Pa"),
    ("sigma_y_membrane", "Pa"), ("tau_xy_membrane", "Pa"), ("sigma_x_bottom", "Pa"), ("sigma_y_bottom", "Pa"), ("tau_xy_bottom", "Pa"),
    ("sigma_x_top", "Pa"), ("sigma_y_top", "Pa"), ("tau_xy_top", "Pa"),
)
GAUSS_COLUMNS = ("eps_x0", "eps_y0", "gamma_xy0", "kappa_x", "kappa_y", "kappa_xy", "Nx", "Ny", "Nxy", "Mx", "My", "Mxy", "e_i_max", "Ebar_min")


def nodal_displacements(disc, fac):
    out = {}
    for f in ("u", "v", "w"):
        ix, iy = disc.sets[f]
        X, Y = fac[f]
        full = np.zeros((disc.nx + 1, disc.ny + 1))
        full[np.ix_(ix, iy)] = np.outer(X, Y)
        out[f] = full
    return out


def to_nodes(g):
    """(2nx, 2ny) Gauss-point array -> (nx + 1, ny + 1) nodes: cell means, then the mean of the adjacent cells."""
    nx, ny = g.shape[0] // 2, g.shape[1] // 2
    cell = g.reshape(nx, 2, ny, 2).mean(axis=(1, 3))
    acc = np.zeros((nx + 1, ny + 1))
    cnt = np.zeros((nx + 1, ny + 1))
    for di in (0, 1):
        for dj in (0, 1):
            acc[di:di + nx, dj:dj + ny] += cell
            cnt[di:di + nx, dj:dj + ny] += 1
    return acc / cnt


def gauss_quantities(disc, fac, Ebar):
    ABD = disc.through(Ebar)
    N, M, e0, ka = disc.resultants(fac, ABD)
    e = disc.intensity(disc.eps_z(e0, ka))
    return {"eps0": e0, "kappa": ka, "N": N, "M": M, "e_i_max": e.max(axis=-1), "Ebar_min": Ebar.min(axis=-1)}


def level_fields(result, fac, Ebar) -> tuple:
    """(nodal fields dict in SI, Gauss-point table rows)."""
    disc, a, E0, t = result.disc, result.a, result.E0, result.t
    gq = gauss_quantities(disc, fac, Ebar)
    out = {k: a * v for k, v in nodal_displacements(disc, fac).items()}
    e0, ka = gq["eps0"], gq["kappa"]
    for name, arr in (("eps_x0", e0[0]), ("eps_y0", e0[1]), ("gamma_xy0", e0[2])):
        out[name] = to_nodes(arr)
    for name, arr in (("kx", -ka[0]), ("ky", -ka[1]), ("kxy", -0.5 * ka[2])):   # w_xx, w_yy, w_xy (kappa = (-w_xx, -w_yy, -2 w_xy))
        out[name] = to_nodes(arr) / a
    for k, name in enumerate(("Nx", "Ny", "Nxy")):
        out[name] = to_nodes(gq["N"][k]) * E0 * a
    for k, name in enumerate(("Mx", "My", "Mxy")):
        out[name] = to_nodes(gq["M"][k]) * E0 * a * a
    th = disc.t
    for face, zf in (("bottom", 0.5 * th), ("top", -0.5 * th)):
        eps = [e0[c] + zf * ka[c] for c in range(3)]
        e = np.sqrt(np.maximum(C[0, 0] * eps[0] ** 2 + 2 * C[0, 1] * eps[0] * eps[1] + C[1, 1] * eps[1] ** 2 + C[2, 2] * eps[2] ** 2, 0.0))
        Es = 1.0 if disc.elastic else secant_ratio(e / disc.e_s)
        sig = [Es * sum(C[c, d] * eps[d] for d in range(3)) for c in range(3)]
        out[f"e_i_{face}"] = to_nodes(e)
        out[f"sigma_i_{face}"] = to_nodes(e if disc.elastic else law_sigma(e, disc.e_s)) * E0
        for k, name in enumerate(("sigma_x", "sigma_y", "tau_xy")):
            out[f"{name}_{face}"] = to_nodes(sig[k]) * E0
    out["e_i_max"] = to_nodes(gq["e_i_max"])
    out["Es_over_E0_min"] = to_nodes(gq["Ebar_min"])
    for k, name in enumerate(("sigma_x_membrane", "sigma_y_membrane", "tau_xy_membrane")):
        out[name] = out[("Nx", "Ny", "Nxy")[k]] / t
    rows = []
    xg, yg = disc.xg * a, disc.yg * a
    vals = [e0[0], e0[1], e0[2], ka[0] / a, ka[1] / a, ka[2] / a, gq["N"][0] * E0 * a, gq["N"][1] * E0 * a, gq["N"][2] * E0 * a,
            gq["M"][0] * E0 * a * a, gq["M"][1] * E0 * a * a, gq["M"][2] * E0 * a * a, gq["e_i_max"], gq["Ebar_min"]]
    for i in range(len(xg)):
        for j in range(len(yg)):
            rows.append([i, j, float(xg[i]), float(yg[j])] + [float(v[i, j]) for v in vals])
    return out, rows
