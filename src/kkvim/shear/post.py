"""Fields, moments and stresses of a computed R8/R9 field (review R8 3.7, 9.5; review R9 3.2, 3.5, 5.4). Level Б/В.

All arrays are on the full node grid (nx + 1, ny + 1), in the units of the discretization (``run`` scales them to SI).
Quantities defined on cells by the scheme are moved to the nodes by ``cells_to_nodes`` (mean inside, linear extrapolation at
the ends) — an engineering transfer, recorded in the result. z is downward, the top face is z = -t/2 (MATH_SPEC 1.2).

R8: M_x = D(psi_x,x + nu psi_y,y), M_y, M_xy = D(1-nu)/2 (psi_x,y + psi_y,x), Q = S(psi + grad w) as in the energy;
sigma = 12 M z / t^3; transverse shear two ways with labels: (a) kinematic tau = Q/(kappa^2 t) (constant in z), (b) 3D
equilibrium (3Q/2t)(1 - 4z^2/t^2).
R9: k1, kw, k3 = -c1(k1 + kw), c1 = 4/(3t^2); sigma(z) = C(z k1 + z^3 k3); M = C(I2 k1 + I4 k3), P = C(I4 k1 + I6 k3);
gamma = psi + grad w, Q = (2t/3) G gamma, R = (t^3/30) G gamma; tau two ways: (a) kinematic G(1 - 4z^2/t^2) gamma, (b) 3D
equilibrium tau_xz(z) = -[d1 (z^2 - t^2/4)/2 + d3 (z^4 - t^4/16)/4], d = div of the in-plane stress coefficients (central
differences of the nodal fields, numpy.gradient) — R9-13: two different quantities, both labelled.
"""

import numpy as np

from kkvim.shear.ops1d import cells_to_nodes

NZ = 21


def _apply(op_x, op_y, F):
    """(op_x ⊗ op_y) applied to a full nodal array F (nx+1, ny+1)."""
    return np.asarray(op_x @ F @ op_y.T)


def fields(disc, u):
    w, px, py = (disc.grid(u, f) for f in ("w", "px", "py"))
    ax, ay = disc.ax["w"], disc.ay["w"]
    Ix, Iy = ax.full["V"], ay.full["V"]
    t, nu = disc.t, disc.nu
    c = disc.const
    z = np.linspace(-t / 2, t / 2, NZ)
    out = {"x": ax.x, "y": ay.x, "z": z, "w": w, "psi_x": px, "psi_y": py}
    if disc.theory == "fsdt":
        D, S, k2 = c["D"], c["S"], disc.kappa2
        Ax, Dx = disc.ax["px"].full["A"], disc.ax["px"].full["Dp"]
        Ay, Dy = disc.ay["py"].full["A"], disc.ay["py"].full["Dp"]
        kxx = cells_to_nodes(_apply(Dx, Iy, px), 0)
        kyy = cells_to_nodes(_apply(Ix, Dy, py), 1)
        kxy = cells_to_nodes(cells_to_nodes(_apply(Ax, disc.ay["px"].full["Dp"], px) + _apply(disc.ax["py"].full["Dp"], Ay, py), 0), 1)
        Mx, My, Mxy = D * (kxx + nu * kyy), D * (kyy + nu * kxx), D * (1 - nu) / 2 * kxy
        Qx = S * cells_to_nodes(_apply(Ax, Iy, px) + _apply(ax.full["Dp"], Iy, w), 0)
        Qy = S * cells_to_nodes(_apply(Ix, Ay, py) + _apply(Ix, ay.full["Dp"], w), 1)
        lin = 12.0 * z / t ** 3
        prof = {"sigma_x": lin[None, None, :] * Mx[..., None], "sigma_y": lin[None, None, :] * My[..., None],
                "tau_xy": lin[None, None, :] * Mxy[..., None],
                "tau_xz_kinematic": np.repeat((Qx / (k2 * t))[..., None], NZ, axis=2),
                "tau_yz_kinematic": np.repeat((Qy / (k2 * t))[..., None], NZ, axis=2)}
        par = 1.5 / t * (1 - 4 * z ** 2 / t ** 2)
        prof["tau_xz_equilibrium"] = par[None, None, :] * Qx[..., None]
        prof["tau_yz_equilibrium"] = par[None, None, :] * Qy[..., None]
        out.update(Mx=Mx, My=My, Mxy=Mxy, Qx=Qx, Qy=Qy)
    else:
        Eb, G = c["Eb"], c["G"]
        c1 = 4.0 / (3.0 * t ** 2)
        I2, I4, I6 = t ** 3 / 12, t ** 5 / 80, t ** 7 / 448
        k1 = {"xx": _apply(disc.ax["px"].full["D0"], Iy, px), "yy": _apply(Ix, disc.ay["py"].full["D0"], py),
              "xy": cells_to_nodes(cells_to_nodes(_apply(disc.ax["px"].full["A"], disc.ay["px"].full["Dp"], px)
                                                  + _apply(disc.ax["py"].full["Dp"], disc.ay["py"].full["A"], py), 0), 1)}
        kw = {"xx": _apply(ax.full["K"], Iy, w), "yy": _apply(Ix, ay.full["K"], w),
              "xy": 2.0 * cells_to_nodes(cells_to_nodes(_apply(ax.full["Dp"], ay.full["Dp"], w), 0), 1)}
        k3 = {k: -c1 * (k1[k] + kw[k]) for k in k1}

        def stress(e):  # plane-stress C applied to (xx, yy, xy engineering)
            return {"xx": Eb * (e["xx"] + nu * e["yy"]), "yy": Eb * (e["yy"] + nu * e["xx"]), "xy": Eb * (1 - nu) / 2 * e["xy"]}

        s1, s3 = stress(k1), stress(k3)
        M = {k: I2 * s1[k] + I4 * s3[k] for k in s1}
        P = {k: I4 * s1[k] + I6 * s3[k] for k in s1}
        gx = px + _apply(ax.full["D0"], Iy, w)
        gy = py + _apply(Ix, ay.full["D0"], w)
        Z, Z3 = z[None, None, :], z[None, None, :] ** 3
        prof = {"sigma_x": Z * s1["xx"][..., None] + Z3 * s3["xx"][..., None],
                "sigma_y": Z * s1["yy"][..., None] + Z3 * s3["yy"][..., None],
                "tau_xy": Z * s1["xy"][..., None] + Z3 * s3["xy"][..., None]}
        shape = (1 - 4 * z ** 2 / t ** 2)[None, None, :]
        prof["tau_xz_kinematic"] = G * shape * gx[..., None]
        prof["tau_yz_kinematic"] = G * shape * gy[..., None]
        hx, hy = ax.h, ay.h
        d1x = np.gradient(s1["xx"], hx, axis=0) + np.gradient(s1["xy"], hy, axis=1)
        d3x = np.gradient(s3["xx"], hx, axis=0) + np.gradient(s3["xy"], hy, axis=1)
        d1y = np.gradient(s1["xy"], hx, axis=0) + np.gradient(s1["yy"], hy, axis=1)
        d3y = np.gradient(s3["xy"], hx, axis=0) + np.gradient(s3["yy"], hy, axis=1)
        a2 = ((z ** 2 - t ** 2 / 4) / 2)[None, None, :]
        a4 = ((z ** 4 - t ** 4 / 16) / 4)[None, None, :]
        prof["tau_xz_equilibrium"] = -(d1x[..., None] * a2 + d3x[..., None] * a4)
        prof["tau_yz_equilibrium"] = -(d1y[..., None] * a2 + d3y[..., None] * a4)
        out.update(Mx=M["xx"], My=M["yy"], Mxy=M["xy"], Px=P["xx"], Py=P["yy"], Pxy=P["xy"],
                   Qx=2 * t / 3 * G * gx, Qy=2 * t / 3 * G * gy, Rx=t ** 3 / 30 * G * gx, Ry=t ** 3 / 30 * G * gy)
    for k, v in prof.items():
        out["profile_" + k] = v
        out[k + "_top"] = v[..., 0]
        out[k + "_bottom"] = v[..., -1]
    return out


# SI scaling of the quantities computed with a = 1, E = 1, q = 1 (``run``): factor = q^i a^j / E^k
SCALE = {"x": (0, 1, 0), "y": (0, 1, 0), "z": (0, 1, 0), "w": (1, 1, 1), "psi_x": (1, 0, 1), "psi_y": (1, 0, 1),
         "Mx": (1, 2, 0), "My": (1, 2, 0), "Mxy": (1, 2, 0), "Qx": (1, 1, 0), "Qy": (1, 1, 0),
         "Px": (1, 4, 0), "Py": (1, 4, 0), "Pxy": (1, 4, 0), "Rx": (1, 3, 0), "Ry": (1, 3, 0)}


def scale_of(name, q, a, E):
    if name in SCALE:
        i, j, k = SCALE[name]
    else:  # stresses and profiles of stresses
        i, j, k = 1, 0, 0
    return q ** i * a ** j / E ** k
