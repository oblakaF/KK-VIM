"""Independent Navier references of the hard simply supported (SSH) plate for R8 (FSDT), R9 (TSDT) and Kirchhoff (D-072).

Does not import kkvim. Per mode (m, n odd for the uniform load, q_mn = 16 q/(m n pi^2); a single (1, 1) mode for the sinusoidal
load) the amplitudes psi_x = X cos(al x) sin(be y), psi_y = Y sin cos, w = W sin sin minimise the continuous energy of the
theory (review R8 3.8, R9 3.9 — own derivation of this module):

- Kirchhoff W = q_mn / (D l^4); FSDT closed form W = q_mn [1/(D l^4) + 1/(S l^2)] (review R8 3.8) and the same 3 x 3 energy
  system (used for moments);
- TSDT: 3 x 3 from t^3 Eb [17/315 k1.Ck1 - 8/315 k1.C kw + 1/252 kw.C kw] + 8/15 G t |gamma|^2 (review R9 3.4).

Reviewed values (rv89 [B1], [B2]): FSDT 100 w D/(q a^4) = 0.4904311, 0.4272842, 0.4114975, 0.4064458 (a/t = 5, 10, 20, 100);
L-068 table 1 (TSDT, w h^3 E/(q a^4)): 0.0535, 0.0467, 0.0444 | 0.1248, 0.1142, 0.1106 (b/a = 1 | 2; a/h = 5, 10, 100).
"""

import math

import numpy as np

K11, K1W, KWW, KS = 17 / 315, -8 / 315, 1 / 252, 8 / 15


def modes(M, load):
    if load == "sin":
        yield 1, 1, 1.0
        return
    if load != "uniform":
        raise ValueError(load)
    for m in range(1, M + 1, 2):
        for n in range(1, M + 1, 2):
            yield m, n, 16.0 / (math.pi ** 2 * m * n)


def mode_matrix(theory, al, be, t, E, nu, kappa2):
    """Energy matrix of one mode in (X, Y, W) (common factor 1/4 of the products dropped) and the strain amplitude maps."""
    G, Eb = E / (2 * (1 + nu)), E / (1 - nu ** 2)
    k1 = np.array([[-al, 0, 0], [0, -be, 0], [be, al, 0]], float)
    kw = np.array([[0, 0, -al * al], [0, 0, -be * be], [0, 0, 2 * al * be]], float)
    g = np.array([[1, 0, al], [0, 1, be]], float)
    C = Eb * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    if theory == "fsdt":
        Kb = t ** 3 / 12 * k1.T @ C @ k1
        Ks = kappa2 * G * t * g.T @ g
    elif theory == "tsdt":
        Kb = t ** 3 * (K11 * k1.T @ C @ k1 + K1W / 2 * (k1.T @ C @ kw + kw.T @ C @ k1) + KWW * kw.T @ C @ kw)
        Ks = KS * G * t * g.T @ g
    else:
        raise ValueError(theory)
    return Kb + Ks, k1, kw, g, C


def solve(theory, a=1.0, b=1.0, t=0.1, E=1.0, nu=0.3, q=1.0, kappa2=5 / 6, M=199, load="uniform", point=None):
    """Values at ``point`` (default centre): w, M_x, M_y; Q_x at (0, y_point). Kirchhoff: w and moments only."""
    xs, ys = (a / 2, b / 2) if point is None else point
    G = E / (2 * (1 + nu))
    D = E * t ** 3 / (12 * (1 - nu ** 2))
    out = {"w": 0.0, "Mx": 0.0, "My": 0.0, "Qx_edge": 0.0}
    c1 = 4 / (3 * t ** 2)
    I2, I4 = t ** 3 / 12, t ** 5 / 80
    for m, n, qmn in modes(M, load):
        al, be = m * math.pi / a, n * math.pi / b
        ss = math.sin(al * xs) * math.sin(be * ys)
        l2 = al * al + be * be
        if theory == "kirch":
            W = q * qmn / (D * l2 * l2)
            out["w"] += W * ss
            out["Mx"] += D * (al * al + nu * be * be) * W * ss
            out["My"] += D * (be * be + nu * al * al) * W * ss
            continue
        A, k1, kw, g, C = mode_matrix(theory, al, be, t, E, nu, kappa2)
        amp = np.linalg.solve(A, np.array([0.0, 0.0, q * qmn]))
        e1, ew = k1 @ amp, kw @ amp
        if theory == "fsdt":
            Mamp = C @ (I2 * e1)
            Qamp = kappa2 * G * t * (g @ amp)
        else:
            Mamp = C @ (I2 * e1 + I4 * (-c1) * (e1 + ew))
            Qamp = 2 * t / 3 * G * (g @ amp)
        out["w"] += amp[2] * ss
        out["Mx"] += Mamp[0] * ss  # xx and yy strains of the mode are (amplitude) * sin sin
        out["My"] += Mamp[1] * ss
        out["Qx_edge"] += Qamp[0] * math.sin(be * ys)  # gamma_x ~ cos(al x) sin(be y); cos(0) = 1
    out["w_bar"] = out["w"] * D / (q * a ** 4)
    out["M_bar_x"] = out["Mx"] / (q * a ** 2)
    out["meta"] = {"theory": theory, "bc": "SSH", "load": load, "M": M, "kappa2": kappa2 if theory == "fsdt" else None,
                   "point": [xs, ys], "source": "own Navier series (review R8 3.8, R9 3.9)", "normalisation": "w_bar = w D/(q a^4)"}
    return out


def closed_form_fsdt(a, b, t, E, nu, q, kappa2, M=199):
    """Centre deflection of FSDT from the closed form of review R8 3.8 (check of ``solve``)."""
    G = E / (2 * (1 + nu))
    D = E * t ** 3 / (12 * (1 - nu ** 2))
    S = kappa2 * G * t
    w = 0.0
    for m, n, qmn in modes(M, "uniform"):
        al, be = m * math.pi / a, n * math.pi / b
        l2 = al * al + be * be
        w += q * qmn * (1 / (D * l2 * l2) + 1 / (S * l2)) * math.sin(al * a / 2) * math.sin(be * b / 2)
    return w
