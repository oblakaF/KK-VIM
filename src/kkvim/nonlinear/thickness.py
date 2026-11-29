"""Through-thickness integration: the variable bending stiffness J(P) (review R11, 3, 4; Ilyushin (4.125), (4.127')).

Strain intensity at a distance z from the middle surface (incompressible, no stretching of the middle surface, Ilyushin (4.125);
review K-5):  e_i(z) = (2 |z| / sqrt 3) sqrt(P),  P = kx^2 + kx ky + ky^2 + kxy^2,  kx = w_xx, ky = w_yy, kxy = w_xy.

Stiffness (Ilyushin (4.127'), J = (4/3) J_3, with c_J = 4/3; review 3, row J — project's closed form, own derivation):

    J(P) = c_J * int_{-t/2}^{t/2} E_s(e_i(z)) z^2 dz = c_J E_0 (t^3 / 4) N(y) / y^3,
    y = t sqrt(P) / (sqrt 3 e_s)   (= e_i(t/2) / e_s),     N(y) = y^2/2 - 1 + (1 + y) e^-y.

Derivation: with u = c z / e_s, c = 2 sqrt(P)/sqrt 3:  2 c_J E_0 (e_s/c)^3 int_0^y (1 - e^-u) u du and int_0^y (u - u e^-u) du = N(y).
N(y)/y^3 = sum_{k>=3} (-1)^(k+1) (k - 1) y^(k-3) / k! = 1/3 - y/8 + y^2/30 - ...  (y < 1: series, else the closed form);
J(0) = c_J E_0 t^3 / 12 (= E_0 t^3 / 9 = D at nu = 1/2 for c_J = 4/3; review 5.1).

Moment limits (review 7): cylindrical bending sup M = c_J (sqrt 3 / 8) sigma_s t^2; biaxial M_0 = sigma_s t^2 / 4.
"""

import math

import numpy as np

C_J = 4.0 / 3.0  # OD-1: the only stiffness factor of ILY-INC-EXP (c_J = 1 is the blocked V-82 mode, not offered)
SERIES_Y = 1.0  # series below, closed form from here (level V: the closed form loses < 2 digits at y >= 1)
_COEFFS = tuple((-1) ** (k + 1) * (k - 1) / math.factorial(k) for k in range(3, 34))  # truncation at y < 1: < 33/34! < 1e-36


def n_over_y3(y):
    """N(y) / y^3 for y >= 0 (= 1/3 at y = 0)."""
    y = np.asarray(y, dtype=float)
    out = np.empty_like(y)
    small = y < SERIES_Y
    ys = y[small]
    acc = np.zeros_like(ys)
    for c in reversed(_COEFFS):  # Horner in y
        acc = acc * ys + c
    out[small] = acc
    yl = y[~small]
    out[~small] = (0.5 * yl * yl - 1.0 + (1.0 + yl) * np.exp(-yl)) / (yl * yl * yl)
    return out


def y_of_P(P, t: float, e_s: float):
    """y = e_i(z = t/2) / e_s = t sqrt(P) / (sqrt 3 e_s)."""
    return t * np.sqrt(np.maximum(np.asarray(P, dtype=float), 0.0)) / (math.sqrt(3.0) * e_s)


def stiffness(P, t: float, law, c_J: float = C_J):
    """J(P) [N·m] of the law ``law`` (``material.ExpLaw``) and thickness t [m]."""
    return c_J * law.E0 * t**3 / 4.0 * n_over_y3(y_of_P(P, t, law.e_s))


def elastic_stiffness(t: float, law, c_J: float = C_J) -> float:
    """J_0 = J(0) = c_J E_0 t^3 / 12."""
    return c_J * law.E0 * t**3 / 12.0


def strain_intensity(P, z, law=None):
    """e_i(z) = (2 |z| / sqrt 3) sqrt(P)."""
    return 2.0 * np.abs(z) / math.sqrt(3.0) * np.sqrt(np.maximum(np.asarray(P, dtype=float), 0.0))


def moment_limit_cylindrical(sigma_s: float, t: float, c_J: float = C_J) -> float:
    """sup M of cylindrical bending (kx only): c_J sqrt(3)/8 sigma_s t^2 (= sigma_s t^2 / (2 sqrt 3) at c_J = 4/3)."""
    return c_J * math.sqrt(3.0) / 8.0 * sigma_s * t * t


def moment_limit_biaxial(sigma_s: float, t: float) -> float:
    """M_0 of the open Mises ellipse M1^2 - M1 M2 + M2^2 + 3 M12^2 < M0^2 (review 7)."""
    return sigma_s * t * t / 4.0


def strip_limit_load(sigma_s: float, t: float, span: float, c_J: float = C_J) -> float:
    """q_c of the clamped strip (plane strain): q_c l^2 = 16 M_inf (review 7). For the plate a lower bound only (BK-3)."""
    return 16.0 * moment_limit_cylindrical(sigma_s, t, c_J) / (span * span)
