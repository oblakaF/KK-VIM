"""Quasi-exact clamped strip in cylindrical bending, model ILY-INC-EXP (review R11, 8.1, 7). Reference; does not import kkvim.

Continuum problem (plane strain, w = w(x), 0 <= x <= l, w = w' = 0 at both ends, uniform q):
    (m)'' = q,  m = J(kappa^2) kappa = M(kappa),  kappa = w''.
By symmetry m(x) = q (x - l/2)^2 / 2 + C. M is odd and strictly increasing with sup |M| = M_inf = c_J (sqrt 3 / 8) sigma_s t^2
(review 7), so kappa(x) = M^{-1}(m(x)) exists while |m| < M_inf. The constant C follows from w'(l) - w'(0) = int_0^l kappa dx = 0, and
    w(l/2) = int_0^{l/2} (l/2 - xi) kappa(xi) dxi        (w(0) = w'(0) = 0).
The limit load of the strip is q_c l^2 = 16 M_inf (q_c-bar = 2 sqrt(3) c_J beta, beta = e_s l^2 / t^2).

Implementation (own code, independent of kkvim.nonlinear): M(kappa) = c_J kappa int_{-t/2}^{t/2} E_s(e_i(z)) z^2 dz with
e_i = 2|z||kappa|/sqrt 3 by Gauss-Legendre quadrature of the thickness integral (not the closed form of the solver), M^{-1} by
bracketed root finding (brentq), the x integrals by Gauss-Legendre, C by brentq. In the linear limit w(l/2) = q l^4 / (384 J_0).
"""

import math

import numpy as np
from scipy.optimize import brentq

C_J = 4.0 / 3.0
_GZ, _GW = np.polynomial.legendre.leggauss(160)


def secant_modulus(e, sigma_s, e_s):
    x = np.asarray(e, dtype=float) / e_s
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(x < 1e-6, 1.0 - x / 2.0 + x * x / 6.0, -np.expm1(-x) / np.where(x == 0.0, 1.0, x))
    return sigma_s / e_s * ratio


def moment(kappa, t, sigma_s, e_s, c_J=C_J):
    """M(kappa) by Gauss-Legendre on z in [0, t/2] (the integrand is even in z)."""
    z = 0.25 * t * (_GZ + 1.0)
    wz = 0.25 * t * _GW
    e = 2.0 * z * abs(kappa) / math.sqrt(3.0)
    return c_J * kappa * 2.0 * float(np.sum(wz * secant_modulus(e, sigma_s, e_s) * z * z))


def moment_limit(t, sigma_s, c_J=C_J):
    return c_J * math.sqrt(3.0) / 8.0 * sigma_s * t * t


def limit_load(span, t, sigma_s, c_J=C_J):
    return 16.0 * moment_limit(t, sigma_s, c_J) / (span * span)


def curvature_of_moment(m, t, sigma_s, e_s, c_J=C_J):
    if m == 0.0:
        return 0.0
    limit = moment_limit(t, sigma_s, c_J)
    if abs(m) >= limit:
        raise ValueError(f"|m| = {abs(m)!r} не меньше предельного момента {limit!r}: нагрузка выше предельной для полосы")
    J0 = c_J * sigma_s / e_s * t**3 / 12.0
    hi = abs(m) / J0
    while moment(hi, t, sigma_s, e_s, c_J) < abs(m):
        hi *= 2.0
    k = brentq(lambda kap: moment(kap, t, sigma_s, e_s, c_J) - abs(m), 0.0, hi, xtol=1e-300, rtol=8.9e-16, maxiter=500)
    return math.copysign(k, m)


def centre_deflection(span, t, sigma_s, e_s, q, c_J=C_J, points=96) -> dict:
    """w(l/2) of the clamped strip and the constant C of m(x); ``points`` Gauss nodes on each half [0, l/2]."""
    if q >= limit_load(span, t, sigma_s, c_J):
        raise ValueError("нагрузка не ниже предельной нагрузки полосы q_c")
    gx, gw = np.polynomial.legendre.leggauss(points)
    half = span / 2.0

    def nodes(C):
        """Gauss nodes on [0, l/2], split at the zero x0 of m(x): J depends on |kappa|, so M(kappa) = J_0 kappa - c kappa|kappa| + ...
        is not analytic at kappa = 0, and the integrand loses smoothness there (one Gauss rule over it converges only algebraically)."""
        cuts = [0.0, half]
        if C < 0.0 and -2.0 * C / q < half * half:
            cuts.insert(1, half - math.sqrt(-2.0 * C / q))
        xs, ws = [], []
        for lo_, hi_ in zip(cuts[:-1], cuts[1:]):
            xs.append(lo_ + 0.5 * (hi_ - lo_) * (gx + 1.0))
            ws.append(0.5 * (hi_ - lo_) * gw)
        return np.concatenate(xs), np.concatenate(ws)

    def kappas(C, xs):
        return np.array([curvature_of_moment(q * (x - half) ** 2 / 2.0 + C, t, sigma_s, e_s, c_J) for x in xs])

    def slope_change(C):
        xs, ws = nodes(C)
        return 2.0 * float(np.sum(ws * kappas(C, xs)))  # symmetric: int_0^l = 2 int_0^{l/2}

    limit = moment_limit(t, sigma_s, c_J)
    lo = -limit * (1.0 - 1e-15)
    hi = limit * (1.0 - 1e-15) - q * half * half / 2.0
    C = brentq(slope_change, lo, hi, xtol=1e-300, rtol=8.9e-16, maxiter=500)
    xs, ws = nodes(C)
    k = kappas(C, xs)
    w_centre = float(np.sum(ws * (half - xs) * k))
    return {"w_centre": w_centre, "C": C, "M_inf": limit, "q_c": limit_load(span, t, sigma_s, c_J), "points": points}
