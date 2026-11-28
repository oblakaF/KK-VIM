"""Exponential law of P82 (A12) and its moduli (review R11, 3.1, 3.2). Level: author's input law / project derivation.

    sigma_i(e) = sigma_s (1 - exp(-x)),  x = e / e_s,  sigma_s > 0, e_s > 0
    E_0 = d sigma_i / d e at 0 = sigma_s / e_s  (exact initial slope; = E_s(0+))
    E_s(e) = sigma_i / e = E_0 (1 - exp(-x)) / x       (secant; series 1 - x/2 + x^2/6 - x^3/24 at x < 1e-4)
    E_t(e) = d sigma_i / d e = E_0 exp(-x)            (tangent)
    0 < E_t <= E_s <= E_0 for every x >= 0  (E_t <= E_s  <=>  (1 + x) e^-x <= 1)

Ilyushin's function at a given E (review 3.2): omega = 1 - E_s / E, omega + omega' e = 1 - E_t / E. The project hypothesis H-E
(OD-2) takes E := sigma_s / e_s = E_0; it is a diagnostic of the theorem of P82 (lambda < 1/2), never a stopping criterion.
"""

import math

import numpy as np

SERIES_X = 1e-4  # below it the secant uses its series: the truncation x^4/120 < 1e-17 relative (< u), engineering choice (level V)


class MaterialInputError(ValueError):
    """sigma_s or e_s is not a finite positive number."""


class ExpLaw:
    """sigma_i = sigma_s (1 - exp(-e_i / e_s)); all functions are vectorized over e >= 0."""

    def __init__(self, sigma_s, e_s):
        for name, value in (("sigma_s", sigma_s), ("e_s", e_s)):
            if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not math.isfinite(value) \
                    or value <= 0:
                raise MaterialInputError(f"{name} должно быть конечным и положительным, получено {value!r}")
        self.sigma_s = float(sigma_s)
        self.e_s = float(e_s)

    @property
    def E0(self) -> float:
        return self.sigma_s / self.e_s

    def sigma(self, e):
        return self.sigma_s * -np.expm1(-np.asarray(e, dtype=float) / self.e_s)

    def secant(self, e):
        """E_s(e) = sigma_i(e) / e, with E_s(0) = E_0 (the zero-strain limit)."""
        x = np.asarray(e, dtype=float) / self.e_s
        return self.E0 * secant_ratio(x)

    def tangent(self, e):
        return self.E0 * np.exp(-np.asarray(e, dtype=float) / self.e_s)

    def omega(self, e, E=None):
        """Ilyushin's omega = 1 - E_s / E (H-E: E = E_0 by default)."""
        E = self.E0 if E is None else float(E)
        return 1.0 - self.secant(e) / E

    def omega_plus(self, e, E=None):
        """omega + omega' e = 1 - E_t / E (the quantity bounded by lambda in the theorem of P82, A8)."""
        E = self.E0 if E is None else float(E)
        return 1.0 - self.tangent(e) / E

    def lambda_he(self, e_max):
        """lambda_max = 1 - exp(-e_max / e_s) under H-E (review 6.1, item 11); diagnostic only."""
        return float(-math.expm1(-float(e_max) / self.e_s))


def secant_ratio(x):
    """(1 - exp(-x)) / x for x >= 0, = 1 at x = 0."""
    x = np.asarray(x, dtype=float)
    small = x < SERIES_X
    out = np.empty_like(x)
    xs = x[small]
    out[small] = 1.0 - xs / 2.0 + xs * xs / 6.0 - xs * xs * xs / 24.0
    xl = x[~small]
    out[~small] = -np.expm1(-xl) / xl
    return out
