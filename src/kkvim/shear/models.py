"""Model-specific parts of R8 (FSDT) and R9 (TSDT): material constants, boundary conditions per field, energy terms.

Every term is ``(c, P, Q)``: its energy is 1/2 c <B_P u, B_Q u>_W, where P and Q list ``(field, op_x, op_y, factor)``
(``kkvim.shear.energy``). The terms are exactly the reviewed discrete energies:

- R8 «staggered» scheme [review R8, 6.2]: bending D[<Dp_x psi_x (x) V>^2 + <V (x) Dp_y psi_y>^2] + 2 nu D <Dp_x(x)A psi_x,
  A(x)Dp_y psi_y> + D(1-nu)/2 <A(x)Dp_y psi_x + Dp_x(x)A psi_y>^2; shear S <A_x psi_x (x) V + Dp_x w (x) V>^2 + S <V (x) A_y psi_y +
  V (x) Dp_y w>^2, S = kappa^2 G t (review R8, 3.2-3.3; L-063 [19]).
- R9 scheme B [review R9, 5.1]: t^3 Eb [17/315 k1.Ck1 - 8/315 k1.C kw + 1/252 kw.C kw] + 8/15 G t |gamma|^2 (review R9, 3.4),
  k1_xx = D0_x psi_x, kw_xx = K_x w, gamma = (psi_x + D0_x w, ...) at nodes; k1_xy = A(x)Dp psi_x + Dp(x)A psi_y and
  kw_xy = 2 Dp(x)Dp w on cells.

Boundary roles (review R8 3.6, R9 3.6 and 5.1): for an edge x = const, psi_x is the normal rotation (role n) and psi_y the
tangential one (role s). Entry = (Dirichlet, ghost rule of D0/K).
"""

from fractions import Fraction

FIELDS = ("w", "px", "py")
ROLE = {"w": ("w", "w"), "px": ("n", "s"), "py": ("s", "n")}  # (role along x, role along y)

BC_ROLES = {
    ("fsdt", "SSH"): {"w": (True, "odd"), "n": (False, "odd"), "s": (True, "odd")},   # w = psi_s = 0, M_n = 0 natural
    ("fsdt", "CC"): {"w": (True, "odd"), "n": (True, "odd"), "s": (True, "odd")},     # w = psi_n = psi_s = 0 (III.58)
    ("tsdt", "SSH"): {"w": (True, "odd"), "n": (False, "even"), "s": (True, "odd")},  # w = psi_s = 0; M_n = P_n = 0
    ("tsdt", "CC"): {"w": (True, "even"), "n": (True, "odd"), "s": (True, "odd")},    # w = dw/dn = psi_n = psi_s = 0
}
BCS = ("SSH", "CC")

# Thickness integration of the TSDT energy (review R9 3.4, exact rationals; I2 = t^3/12, I4 = t^5/80, I6 = t^7/448, c1 = 4/(3t^2)).
TSDT_K11 = Fraction(17, 315)
TSDT_K1W = Fraction(-8, 315)
TSDT_KWW = Fraction(1, 252)
TSDT_SHEAR = Fraction(8, 15)


def thickness_coefficients():
    """The four coefficients recomputed from the moments of z (unit thickness) as exact fractions."""
    I2, I4, I6 = Fraction(1, 12), Fraction(1, 80), Fraction(1, 448)
    c1 = Fraction(4, 3)
    return {"k1k1": I2 - 2 * c1 * I4 + c1 ** 2 * I6, "k1kw": -2 * c1 * I4 + 2 * c1 ** 2 * I6, "kwkw": c1 ** 2 * I6,
            "shear": 1 - 6 * c1 * I2 + 9 * c1 ** 2 * I4}


def constants(E, nu, t, kappa2=None):
    G = E / (2.0 * (1.0 + nu))
    Eb = E / (1.0 - nu ** 2)
    D = E * t ** 3 / (12.0 * (1.0 - nu ** 2))
    out = {"G": G, "Eb": Eb, "D": D}
    if kappa2 is not None:
        out["S"] = kappa2 * G * t
    return out


def terms(theory, E, nu, t, kappa2=None):
    k = constants(E, nu, t, kappa2)
    D, G, Eb = k["D"], k["G"], k["Eb"]
    if theory == "fsdt":
        S = k["S"]
        exx = [("px", "Dp", "V", 1.0)]
        eyy = [("py", "V", "Dp", 1.0)]
        exxc = [("px", "Dp", "A", 1.0)]
        eyyc = [("py", "A", "Dp", 1.0)]
        exy = [("px", "A", "Dp", 1.0), ("py", "Dp", "A", 1.0)]
        gx = [("px", "A", "V", 1.0), ("w", "Dp", "V", 1.0)]
        gy = [("py", "V", "A", 1.0), ("w", "V", "Dp", 1.0)]
        return [(D, exx, exx), (D, eyy, eyy), (2.0 * nu * D, exxc, eyyc), (D * (1.0 - nu) / 2.0, exy, exy),
                (S, gx, gx), (S, gy, gy)]
    if theory == "tsdt":
        k1 = {"xx": [("px", "D0", "V", 1.0)], "yy": [("py", "V", "D0", 1.0)],
              "xy": [("px", "A", "Dp", 1.0), ("py", "Dp", "A", 1.0)]}
        kw = {"xx": [("w", "K", "V", 1.0)], "yy": [("w", "V", "K", 1.0)], "xy": [("w", "Dp", "Dp", 2.0)]}
        out = []
        for c, P, Q in ((float(TSDT_K11), k1, k1), (float(TSDT_K1W), k1, kw), (float(TSDT_KWW), kw, kw)):
            s = t ** 3 * c * Eb
            out += [(s, P["xx"], Q["xx"]), (s, P["yy"], Q["yy"]), (s * nu, P["xx"], Q["yy"]), (s * nu, P["yy"], Q["xx"]),
                    (s * (1.0 - nu) / 2.0, P["xy"], Q["xy"])]
        S = float(TSDT_SHEAR) * G * t
        gx = [("px", "V", "V", 1.0), ("w", "D0", "V", 1.0)]
        gy = [("py", "V", "V", 1.0), ("w", "V", "D0", 1.0)]
        return out + [(S, gx, gx), (S, gy, gy)]
    raise ValueError(f"theory {theory!r}")
