"""Independent 3D elasticity reference of the simply supported plate (D-072): Navier modes in x, y, exact propagation in z.

Does not import kkvim. Lateral faces: sigma_x = v = w = 0 (x = 0, a) and sigma_y = u = w = 0 (y = 0, b) — the SS conditions of
L-035 (7) and L-040; isotropic linear elasticity. For a mode u = U(z) cos(al x) sin(be y), v = V(z) sin cos, w = W(z) sin sin the
Navier equations are a linear system Y' = A Y of order 6 (Y = U, V, W, U', V', W'); it is propagated exactly by the matrix
exponential over sub-layers and solved by multiple shooting (the method of review R8 7.3, rv89_3d; own code). Load: pressure
q_mn on the top face z = -t/2 (z downward), bottom face free. Returned: the mid-plane deflection at the centre.

Reviewed values (L-035, uniform, G w/(c q0), c = t/2): 5522.5 / 356.9 / 96.801 for c/a = 0.05 / 0.10 / 0.14; rv89_3d:
w D/(q a^4) = 5.2149730e-3, 4.8034716e-3, 4.2487797e-3, 4.1090315e-3 (a/t = 4, 5, 10, 20). Domain of this reference: the review
records the a/t <= 20 boundary of the 3D checks (review R8 8, B3); it is used here for a/t in [2, 20].
"""

import math

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

A_OVER_T_MIN, A_OVER_T_MAX = 2.0, 20.0


def mode(E, nu, t, al, be, qmn, kdz=0.4):
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    lm = lam + mu
    k2 = al * al + be * be
    A = np.zeros((6, 6))
    A[0, 3] = A[1, 4] = A[2, 5] = 1.0
    A[3, 0] = (mu * k2 + lm * al * al) / mu
    A[3, 1] = lm * al * be / mu
    A[3, 5] = -lm * al / mu
    A[4, 0] = lm * al * be / mu
    A[4, 1] = (mu * k2 + lm * be * be) / mu
    A[4, 5] = -lm * be / mu
    A[5, 2] = mu * k2 / (lam + 2 * mu)
    A[5, 3] = lm * al / (lam + 2 * mu)
    A[5, 4] = lm * be / (lam + 2 * mu)
    L = max(2, 2 * int(math.ceil(math.sqrt(k2) * t / kdz / 2)))
    dz = t / L
    Ex = sla.expm(A * dz)
    n = 6 * (L + 1)
    j = np.arange(L)
    rows_i = (6 * j[:, None] + np.arange(6)[None, :]).ravel()                       # continuity rows Y_{j+1} - Ex Y_j = 0
    r_id, c_id = rows_i, (6 * (j[:, None] + 1) + np.arange(6)[None, :]).ravel()
    rr = np.repeat(rows_i, 6)
    cc = (6 * j[:, None, None] + np.arange(6)[None, None, :] + 0 * np.arange(6)[None, :, None]).ravel()
    vv = -np.tile(Ex.ravel(), L)
    rows, cols, vals = [r_id, rr], [c_id, cc], [np.ones(r_id.size), vv]
    rhs = np.zeros(n)
    r = 6 * L
    entries = []  # (row, column, value) of the face conditions
    for jj, szz in ((0, -qmn), (L, 0.0)):
        b0 = 6 * jj
        entries += [(r, b0 + 3, mu), (r, b0 + 2, mu * al)]                       # tau_xz = mu (U' + al W) = 0
        entries += [(r + 1, b0 + 4, mu), (r + 1, b0 + 2, mu * be)]               # tau_yz = 0
        entries += [(r + 2, b0 + 0, -lam * al), (r + 2, b0 + 1, -lam * be), (r + 2, b0 + 5, lam + 2 * mu)]   # sigma_zz = given
        rhs[r + 2] = szz
        r += 3
    er, ec, ev = (np.array(v) for v in zip(*entries))
    rows.append(er)
    cols.append(ec)
    vals.append(ev)
    M = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    sol = spla.spsolve(M, rhs)
    return sol[2::6], L


def centre_deflection(a=1.0, b=1.0, t=0.1, E=1.0, nu=0.3, q=1.0, M=99, load="uniform"):
    w = 0.0
    if load == "sin":
        ms = [(1, 1, 1.0)]
    else:
        ms = [(m, n, 16.0 / (math.pi ** 2 * m * n)) for m in range(1, M + 1, 2) for n in range(1, M + 1, 2)]
    for m, n, qmn in ms:
        al, be = m * math.pi / a, n * math.pi / b
        W, L = mode(E, nu, t, al, be, q * qmn)
        w += W[L // 2] * math.sin(al * a / 2) * math.sin(be * b / 2)
    D = E * t ** 3 / (12 * (1 - nu ** 2))
    return {"w": w, "w_bar": w * D / (q * a ** 4),
            "meta": {"theory": "3D elasticity", "bc": "SS (sigma_n = u_s = w = 0 on the lateral faces)", "load": load, "M": M,
                     "point": [a / 2, b / 2, 0.0], "source": "own Navier x exact z propagation (method of rv89_3d)",
                     "normalisation": "w_bar = w D/(q a^4), mid-plane", "domain_a_over_t": [A_OVER_T_MIN, A_OVER_T_MAX]}}
