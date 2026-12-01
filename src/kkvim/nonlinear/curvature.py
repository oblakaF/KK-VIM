"""Curvatures, the invariant P and the strain intensity of variant E (review R11, 5.2; contract 9.1). Level B.

For w on the inner nodes (array m_x x m_y, axis 0 = x):
- kx = w_xx, ky = w_yy at the nodes (hat-L of ``grid``, the reflection at the clamped edge — variant A of R6);
- kxy = w_xy on the cells (Dp_x Dp_y);
- P_n at the nodes with kxy averaged over the adjacent cells (4 inside, 2 on an edge, 1 at a corner);
- P_c on the cells with kx, ky averaged over the four corner nodes;
- P = kx^2 + kx ky + ky^2 + kxy^2 (from e_i of Ilyushin (4.125) at eps_z = -(eps_x + eps_y); review K-5).
Signs of the curvatures do not enter J (P is quadratic); moments use kx = w_xx (L-107 convention, review 3).
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Curvatures:
    kx: np.ndarray  # nodes (n_x+1, n_y+1) [1/m]
    ky: np.ndarray  # nodes
    kxy_cells: np.ndarray  # cells (n_x, n_y)
    kxy: np.ndarray  # nodes: averaged over the adjacent cells
    P_nodes: np.ndarray  # [1/m^2]
    P_cells: np.ndarray


def node_average_of_cells(c: np.ndarray) -> np.ndarray:
    nx, ny = c.shape
    acc = np.zeros((nx + 1, ny + 1))
    cnt = np.zeros((nx + 1, ny + 1))
    for di in (0, 1):
        for dj in (0, 1):
            acc[di:di + nx, dj:dj + ny] += c
            cnt[di:di + nx, dj:dj + ny] += 1.0
    return acc / cnt


def cell_average_of_nodes(f: np.ndarray) -> np.ndarray:
    return 0.25 * (f[:-1, :-1] + f[1:, :-1] + f[:-1, 1:] + f[1:, 1:])


def curvatures(w_inner: np.ndarray, ax, ay) -> Curvatures:
    """Variant E curvatures of the inner field ``w_inner`` (m_x x m_y)."""
    kx = np.asarray(ax.K @ w_inner @ ay.S.T.toarray())
    ky = np.asarray(ax.S @ (ay.K @ w_inner.T).T)
    kxy_c = np.asarray(ax.Dp @ w_inner @ ay.Dp.T.toarray())
    kxy_n = node_average_of_cells(kxy_c)
    P_n = kx * kx + kx * ky + ky * ky + kxy_n * kxy_n
    akx, aky = cell_average_of_nodes(kx), cell_average_of_nodes(ky)
    P_c = akx * akx + akx * aky + aky * aky + kxy_c * kxy_c
    return Curvatures(kx, ky, kxy_c, kxy_n, P_n, P_c)


def curvatures_of_factors(X: np.ndarray, Y: np.ndarray, ax, ay) -> Curvatures:
    """The same for w = X ⊗ Y, through the one-dimensional operators (identical values, no m_x x m_y product needed)."""
    KX, SX, DX = ax.K @ X, ax.S @ X, ax.Dp @ X
    KY, SY, DY = ay.K @ Y, ay.S @ Y, ay.Dp @ Y
    kx, ky, kxy_c = np.outer(KX, SY), np.outer(SX, KY), np.outer(DX, DY)
    kxy_n = node_average_of_cells(kxy_c)
    P_n = kx * kx + kx * ky + ky * ky + kxy_n * kxy_n
    akx, aky = cell_average_of_nodes(kx), cell_average_of_nodes(ky)
    P_c = akx * akx + akx * aky + aky * aky + kxy_c * kxy_c
    return Curvatures(kx, ky, kxy_c, kxy_n, P_n, P_c)


def e_max(c: Curvatures, t: float) -> float:
    """The largest e_i over the nodes, the cells and the thickness: (t / sqrt 3) sqrt(max P) at z = +-t/2."""
    return t / math.sqrt(3.0) * math.sqrt(max(float(np.max(c.P_nodes)), float(np.max(c.P_cells)), 0.0))
