"""SSSS full-discrete worker of the GUI: one isolated process computes the full two-dimensional finite-difference solution of a
simply supported (SSSS) plate on the grid of the run (task KK-VIM-LIVE-LINEAR-COMPARISON-01).

The GUI (``kkvim_gui``) never imports this package or ``kkvim_reference``: it starts ``python -I -m kkvim_ssss_fd_worker`` as a
separate process (``kkvim_gui.backend.d2_job``, the same job machinery as the CCCC D2 worker) and exchanges JSON only. This
package imports ``kkvim_reference`` and the standard library; it never imports ``kkvim`` (the KK-VIM solver) or ``kkvim_gui``
(tests/test_gui_independence.py). It therefore never sees a KK-VIM field: it receives only the physical input and the grid.

Reference (unchanged, used through its public API; D-046, R4_NUMERICAL_SPEC 2.1, docs/R4_REFERENCE_PREQUALIFICATION.qa-report.md):

- ``kkvim_reference.navier.flexural_rigidity(E, t, nu)`` — D = E t^3 / (12 (1 - nu^2)) [L-107, eq. (3), p. 16];
- ``kkvim_reference.r4_spectral_control.SpectralGrid(a, b, n_x, n_y, q, D)`` — the accepted SSSS discrete functional
  Pi_h(w) = 1/2 D h_x h_y |Delta_h w|^2 - q h_x h_y sum w, Delta_h = L_x (x) I + I (x) L_y with zero boundary values, in the
  basis of the discrete sine transform; ``w_star`` are the spectral coefficients of its exact minimiser omega_h, ``to_nodal``
  gives the nodal field, ``omega_energy`` gives Pi_h(omega_h); ``nodal_energy`` and ``nodal_laplacian`` assemble the same
  quantities node by node (the independent R2 path).

The SSSS full-discrete solution is NOT the CCCC scheme D2 (D-049.1: the SSSS boundary scheme is not carried over to CCCC and
vice versa). It solves the SAME discrete problem as KK-VIM SSSS on the same grid: KK-VIM - omega_h is the error of the finite-N
alternating approximation; omega_h - Navier (continuum) is the discretisation error. Agreement says nothing about the
continuum on its own, and nothing about other grids.

Residual (diagnostic): r = q - D Delta_h(Delta_h w) at the interior nodes, assembled node by node (no sine transform), scaled by
the rounding scale |q| + D |Delta_h|(|Delta_h| |w|); it checks the solution of the discrete equations, not the grid error.

Contract ``kkvim-ssss-fd-worker/1`` (one request per process):

    stdin  {"contract", "supports", "a", "b", "t", "E", "nu", "q", "n_x", "n_y"}          SI: m, Pa
    stdout {"contract", "state": "ok" | "out_of_scope" | "rejected" | "error", "reason", "inputs" (echo), "scheme", "method",
            "source", "problem", "D", "result", "timing", "runtime", "versions"}

Timing: ``import_s`` (NumPy and the reference), ``solve_s`` (SpectralGrid: DST matrices, eigenvalues, w_star, then to_nodal),
``check_s`` (energies and the nodal residual), ``post_s`` (centre, extrema, lists), ``worker_s`` (entry of main to the end of
the computation). One execution, an observation.
"""

import time

CONTRACT = "kkvim-ssss-fd-worker/1"
SCHEME = "SSSS_FULL_DISCRETE"
INPUT_KEYS = ("a", "b", "t", "E", "nu", "q")
GRID_KEYS = ("n_x", "n_y")
SUPPORTS = "SSSS"
MAX_N = 1280  # the largest grid of the R4 study (family I); a larger one is refused without a computation
MAX_UNKNOWNS = (1280 - 1) * (256 - 1)  # the same engineering bound of the GUI as the D2 worker
METHOD = ("kkvim_reference.r4_spectral_control.SpectralGrid(a, b, n_x, n_y, q, D): omega_h = to_nodal(w_star), "
          "Pi_h(omega_h) = omega_energy(); D = kkvim_reference.navier.flexural_rigidity(E, t, nu)")
SOURCE = ("QA reference of R4 (D-046; docs/R4_REFERENCE_PREQUALIFICATION.qa-report.md, sect. 2): exact minimiser of the accepted "
          "SSSS discrete functional Pi_h (R4_NUMERICAL_SPEC 2.1) in the discrete sine basis - the same discrete problem as "
          "KK-VIM SSSS on this grid; not the CCCC scheme D2 and not a check of the grid error")


def _float(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {value!r}")
    return float(value)


def _int(value, name):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    return value


def runtime() -> dict:
    import os
    import platform

    return {"python": platform.python_version(), "implementation": platform.python_implementation(),
            "platform": platform.platform(), "machine": platform.machine(), "processor": platform.processor(),
            "cpu_count": os.cpu_count()}


def _abs_laplacian(W, hx, hy):
    import numpy as np

    P = np.zeros((W.shape[0] + 2, W.shape[1] + 2))
    P[1:-1, 1:-1] = np.abs(W)
    return ((P[:-2, 1:-1] + 2.0 * P[1:-1, 1:-1] + P[2:, 1:-1]) / hx**2
            + (P[1:-1, :-2] + 2.0 * P[1:-1, 1:-1] + P[1:-1, 2:]) / hy**2)


def compute(request: dict, t_entry: float | None = None) -> dict:
    """Run the SSSS full-discrete solution for one request of the contract; never raises (the state names the outcome)."""
    t_entry = time.perf_counter() if t_entry is None else t_entry
    out = {"contract": CONTRACT, "state": "error", "reason": "", "inputs": request, "scheme": SCHEME, "method": METHOD,
           "source": SOURCE, "problem": None, "D": None, "result": None, "timing": {}, "runtime": runtime(), "versions": {}}
    try:
        if not isinstance(request, dict) or request.get("contract") != CONTRACT:
            raise TypeError(f"unknown contract {request.get('contract') if isinstance(request, dict) else request!r}")
        supports = request.get("supports")
        a, b, t, E, nu, q = (_float(request[key], key) for key in INPUT_KEYS)
        n_x, n_y = (_int(request[key], key) for key in GRID_KEYS)
    except (KeyError, TypeError) as exc:
        out.update(state="rejected", reason=f"invalid request: {exc}")
        return out
    if supports != SUPPORTS:
        out.update(state="rejected", reason=f"this worker solves the simply supported plate (SSSS: w = 0 and the discrete "
                                            f"moment condition on the boundary); supports {supports!r} are not computed by it")
        return out
    if n_x < 2 or n_y < 2:
        out.update(state="rejected", reason=f"grid {n_x} x {n_y}: at least 2 intervals in each direction")
        return out
    if max(n_x, n_y) > MAX_N or (n_x - 1) * (n_y - 1) > MAX_UNKNOWNS:
        out.update(state="out_of_scope", reason=f"grid {n_x} x {n_y} exceeds the engineering limit of the GUI (n <= {MAX_N}, "
                                                f"at most {MAX_UNKNOWNS} unknowns); not computed")
        return out
    t0 = time.perf_counter()
    try:
        import math

        import numpy as np

        from kkvim_reference import navier, r4_spectral_control as sc
    except Exception as exc:  # noqa: BLE001 - reported to the GUI as a failed reference, never as a value
        out.update(state="error", reason=f"reference not imported: {type(exc).__name__}: {exc}")
        return out
    t1 = time.perf_counter()
    out["timing"]["import_s"] = t1 - t0
    try:
        D = navier.flexural_rigidity(E, t, nu)
        t2 = time.perf_counter()
        grid = sc.SpectralGrid(a, b, n_x, n_y, q, D)
        W = grid.to_nodal(grid.w_star)
        t3 = time.perf_counter()
    except ValueError as exc:
        out.update(state="rejected", reason=f"input not accepted by the reference: {exc}")
        return out
    except Exception as exc:  # noqa: BLE001
        out.update(state="error", reason=f"{type(exc).__name__}: {exc}")
        return out
    out["D"] = D
    out["problem"] = {"lx": a, "ly": b, "nx": n_x, "ny": n_y, "D": D, "q": q, "unknowns": (n_x - 1) * (n_y - 1)}
    try:
        hx, hy = grid.hx, grid.hy
        energy = grid.omega_energy()
        energy_nodal = sc.nodal_energy(W, hx, hy, q, D)
        lap = sc.nodal_laplacian(W, hx, hy)
        r = q - D * sc.nodal_laplacian(lap, hx, hy)
        scale = abs(q) + D * _abs_laplacian(_abs_laplacian(W, hx, hy), hx, hy)
        residual_rel = float(np.max(np.abs(r) / scale))
        t4 = time.perf_counter()
        field = np.zeros((n_x + 1, n_y + 1))
        field[1:-1, 1:-1] = W
        centre = float(field[n_x // 2, n_y // 2]) if n_x % 2 == 0 and n_y % 2 == 0 else None
        k = int(np.abs(field).argmax())
        i_max, j_max = divmod(k, n_y + 1)
        short = min(a, b)
        result = {
            "w_centre_m": centre,
            "centre": None if centre is None else {"i": n_x // 2, "j": n_y // 2},
            "centre_reason": "" if centre is not None else
            "the plate centre (a/2, b/2) is not a node of the grid (odd n_x or n_y): no centre value, nothing interpolated",
            "beta_a": None if centre is None else centre * D / (q * a ** 4),
            "alpha_short_side": None if centre is None else centre * D / (q * short ** 4),
            "short_side_m": short,
            "w_max_abs_node": {"i": i_max, "j": j_max, "w_m": float(field[i_max, j_max])},
            "energy_J": energy,
            "energy_nodal_J": energy_nodal,
            "energy_relative_difference": abs(energy - energy_nodal) / abs(energy) if energy else None,
            "residual_max_rel": residual_rel,
            "residual_max_abs_Pa": float(np.max(np.abs(r))),
            "field_m": field.tolist(),
        }
        if not (math.isfinite(energy) and np.all(np.isfinite(field))):
            raise ArithmeticError("non-finite field or energy")
        t5 = time.perf_counter()
    except Exception as exc:  # noqa: BLE001
        out.update(state="error", reason=f"{type(exc).__name__}: {exc}")
        return out
    out["timing"].update(solve_s=t3 - t2, check_s=t4 - t3, post_s=t5 - t4, worker_s=t5 - t_entry)
    out.update(state="ok", result=result)
    try:
        from importlib import metadata

        out["versions"] = {name: metadata.version(name) for name in ("kkvim", "numpy", "scipy")}
    except Exception:  # noqa: BLE001
        pass
    return out


def main() -> int:
    import json
    import sys

    t_entry = time.perf_counter()
    try:
        request = json.loads(sys.stdin.read())
    except ValueError as exc:
        request = {"contract": None, "error": str(exc)}
    answer = compute(request, t_entry)
    sys.stdout.write(json.dumps(answer, ensure_ascii=True))
    sys.stdout.flush()
    return 0
