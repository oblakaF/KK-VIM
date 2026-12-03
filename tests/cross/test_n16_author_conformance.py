"""Author conformance of the implemented KK-VIM routes, N = 1-6, SSSS and CCCC (task KK-VIM-N16-AUTHOR-CONFORMANCE-AND-SOLVER-CORRECTION-01).

The authors' operation (level A; P81 Def. 1, eq. (2), (3); P82 eq. (3), (4); D-004, D-044, D-045; MATH_SPEC Б.2-Б.4, C.3) is: with N fixed,
one set of N functions is given and ALL N functions of the other direction are found jointly from the variational condition; the next
half-step takes the set just found as the given one and changes direction (Y, X, Y, ...). Discretised by the accepted functionals
(level B: Pi_h, R4_NUMERICAL_SPEC 2.1; Pi_h^C, D-049.1) this is: the field after half-step s is the minimiser of the discrete energy of
the WHOLE plate over M_h(U) = {sum_j U_j (x) v_j}, U the given set.

Checked here for every completed half-step of every route, with an assembly that does not use the solvers:
  * SSSS: H = Delta_h^T Delta_h, Delta_h = L_x (x) I + I (x) L_y assembled in this file from the definition;
  * CCCC: H = kkvim_reference.r5_cccc_d2.energy_hessian (D1; independent reference accepted in Q1, D-051);
  * the projected system D P^T H P v = q P^T 1 is solved densely; the route's field must equal P v within rounding;
  * N independent scalar problems (diagonal coupling) give a DIFFERENT field: the coupling is active;
  * the bookkeeping: directions Y, X, Y, ..., N constant, the given set of s spans the solved set of s - 1, the first given set spans
    the start family (odd sines / sin(pi x / a) for SSSS, sin^2(i pi x / a) for CCCC).
The bound 64 gamma(n_x + n_y) cond(P^T H P) is a rounding bound of the same kind as the existing tests (tests/kkvim/test_coupled.py);
it is not a scientific tolerance and qualifies nothing.
"""

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from kkvim_reference.r5_cccc_d2 import D2Problem, energy_hessian

ROOT = Path(__file__).resolve().parents[2]
U = 2.0**-53


def gamma(m: int) -> float:
    return m * U / (1.0 - m * U)


def dirichlet_L(n: int, h: float):
    m = n - 1
    return sp.diags([np.ones(m - 1), -2.0 * np.ones(m), np.ones(m - 1)], [-1, 0, 1]) / h**2


def hessian(bc, a, b, nx, ny):
    if bc == "SSSS":
        lap = sp.kron(dirichlet_L(nx, a / nx), sp.identity(ny - 1)) + sp.kron(sp.identity(nx - 1), dirichlet_L(ny, b / ny))
        return (lap.T @ lap).tocsr()
    return energy_hessian(D2Problem(a, b, nx, ny)).tocsr()


def projected(H, fixed, direction, nx, ny, D, q):
    """(field of the coupled projected system, cond(K), field of the N independent scalar problems = the diagonal blocks of K only,
    relative size of the off-diagonal blocks of K)."""
    N, m = fixed.shape[1], (ny - 1 if direction == "Y" else nx - 1)
    P = np.kron(fixed, np.eye(ny - 1)) if direction == "Y" else np.kron(np.eye(nx - 1), fixed)
    K = D * (P.T @ np.asarray(H @ P))
    rhs = q * P.sum(axis=0)
    v = np.linalg.solve(K, rhs)
    # the unknown index is (j, k) = j m + k for a Y-half-step and k N + j for an X-half-step; block (i, j) couples set members i and j
    member = np.repeat(np.arange(N), m) if direction == "Y" else np.tile(np.arange(N), m)
    diagonal = np.where(member[:, None] == member[None, :], K, 0.0)
    alone = np.linalg.solve(diagonal, rhs)
    coupling = np.linalg.norm(K - diagonal) / np.linalg.norm(K)
    return (P @ v).reshape(nx - 1, ny - 1), np.linalg.cond(K), (P @ alone).reshape(nx - 1, ny - 1), coupling


def same_span(A, B) -> float:
    """||(I - Q_A Q_A^T) Q_B||_2: zero iff span(B) is in span(A) (A, B of equal column count)."""
    Qa, _ = np.linalg.qr(A)
    Qb, _ = np.linalg.qr(B)
    return float(np.linalg.norm(Qb - Qa @ (Qa.T @ Qb), 2))


def galerkin_residual_ok(H, given, direction, field, nx, ny, D, q) -> tuple:
    """The Galerkin equations of the half-step for the ROUTE's field, componentwise: r = P^T (q 1 - D H w) against the rounding scale
    s = |P|^T (|q| 1 + D |H| |w|). A backward-error bound (no cond(K)): 64 gamma(k) with k = n_x + n_y + 32 terms per entry. It is the
    rounding bound of evaluating r for the exact solution of the projected system, not a tolerance of the method."""
    w = field.ravel()
    P = np.kron(given, np.eye(ny - 1)) if direction == "Y" else np.kron(np.eye(nx - 1), given)
    r = P.T @ (q * np.ones_like(w) - D * (H @ w))
    s = np.abs(P).T @ (abs(q) * np.ones_like(w) + D * (abs(H) @ np.abs(w)))
    ratio = float(np.max(np.abs(r) / s))
    return ratio <= 64 * gamma(nx + ny + 32), ratio


def check(bc, a, b, nx, ny, D, q, rows, start, N):
    """rows: (s, direction, given set, solved set, field on the inner nodes) of every completed half-step, in order."""
    H = hessian(bc, a, b, nx, ny)
    assert [r[1] for r in rows] == ["Y" if s % 2 else "X" for s in range(1, len(rows) + 1)]
    assert [r[0] for r in rows] == list(range(1, len(rows) + 1))
    previous, active = None, 0
    for s, direction, given, solved, field in rows:
        assert given.shape[1] == N and solved.shape[1] == N  # N is fixed: never reduced, never enriched
        w, cond, alone, coupling = projected(H, given, direction, nx, ny, D, q)
        bound = 64 * gamma(nx + ny) * cond
        rel = np.max(np.abs(field - w)) / np.max(np.abs(w))
        assert rel <= bound, (bc, N, s, rel, cond)
        ok, ratio = galerkin_residual_ok(H, given, direction, field, nx, ny, D, q)  # independent of cond(K): tight
        assert ok, (bc, N, s, "Galerkin residual / rounding scale", ratio)
        reference = start if s == 1 else previous
        span_bound = 64 * gamma(nx + ny) * max(np.linalg.cond(given), np.linalg.cond(reference))  # QR of an ill-conditioned set
        assert same_span(reference, given) <= span_bound, (bc, N, s)
        if N > 1:
            separate = np.max(np.abs(alone - w)) / np.max(np.abs(w))
            if separate > 1e3 * bound:  # coupled half-step: N independent scalar problems give a clearly different field
                active += 1
                assert rel < separate * 1e-3, (bc, N, s, separate, rel)
            elif coupling <= bound:  # discretely orthogonal given set (odd sines, ChV4-8): the system is diagonal, both fields agree
                assert separate <= bound, (bc, N, s, separate)
        previous = solved
    if N > 1:
        assert active >= 1  # the coupling is clearly active in at least one half-step of every run with N >= 2


def _sines(n, N, odd=True, square=False):
    l = np.arange(1, n)  # noqa: E741
    k = [(2 * i - 1) if odd else i for i in range(1, N + 1)]
    S = np.column_stack([np.sin(m * math.pi * l / n) for m in k])
    return S**2 if square else S


# --- SSSS -------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("b", [1.0, 2.0])
def test_ssss_n1_r2_r3_halfsteps_are_the_projections(b):
    from kkvim.rectangle import rectangle_halfsteps

    nx = ny = 16
    hist = rectangle_halfsteps(1.0, b, 1.0, 1.0, nx, ny, 6)
    rows = [(r.s, r.direction, (r.x if r.direction == "Y" else r.y)[:, None], (r.y if r.direction == "Y" else r.x)[:, None],
             np.outer(r.x, r.y)) for r in hist.records]
    check("SSSS", 1.0, b, nx, ny, 1.0, 1.0, rows, _sines(nx, 1), 1)


def _captured(monkeypatch, module, names):
    """Record every half-step object the route itself uses (after its one refinement, if any); the functions are unchanged."""
    captured = []
    for name in names:
        original = getattr(module, name)

        def wrapper(*args, _o=original, _n=name, **kwargs):
            step = _o(*args, **kwargs)
            if _n == "refine_once":
                captured[-1] = step
            else:
                captured.append(step)
            return step
        monkeypatch.setattr(module, name, wrapper)
    return captured


def _coupled_rows(captured):
    return [(s, st.direction, st.fixed, st.solved, st.fixed @ st.solved.T if st.direction == "Y" else st.solved @ st.fixed.T)
            for s, st in enumerate(captured, start=1)]


def _captured_qr(monkeypatch, module):
    """Record every (received, companion, result) of the route's QR with the companion transformation; the function is unchanged."""
    calls = []
    original = module.orthogonalize_received

    def wrapper(grid, received, companion):
        result = original(grid, received, companion)
        calls.append((np.array(received), np.array(companion), result))
        return result
    monkeypatch.setattr(module, "orthogonalize_received", wrapper)
    return calls


def check_representation(captured, qr_calls, run, nx, ny):
    """The QR between half-steps keeps the FIELD (companion R^T with Q: the authors' field, a new basis of the same span, ВБ-16), the next
    half-step is given exactly the rotated set, and the run reports the field of its last half-step."""
    assert len(qr_calls) == len(captured) - 1
    for k, (received, companion, result) in enumerate(qr_calls):
        before = companion @ received.T if captured[k].direction == "Y" else received @ companion.T  # x factor first
        after = result.companion @ result.received.T if captured[k].direction == "Y" else result.received @ result.companion.T
        bound = 64 * gamma(nx + ny) * np.linalg.cond(received)
        assert np.max(np.abs(after - before)) <= bound * np.max(np.abs(before)), k
        assert np.array_equal(captured[k + 1].fixed, result.received)  # the next half-step is given the rotated set itself
    last = _coupled_rows(captured)[-1][4]
    assert np.array_equal(run.x @ run.y.T, last) or np.max(np.abs(run.x @ run.y.T - last)) <= 64 * gamma(nx + ny) * np.max(np.abs(last))


@pytest.mark.parametrize("N", [2, 3])
@pytest.mark.parametrize("b, D, q", [(1.0, 1.0, 1.0), (2.0, 1.0, 1.0), (1.4, 3.7e3, -5.0e3)])
def test_ssss_n2_n3_run_coupled_halfsteps_are_the_projections(N, b, D, q, monkeypatch):
    import kkvim.coupled_run as cr

    captured = _captured(monkeypatch, cr, ("solve_coupled_halfstep", "refine_once"))
    qr_calls = _captured_qr(monkeypatch, cr)
    ny = 16 if b < 2 else 20
    run = cr.run_coupled(1.0, b, D, q, 12, ny, N, transform="fft", half_steps=6, research_mode=True, stop_on_stabilization=False)
    check("SSSS", 1.0, b, 12, ny, D, q, _coupled_rows(captured), _sines(12, N), N)  # first: whatever the route completed
    check_representation(captured, qr_calls, run, 12, ny)
    assert run.status == cr.RESEARCH_LIMIT_REACHED and len(captured) == 6


@pytest.mark.parametrize("N", [4, 5, 6])
@pytest.mark.parametrize("b", [1.0, 2.0])
def test_ssss_n4_n6_research_halfsteps_are_the_projections(N, b, monkeypatch):
    import kkvim.coupled_run as cr
    import kkvim.research_ssss as rs

    captured = _captured(monkeypatch, rs, ("research_halfstep", "refine_once"))
    qr_calls = _captured_qr(monkeypatch, rs)
    run = rs.run_research(b, 40, 40, N, half_steps=6)  # the smallest grid of the studied domain (family I); a = 1, q = D = 1
    check("SSSS", 1.0, b, 40, 40, 1.0, 1.0, _coupled_rows(captured), _sines(40, N), N)  # first: whatever the route completed
    check_representation(captured, qr_calls, run, 40, 40)
    assert run.status == cr.RESEARCH_LIMIT_REACHED and len(captured) == 6


# --- CCCC -------------------------------------------------------------------------------------------------------------------------

def _cccc_rows(steps):
    rows = []
    for st in steps:
        if st.done:
            x, y = st.field_factors()
            rows.append((st.s, st.direction, st.G, st.V, x @ y.T))
    return rows


@pytest.mark.parametrize("b, ny", [(1.0, 12), (2.0, 24)])
def test_cccc_n1_halfsteps_are_the_projections(b, ny):
    import kkvim.cccc_n1 as n1

    run = n1.run_cccc_n1(1.0, b, 1.0, 1.0, 12, ny, 6)
    assert run.status == n1.COMPLETED_FIXED_HALF_STEPS
    rows = []
    for st in run.steps:
        X, Y = n1._field_factors(st)
        rows.append((st.s, st.direction, st.given[:, None], st.raw[:, None], np.outer(X, Y)))
    check("CCCC", 1.0, b, 12, ny, 1.0, 1.0, rows, _sines(12, 1, odd=False, square=True), 1)


def check_companion(rows, nx, ny):
    """Before every QR of a solved set (s >= 2): companion (x) G_s is the field of half-step s - 1 (the field is kept, ВБ-16)."""
    done = [st for st in rows if st.done]
    for prev, st in zip(done, done[1:]):
        x_prev, y_prev = prev.field_factors()
        w_prev = x_prev @ y_prev.T
        kept = st.companion @ st.G.T if st.direction == "X" else st.G @ st.companion.T
        bound = 64 * gamma(nx + ny) * np.linalg.cond(st.given)
        assert np.max(np.abs(kept - w_prev)) <= bound * np.max(np.abs(w_prev)), st.s


@pytest.mark.parametrize("N", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("shape", ["square", "rectangle"])
def test_cccc_n2_n6_production_halfsteps_are_the_projections_and_s3_only_through_the_certificate(N, shape):
    import kkvim.cccc_n23 as n23
    import kkvim.cccc_n46 as n46

    if shape == "square":  # even, >= 2N + 1 (D-067) and >= 7 (D-061.2); inside the D-065 / D-068 grid of s = 2
        b, nx, ny, D, q = 1.0, max(2 * N + 2, 8), max(2 * N + 2, 8), 1.0, 1.0
    else:  # x and y not interchangeable; D != 1 and q < 0 (scaling and the sign of the load)
        b, nx, ny, D, q = 1.4, max(2 * N + 2, 12), 16, 3.7e3, -5.0e3
    run = (n23.run_cccc_n23 if N <= 3 else n46.run_cccc_n46)(1.0, b, D, q, nx, ny, N, 4)
    check("CCCC", 1.0, b, nx, ny, D, q, _cccc_rows(run.steps), _sines(nx, N, odd=False, square=True), N)  # first
    check_companion(run.steps, nx, ny)
    assert [st.s for st in run.steps if st.done] == [1, 2, 3, 4]  # D-075: s = 3, 4 executed only through the certificate of this run
    assert run.status == n23.COMPLETED_FIXED_HALF_STEPS and run.sequence_certificate["outcome"] == "CERTIFIED"
    assert all(st.e3["E3"] for st in run.steps[2:]) and run.sequence_certificate["certified_rows"] == 4
    second = run.steps[1]
    assert second.rn5["certified"] and second.rt7["passed"]  # s = 2 used G2 only after RN-5 and RT-7


@pytest.mark.parametrize("N", [2, 4])
def test_cccc_pilot_continuation_is_the_same_alternating_coupled_procedure(N):
    name = "r5_cccc_n23_sequence_pilot" if N <= 3 else "r5_cccc_n46_sequence_pilot"
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    pilot = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pilot)
    nx, ny = max(2 * N + 2, 12), 16
    status, _reason, result, rows = pilot.run_pilot(1.0, 1.4, 0.01, 2.1e11, 0.3, -1000.0, nx, ny, N, 6)
    check("CCCC", 1.0, 1.4, nx, ny, result.D, result.q, _cccc_rows(rows), _sines(nx, N, odd=False, square=True), N)  # first
    check_companion(rows, nx, ny)
    assert len([r for r in rows if r.done]) == 6, status
