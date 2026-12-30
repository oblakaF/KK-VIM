"""``kkvim.cccc_sequence_certificate`` and the certified continuation of CCCC, N = 2...6, s >= 3 (D-075). Builder tests, not the independent QA.

Negative controls of D-075.6: a rank deficit by RN-3, a start without a radius, a distorted D4 row, the mutations of the binding after QA
section 5; also insufficient precision, resource limits, exceptions, a wrong direction, the order of the operations of D-075.3 and the
unchanged half-steps s = 1, 2. Every comparison of the certificate is strict and exact; no tolerance is introduced.
"""

import math
from fractions import Fraction

import numpy as np
import pytest

import kkvim.cccc_n23 as n23
import kkvim.cccc_n46 as n46
import kkvim.cccc_sequence_certificate as sc
from kkvim.cccc_n23_certificate import band_ldl

PLATE = {"a": 1.0, "b": 1.0, "D": 19230.769230769234, "q": 1000.0}


def run(N=2, K=6, n_x=12, n_y=12, b=1.0, q=1000.0, settings=None):
    module = n23.run_cccc_n23 if N <= 3 else n46.run_cccc_n46
    return module(1.0, b, PLATE["D"], q, n_x, n_y, N, K, certificate=settings)


@pytest.fixture(scope="module")
def certified():
    return run(2, 6)


# --- the certified path -------------------------------------------------------------------------------------------------------------

def test_a_certified_run_completes_every_half_step_and_certifies_the_terminal_one(certified):
    r = certified
    assert r.status == n23.COMPLETED_FIXED_HALF_STEPS and r.half_steps_completed == 6 and [st.direction for st in r.steps] == list("YXYXYX")
    c = r.sequence_certificate
    assert c["outcome"] == sc.CERTIFIED and c["certified_rows"] == 6 and len(c["rows"]) == 6  # rows 1..K, K = the terminal half-step
    assert [e["s"] for e in c["e3"]] == [3, 4, 5, 6] and all(e["E3"] for e in c["e3"])
    assert all(st.certificate_row["verdict"] == sc.CERTIFIED and st.certificate_row["P_bits"] == 2000 for st in r.steps)
    assert [b["s"] for b in c["binding"]] == [1, 2, 3, 4, 5, 6] and c["run_record"]["K"] == 6 and c["run_record"]["P"] == 2000
    assert c["start"]["check"]["entries_checked"] == 11 * 2 and c["settings"]["bits"] == 2000
    assert r.steps[-1].status == n23.COMPLETED_FIXED_HALF_STEPS and all(st.status == n23.HALF_STEP_DONE for st in r.steps[:-1])
    assert all(st.e3 is None for st in r.steps[:2]) and all(st.e4 is not None for st in r.steps)
    assert c["timing"]["certificate_s"] > 0 and all(st.seconds is not None for st in r.steps)
    assert "CONVERGED" not in str(c) and r.mode == "FIXED_HALF_STEPS_RESEARCH"


def test_the_half_steps_s3_on_are_the_operations_of_s2_in_the_alternating_order(certified):
    """Y1, X2, Y3, ...: G_{s+1} = QR(V_s) with the weight of the direction; the field of a row is G V^T oriented by its direction."""
    r = certified
    for prev, step in zip(r.steps[1:], r.steps[2:], strict=False):
        h = (1.0 if step.direction == "Y" else PLATE["b"]) / 12
        G, R = n23.orthonormalise(prev.V, h)
        assert np.array_equal(G, step.G) and np.array_equal(R, step.R) and step.given is prev.V
        assert np.array_equal(step.companion, prev.G @ step.R.T) and step.V.shape == (11, 2)
        x, y = step.field_factors()
        assert np.array_equal(r.steps[-1].field_factors()[0], r.factors()[0])
        assert x.shape == (11, 2) and y.shape == (11, 2)


def test_s1_and_s2_are_unchanged_bit_for_bit(certified):
    two = run(2, 2)
    assert two.sequence_certificate is None and two.status == n23.COMPLETED_FIXED_HALF_STEPS  # K <= 2: RN-5 and RT-7 only, as before
    for old, new in zip(two.steps, certified.steps[:2], strict=True):
        for name in ("T", "G", "R", "A", "B", "C", "F", "V", "companion"):
            x, y = getattr(old, name), getattr(new, name)
            assert (x is None and y is None) or np.array_equal(x, y), name
        assert (old.eta, old.P_hat, old.sigma) == (new.eta, new.P_hat, new.sigma)
    assert two.steps[1].rn5["verdict"] == certified.steps[1].rn5["verdict"] == "RN5_CERTIFIED" and certified.steps[1].rt7["passed"]


def test_the_order_of_d075_3(monkeypatch):
    """Per transition: binding and E-1/E-2 (the gate), the binary64 guards, the QR, E-3 on the actual G, the solve; the terminal row last."""
    events = []
    gate, e3, qr, solve = sc.SequenceCertificate.gate_before_qr, sc.SequenceCertificate.e3_after_qr, n23.orthonormalise, n23._solve_given
    monkeypatch.setattr(sc.SequenceCertificate, "gate_before_qr", lambda self, s, *a: (events.append(("gate", s)), gate(self, s, *a))[1])
    monkeypatch.setattr(sc.SequenceCertificate, "e3_after_qr", lambda self, s, G: (events.append(("E3", s)), e3(self, s, G))[1])
    monkeypatch.setattr(n23, "orthonormalise", lambda V, h: (events.append(("QR", V.shape)), qr(V, h))[1])
    monkeypatch.setattr(n23, "_solve_given", lambda step, *a, **k: (events.append(("solve", step.s)), solve(step, *a, **k))[1])
    r = run(2, 4)
    assert r.status == n23.COMPLETED_FIXED_HALF_STEPS
    after_s2 = events[events.index(("gate", 2)):]
    order = [e for e in after_s2 if e[0] in ("gate", "E3", "solve")]
    assert order == [("gate", 2), ("E3", 3), ("solve", 3), ("gate", 3), ("E3", 4), ("solve", 4), ("gate", 4)]  # gate 4 = the terminal row
    for s in (3, 4):  # the production QR of V_{s-1} comes after the gate of s - 1 (whose chain checks recompute QRs) and right before E-3
        i_gate, i_e3 = events.index(("gate", s - 1)), events.index(("E3", s))
        assert i_gate < i_e3 - 1 and events[i_e3 - 1][0] == "QR" and ("solve", s) not in events[:i_e3]


@pytest.mark.parametrize("N, n_x, n_y, b", [(3, 12, 12, 1.0), (4, 9, 10, 1.25), (5, 11, 12, 0.8), (6, 13, 14, 1.0)])
def test_n2_to_6_and_a_rectangle_go_the_same_way(N, n_x, n_y, b):
    r = run(N, 4, n_x, n_y, b)
    assert r.status == n23.COMPLETED_FIXED_HALF_STEPS and r.sequence_certificate["certified_rows"] == 4
    assert all(st.N == N and st.V.shape[1] == N for st in r.steps)  # no lowering of N
    if N >= 4:
        assert r.rank_guard_rule == n46.RANK_GUARD_RULE


def test_a_negative_load_gives_the_odd_field_and_the_same_certificate():
    up, down = run(2, 4, q=1000.0), run(2, 4, q=-1000.0)
    assert down.status == up.status == n23.COMPLETED_FIXED_HALF_STEPS
    assert np.array_equal(down.field(), -up.field())
    assert [row["verdict"] for row in down.sequence_certificate["rows"]] == [sc.CERTIFIED] * 4
    assert [row["Delta"] for row in down.sequence_certificate["rows"]] == [row["Delta"] for row in up.sequence_certificate["rows"]]


def test_beyond_32_and_outside_the_budget_nothing_changes():
    r = run(2, 5, n_x=33)
    assert r.status == n23.STOPPED_RANK_GUARD_UNCERTIFIED and r.half_steps_completed == 1 and r.sequence_certificate is None
    for K in (0, 33):
        assert run(2, K).status == n23.NOT_EXECUTED_OUTSIDE_DOMAIN
    assert n46.run_cccc_n46(1.0, 1.0, 1.0, 1.0, 12, 12, 4, 33).status == n46.NOT_EXECUTED_OUTSIDE_DOMAIN


# --- negative controls of D-075.6 -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("N, n_x, n_y", [(3, 8, 5), (4, 9, 7)])
def test_a_rank_deficit_by_rn3_is_not_certified(N, n_x, n_y):
    """N > floor(n_y / 2): the exact solved set cannot have rank N; the certificate must not establish E-2 (a mathematical control)."""
    out = sc.certify_exact_sequence(1.0, 1.0, 1.0, 1.0, n_x, n_y, N, 2, sc.CertificateSettings(bits=400))
    assert out["rows"][0]["verdict"] in (sc.E1_NOT_ESTABLISHED, sc.E2_NOT_ESTABLISHED) and len(out["rows"]) == 1
    assert out["rows"][0]["verdict"] == sc.E2_NOT_ESTABLISHED


def test_a_positive_small_control_is_certified():
    out = sc.certify_exact_sequence(1.0, 1.0, 1.0, 1.0, 8, 7, 3, 4, sc.CertificateSettings(bits=400))
    assert [row["verdict"] for row in out["rows"]] == [sc.CERTIFIED] * 4


def _binary64_start(seq, shift=Fraction(0)):
    T = n23.start_set(seq.n_x, seq.N)
    Tint = np.empty(T.shape, dtype=object)
    for idx, v in np.ndenumerate(T):
        Tint[idx] = int(round((Fraction(float(v)) + shift) * (1 << seq.ctx.P)))
    return Tint, Fraction(0)


@pytest.mark.parametrize("shift", [Fraction(0), Fraction(1, 10**40)])
def test_a_start_without_a_radius_is_refused(shift):
    seq = sc.ExactSequence(1.0, 1.0, 1.0, 1.0, 12, 12, 2, sc.CertificateSettings(bits=400))
    with pytest.raises(sc.CertificateFailure) as failure:
        seq.build_start(override=_binary64_start(seq, shift))
    assert failure.value.kind == sc.INVALID_START_ENCLOSURE


def test_the_independent_sin_enclosure_contains_the_values():
    for n in (7, 12, 32):
        for k in range(0, n // 2 + 1):
            lo, hi = sc.sin2_independent(k, n, 200)
            v = math.sin(math.pi * k / n) ** 2
            assert lo <= hi and hi - lo < Fraction(1, 2**190)
            assert abs(float(lo) - v) <= 4 * 2**-53  # the double of sin^2 is within a few ulp (reading check, not part of the proof)


def _omega_h(n_x, n_y, a, b, D4_boundary):
    """The full discrete CCCC solution: D (D4_x W + 2 L_x W L_y + W D4_y) = q 1 1^T, D = q = 1, by an exact band elimination (test code)."""
    mx, my = n_x - 1, n_y - 1
    hx, hy = Fraction(a) / n_x, Fraction(b) / n_y

    def lap(m, h):
        return {(i, j): Fraction(v) / h**2 for i in range(m) for j, v in ((i - 1, 1), (i, -2), (i + 1, 1)) if 0 <= j < m}

    def d4(m, h):
        out = {}
        for i in range(m):
            for j, v in ((i - 2, 1), (i - 1, -4), (i, 6), (i + 1, -4), (i + 2, 1)):
                if 0 <= j < m:
                    out[(i, j)] = Fraction(v) / h**4
        out[(0, 0)] = out[(m - 1, m - 1)] = Fraction(D4_boundary) / h**4
        return out

    Lx, Ly, Dx, Dy = lap(mx, hx), lap(my, hy), d4(mx, hx), d4(my, hy)
    K = {}
    idx = lambda i, j: i * my + j  # noqa: E731
    for i in range(mx):
        for j in range(my):
            for (p, r), v in Dx.items():
                if p == i:
                    K[(idx(i, j), idx(r, j))] = K.get((idx(i, j), idx(r, j)), 0) + v
            for (p, r), v in Dy.items():
                if p == j:
                    K[(idx(i, j), idx(i, r))] = K.get((idx(i, j), idx(i, r)), 0) + v
            for (p, r), vx in Lx.items():
                if p == i:
                    for (u, t), vy in Ly.items():
                        if u == j:
                            K[(idx(i, j), idx(r, t))] = K.get((idx(i, j), idx(r, t)), 0) + 2 * vx * vy
    ok, x = band_ldl(K, mx * my, 2 * my + 2, Fraction(0), [Fraction(1)] * (mx * my))
    assert ok
    return np.array(x, dtype=object).reshape(mx, my)


def _contains(seq, s, W):
    """||W - Wc_s||_F <= eps ||Vc||_F + (||Gc||_F + eps) Delta, exactly (W oriented with x along axis 0)."""
    P = seq.ctx.P
    Gint, eps = seq.centres[s - 1]
    data = seq.row_data[s - 1]
    Wc = Gint.dot(data["Vint"].T)
    Wc = Wc if s % 2 else Wc.T
    diff2 = sum((Fraction(int(c), 1 << (2 * P)) - w) ** 2 for c, w in zip(Wc.flat, W.flat, strict=True))
    g = sc.sqrt_up(Fraction(sc.frob2_int(Gint), 1 << (2 * P)))
    v = sc.sqrt_up(Fraction(sc.frob2_int(data["Vint"]), 1 << (2 * P)))
    encl = eps * v + (g + eps) * data["Delta"]
    return diff2 <= encl * encl


@pytest.mark.parametrize("boundary, inside", [(7, True), (6, False)])
def test_the_rn4_block_d_case_and_a_distorted_d4_row(monkeypatch, boundary, inside):
    """RN-4, block D (14 x 6, N = 3): the exact sequence reaches omega_h at s >= 2; with the boundary row 6 instead of 7 the certificate still
    certifies a rank but its enclosure misses omega_h of the accepted operator: the rank does not catch an operator error, the field does."""
    monkeypatch.setattr(sc, "D4_BOUNDARY", boundary)
    out = sc.certify_exact_sequence(1.0, 1.0, 1.0, 1.0, 14, 6, 3, 4, sc.CertificateSettings(bits=400))
    assert [row["verdict"] for row in out["rows"]] == [sc.CERTIFIED] * 4
    omega = _omega_h(14, 6, 1, 1, 7)
    seq = out["sequence"]
    assert [_contains(seq, s, omega) for s in (2, 3, 4)] == [inside] * 3
    assert not _contains(seq, 1, omega)


# --- precision, resources, exceptions ---------------------------------------------------------------------------------------------------

def test_insufficient_precision_is_an_explicit_stop_without_continuation():
    r = run(2, 8, settings=sc.CertificateSettings(bits=120))
    c = r.sequence_certificate
    assert r.status == n23.STOPPED_RANK_GUARD_UNCERTIFIED and c["outcome"] in (sc.E1_NOT_ESTABLISHED, sc.E2_NOT_ESTABLISHED)
    failed = c["rows"][-1]
    assert failed["verdict"] != sc.CERTIFIED and failed["precision_limited_indication"] is True
    stop = r.steps[-1]
    assert stop.qr_executed is False and stop.G is None and stop.V is None and r.half_steps_completed == len(r.steps) - 1 < 8
    assert np.array_equal(r.field(), run(2, r.half_steps_completed).field())  # the field of the last completed half-step, diagnostic


def test_a_precision_below_the_arithmetic_is_an_execution_failure():
    r = run(2, 3, settings=sc.CertificateSettings(bits=32))
    assert r.status == n23.CERTIFICATE_EXECUTION_FAILURE and r.sequence_certificate["failure"]["kind"] == sc.INSUFFICIENT_PRECISION
    assert r.half_steps_completed == 2 and r.steps[2].qr_executed is False and r.steps[2].status == n23.CERTIFICATE_EXECUTION_FAILURE


# a limit must be finite and > 0 (CertificateSettings refuses 0 at construction): the smallest positive time limit exhausts the budget
@pytest.mark.parametrize("settings, kind", [(sc.CertificateSettings(time_limit_s=1e-12), sc.TIME_LIMIT),
                                            (sc.CertificateSettings(memory_limit_mb=1.0), sc.MEMORY_LIMIT)])
def test_an_exhausted_budget_is_an_execution_failure(settings, kind):
    if kind == sc.MEMORY_LIMIT and sc.peak_memory_mb() is None:
        pytest.skip("the peak memory of the process is unknown on this platform")
    r = run(2, 5, settings=settings)
    assert r.status == n23.CERTIFICATE_EXECUTION_FAILURE and r.sequence_certificate["failure"]["kind"] == kind
    assert r.half_steps_completed == 2 and r.sequence_certificate["outcome"] == "EXECUTION_FAILURE"


def test_an_exception_of_the_certificate_is_an_execution_failure(monkeypatch):
    monkeypatch.setattr(sc, "halfstep", lambda *a: 1 / 0)
    r = run(2, 4)
    assert r.status == n23.CERTIFICATE_EXECUTION_FAILURE and r.sequence_certificate["failure"]["kind"] == sc.EXCEPTION
    assert "ZeroDivisionError" in r.reason and r.half_steps_completed == 2


def test_e3_not_established_stops_after_the_qr_and_the_basis_is_not_used(monkeypatch):
    real = sc.e3_transversality

    def failing(ctx, Gint, eps, G_hat):
        out = real(ctx, Gint, eps, G_hat)
        return {**out, "E3": False}

    monkeypatch.setattr(sc, "e3_transversality", failing)
    r = run(2, 5)
    third = r.steps[2]
    assert r.status == n23.STOPPED_RANK_GUARD_UNCERTIFIED and r.sequence_certificate["outcome"] == sc.E3_NOT_ESTABLISHED
    assert third.qr_executed is True and third.G is not None and third.A is None and third.V is None and not third.done
    assert r.half_steps_completed == 2 and "E-3" in r.reason


def test_e3_rejects_a_basis_transversal_to_the_exact_subspace(certified):
    cert = sc.SequenceCertificate(sc.run_record(1.0, 1.0, PLATE["D"], 1000.0, 12, 12, 2, 6, 2000), sc.CertificateSettings(),
                                  n23.orthonormalise, n23.start_set)
    steps = list(certified.steps)
    assert cert.gate_before_qr(2, steps, cert.record)["passed"]
    assert cert.e3_after_qr(3, steps[2].G)["E3"]
    corner = np.zeros_like(steps[2].G)  # span{e_1, e_2}: far from the exact y-subspace, E-3 must not hold
    corner[0, 0] = corner[1, 1] = 1.0
    assert not cert.e3_after_qr(3, corner)["E3"]


def test_a_failure_of_the_terminal_row_stops_with_the_field_as_diagnostic(monkeypatch):
    real = sc.SequenceCertificate.certify_terminal

    def terminal(self, K, steps, actual):
        out = real(self, K, steps, actual)
        last = out.get("row") or self.seq.rows[-1]
        return {"passed": False, "row": {**last, "verdict": sc.E2_NOT_ESTABLISHED, "reason": "injected"}}

    monkeypatch.setattr(sc.SequenceCertificate, "certify_terminal", terminal)
    r = run(2, 4)
    assert r.status == n23.STOPPED_RANK_GUARD_UNCERTIFIED and r.half_steps_completed == 4 and "конечный полушаг" in r.reason
    assert r.steps[-1].status == n23.STOPPED_RANK_GUARD_UNCERTIFIED


# --- the binding (D-075.3 item 1; the mutations of QA section 5) --------------------------------------------------------------------------

def _fresh(record=None):
    record = record or sc.run_record(1.0, 1.0, PLATE["D"], 1000.0, 12, 12, 2, 6, 2000)
    return sc.SequenceCertificate(record, sc.CertificateSettings(), n23.orthonormalise, n23.start_set)


def _copy(step, **changes):
    import copy

    new = copy.copy(step)
    for name, value in changes.items():
        setattr(new, name, value)
    return new


def _refused(cert, s, steps, actual=None):
    with pytest.raises(sc.CertificateFailure) as failure:
        cert.gate_before_qr(s, steps, actual or cert.record)
    assert failure.value.kind == sc.INVALID_BINDING
    return failure.value.reason


def test_the_record_of_this_run_passes(certified):
    assert _fresh().gate_before_qr(5, list(certified.steps), _fresh().record)["passed"]


def test_mismatched_parameters_are_refused(certified):
    cert = _fresh()
    other = {**cert.record, "q": (2000.0).hex()}
    assert "q" in _refused(cert, 3, list(certified.steps), other)
    assert "N" in _refused(cert, 3, list(certified.steps), {**cert.record, "N": 3})
    assert "n_x" in _refused(cert, 3, list(certified.steps), {**cert.record, "n_x": 14})


def test_a_certificate_of_another_run_is_refused(certified):
    foreign = _fresh(sc.run_record(1.0, 1.0, PLATE["D"], 1000.0, 12, 12, 2, 8, 2000))  # another K
    _refused(foreign, 3, list(certified.steps), sc.run_record(1.0, 1.0, PLATE["D"], 1000.0, 12, 12, 2, 6, 2000))


def test_a_foreign_certificate_stops_the_production_run(monkeypatch):
    def foreign(record, settings, qr, start):
        return sc.SequenceCertificate({**record, "q": (-record_q(record)).hex()}, settings, qr, start)

    def record_q(record):
        return float.fromhex(record["q"])

    steps = list(run(2, 2).steps)
    status, reason, rec = n23._continue(steps, 1.0, 1.0, PLATE["D"], 1000.0, 12, 12, 2, 4, sc.CertificateSettings(), make_certificate=foreign)
    assert status == n23.CERTIFICATE_EXECUTION_FAILURE and rec["failure"]["kind"] == sc.INVALID_BINDING
    assert len(steps) == 3 and steps[2].qr_executed is False and steps[2].G is None


@pytest.mark.parametrize("mutation", ["swap 3 and 4", "V3 := V5", "V4 * (1 + 1e-12)", "G4 * (1 + 1e-6)", "direction of s = 3", "index of s = 4"])
def test_mutated_trajectories_are_refused(certified, mutation):
    steps = list(certified.steps)
    if mutation == "swap 3 and 4":
        steps[2], steps[3] = steps[3], steps[2]
    elif mutation == "V3 := V5":
        steps[2] = _copy(steps[2], V=steps[4].V)
    elif mutation == "V4 * (1 + 1e-12)":
        steps[3] = _copy(steps[3], V=steps[3].V * (1 + 1e-12))
    elif mutation == "G4 * (1 + 1e-6)":
        steps[3] = _copy(steps[3], G=steps[3].G * (1 + 1e-6))
    elif mutation == "direction of s = 3":
        steps[2] = _copy(steps[2], direction="X")
    else:
        steps[3] = _copy(steps[3], s=5)
    _refused(_fresh(), 5, steps)


def test_arrays_changed_after_the_binding_are_refused(certified):
    cert = _fresh()
    steps = list(certified.steps)
    assert cert.gate_before_qr(4, steps, cert.record)["passed"]
    steps[4] = _copy(steps[4], V=steps[4].V.copy())
    steps[4].V[0, 0] = np.nextafter(steps[4].V[0, 0], np.inf)
    assert cert.gate_before_qr(4, steps, cert.record)["passed"]  # s = 5 is not yet bound
    steps[1] = _copy(steps[1], V=steps[1].V.copy())
    steps[1].V[0, 0] = np.nextafter(steps[1].V[0, 0], np.inf)
    _refused(cert, 4, steps)


def test_e3_is_bound_to_the_array_it_was_checked_on(certified):
    cert = _fresh()
    steps = list(certified.steps)
    assert cert.gate_before_qr(2, steps, cert.record)["passed"] and cert.e3_after_qr(3, steps[2].G)["E3"]
    cert.e3[3]["G_hat_sha256"] = "0" * 64
    assert "E-3" in _refused(cert, 3, steps)


def test_outside_the_certified_domain_a_certificate_is_not_built():
    for record in (sc.run_record(1.0, 1.0, 1.0, 1.0, 33, 12, 2, 4, 2000), sc.run_record(1.0, 1.0, 1.0, 1.0, 12, 12, 7, 4, 2000),
                   sc.run_record(1.0, 1.0, 1.0, 1.0, 12, 12, 2, 33, 2000), sc.run_record(1.0, 6.0, 1.0, 1.0, 12, 12, 2, 4, 2000),
                   sc.run_record(1.0, 1.0, 1.0, 1.0, 8, 12, 4, 4, 2000)):
        with pytest.raises(sc.CertificateFailure) as failure:
            _fresh(record)
        assert failure.value.kind == sc.INVALID_BINDING


def test_no_rank_reduction_regularization_or_replacement_of_directions_in_the_solver():
    text = open(n23.__file__, encoding="utf-8").read() + open(n46.__file__, encoding="utf-8").read()
    for forbidden in ("lstsq", "pinv", "regulari" + "zation(", "truncat", "rank_tol", "CONVERGED ="):
        assert forbidden not in text, forbidden
