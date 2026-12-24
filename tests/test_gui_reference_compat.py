"""External audit KK-VIM-EXTERNAL-AUDIT-REMEDIATION-01, HIGH-02: a reference computed for another supports, scheme, input or
grid is never compared with a run (benchmarks.compare, vim_cycles.cycle_table, d2_job.field_difference, the load series and
the report); a reference computed for the run itself still is.

The references are real worker answers (kkvim_d2_worker, kkvim_ssss_fd_worker, kkvim_navier_worker, each in its own process)
and the runs real KK-VIM calculations."""

import time

import numpy as np
import pytest

from kkvim_gui.backend import benchmarks, d2_job, fem_job, kkvim_adapter, navier_job, report, vim_cycles
from kkvim_gui.backend.request import RunRequest

PLATE = dict(a=1.0, b=1.0, t=0.01, E=200e9, nu=0.3, q=100.0)


def req(supports="SSSS", N=1, n=16, **kw):
    base = dict(entered=(), **PLATE, n_x=n, n_y=n, N=N, supports=supports)
    if supports == "SSSS" and N == 1:
        base.update(tol_inf=1e-10, tol_E=1e-8, s_min=3, s_max=100)
    if supports == "CCCC":
        base.setdefault("half_steps", 8 if N == 1 else 1)
    base.update(kw)
    return RunRequest(**base)


def wait(job, limit=300.0):
    t0 = time.monotonic()
    while (record := job.poll()) is None:
        assert time.monotonic() - t0 < limit
        time.sleep(0.05)
    return record


def fd(request):
    return d2_job.d2_record(wait(d2_job.D2Job(d2_job.worker_input(request))), request)


def navier(request):
    return navier_job.point_record(wait(navier_job.NavierJob(navier_job.worker_input(request, [request.q]))), request)


@pytest.fixture(scope="module")
def runs():
    ssss, cccc = req(), req(supports="CCCC")
    out = {"ssss": ssss, "cccc": cccc, "o_ssss": kkvim_adapter.execute(ssss), "o_cccc": kkvim_adapter.execute(cccc),
           "fd_ssss": fd(ssss), "d2_cccc": fd(cccc), "nav": navier(ssss),
           "d2_other_q": fd(req(supports="CCCC", q=200.0)), "d2_other_grid": fd(req(supports="CCCC", n=20)),
           "nav_other_q": navier(req(q=200.0))}
    for key in ("fd_ssss", "d2_cccc", "nav", "d2_other_q", "d2_other_grid", "nav_other_q"):
        assert out[key]["state"] == "ok", (key, out[key])
    return out


def kinds(c):
    return [row.reference.kind for row in c.rows]


# --- valid references still work ------------------------------------------------------------------------------------------

def test_own_references_are_compared(runs):
    c = benchmarks.compare(runs["o_cccc"], d2=runs["d2_cccc"])
    assert "D2_live" in kinds(c)
    assert d2_job.field_difference(runs["d2_cccc"], runs["o_cccc"]) is not None
    assert any(cy.delta_w_m is not None for cy in vim_cycles.cycle_table(runs["o_cccc"], d2=runs["d2_cccc"]).cycles)
    live = benchmarks.compare(runs["o_ssss"], navier=runs["nav"], d2=runs["fd_ssss"])
    assert live.state == benchmarks.AVAILABLE and kinds(live) == ["FD_SSSS_live", "navier_live"]
    assert d2_job.field_difference(runs["fd_ssss"], runs["o_ssss"]) is not None
    assert d2_job.compatibility_problem(runs["d2_cccc"], runs["cccc"]) == ""
    assert navier_job.compatibility_problem(runs["nav"], runs["ssss"]) == ""


# --- the audit's demonstration and its class ------------------------------------------------------------------------------

@pytest.mark.parametrize("key", ["fd_ssss", "d2_other_q", "d2_other_grid"])
def test_foreign_fd_is_not_compared_with_a_cccc_run(runs, key):
    o, record = runs["o_cccc"], runs[key]
    c = benchmarks.compare(o, d2=record)
    assert "D2_live" not in kinds(c)
    assert any(kind == "D2_live" and reason for kind, reason in c.missing)  # stated, not silently dropped
    assert all(cy.delta_w_m is None and cy.ref_w_m is None for cy in vim_cycles.cycle_table(o, d2=record).cycles)
    assert vim_cycles.cycle_table(o, d2=record).reference == vim_cycles.D2
    assert d2_job.field_difference(record, o) is None
    assert d2_job.compatibility_problem(record, runs["cccc"])


def test_cccc_d2_is_not_compared_with_an_ssss_run(runs):
    o, record = runs["o_ssss"], runs["d2_cccc"]
    live = benchmarks.compare(o, navier=runs["nav"], d2=record)
    assert "FD_SSSS_live" not in kinds(live) and kinds(live) == ["navier_live"]
    assert d2_job.field_difference(record, o) is None
    assert d2_job.compatibility_problem(record, runs["ssss"])


def test_navier_of_another_load_is_not_compared(runs):
    o = runs["o_ssss"]
    nav = runs["nav_other_q"]
    c = benchmarks.compare(o, navier=nav)
    assert c.state == benchmarks.UNAVAILABLE and not c.rows
    assert all(cy.delta_w_m is None for cy in vim_cycles.cycle_table(o, navier=nav).cycles)
    assert navier_job.compatibility_problem(nav, runs["ssss"])


def test_navier_is_never_the_reference_of_a_cccc_run(runs):
    assert navier_job.compatibility_problem(runs["nav"], runs["cccc"])


def test_navier_at_another_point_is_not_compared(runs):
    moved = {**runs["nav"], "x": runs["nav"]["x"] / 2}
    assert not benchmarks.compare(runs["o_ssss"], navier=moved).rows
    assert navier_job.compatibility_problem(moved, runs["ssss"])


@pytest.mark.parametrize("change", ["scheme", "contract", "supports", "centre", "beta_a", "field_shape"])
def test_inconsistent_fd_record_is_rejected(runs, change):
    record = dict(runs["d2_cccc"])
    if change == "scheme":
        record["scheme"] = d2_job.SCHEMES["SSSS"]
    elif change == "contract":
        record["inputs"] = {**record["inputs"], "contract": d2_job.WORKERS["SSSS"][1]}
    elif change == "supports":
        record["supports"] = "SSSS"
    elif change == "centre":
        record["centre"] = {**record["centre"], "i": record["centre"]["i"] + 1}
    elif change == "beta_a":
        record["beta_a"] = record["beta_a"] * 2.0
    else:
        record["field"] = record["field"][:-1]
    assert "D2_live" not in kinds(benchmarks.compare(runs["o_cccc"], d2=record))
    assert d2_job.compatibility_problem(record, runs["cccc"])


def test_report_does_not_write_a_foreign_d2(runs, tmp_path):
    report.write_package(runs["o_cccc"], tmp_path / "pkg", d2=runs["fd_ssss"])
    assert not (tmp_path / "pkg" / report.D2_FIELD_FILE).exists()
    own = report.write_package(runs["o_cccc"], tmp_path / "own", d2=runs["d2_cccc"])
    assert (tmp_path / "own" / report.D2_FIELD_FILE).exists() and own


def test_series_point_uses_only_a_compatible_d2(runs):
    from kkvim_gui.model import series

    class Run:
        def __init__(self, request, outcome, d2):
            self.request, self.outcome, self.d2 = request, outcome, d2

    good = series._d2_fields(Run(runs["cccc"], runs["o_cccc"], runs["d2_cccc"]), True)
    bad = series._d2_fields(Run(runs["cccc"], runs["o_cccc"], runs["d2_other_q"]), True)
    assert good["d2_w_m"] == runs["d2_cccc"]["w_centre_m"]
    assert bad["d2_w_m"] is None and bad["d2_state"] == "incompatible" and bad["d2_reason"]


def test_fem_record_of_another_problem_is_rejected():
    r = req(supports="CCCC")
    plate = {k: getattr(r, k) for k in ("a", "b", "t", "E", "nu")}
    own = {"state": "ok", "inputs": fem_job.request_input(r, 8, 8)}
    assert fem_job.compatibility_problem(own, "CCCC", plate, r.q) == ""
    assert fem_job.compatibility_problem(own, "CCCC", plate, r.q) == fem_job.compatibility_problem(
        {"state": "ok", "inputs": fem_job.request_input(r, 32, 32)}, "CCCC", plate, r.q)  # its own mesh: not required
    assert fem_job.compatibility_problem(own, "SSSS", plate, r.q)
    assert fem_job.compatibility_problem(own, "CCCC", plate, 2 * r.q)
    assert fem_job.compatibility_problem(own, "CCCC", {**plate, "t": 0.02}, r.q)
    assert fem_job.compatibility_problem({**own, "inputs": {**own["inputs"], "contract": "x/1"}}, "CCCC", plate, r.q)


def test_fem_in_the_approximation_data_is_checked():
    from kkvim_gui.model.approximations import ApproxData

    r = req(supports="CCCC")
    plate = {k: getattr(r, k) for k in ("a", "b", "t", "E", "nu")}
    record = {"state": "ok", "inputs": fem_job.request_input(req(supports="SSSS"), 8, 8), "w_centre_m": 1.0}
    data = ApproxData(series_id=1, status="finished", started="", supports="CCCC", plate=plate, grid=(16, 16), loads=(r.q,),
                      approximations=(1,), points=(), navier=None, d2=False, fem={r.q: record})
    assert data.fem_at(r.q) is None and data.fem_record(r.q)["state"] == "incompatible"
    data.fem[r.q] = {**record, "inputs": fem_job.request_input(r, 8, 8)}
    assert data.fem_at(r.q) == 1.0
