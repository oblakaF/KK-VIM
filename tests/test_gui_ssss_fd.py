"""Live SSSS full-discrete solution of the GUI (task KK-VIM-LIVE-LINEAR-COMPARISON-01): worker, job record and comparison.

- the worker (``kkvim_ssss_fd_worker``) gives omega_h of the accepted SSSS functional Pi_h; here it is compared with an assembly of the
  same discrete problem written in this test (Delta_h^T Delta_h w = q/D 1 by a sparse solve), not with the worker's reference module;
- it refuses CCCC, other contracts, wrong values and grids beyond the engineering limit, without computing;
- ``d2_job`` routes SSSS to its own worker and contract, keeps the scheme in the record and never names D2 for SSSS;
- the comparison of an SSSS run shows the computed full-discrete row next to the Navier row and states the two error parts;
- the real separate process answers (as tests/test_gui_d2.py does for D2).
The bound 64 gamma(n_x + n_y) cond(H) is a rounding bound of the same kind as tests/kkvim/test_coupled.py, not a tolerance.
"""

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from kkvim_gui.backend import benchmarks, d2_job
from kkvim_ssss_fd_worker import CONTRACT, compute

U = 2.0**-53
PLATE = {"a": 1.0, "b": 2.0, "t": 0.01, "E": 2.1e11, "nu": 0.3, "q": 1000.0}


def gamma(m):
    return m * U / (1 - m * U)


def request(**changes):
    return {"contract": CONTRACT, "supports": "SSSS", **PLATE, "n_x": 20, "n_y": 24, **changes}


def own_solution(a, b, nx, ny, D, q):
    """omega_h by a sparse solve of Delta_h^T Delta_h w = q/D 1 (zero boundary values), assembled here; and cond(H)."""
    def L(n, h):
        return sp.diags([np.ones(n - 2), -2 * np.ones(n - 1), np.ones(n - 2)], [-1, 0, 1]) / h**2
    lap = sp.kron(L(nx, a / nx), sp.identity(ny - 1)) + sp.kron(sp.identity(nx - 1), L(ny, b / ny))
    H = (lap.T @ lap).tocsc()
    w = spla.spsolve(H, np.full(H.shape[0], q / D)).reshape(nx - 1, ny - 1)
    mu = lambda n, h: 4 / h**2 * np.sin(np.arange(1, n) * math.pi / (2 * n)) ** 2  # noqa: E731
    lam = (mu(nx, a / nx)[:, None] + mu(ny, b / ny)[None, :]) ** 2
    return w, float(lam.max() / lam.min())


@pytest.mark.parametrize("b, nx, ny", [(1.0, 16, 16), (2.0, 20, 24), (0.5, 24, 12)])
def test_the_worker_solves_the_same_discrete_problem(b, nx, ny):
    out = compute(request(b=b, n_x=nx, n_y=ny))
    assert out["state"] == "ok" and out["scheme"] == "SSSS_FULL_DISCRETE" and out["inputs"]["supports"] == "SSSS"
    r = out["result"]
    field = np.array(r["field_m"])
    assert field.shape == (nx + 1, ny + 1) and not field[0].any() and not field[-1].any() and not field[:, 0].any()
    D = PLATE["E"] * PLATE["t"] ** 3 / (12 * (1 - PLATE["nu"] ** 2))
    assert out["D"] == pytest.approx(D, rel=4 * U)
    w, cond = own_solution(1.0, b, nx, ny, out["D"], PLATE["q"])
    assert np.max(np.abs(field[1:-1, 1:-1] - w)) <= 64 * gamma(nx + ny) * cond * np.max(np.abs(w))
    assert r["w_centre_m"] == field[nx // 2, ny // 2] and r["beta_a"] == r["w_centre_m"] * out["D"] / (PLATE["q"] * 1.0**4)
    assert r["residual_max_rel"] <= 64 * gamma(64)  # q - D Delta_h^2 w at the rounding scale of its own evaluation
    assert r["energy_J"] < 0 and r["energy_relative_difference"] <= 64 * gamma(nx * ny)
    assert set(out["timing"]) >= {"import_s", "solve_s", "check_s", "post_s", "worker_s"}


def test_odd_grid_gives_no_centre_value():
    r = compute(request(n_x=15))["result"]
    assert r["w_centre_m"] is None and r["beta_a"] is None and "not a node" in r["centre_reason"]


@pytest.mark.parametrize("changes, state", [({"supports": "CCCC"}, "rejected"), ({"contract": "kkvim-d2-worker/1"}, "error"),
                                            ({"n_x": 1}, "rejected"), ({"n_x": 2000}, "out_of_scope"),
                                            ({"t": "0.01"}, "rejected"), ({"E": -1.0}, "rejected")])
def test_the_worker_refuses_without_computing(changes, state):
    out = compute(request(**changes))
    assert out["state"] in (state, "rejected") and out["result"] is None


def run_request(supports="SSSS", n_x=20, n_y=24):
    return SimpleNamespace(supports=supports, n_x=n_x, n_y=n_y, **PLATE)


def test_the_job_routes_ssss_to_its_own_worker_and_keeps_the_scheme():
    req = run_request()
    sent = d2_job.worker_input(req)
    assert sent["contract"] == "kkvim-ssss-fd-worker/1" and d2_job.worker_command("SSSS")[-1] == "kkvim_ssss_fd_worker"
    assert d2_job.worker_input(run_request("CCCC"))["contract"] == "kkvim-d2-worker/1"
    assert d2_job.worker_command("CCCC")[-1] == "kkvim_d2_worker"
    job = d2_job.parse_output(json.dumps(compute(sent)), sent)
    record = d2_job.d2_record(job, req)
    assert record["state"] == "ok" and record["scheme"] == "SSSS_FULL_DISCRETE" and record["supports"] == "SSSS"
    assert record["field"].shape == (21, 25) and record["energy_J"] < 0
    assert d2_job.title_of(record) == d2_job.TITLE_SSSS and "D2" not in d2_job.title_of(record)
    rows = dict(d2_job.detail_rows(record))
    assert "Невязка D·Δ_h²w − q" in rows and not any("e_D2" in k for k in rows)
    other = {**sent, "contract": "kkvim-d2-worker/1"}
    assert d2_job.parse_output(json.dumps(compute(sent)), other)["state"] == d2_job.FAILED  # the answer of another contract
    assert d2_job.d2_record(job, run_request(n_x=22))["state"] == d2_job.FAILED  # the record of other inputs
    assert "МКР SSSS" in d2_job.pending_record("SSSS")["reason"] and "МКР D2" in d2_job.pending_record("CCCC")["reason"]


class Outcome(SimpleNamespace):
    pass


def test_the_comparison_shows_the_computed_full_discrete_row_next_to_navier():
    req = run_request(n_x=20, n_y=24)
    sent = d2_job.worker_input(req)
    fd = d2_job.d2_record(d2_job.parse_output(json.dumps(compute(sent)), sent), req)
    D = fd["D"]
    w = fd["field"] * (1 + 1e-4)  # a stand-in KK-VIM field, 1e-4 above omega_h
    outcome = Outcome(is_demo=False, has_field=True, diagnostic_only=False, is_error=False, requested_completed=True,
                      status="RESEARCH_LIMIT_REACHED", request=SimpleNamespace(**vars(req), N=2), w=w, w_bar=None, D=D,
                      mark=None, x=np.linspace(0, 1.0, 21), y=np.linspace(0, 2.0, 25))
    nav_beta = 0.0101286630552  # Navier, b/a = 2 (stand-in value of the live record)
    nav = {"state": "ok", "M": 99, "x": 0.5, "y": 1.0, "w_coef": nav_beta, "w_m": nav_beta * PLATE["q"] / D,
           "error_bound_coef": 1e-12, "D": D, "method": "navier", "source": "navier", **PLATE}
    c = benchmarks.compare(outcome, navier=nav, d2=fd)
    kinds = [row.reference.kind for row in c.rows]
    assert kinds == ["FD_SSSS_live", "navier_live"] and c.executed and not c.saved
    fd_row = c.rows[0]
    assert fd_row.rel_pct == pytest.approx(1e-2, rel=1e-6)  # the stand-in difference: finite-N part only
    assert any("Сеточная погрешность" in n and "β_МКР SSSS − β_Навье" in n for n in c.notes)
    assert benchmarks.state_title(c) == benchmarks.LIVE_TITLE
    assert "r4_spectral_control" in benchmarks.row_source(c, fd_row)


def test_the_real_process_answers():
    req = run_request(n_x=16, n_y=16)
    job = d2_job.D2Job(d2_job.worker_input(req))
    import time

    t0 = time.monotonic()
    while job.poll() is None and time.monotonic() - t0 < 120:
        time.sleep(0.05)
    record = d2_job.d2_record(job.poll(), req)
    assert record["state"] == "ok" and record["scheme"] == "SSSS_FULL_DISCRETE"
    assert record["timing"]["wall_s"] > 0 and job.terminate()


def test_the_project_file_keeps_the_ssss_choice_and_reads_earlier_files(tmp_path):
    from kkvim_gui.model import project_file
    from kkvim_gui.model.setup_state import SetupState

    state = SetupState().with_choice(supports="SSSS", with_fd_ssss=True)
    assert state.d2 and not SetupState().with_choice(supports="SSSS").d2  # off by default for SSSS
    path = tmp_path / "p.kkv"
    project_file.write(path, state)
    assert '"with_fd_ssss": true' in path.read_text(encoding="utf-8") and project_file.read(path).state == state
    plain = SetupState().with_choice(supports="SSSS")
    project_file.write(path, plain)  # not chosen: the key is not written, the file is exactly the earlier format
    assert "with_fd_ssss" not in path.read_text(encoding="utf-8") and project_file.read(path).state == plain
