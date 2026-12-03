"""Integration of the two GUI branches (KK-VIM-GUI-UNIFIED-COMPARISON-INTEGRATION-01).

- SSSS comparison of approximations VIM-N with «МКР — двумерный SSSS» chosen: the full discrete solution of Pi_h
  (``kkvim_ssss_fd_worker``) computed for the runs of the comparison appears in the comparison data, the table, the
  plots, the reference table, the CSV and the PDF, named by its scheme (never «D2»), computed once per q and reused
  with its run named, exactly like D2 for CCCC (QA_REPORT KK-VIM-GUI-VIM-N16-LIVE-FEM-QA-01, section 5, items 5-6);
- the project file: an SSSS setup without the Pi_h choice has the run_config of the earlier program (no
  "independent_d2"), so every earlier SSSS project still opens; with the choice it is recorded; schema versions 1 and 2.
"""

import json

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
pytest.importorskip("pyqtgraph")

from kkvim_gui.analysis.approximations import ApproximationWindow, headers_of  # noqa: E402
from kkvim_gui.backend import d2_job, kkvim_adapter, navier_job  # noqa: E402
from kkvim_gui.backend.process import INPUT, OK  # noqa: E402
from kkvim_gui.main_window.window import MainWindow  # noqa: E402
from kkvim_gui.model.approximations import approximation_data  # noqa: E402
from kkvim_gui.session import Session  # noqa: E402


class InlineProcess:
    def __init__(self, request):
        self.request, self.message = request, None

    def poll(self):
        if self.message is None:
            try:
                self.message = (OK, kkvim_adapter.execute(self.request))
            except kkvim_adapter.AdapterInputError as exc:
                self.message = (INPUT, str(exc))
        return self.message

    def terminate(self, timeout=2.0):
        return True


class InlineNavier:
    def __init__(self, inputs):
        self.inputs = inputs

    def poll(self):
        from kkvim_navier_worker import compute

        return navier_job.parse_output(json.dumps(compute(self.inputs)), self.inputs)

    def terminate(self, timeout=2.0):
        return True


class InlineFD:
    """The worker of the request's own scheme (the contract chosen by d2_job.worker_input), computed inline."""
    created = []

    def __init__(self, inputs):
        self.inputs = inputs
        InlineFD.created.append(self)

    def poll(self):
        if self.inputs["supports"] == "SSSS":
            from kkvim_ssss_fd_worker import compute
        else:
            from kkvim_d2_worker import compute
        return d2_job.parse_output(json.dumps(compute(self.inputs)), self.inputs)

    def terminate(self, timeout=2.0):
        return True


@pytest.fixture
def main(qtbot, tmp_path):
    InlineFD.created = []
    w = MainWindow(Session(settings=None), protocol_dir=tmp_path / "runs", process_factory=InlineProcess)
    w.runs.navier_factory = InlineNavier
    w.runs.d2_factory = InlineFD
    qtbot.addWidget(w)
    w.set_state("setup")
    return w


def finish(main, qtbot, timeout=300000):
    qtbot.waitUntil(lambda: main.runs.active is None and not main.runs.references_pending
                    and not any(s.active for s in main.runs.series), timeout=timeout)


def plate(m, n, q="1"):
    for key, text in (("a", "1"), ("b", "1"), ("h", "10"), ("E", "210"), ("nu", "0,3"), ("q", q), ("n_x", n), ("n_y", n)):
        m.set_text(key, text)
    m.set_unit("q", "kPa")
    m.set_unit("h", "mm")


def test_ssss_comparison_shows_the_computed_full_discrete_solution(main, qtbot, tmp_path):
    m = main.setup_model
    plate(m, "16")
    m.set_choice(with_fd_ssss=True)
    m.set_choice(compare=True, approximations={1, 2, 3}, cmp_r4_mode="research_stop")
    series = main._start_run()
    assert series is not None and series.kind == "approximations"
    finish(main, qtbot)
    data = approximation_data(series, main.runs)

    # computed once for the single q (Pi_h does not depend on N) by the SSSS worker, reused with its run named
    assert len(InlineFD.created) == 1 and InlineFD.created[0].inputs["contract"] == "kkvim-ssss-fd-worker/1"
    assert data.d2 and data.fd_name == "МКР SSSS (Π_h)"
    w_fd = data.d2_at(1000.0)
    assert w_fd is not None and w_fd > 0
    from kkvim_ssss_fd_worker import compute

    assert w_fd == compute(InlineFD.created[0].inputs)["result"]["w_centre_m"]  # the value of the worker, nothing rescaled
    first = data.points[0].run_id
    assert [p.d2_reused_from for p in data.points] == [None, first, first]
    assert all(p.point.d2_w_m == w_fd for p in data.points)

    w = ApproximationWindow(Session(settings=None), data)
    qtbot.addWidget(w)
    headers = w.headers
    assert headers == headers_of(data) and "МКР SSSS (Π_h) (рассчитан), mm" in headers and "Δ к МКР SSSS (Π_h), %" in headers
    assert not any("D2" in h for h in headers)
    col = headers.index("МКР SSSS (Π_h) (рассчитан), mm")
    assert all(r[col] == pytest.approx(w_fd * 1000.0, rel=0, abs=0) for r in w.table_rows)
    assert "d2" in w.boxes and "МКР SSSS" in w.boxes["d2"].text()
    xs, ys = w.ld_figure.items["d2"].getData()
    assert list(ys) == [w_fd * 1000.0]
    refs = [r for r in w.ref_rows if r[1] == "МКР SSSS (Π_h)"]
    assert len(refs) == 1 and refs[0][4] == w_fd * 1000.0 and "Π_h" in refs[0][10]
    assert not any(r[1] == "МКР D2" for r in w.ref_rows)
    text = w.save_csv(tmp_path / "c.csv").read_text(encoding="utf-8")
    assert "МКР SSSS (Π_h) (рассчитан), mm" in text and repr(w_fd * 1000.0) in text
    report = w.build_report(tmp_path / "rep", "ru")
    assert report["pdf"].stat().st_size > 1000


def test_ssss_comparison_without_the_choice_has_no_fd(main, qtbot):
    m = main.setup_model
    plate(m, "16")
    m.set_choice(compare=True, approximations={1})
    series = main._start_run()
    finish(main, qtbot)
    data = approximation_data(series, main.runs)
    assert not data.d2 and not InlineFD.created and data.d2_at(1000.0) is None


def test_cccc_comparison_keeps_the_d2_name(main, qtbot):
    m = main.setup_model
    m.set_choice(supports="CCCC")
    plate(m, "16")
    m.set_choice(compare=True, approximations={1, 2}, cmp_cccc_s1=2, cmp_cccc_s26=2)
    series = main._start_run()
    finish(main, qtbot)
    data = approximation_data(series, main.runs)
    assert data.fd_name == "D2" and len(InlineFD.created) == 1
    assert InlineFD.created[0].inputs["contract"] == "kkvim-d2-worker/1"
    assert "D2 (рассчитан), mm" in headers_of(data)


def test_project_run_config_of_earlier_ssss_files_is_unchanged():
    from kkvim_gui.model import project_file
    from kkvim_gui.model.setup_state import SetupState, to_config

    plain = SetupState().with_choice(supports="SSSS")
    assert "independent_d2" not in to_config(plain)["method"]  # as written by the program before the SSSS Pi_h choice
    assert to_config(SetupState().with_choice(supports="CCCC"))["method"]["independent_d2"] is True  # CCCC unchanged
    chosen = SetupState().with_choice(supports="SSSS", with_fd_ssss=True)
    assert to_config(chosen)["method"]["independent_d2"] is True
    # an SSSS document of the earlier program (version 1, no with_fd_ssss, no independent_d2) still opens
    doc = json.loads(project_file.dumps(plain, "old"))
    assert doc["schema_version"] == 1 and "with_fd_ssss" not in doc["setup"]
    assert project_file.loads(json.dumps(doc)).state == plain
    # a document that claims the Pi_h choice in run_config but not in setup is inconsistent
    doc["run_config"]["method"]["independent_d2"] = True
    with pytest.raises(project_file.ProjectError):
        project_file.loads(json.dumps(doc))


def test_project_with_fd_and_comparison_is_version_2_and_round_trips(tmp_path):
    from kkvim_gui.model import project_file
    from kkvim_gui.model.setup_state import SetupState

    state = SetupState().with_choice(supports="SSSS", with_fd_ssss=True)
    v1 = json.loads(project_file.dumps(state, "p"))
    assert v1["schema_version"] == 1 and v1["setup"]["with_fd_ssss"] is True and "comparison" not in v1["setup"]
    state2 = state.with_choice(compare=True, approximations=frozenset({1, 2, 3}), cmp_fem=True)
    path = tmp_path / "p.kkv"
    project_file.write(path, state2)
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["schema_version"] == 2 and doc["setup"]["with_fd_ssss"] is True and doc["setup"]["comparison"]["cmp_fem"]
    assert doc["run_config"]["method"]["independent_d2"] is True
    assert project_file.read(path).state == state2


def test_report_text_names_only_the_references_of_the_comparison():
    """The PDF paragraph lists the references actually computed for this comparison (SSSS: Navier and Pi_h; CCCC: D2)."""
    import inspect

    from kkvim_gui.analysis import approximations as an

    source = inspect.getsource(an.ApproximationWindow.build_report)
    assert "Навье, D2 (CCCC) и МКР SSSS" not in source and "d.fd_name" in source


# --- KK-VIM-UNIFIED-CERTIFIED-APPLICATION-01: the certified CCCC continuation of D-075 in the comparison (D-077) -----------

def test_cccc_comparison_with_certified_continuation(main, qtbot):
    m = main.setup_model
    m.set_choice(supports="CCCC")
    plate(m, "12")
    m.set_choice(compare=True, approximations={1, 2, 4}, cmp_cccc_s1=4, cmp_cccc_s26=4)
    assert main.setup_model.state.certified
    series = main._start_run()
    finish(main, qtbot)
    data = approximation_data(series, main.runs)
    runs = {p.N: main.runs.get(p.run_id) for p in data.points}
    for N in (2, 4):  # s = 3, 4 through the solver's certificate of each run, production defaults
        o = runs[N].outcome
        assert o.status == "COMPLETED_FIXED_HALF_STEPS" and o.s == 4 and o.certificate["summary"]["outcome"] == "CERTIFIED"
        assert data.at(N, 1000.0).on_curve and data.at(N, 1000.0).budget.endswith("P = 2000 бит)")
    assert runs[1].outcome.certificate is None and data.at(1, 1000.0).on_curve
    assert data.d2 and data.d2_at(1000.0) is not None and len(InlineFD.created) == 1


def test_uncertified_run_is_not_a_point_of_the_comparison(main, qtbot):
    m = main.setup_model
    m.set_choice(supports="CCCC")
    plate(m, "12")
    m.set_choice(with_d2=False, compare=True, approximations={1, 2}, cmp_cccc_s1=3, cmp_cccc_s26=3, cert_bits=32)
    series = main._start_run()
    finish(main, qtbot)
    data = approximation_data(series, main.runs)
    failed = data.at(2, 1000.0)
    o = main.runs.get(failed.run_id).outcome
    assert o.status == "CERTIFICATE_EXECUTION_FAILURE" and o.field_role == "diagnostic"
    assert not failed.on_curve and failed.w_m is None and data.curve(2) == []
    assert data.at(1, 1000.0).on_curve  # N = 1 has no certificate and is unaffected
