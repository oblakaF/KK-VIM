"""The comparison of approximations VIM-N in the windows (GUI-VIM-N16-COMPARISON-01).

- the form card «Приближения VIM-N»: selection, explicit budgets, the plan; the main window starts one run per (q, N);
- every point of a VIM-N curve is the run with THAT N (request.N, outcome.request.N) — never a cycle of N = 1;
- Navier (SSSS) is the job computed for these inputs; D2 (CCCC) is computed once per q and reused with its run named;
- stored FEM appears only for exactly matching inputs, labelled stored;
- «Стоп» cancels the rest; a protective stop stays a table row, not a curve point; CSV and PDF exports; a run of the
  comparison opens in its ordinary analysis window (fields, cycles), never with a mixed-N load series.
"""

import json

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
pytest.importorskip("pyqtgraph")

from kkvim_gui.analysis.approximations import ApproximationWindow  # noqa: E402
from kkvim_gui.backend import d2_job, kkvim_adapter, navier_job  # noqa: E402
from kkvim_gui.backend.process import INPUT, OK  # noqa: E402
from kkvim_gui.main_window.window import MainWindow  # noqa: E402
from kkvim_gui.model.approximations import approximation_data, curve_key  # noqa: E402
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


class InlineD2:
    created = []

    def __init__(self, inputs):
        self.inputs = inputs
        InlineD2.created.append(self)

    def poll(self):
        from kkvim_d2_worker import compute

        return d2_job.parse_output(json.dumps(compute(self.inputs)), self.inputs)

    def terminate(self, timeout=2.0):
        return True


@pytest.fixture
def main(qtbot, tmp_path):
    InlineD2.created = []
    w = MainWindow(Session(settings=None), protocol_dir=tmp_path / "runs", process_factory=InlineProcess)
    w.runs.navier_factory = InlineNavier
    w.runs.d2_factory = InlineD2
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


def test_form_card_plan_and_disabled_single_n(main):
    view, m = main.setup_view, main.setup_model
    plate(m, "16")
    assert not view.compare.isChecked() and view.N.isEnabled()
    view.compare.click()
    assert m.state.compare and not view.N.isEnabled() and view.run_button.text() == "▶  Рассчитать сравнение VIM-N"
    view.approx_boxes[4].click()
    assert m.state.approximations == {1, 2, 3, 4}
    assert "research" in m.errors() and not view.try_run()  # SSSS N = 4-6 needs the explicit research choice
    view.cmp_research.click()
    assert "VIM-4" in view.approx_plan.text() and "NOT_EXECUTED_OUTSIDE_DOMAIN" in view.approx_plan.text()  # 16 x 16
    view.approx_boxes[4].click()
    assert "План: 3 отдельных расчётов" in view.approx_plan.text() and "VIM-1 · R3" in view.approx_plan.text()


def test_ssss_comparison_each_curve_is_its_own_N(main, qtbot, tmp_path):
    m = main.setup_model
    plate(m, "16")
    m.set_choice(compare=True, approximations={1, 2, 3}, cmp_r4_mode="research_stop")
    series = main._start_run()
    assert series is not None and series.kind == "approximations" and [r.N for r in series.requests] == [1, 2, 3]
    finish(main, qtbot)
    data = approximation_data(series, main.runs)
    for p in data.points:
        run = main.runs.get(p.run_id)
        assert run.request.N == p.N == run.outcome.request.N and run.snapshot.N == p.N  # a real run with THAT N
    assert all(p.on_curve for p in data.points) and len({p.w_m for p in data.points}) == 3
    nav = data.navier_at(1000.0)
    assert nav is not None and all(main.runs.get(p.run_id).navier["w_m"] == nav for p in data.points)
    w = ApproximationWindow(Session(settings=None), data)
    qtbot.addWidget(w)
    xs, ys = w.n_figure.items["kkvim_n"].getData()
    assert list(xs) == [1, 2, 3] and list(ys) == [p.w_m * 1000.0 for p in data.points]
    w.boxes[curve_key(2)].click()  # VIM-2 hidden: display only
    xs, _ = w.n_figure.items["kkvim_n"].getData()
    assert list(xs) == [1, 3] and not w.ld_figure.items[curve_key(2)].isVisible()
    assert len(w.table_rows) == 3 and [r[1] for r in w.table_rows] == ["VIM-1", "VIM-2", "VIM-3"]
    csv = w.save_csv(tmp_path / "c.csv").read_text(encoding="utf-8")
    assert "VIM-3" in csv and "Навье (рассчитан)" in csv
    report = w.build_report(tmp_path / "rep", "ru")
    assert report["pdf"].stat().st_size > 1000 and json.loads(report["manifest"].read_text(encoding="utf-8"))["runs"][2]["N"] == 3


def test_cccc_comparison_d2_once_stored_fem_and_protective_stop(main, qtbot):
    m = main.setup_model
    m.set_choice(supports="CCCC")
    plate(m, "16")
    m.set_choice(compare=True, approximations={1, 2, 4}, cmp_cccc_s1=2, cmp_cccc_s26=2)
    series = main._start_run()
    finish(main, qtbot)
    data = approximation_data(series, main.runs)
    assert len(InlineD2.created) == 1  # D2 depends only on the plate, q and the grid: computed once, reused
    reused = [p.d2_reused_from for p in data.points]
    assert reused[0] is None and reused[1:] == [data.points[0].run_id] * 2
    assert all(p.point.d2_w_m == data.points[0].point.d2_w_m for p in data.points)
    assert data.stored_kinds and "FEM" in data.stored_kinds  # a = 1 m, h = 10 mm, E = 210 GPa, nu = 0.3, q = 1 kPa, 16 x 16
    assert all(k in ("published", "D2", "FEM") for k in data.stored_kinds)
    assert [p.requested_s for p in data.points] == [2, 2, 2] and [p.s for p in data.points] == [2, 2, 2]
    w = ApproximationWindow(Session(settings=None), data)
    qtbot.addWidget(w)
    assert "stored_FEM" in w.ld_figure.items and "сохранённые данные (не рассчитывались)" in w.ld_figure.specs[-1][1]


def test_stop_cancels_the_rest_and_runs_open_individually(main, qtbot, tmp_path):
    m = main.setup_model
    plate(m, "16")
    m.set_choice(compare=True, approximations={1, 2}, load_mode="series")
    m.set_text("q_series", "1; 2")
    series = main._start_run()
    main.runs.tick()
    finish_first = main.runs.get(series.run_ids[0])
    qtbot.waitUntil(lambda: finish_first.status != "running", timeout=60000)
    active = main.runs.active
    if active is not None:
        main.runs.stop(active.run_id)
    finish(main, qtbot)
    assert series.status == "cancelled" and len(series.run_ids) < 4
    data = approximation_data(series, main.runs)
    assert sum(p.run_id is None for p in data.points) >= 1 and all(not p.on_curve for p in data.points if p.run_id is None)
    run = main.runs.get(series.run_ids[0])
    from kkvim_gui.analysis.window import AnalysisWindow

    a = AnalysisWindow(Session(settings=None), run=run, series=None)  # its own window: field, cycles of THIS run
    qtbot.addWidget(a)
    assert a.outcome.request.N == 1


def test_higher_approximations_stay_unavailable_for_r8_to_r12(qtbot, tmp_path):
    """G: R8/R9 offer VIM-1…3 (N = 2-3 only in research, D-072) and never N = 4-6; R10, R11, R12 show VIM-1 only."""
    from kkvim_gui.main_window.nonlinear_view import BANNER as R11_BANNER
    from kkvim_gui.main_window.shear_view import ShearRunWindow
    from kkvim_gui.main_window.vk_view import SPEC, VKRunWindow

    s = ShearRunWindow(Session(settings=None), tmp_path / "s")
    qtbot.addWidget(s)
    assert (s.N.minimum(), s.N.maximum()) == (1, 3)
    s.N.setValue(6)
    assert s.N.value() == 3
    for model in ("R10", "R12"):
        w = VKRunWindow(Session(settings=None), model, tmp_path / model)
        qtbot.addWidget(w)
        assert "VIM-1" in SPEC[model]["banner"] and not hasattr(w, "N")
    assert "VIM-1" in R11_BANNER

def test_application_opens_the_comparison_window_and_runs_from_it(qtbot, tmp_path):
    """Through GuiApplication: «Сравнение приближений VIM-N…» opens the comparison window with the application header
    (settings, help, F1), and a table row opens the analysis window of THAT run."""
    from kkvim_gui.app import GuiApplication

    gui = GuiApplication(Session(settings=None), protocol_dir=tmp_path / "runs")
    main = gui.main_window
    qtbot.addWidget(main)
    main.runs.process_factory, main.runs.navier_factory, main.runs.d2_factory = InlineProcess, InlineNavier, InlineD2
    main.set_state("setup")
    plate(main.setup_model, "16")
    main.setup_model.set_choice(compare=True, approximations={1, 2})
    series = main._start_run()
    finish(main, qtbot)
    try:
        w = gui.open_series(series.series_id)
        assert isinstance(w, ApproximationWindow) and w in gui.analysis_windows
        assert w.header is not None and w.help_context() == "results.series"
        w.table.selectRow(1)
        assert w.open_selected() is not None
        opened = gui.analysis_windows[-1]
        assert opened is not w and opened.outcome.request.N == 2
    finally:
        for x in list(gui.analysis_windows):
            x.close()
        main.runs.shutdown()
        gui.help.close()
