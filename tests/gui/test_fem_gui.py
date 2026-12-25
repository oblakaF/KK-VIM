"""The live independent FEM in the windows (GUI-VIM-N16-COMPARISON-01, FEM extension).

- «Независимый МКЭ»: FEM-only runs (loads × meshes), the table, the mesh-refinement differences, the result window (mesh,
  deflection, sections, element and recovered moments/stresses, values), CSV, PDF, the package reopened through
  «Открыть сохранённый расчёт…», «Стоп» (the running job terminated, the rest not run);
- the comparison of approximations with the live FEM: one FEM job per load after the KK-VIM runs, the FEM curve and rows
  labelled «рассчитан», distinct from the stored FEM; «Стоп» during the FEM stage; the project file keeps the choice.
"""

import json

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
pytest.importorskip("pyqtgraph")
pytest.importorskip("skfem")

from kkvim_gui.analysis.approximations import ApproximationWindow  # noqa: E402
from kkvim_gui.analysis.fem_view import FemResultWindow  # noqa: E402
from kkvim_gui.app import GuiApplication  # noqa: E402
from kkvim_gui.backend import d2_job, fem_job, kkvim_adapter, navier_job  # noqa: E402
from kkvim_gui.backend.process import INPUT, OK  # noqa: E402
from kkvim_gui.model import project_file as pf  # noqa: E402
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


class InlineD2:
    def __init__(self, inputs):
        self.inputs = inputs

    def poll(self):
        from kkvim_d2_worker import compute

        return d2_job.parse_output(json.dumps(compute(self.inputs)), self.inputs)

    def terminate(self, timeout=2.0):
        return True


class InlineFEM:
    created = []

    def __init__(self, inputs):
        self.inputs = inputs
        InlineFEM.created.append(inputs)

    def poll(self):
        from kkvim_fem_worker import compute

        return fem_job.parse_output(json.dumps(compute(self.inputs)), self.inputs)

    def terminate(self, timeout=2.0):
        return True


class HangingFEM(InlineFEM):
    terminated = []

    def poll(self):
        return None

    def terminate(self, timeout=2.0):
        HangingFEM.terminated.append(self.inputs)
        return True


@pytest.fixture
def gui(qtbot, tmp_path):
    InlineFEM.created = []
    g = GuiApplication(Session(settings=None), protocol_dir=tmp_path / "runs")
    m = g.main_window
    qtbot.addWidget(m)
    m.runs.process_factory, m.runs.navier_factory, m.runs.d2_factory, m.runs.fem_factory = InlineProcess, InlineNavier, InlineD2, InlineFEM
    m.set_state("setup")
    yield g
    for w in list(g.analysis_windows):
        w.close()
    if g.fem_window is not None:
        g.fem_window.close()
    m.runs.shutdown()
    g.help.close()


def plate(m, n, q="1"):
    for key, text in (("a", "1"), ("b", "1"), ("h", "10"), ("E", "210"), ("nu", "0,3"), ("q", q), ("n_x", n), ("n_y", n)):
        m.set_text(key, text)
    m.set_unit("q", "kPa")
    m.set_unit("h", "mm")


def finish(main, qtbot, timeout=300000):
    qtbot.waitUntil(lambda: main.runs.active is None and not main.runs.references_pending
                    and not any(s.active for s in main.runs.series), timeout=timeout)


def test_fem_only_window_runs_exports_and_reopens(gui, qtbot, tmp_path):
    w = gui.open_fem()
    w.factory = InlineFEM
    assert gui.main_window.setup_view.fem_window_button.text().startswith("Только МКЭ")  # in «Методы расчёта и сравнение»
    w.supports.setCurrentIndex(w.supports.findData("CCCC"))
    w.fields["loads"].setText("1000; 2000")
    w.fields["meshes"].setText("8; 16")
    assert w.start()
    qtbot.waitUntil(lambda: not w.running, timeout=120000)
    assert [r[3] for r in w.rows] == [fem_job.STATE_TEXT[fem_job.OK]] * 4
    assert [(r[1], r[2]) for r in w.rows] == [(1000.0, "8×8"), (1000.0, "16×16"), (2000.0, "8×8"), (2000.0, "16×16")]
    assert w.rows[2][4] == pytest.approx(2 * w.rows[0][4], rel=1e-12)  # linear in q
    diffs = w.refinement_rows()
    assert len(diffs) == 2 and diffs[0][1:3] == (8, 16)
    csv = w.save_csv(tmp_path / "runs.csv").read_text(encoding="utf-8")
    assert "Taylor, Govindjee" in csv and "сохранённые данные" in csv and "refinement" in csv  # stored: q = 1000 Pa only
    w.table.selectRow(1)
    assert w.open_selected() is not None
    res = gui.analysis_windows[-1]
    assert isinstance(res, FemResultWindow)
    assert [res.tabs.tabText(i) for i in range(res.tabs.count())] == ["Сетка", "Прогиб", "Сечения", "Моменты и напряжения", "Значения"]
    assert res.mesh_edges == 3 * 2 * 16 * 16
    values, _, unit, kind = res.moment_values("sigma_x_bottom", "element")
    assert kind == "element" and unit == "МПа" and len(values) == 2 * 16 * 16
    res.kind.setCurrentIndex(1)  # recovered vertex values: labelled post-processing
    assert "постобработка" in res.moment_note.text()
    pkg = res.save_package(tmp_path / "pkg")
    report = res.build_report(tmp_path)
    assert report["pdf"].stat().st_size > 1000
    again = gui.open_saved(str(pkg))
    assert isinstance(again, FemResultWindow) and again.record["beta_a"] == res.record["beta_a"] and again.record["saved_from"]
    assert w.build_report(tmp_path)["pdf"].is_file()


def test_fem_only_stop_terminates_and_skips_the_rest(gui, qtbot):
    w = gui.open_fem()
    HangingFEM.terminated = []
    w.factory = HangingFEM
    w.fields["meshes"].setText("8; 16; 32")
    assert w.start() and w.running
    w.stop()
    assert not w.running and len(HangingFEM.terminated) == 1
    assert [r.get("state") for r in w.records] == [fem_job.CANCELLED, fem_job.NOT_RUN, fem_job.NOT_RUN]
    assert all(r[4] is None for r in w.rows)  # no value invented for a cancelled or skipped job


def test_comparison_with_live_fem(gui, qtbot, tmp_path):
    main = gui.main_window
    m = main.setup_model
    m.set_choice(supports="CCCC")
    plate(m, "16")
    m.set_choice(compare=True, approximations={1, 2}, cmp_cccc_s1=2, cmp_cccc_s26=2, cmp_fem=True, cmp_fem_mesh=16,
                 load_mode="series")
    m.set_text("q_series", "1; 2")
    view = main.setup_view
    assert view.cmp_fem.isChecked() and view.cmp_fem_mesh.value() == 16
    series = main._start_run()
    finish(main, qtbot)
    assert [i["q"] for i in InlineFEM.created] == [1000.0, 2000.0] and all(i["m_x"] == 16 for i in InlineFEM.created)
    data = approximation_data(series, main.runs)
    assert data.fem_mesh == (16, 16) and data.fem_at(1000.0) is not None and data.fem_at(2000.0) == pytest.approx(2 * data.fem_at(1000.0))
    win = gui.open_series(series.series_id)
    assert isinstance(win, ApproximationWindow)
    assert "fem" in win.ld_figure.items and "stored_FEM" in win.ld_figure.items  # executed and stored kept apart
    assert "рассчитан" in win.boxes["fem"].text()
    kinds = [(r[1], r[2]) for r in win.ref_rows]
    assert ("МКЭ Морли", "рассчитан (kkvim_fem_worker)") in kinds and ("FEM", "сохранённые данные (не рассчитывались)") in kinds
    assert any(r[2] == "fem_solve_s" for r in win.time_rows) and any(r[2] == "kkvim_wall_s" for r in win.time_rows)
    live = data.fem_at(1000.0)
    stored = data.stored_at(1000.0, "FEM")
    assert live == pytest.approx(stored, rel=1e-12)  # the same forms on the same 16 x 16 mesh as the stored benchmark
    csv = win.save_csv(tmp_path / "c.csv").read_text(encoding="utf-8")
    assert "МКЭ (рассчитан), mm" in csv and "fem_solve_s" in csv  # wall_s is set by FEMJob (process timer), not by the inline job
    assert win.open_fem() is not None and isinstance(gui.analysis_windows[-1], FemResultWindow)
    report = win.build_report(tmp_path / "rep", "ru")
    manifest = json.loads(report["manifest"].read_text(encoding="utf-8"))
    assert manifest["fem"] and (report["folder"] / "fem_q1_package" / "manifest.json").is_file()
    text = pf.dumps(m.state, "fem")
    assert '"cmp_fem": true' in text and pf.loads(text).state == m.state


def test_stop_during_the_fem_stage(gui, qtbot):
    main = gui.main_window
    main.runs.fem_factory = HangingFEM
    HangingFEM.terminated = []
    m = main.setup_model
    plate(m, "16")
    m.set_choice(compare=True, approximations={1}, cmp_fem=True, cmp_fem_mesh=8, load_mode="series")
    m.set_text("q_series", "1; 2")
    series = main._start_run()
    qtbot.waitUntil(lambda: series.stage == "fem", timeout=120000)
    assert series.active and main.runs.active is None
    main.runs.stop_series(series.series_id)
    assert series.status == "cancelled" and len(HangingFEM.terminated) == 1
    assert [r["state"] for r in series.fem.values()] == [fem_job.CANCELLED, fem_job.NOT_RUN]
    data = approximation_data(series, main.runs)
    assert data.fem_at(1000.0) is None and data.fem_at(2000.0) is None
