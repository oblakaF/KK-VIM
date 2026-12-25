"""R11 (D-071) in the GUI: the separate nonlinear window, its own process (the command line itself), progress, «Стоп», the analysis
window of a saved package, the reference of the same discrete problem (accepted levels only), the report, saving and reopening.

The GUI computes nothing: a GUI run and a command-line run with the same input give byte-identical data files; the analysis reads
the package. Linear windows and the reopening of linear folders are unchanged.
"""

import hashlib
import json
import subprocess
import sys
import time

import numpy as np
import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
pytest.importorskip("pyqtgraph")

from kkvim_gui.analysis.nonlinear_window import NonlinearAnalysisWindow  # noqa: E402
from kkvim_gui.app import GuiApplication  # noqa: E402
from kkvim_gui.backend import nonlinear_job as nj  # noqa: E402
from kkvim_gui.backend import nonlinear_package as npk  # noqa: E402
from kkvim_gui.main_window.nonlinear_view import NonlinearRunWindow  # noqa: E402
from kkvim_gui.session import Session  # noqa: E402

E0T4 = 4.2e7 / 2e-4 * 0.02**4  # q_bar = 1 at a = 1 m
CASE = {"a": 1.0, "b": 1.0, "t": 0.02, "sigma_s": 4.2e7, "e_s": 2e-4, "q_levels": [0.5 * E0T4, 1.0 * E0T4, 2.0 * E0T4], "n_x": 12, "n_y": 12}


def wait(qtbot, condition, timeout=300_000):
    qtbot.waitUntil(condition, timeout=timeout)


def run_window(qtbot, tmp_path, case=CASE):
    w = NonlinearRunWindow(Session(settings=None), tmp_path / "runs")
    qtbot.addWidget(w)
    w.set_inputs(case)
    assert w.start() is not None
    wait(qtbot, lambda: w.job is None)
    return w


def digests(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir()) if p.is_file()}


@pytest.fixture(scope="module")
def complete(tmp_path_factory, qapp):
    """One complete GUI run (three accepted levels) shared by the read-only tests."""
    tmp = tmp_path_factory.mktemp("r11_complete")
    w = NonlinearRunWindow(Session(settings=None), tmp / "runs")
    w.set_inputs(CASE)
    w.start()
    t0 = time.monotonic()
    while w.job is not None and time.monotonic() - t0 < 300:
        qapp.processEvents()
        time.sleep(0.02)
    yield w, tmp
    w.close()
    w.deleteLater()  # deleted while QApplication lives: a Qt object destroyed at interpreter exit can crash the process (0xC0000409)
    qapp.processEvents()


def test_gui_run_is_the_command_line_run(complete, tmp_path):
    w, _ = complete
    assert w.record["state"] == nj.SAVED and w.record["exit_code"] == 0 and w.analysis_button.isEnabled()
    assert any(e["event"] == "outer" for e in w.record["events"]) and w.progress.value() == 3
    out = tmp_path / "cli"
    argv = nj.command(w.inputs(), out)
    assert subprocess.run(argv, capture_output=True, timeout=300).returncode == 0
    gui, cli = digests(w.last_folder), digests(out)
    data = [name for name in gui if name != "result.json"]
    assert set(gui) == set(cli) and all(gui[name] == cli[name] for name in data)  # result.json differs only in the --out path
    a, b = (json.loads((f / "result.json").read_text(encoding="utf-8")) for f in (w.last_folder, out))
    for doc in (a, b):
        doc.pop("program"), doc.pop("provenance")
    assert a == b


def test_analysis_window_reads_the_package(complete, qtbot):
    w, tmp = complete
    win = NonlinearAnalysisWindow(Session(settings=None), npk.load(w.last_folder), tmp / "work")
    qtbot.addWidget(win)
    assert [win.tabs.tabText(i) for i in range(win.tabs.count())] == ["Обзор", "Нагрузка — прогиб", "Итерации", "Поля", "Значения"]
    pkg = win.pkg
    assert pkg.doc["status"] == "COMPLETED_ALL_LEVELS" and win.levels_model.rowCount() == 3
    # load–deflection: the stored w at the centre, the unloaded state first; the chart tools of P5–P8 are attached
    rows = dict((c.key, c) for c in win.ld_figure.curves())["centre"].rows()
    assert [r[2] for r in rows[1:]] == [lv["w_centre"] for lv in pkg.levels] and rows[0][1:] == (0.0, 0.0)
    assert win.ld_figure.tools.toolbar is not None and win.ld_figure.tools.interaction.snap_button is not None
    spec = win.ld_figure.tools.spec("en")
    assert npk.FIGURE_MARK in spec.marks
    # fields: every quantity draws the stored values (unit factor only); sections give the stored SI values
    f = pkg.fields(3)
    for index, key in enumerate(npk.QUANTITIES):
        win.quantity.setCurrentIndex(index)
        assert np.array_equal(win.field.values(), npk.display_values(pkg, 3, key))
    win.quantity.setCurrentIndex(list(npk.QUANTITIES).index("sigma_i_bottom"))
    win.at_y.set_index(6)
    assert win.sec_x.rows() == [(float(x), float(v)) for x, v in zip(f["x"], f["sigma_i_bottom"][:, 6])]
    assert win.values_model.rowCount() == 13 * 13
    # iterations: the outer history of the package
    outer = dict((c.key, c) for c in win.outer_figure.curves())["delta"].rows()
    assert len(outer) == sum(lv["n"] for lv in pkg.levels)


def test_reference_of_the_same_discrete_problem(complete, qtbot):
    w, tmp = complete
    win = NonlinearAnalysisWindow(Session(settings=None), npk.load(w.last_folder), tmp / "work_ref")
    qtbot.addWidget(win)
    before = digests(w.last_folder)
    win.reference_button.click()
    wait(qtbot, lambda: win.reference_job is None)
    assert win.reference is not None and [r["level"] for r in win.reference["levels"]] == [1, 2, 3]
    for r in win.reference["levels"]:
        assert r["full2d_converged"] and 1e-4 < r["centre_relative_difference"] < 1e-1  # the N = 1 method error (review 8.2)
        assert abs(r["n1_residual_Y_reference"] - r["n1_residual_Y_solver"]) <= 1e-12
    assert win.reference_model.rowCount() == 3 and digests(w.last_folder) == before


def test_report_and_reopening(complete, qtbot, tmp_path):
    w, tmp = complete
    gui = GuiApplication(Session(settings=None), protocol_dir=str(tmp_path / "protocols"))
    qtbot.addWidget(gui.main_window)
    win = gui.open_saved(str(w.last_folder))  # «Открыть сохранённый расчёт…» recognises an R11 package
    assert isinstance(win, NonlinearAnalysisWindow)
    qtbot.addWidget(win)
    before = digests(w.last_folder)
    result = win.build_report(tmp_path / "report", "ru")
    folder = result["folder"]
    manifest = json.loads(result["manifest"].read_text(encoding="utf-8"))
    for name, sha in manifest["files"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == sha
    assert {"report.pdf", "tables/load_deflection.csv", "tables/result.json", "figures/load_deflection.png"} <= set(manifest["files"])
    assert (folder / "tables/load_deflection.csv").read_bytes() == (w.last_folder / "load_deflection.csv").read_bytes()
    assert manifest["diagnostic_levels"] == [] and manifest["application_status"] == "RESEARCH / NOT_QUALIFIED"
    saved = win.save_package(tmp_path / "saved")
    again = gui.open_saved(str(saved))
    qtbot.addWidget(again)
    assert isinstance(again, NonlinearAnalysisWindow) and again.pkg.doc == win.pkg.doc and digests(w.last_folder) == before
    gui.main_window.close()


def test_protective_level_is_diagnostic_everywhere(qtbot, tmp_path):
    case = dict(CASE, q_levels=[1.0 * E0T4, 2.0 * E0T4, 3.0 * E0T4], policy={"n_max": 5})
    w = run_window(qtbot, tmp_path, case)
    assert w.record["state"] == nj.SAVED and w.record["exit_code"] == 6
    win = NonlinearAnalysisWindow(Session(settings=None), npk.load(w.last_folder), tmp_path / "work")
    qtbot.addWidget(win)
    doc = win.pkg.doc
    assert doc["status"] == "STOPPED_AT_LEVEL" and doc["numerical_policy"]["n_max"]["status"].startswith("USER_SUPPLIED")
    failed = [lv for lv in doc["levels"] if not lv["accepted"]]
    assert len(failed) == 1 and failed[0]["status"] == "MAX_OUTER" and failed[0]["role"] == "diagnostic"
    index = win.field_levels.index(failed[0]["level"])
    win.level_choice.setCurrentIndex(index)
    assert win.field.outcome.diagnostic_only and "ДИАГНОСТИКА" in win.field_note.text()
    assert "DIAGNOSTIC" in " ".join(win.publisher.spec("en").marks) or "ДИАГНОСТИКА" in " ".join(win.publisher.spec("ru").marks)
    if win.pkg.accepted:
        win.reference_button.click()
        wait(qtbot, lambda: win.reference_job is None)
        assert failed[0]["level"] not in [r["level"] for r in win.reference["levels"]]  # a diagnostic level is never compared
    else:
        assert not win.reference_button.isEnabled()


def test_stop_leaves_no_process_and_no_folder(qtbot, tmp_path, monkeypatch):
    w = NonlinearRunWindow(Session(settings=None), tmp_path / "runs")
    qtbot.addWidget(w)
    w.set_inputs(dict(CASE, n_x=96, n_y=96, q_levels=[1.0 * E0T4, 2.0 * E0T4, 3.0 * E0T4, 4.0 * E0T4]))
    job = w.start()
    wait(qtbot, lambda: len(job.events) >= 2, 120_000)
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    w.stop_button.click()
    assert w.job is None and w.record["state"] == nj.CANCELLED and job._process.poll() is not None
    assert not any((tmp_path / "runs").glob("r11_*/result.json")) and not any((tmp_path / "runs").glob(".*kkvim-partial*"))
    assert "остановлен" in w.state.text() and w.run_button.isEnabled()


def test_refused_and_invalid_input(qtbot, tmp_path):
    w = NonlinearRunWindow(Session(settings=None), tmp_path / "runs")
    qtbot.addWidget(w)
    w.fields["t"].setText("abc")
    assert w.start() is None and "не число" in w.state.text()
    w.set_inputs(dict(CASE, q_levels=[2.0 * E0T4, 1.0 * E0T4]))  # not increasing: refused by kkvim itself
    w.start()
    wait(qtbot, lambda: w.job is None)
    assert w.record["state"] == nj.REFUSED and "возрастать" in w.state.text() and not w.analysis_button.isEnabled()


def test_linear_saved_folder_still_opens_the_linear_window(qtbot, tmp_path):
    from kkvim import cli
    from kkvim_gui.analysis.window import AnalysisWindow

    out = tmp_path / "linear"
    cli.main(["run", "--a", "1", "--b", "1", "--t", "0.01", "--E", "2.1e11", "--nu", "0.3", "--q", "1000", "--nx", "16", "--ny", "16",
              "--out", str(out)])
    assert not npk.is_package(out)
    gui = GuiApplication(Session(settings=None))
    qtbot.addWidget(gui.main_window)
    win = gui.open_saved(str(out))
    qtbot.addWidget(win)
    assert isinstance(win, AnalysisWindow)
    gui.main_window.close()


def test_the_model_choice_shows_the_r11_panel(qtbot):
    """KK-VIM-GUI-USER-WORKFLOW-01: R11 is chosen in «Модель расчёта» of the setup; its existing panel is shown there."""
    gui = GuiApplication(Session(settings=None))
    qtbot.addWidget(gui.main_window)
    gui.main_window.show()
    gui.main_window.new_project()
    gui.main_window.setup_model.set_choice(model="r11")
    panel = gui.main_window.setup_view.pages.currentWidget()
    assert isinstance(panel, NonlinearRunWindow) and panel.isVisible() and panel is gui.model_panels["r11"]
    assert gui.main_window.nav.buttons.keys() == {"start", "setup", "run"}  # the linear navigation is unchanged
    gui.main_window.close()


def test_command_of_the_job():
    argv = nj.command(dict(CASE, policy={"tau_out": 1e-7, "n_max": 50}, elastic_restart=True), "OUT", python="PY")
    assert argv[:5] == ["PY", "-I", "-m", "kkvim", "run-nonlinear-cccc-n1"] and "--progress" in argv and "--elastic-restart" in argv
    assert argv[argv.index("--tau-out") + 1] == "1e-07" and argv[argv.index("--n-max") + 1] == "50"
    with pytest.raises(nj.JobInputError):
        nj.command(dict(CASE, t=float("nan")), "OUT")
    assert sys.executable == nj.command(CASE, "OUT")[0]
