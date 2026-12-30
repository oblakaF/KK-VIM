"""R8/R9 (D-072) in the GUI: the window of the plate theories, its own process (the command line itself), progress, «Стоп», the
analysis window of a saved package, the references in their own process, the report, saving and reopening, the protective status,
the comparison of Kirchhoff, Mindlin and Reddy. The GUI computes nothing: a GUI run and a CLI run give byte-identical data files.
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

from kkvim_gui.analysis.shear_compare import ComparisonWindow  # noqa: E402
from kkvim_gui.analysis.shear_window import ShearAnalysisWindow  # noqa: E402
from kkvim_gui.app import GuiApplication  # noqa: E402
from kkvim_gui.backend import shear_job as sj  # noqa: E402
from kkvim_gui.backend import shear_package as spk  # noqa: E402
from kkvim_gui.main_window.shear_view import ShearRunWindow  # noqa: E402
from kkvim_gui.session import Session  # noqa: E402

CASE = {"theory": "tsdt", "a": 1.0, "b": 1.0, "t": 0.1, "E": 2.1e11, "nu": 0.3, "q": 1.0e4, "bc": "CC", "n_x": 12, "n_y": 12}


def wait(qtbot, condition, timeout=300_000):
    qtbot.waitUntil(condition, timeout=timeout)


def digests(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir()) if p.is_file()}


def run_window(qtbot, tmp_path, case):
    w = ShearRunWindow(Session(settings=None), tmp_path / "runs")
    qtbot.addWidget(w)
    w.set_inputs(case)
    assert w.start() is not None
    wait(qtbot, lambda: w.job is None)
    return w


@pytest.fixture(scope="module")
def complete(tmp_path_factory, qapp):
    tmp = tmp_path_factory.mktemp("shear_complete")
    w = ShearRunWindow(Session(settings=None), tmp / "runs")
    w.set_inputs(CASE)
    w.start()
    t0 = time.monotonic()
    while w.job is not None and time.monotonic() - t0 < 300:
        qapp.processEvents()
        time.sleep(0.02)
    yield w, tmp
    w.close()
    w.deleteLater()  # deleted while QApplication lives (a Qt object destroyed at interpreter exit can crash the process)
    qapp.processEvents()


def test_gui_run_is_the_command_line_run(complete, tmp_path):
    w, _ = complete
    assert w.record["state"] == sj.SAVED and w.record["exit_code"] == 1 and w.analysis_button.isEnabled()
    assert len(w.record["events"]) == 40  # 20 half-steps on n and 20 on 2n (R9 CC, review R9 5.3)
    out = tmp_path / "cli"
    argv = sj.command("tsdt", w.inputs(), out)
    assert subprocess.run(argv, capture_output=True, timeout=300).returncode == 1
    gui, cli = digests(w.last_folder), digests(out)
    assert set(gui) == set(cli) and all(gui[n] == cli[n] for n in gui if n not in ("result.json", "fields.npz", "factors.npz"))
    for name in ("fields.npz", "factors.npz"):
        with np.load(w.last_folder / name) as a, np.load(out / name) as b:
            assert a.files == b.files and all(np.array_equal(a[k], b[k]) for k in a.files)
    docs = [json.loads((f / "result.json").read_text(encoding="utf-8")) for f in (w.last_folder, out)]
    for d in docs:
        d.pop("program"), d.pop("provenance"), d.pop("seconds")
    assert docs[0] == docs[1]


def test_analysis_window_reads_the_package(complete, qtbot):
    w, tmp = complete
    win = ShearAnalysisWindow(Session(settings=None), spk.load(w.last_folder), tmp / "work")
    qtbot.addWidget(win)
    assert [win.tabs.tabText(i) for i in range(win.tabs.count())] == ["Обзор", "Поля", "По толщине", "Итерации", "Эталоны", "Значения"]
    pkg = win.pkg
    for k in range(win.quantity.count()):
        win.quantity.setCurrentIndex(k)
        key = win.quantity.currentData()
        assert np.array_equal(win.field.values(), spk.display_values(pkg, key))
    win.quantity.setCurrentIndex(win.quantity.findData("Mx"))
    win.at_y.set_index(6)
    f = pkg.fields()
    assert win.sec_x.rows() == [(float(x), float(v)) for x, v in zip(f["x"], f["Mx"][:, 6])]
    assert "Px" in pkg.quantities() and "Rx" in pkg.quantities()
    prof = dict((c.key, c) for c in win.profile_figure.curves())["tau_xz_kinematic"].rows()
    assert len(prof) == 21 and abs(prof[0][1]) == 0.0 and abs(prof[-1][1]) == 0.0  # TSDT: tau(+-t/2) = 0 (kinematics)
    hist = dict((c.key, c) for c in win.history_figure.curves())
    assert "second_grid_rel_dPi_cycle" in hist and len(hist["main_rel_dPi_cycle"].rows()) == 20
    assert win.values_model.rowCount() == 13 * 13
    marks = " ".join(win.publisher.spec("ru").marks)
    assert "R9 · RESEARCH_ONLY" in marks and "MAX_HALFSTEPS" in marks and "ошибки дискретизации" in marks


def test_references_in_their_own_process(complete, qtbot):
    w, tmp = complete
    win = ShearAnalysisWindow(Session(settings=None), spk.load(w.last_folder), tmp / "work_ref")
    qtbot.addWidget(win)
    before = digests(w.last_folder)
    win.reference_button.click()
    wait(qtbot, lambda: win.reference_job is None)
    ref = win.reference
    assert ref is not None and ref["full2d"]["residual"] < 1e-10 and ref["three_d"]["w_bar_centre"] is None
    assert ref["continuum"]["source"].startswith("Ritz") and "two_grid" in ref
    assert abs(ref["separation"]["kkvim_error"]) < 1e-2 and digests(w.last_folder) == before


def test_report_and_reopening(complete, qtbot, tmp_path):
    w, _ = complete
    gui = GuiApplication(Session(settings=None), protocol_dir=str(tmp_path / "protocols"))
    qtbot.addWidget(gui.main_window)
    win = gui.open_saved(str(w.last_folder))  # «Открыть сохранённый расчёт…» recognises an R8/R9 package
    assert isinstance(win, ShearAnalysisWindow)
    qtbot.addWidget(win)
    before = digests(w.last_folder)
    result = win.build_report(tmp_path / "report", "ru")
    folder = result["folder"]
    manifest = json.loads(result["manifest"].read_text(encoding="utf-8"))
    for name, sha in manifest["files"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == sha
    assert {"report.pdf", "tables/result.json", "tables/fields.npz", "figures/history.png", "figures/field_w.png", "figures/profiles.png"} <= set(manifest["files"])
    assert manifest["application_status"] == "RESEARCH_ONLY / NOT_QUALIFIED" and manifest["has_result"]
    saved = win.save_package(tmp_path / "saved")
    again = gui.open_saved(str(saved))
    qtbot.addWidget(again)
    assert isinstance(again, ShearAnalysisWindow) and again.pkg.doc == win.pkg.doc and digests(w.last_folder) == before
    gui.main_window.close()


def test_protective_status_is_diagnostic(qtbot, tmp_path):
    w = run_window(qtbot, tmp_path, dict(CASE, theory="fsdt", tau_solve=1e-30))
    assert w.record["state"] == sj.SAVED and w.record["exit_code"] == 6 and "Числового результата нет" in w.state.text()
    win = ShearAnalysisWindow(Session(settings=None), spk.load(w.last_folder), tmp_path / "work")
    qtbot.addWidget(win)
    assert [win.tabs.tabText(i) for i in range(win.tabs.count())] == ["Обзор", "Итерации"]
    assert not win.pkg.has_result and win.pkg.doc["status"] == "ERROR_SOLVE_ACCURACY"
    assert "ДИАГНОСТИКА" in " ".join(win.history_figure.tools.spec("ru").marks)
    result = win.build_report(tmp_path / "report", "ru")
    assert not json.loads(result["manifest"].read_text(encoding="utf-8"))["has_result"]


def test_stop_leaves_no_process_and_no_folder(qtbot, tmp_path, monkeypatch):
    w = ShearRunWindow(Session(settings=None), tmp_path / "runs")
    qtbot.addWidget(w)
    w.set_inputs(dict(CASE, n_x=128, n_y=128, s_max=200))
    job = w.start()
    wait(qtbot, lambda: len(job.events) >= 2, 120_000)
    from PySide6.QtWidgets import QMessageBox

    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.StandardButton.Yes)
    w.stop_button.click()
    assert w.job is None and w.record["state"] == sj.CANCELLED and job._process.poll() is not None
    assert not any((tmp_path / "runs").glob("*/result.json")) and not any((tmp_path / "runs").glob(".*kkvim-partial*"))
    assert "остановлен" in w.state.text() and w.run_button.isEnabled()


def test_refused_and_invalid_input(qtbot, tmp_path):
    w = ShearRunWindow(Session(settings=None), tmp_path / "runs")
    qtbot.addWidget(w)
    w.fields["t"].setText("abc")
    assert w.start() is None and "не число" in w.state.text()
    w.set_inputs(dict(CASE, nu=0.6))  # outside the domain: refused by kkvim itself
    w.start()
    wait(qtbot, lambda: w.job is None)
    assert w.record["state"] == sj.REFUSED and w.record["exit_code"] == 3 and not w.analysis_button.isEnabled()


def test_comparison_of_three_theories(qtbot, tmp_path):
    gui = GuiApplication(Session(settings=None), protocol_dir=str(tmp_path / "protocols"))
    qtbot.addWidget(gui.main_window)
    gui.main_window.new_project()
    gui.main_window.setup_model.set_choice(model="fsdt")  # «Модель расчёта» (KK-VIM-GUI-USER-WORKFLOW-01)
    w = gui.model_panels["shear"]
    w.workspace = tmp_path / "runs"
    w.set_inputs(dict(CASE, bc="SSH", t=0.05, n_x=16, n_y=16))
    assert w.start_comparison() is not None
    wait(qtbot, lambda: w.job is None and not w.queue)
    comp = [x for x in gui.analysis_windows if isinstance(x, ComparisonWindow)]
    assert len(comp) == 1
    qtbot.addWidget(comp[0])
    rows = comp[0].rows
    assert [r[0].split(" ")[0] for r in rows] == ["Кирхгоф–Лав", "R8", "R9"]
    assert rows[1][4] > 1.0 and rows[2][4] > 1.0  # shear makes the plate softer than Kirchhoff (a/t = 20)
    assert abs(rows[1][3] / rows[2][3] - 1) < 2e-2
    gui.main_window.close()


def test_start_page_and_linear_navigation_unchanged(qtbot):
    gui = GuiApplication(Session(settings=None))
    qtbot.addWidget(gui.main_window)
    gui.main_window.show()
    gui.main_window.new_project()
    gui.main_window.setup_model.set_choice(model="fsdt")
    panel = gui.model_panels["shear"]
    assert isinstance(panel, ShearRunWindow) and panel.isVisible() and not panel.isWindow()
    assert gui.main_window.nav.buttons.keys() == {"start", "setup", "run"}
    assert [panel.theory.itemData(i) for i in range(3)] == ["kirchhoff", "fsdt", "tsdt"]
    gui.main_window.setup_model.set_choice(model="tsdt")  # Reddy: the panel follows the model choice
    assert panel.theory.currentData() == "tsdt" and not panel.policy["kappa2"].isEnabled()
    gui.main_window.close()


def test_command_of_the_job():
    argv = sj.command("fsdt", dict(CASE, kappa2=0.8, s_max=30, eps_E=1e-9, eps_w=1e-7, N=2, mode="research"), "OUT", python="PY")
    assert argv[:5] == ["PY", "-I", "-m", "kkvim", "run-fsdt"] and "--progress" in argv
    assert argv[argv.index("--kappa2") + 1] == "0.8" and argv[argv.index("--s-max") + 1] == "30" and "--mode" in argv
    assert "--kappa2" not in sj.command("tsdt", dict(CASE, kappa2=0.8, N=1), "OUT")
    with pytest.raises(sj.JobInputError):
        sj.command("fsdt", dict(CASE, t=float("nan"), N=1), "OUT")
    k = sj.kirchhoff_command(dict(CASE, bc="CC"), "OUT", python="PY")
    assert k[4] == "run-cccc-n1" and k[k.index("--half-steps") + 1] == "8"
    assert sj.kirchhoff_command(dict(CASE, bc="SSH"), "OUT")[4] == "run" and sys.executable
