"""R10 / R12 (D-073, D-074) in the GUI: the input window, its own process (the command line itself), progress, «Стоп», the analysis
window of a saved package, the references in their own process, the report, saving and reopening, a protective status. The GUI
computes nothing: a GUI run and a CLI run give byte-identical data files.
"""

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
pytest.importorskip("pyqtgraph")

from kkvim_gui.analysis.vk_window import VKAnalysisWindow  # noqa: E402
from kkvim_gui.app import GuiApplication  # noqa: E402
from kkvim_gui.backend import vk_job as vj  # noqa: E402
from kkvim_gui.backend import vk_package as vpk  # noqa: E402
from kkvim_gui.main_window.vk_view import VKRunWindow  # noqa: E402
from kkvim_gui.session import Session  # noqa: E402

R10 = {"a": 1.0, "b": 1.0, "t": 0.01, "E": 2.1e11, "nu": 0.3, "bc": "SS-M1", "q_bar_levels": [10.0, 50.0], "n_x": 16, "n_y": 16}


def digests(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir()) if p.is_file()}


def run(qapp, w, timeout=600):
    assert w.start() is not None
    t0 = time.monotonic()
    while w.job is not None and time.monotonic() - t0 < timeout:
        qapp.processEvents()
        time.sleep(0.02)
    assert w.job is None
    return w.record


@pytest.fixture(scope="module")
def r10(tmp_path_factory, qapp):
    tmp = tmp_path_factory.mktemp("r10_gui")
    w = VKRunWindow(Session(settings=None), "R10", tmp / "runs")
    w.set_inputs(R10)
    rec = run(qapp, w)
    yield w, rec, tmp
    w.close()
    w.deleteLater()
    qapp.processEvents()


def test_r10_window_runs_the_command_and_saves_a_package(r10):
    w, rec, tmp = r10
    assert rec["state"] == vj.SAVED and rec["exit_code"] == 0, rec["stderr"]
    assert rec["argv"][rec["argv"].index("kkvim") + 1] == "run-vk-n1"
    assert any(e["event"] == "outer" for e in rec["events"]) and any(e["event"] == "level_end" for e in rec["events"])
    doc = vpk.load(rec["folder"]).doc
    assert doc["status"] == "COMPLETED_ALL_LEVELS" and doc["model"]["boundary"]["label"] == "SS-M1"
    assert "Расчёт завершён" in w.state.text() and w.analysis_button.isEnabled()


def test_r10_gui_and_cli_give_identical_data_files(r10):
    w, rec, tmp = r10
    out = tmp / "cli"
    argv = [sys.executable, "-I", "-m", "kkvim", "run-vk-n1", "--a", "1.0", "--b", "1.0", "--t", "0.01", "--E", "210000000000.0", "--nu", "0.3",
            "--bc", "SS-M1", "--q-bar", "10.0", "50.0", "--nx", "16", "--ny", "16", "--out", str(out)]
    assert subprocess.run(argv, capture_output=True, check=False).returncode == 0
    a, b = digests(Path(rec["folder"])), digests(out)
    own = ("result.json", "integrity.json")  # the command line of the run, and the SHA-256 of result.json that records it
    assert {k: v for k, v in a.items() if k not in own} == {k: v for k, v in b.items() if k not in own}


def test_r10_analysis_window_reference_report_and_reopen(r10, qapp, tmp_path):
    w, rec, tmp = r10
    gui = GuiApplication(Session(settings=None), protocol_dir=tmp_path / "proto")
    win = gui.open_vk_package(rec["folder"])
    assert isinstance(win, VKAnalysisWindow)
    tabs = [win.tabs.tabText(i) for i in range(win.tabs.count())]
    assert tabs == ["Обзор", "Нагрузка — прогиб", "Итерации", "Поля", "Значения"]
    assert win.energy_figure is None and win.material_figure is None   # no energy plot for the saddle problem
    win.start_reference()
    t0 = time.monotonic()
    while win.reference_job is not None and time.monotonic() - t0 < 300:
        qapp.processEvents()
        time.sleep(0.05)
    ref = win.reference
    assert ref is not None and ref["contract"] == "kkvim-r10-full2d/1" and len(ref["levels"]) == 2
    assert all(r["continuum_w_bar_centre"] is not None and r["full2d_status"].startswith("CONVERGED") for r in ref["levels"])
    report = win.build_report(tmp_path / "report", "ru")
    files = {p.relative_to(report["folder"]).as_posix() for p in report["folder"].rglob("*") if p.is_file()}
    assert {"report.pdf", "manifest.json", "tables/load_deflection.csv", "tables/references.json", "figures/load_deflection.png"} <= files
    assert json.loads((report["folder"] / "manifest.json").read_text(encoding="utf-8"))["kind"] == "kkvim-r10-report/1"
    saved = win.save_package(tmp_path / "saved")
    again = gui.open_saved(str(saved))
    assert isinstance(again, VKAnalysisWindow) and again.pkg.doc == win.pkg.doc
    for x in (win, again):
        x.close()
        x.deleteLater()
    gui.main_window.runs.shutdown()
    gui.main_window.close()
    gui.main_window.deleteLater()
    qapp.processEvents()


def test_r10_protective_status_is_a_diagnostic_package(qapp, tmp_path):
    w = VKRunWindow(Session(settings=None), "R10", tmp_path / "runs")
    w.set_inputs(dict(R10, q_bar_levels=[50.0], policy={"n_max": 1}))
    rec = run(qapp, w)
    assert rec["state"] == vj.SAVED and rec["exit_code"] == 6
    pkg = vpk.load(rec["folder"])
    assert pkg.levels[0]["status"] == "MAX_OUTER" and not pkg.levels[0]["accepted"]
    assert pkg.doc["numerical_policy"]["n_max"]["status"].startswith("USER_SUPPLIED")
    win = VKAnalysisWindow(Session(settings=None), pkg)
    assert not win.reference_button.isEnabled()
    assert "ДИАГНОСТИКА" in win.field_note.text()
    for x in (w, win):
        x.close()
        x.deleteLater()
    qapp.processEvents()


def test_r10_stop_leaves_no_package_and_no_process(qapp, tmp_path):
    w = VKRunWindow(Session(settings=None), "R10", tmp_path / "runs")
    w.set_inputs(dict(R10, q_bar_levels=[1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 150.0, 200.0, 250.0], n_x=48, n_y=48,
                      policy={"tau_in": 1e-10}))
    job = w.start()
    t0 = time.monotonic()
    while len(job.events) < 2 and time.monotonic() - t0 < 120:
        qapp.processEvents()
        time.sleep(0.02)
    rec = w.cancel()
    assert rec["state"] == vj.CANCELLED and job._process.poll() is not None
    assert not any((tmp_path / "runs").glob("*/result.json")) and not any((tmp_path / "runs").glob(".*kkvim-partial*"))
    w.close()
    w.deleteLater()
    qapp.processEvents()


def test_six_models_on_the_start_view(qapp, tmp_path):
    gui = GuiApplication(Session(settings=None), protocol_dir=tmp_path / "proto")
    setup = gui.main_window.setup_view  # «Модель расчёта» of the setup (KK-VIM-GUI-USER-WORKFLOW-01)
    names = [setup.model_combo.itemText(i) for i in range(setup.model_combo.count())]
    assert names[4].startswith("Геометрическая нелинейность (R10") and names[5].startswith("Физическая и геометрическая нелинейность (R12)")
    for key in ("r10", "r12"):
        gui.main_window.setup_model.set_choice(model=key)
    qapp.processEvents()
    assert {"r10", "r12"} <= set(gui.model_panels) and gui.model_panels["r12"].bc.currentData() == "CC-IMM"
    gui.main_window.close()
    gui.main_window.deleteLater()
    gui.main_window.runs.shutdown()
    gui.main_window.close()
    gui.main_window.deleteLater()
    qapp.processEvents()


R12 = {"a": 1.0, "b": 1.0, "t": 0.02, "sigma_s": 4.2e7, "e_s": 8e-4, "bc": "CC-IMM", "q_bar_levels": [1.0, 5.0], "n_x": 8, "n_y": 8}


def test_r12_window_analysis_reference_report(qapp, tmp_path):
    w = VKRunWindow(Session(settings=None), "R12", tmp_path / "runs")
    w.set_inputs(R12)
    rec = run(qapp, w)
    assert rec["state"] == vj.SAVED and rec["exit_code"] == 0, rec["stderr"]
    assert rec["argv"][rec["argv"].index("kkvim") + 1] == "run-vk-ilyushin-n1"
    gui = GuiApplication(Session(settings=None), protocol_dir=tmp_path / "proto")
    win = gui.open_vk_package(rec["folder"])
    assert isinstance(win, VKAnalysisWindow) and win.family == "R12"
    tabs = [win.tabs.tabText(i) for i in range(win.tabs.count())]
    assert tabs == ["Обзор", "Нагрузка — прогиб", "Итерации", "Материал", "Поля", "Значения"]
    assert win.energy_figure is not None and win.material_figure is not None   # energies: the R12 descent statement applies
    win.start_reference()
    t0 = time.monotonic()
    while win.reference_job is not None and time.monotonic() - t0 < 300:
        qapp.processEvents()
        time.sleep(0.05)
    assert win.reference is not None and win.reference["contract"] == "kkvim-r12-full2d/1"
    assert all(r["full2d_status"] == "CONVERGED" for r in win.reference["levels"])
    report = win.build_report(tmp_path / "report", "en")
    files = {p.relative_to(report["folder"]).as_posix() for p in report["folder"].rglob("*") if p.is_file()}
    assert {"report.pdf", "figures/energy_history.png", "figures/material.png", "tables/references.json"} <= files
    saved = win.save_package(tmp_path / "saved")
    again = gui.open_saved(str(saved))
    assert isinstance(again, VKAnalysisWindow) and again.pkg.doc == win.pkg.doc
    for x in (w, win, again):
        x.close()
        x.deleteLater()
    gui.main_window.runs.shutdown()
    gui.main_window.close()
    gui.main_window.deleteLater()
    qapp.processEvents()


def test_r12_stop_leaves_no_package_and_no_process(qapp, tmp_path):
    w = VKRunWindow(Session(settings=None), "R12", tmp_path / "runs")
    w.set_inputs(dict(R12, q_bar_levels=[1.0, 2.0, 5.0, 10.0, 20.0], n_x=16, n_y=16))
    job = w.start()
    t0 = time.monotonic()
    while len(job.events) < 3 and time.monotonic() - t0 < 120:
        qapp.processEvents()
        time.sleep(0.02)
    rec = w.cancel()
    assert rec["state"] == vj.CANCELLED and job._process.poll() is not None
    assert not any((tmp_path / "runs").glob("*/result.json")) and not any((tmp_path / "runs").glob(".*kkvim-partial*"))
    w.close()
    w.deleteLater()
    qapp.processEvents()