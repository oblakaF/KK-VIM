"""The smoke-test driver of the installed application (KK-VIM-GUI-SMOKE-REGRESSION-FIX-01).

1. Navigation: the cases of the models other than Kirchhoff–Love (mode shear / nonlinear / vk) go the user's way of the unified
   setup — «Новый расчёт», the model in «Модель расчёта», its panel embedded in «Настройка расчёта», «Выполнить расчёт» (or the
   panel's «Сравнить три теории») — not the removed buttons of the start page. The calculation itself is replaced by a stub here:
   these tests check the route, not a solver.
2. Unattended runs: an unexpected interface exception (in a GUI callback or during the start) ends the process with a non-zero code
   and a smoke.json that records the traceback, without any dialog; a modal dialog or a frozen interface ends by the time limit.
   Each process runs under an external timeout, so no test can wait for ever. Outside smoke mode the error dialog is still shown.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
pytest.importorskip("pyqtgraph")

from PySide6.QtWidgets import QApplication  # noqa: E402

from kkvim_gui import app as appmod  # noqa: E402
from kkvim_gui.app import GuiApplication, SmokeTest  # noqa: E402
from kkvim_gui.main_window.nonlinear_view import NonlinearRunWindow  # noqa: E402
from kkvim_gui.main_window.shear_view import ShearRunWindow  # noqa: E402
from kkvim_gui.main_window.vk_view import VKRunWindow  # noqa: E402
from kkvim_gui.session import Session  # noqa: E402

HELPER = Path(__file__).with_name("smoke_inject.py")
SUBPROCESS_TIMEOUT = 180  # s, external bound of every process started here

# The smoke cases of the installed application that failed (PREFLIGHT_REPORT), reduced to what the route needs.
CASES = {
    "fsdt": ({"mode": "shear", "tag": "r8_ssh", "inputs": {"theory": "fsdt", "t": 0.1, "bc": "SSH", "n_x": 32, "n_y": 32}},
             "shear", "start"),
    "tsdt": ({"mode": "shear", "tag": "r9_cc", "inputs": {"theory": "tsdt", "t": 0.1, "bc": "CC", "n_x": 32, "n_y": 32}},
             "shear", "start"),
    "fsdt_compare": ({"mode": "shear", "tag": "compare", "comparison": True,
                      "inputs": {"theory": "fsdt", "t": 0.05, "bc": "SSH", "n_x": 16, "n_y": 16}}, "shear", "start_comparison"),
    "r11": ({"mode": "nonlinear", "inputs": {"t": 0.02, "q_levels": [16800.0, 33600.0], "n_x": 24, "n_y": 24}}, "r11", "start"),
    "r10": ({"mode": "vk", "model": "R10", "tag": "r10_ss", "inputs": {"t": 0.01, "bc": "SS-M1", "q_bar_levels": [1.0, 25.0],
                                                                      "n_x": 32, "n_y": 32}}, "r10", "start"),
    "r12": ({"mode": "vk", "model": "R12", "tag": "r12_cc", "inputs": {"t": 0.02, "bc": "CC-IMM", "q_bar_levels": [1.0, 5.0],
                                                                      "n_x": 12, "n_y": 12}}, "r12", "start"),
}


class StubJob:
    """Stands for the process of a panel: the route is checked, nothing is computed."""

    events, argv, _process = [], ["solver", "--stub"], None


@pytest.fixture
def stub_runs(monkeypatch):
    calls = []
    for cls in (ShearRunWindow, NonlinearRunWindow, VKRunWindow):
        for name in ("start", "start_comparison"):
            if hasattr(cls, name):
                def run(self, *_checked, name=name):  # clicked(bool) passes «checked»
                    calls.append((self, name))
                    self.job = StubJob()
                    return self.job

                monkeypatch.setattr(cls, name, run)
    return calls


@pytest.mark.parametrize("name", sorted(CASES))
def test_a_smoke_case_of_another_model_goes_through_the_unified_setup(qtbot, tmp_path, stub_runs, name):
    case, group, action = CASES[name]
    gui = GuiApplication(Session(settings=None), protocol_dir=tmp_path / "runs")
    main = gui.main_window
    qtbot.addWidget(main)
    main.show()
    assert not any(hasattr(main.start_view, b) for b in ("shear_button", "nonlinear_button", "geometric_button", "combined_button"))
    smoke = SmokeTest(gui, QApplication.instance(), tmp_path / "smoke", case)
    try:
        job = smoke.start()
        smoke.timer.stop()
        key = case["inputs"].get("theory") or {"nonlinear": "r11"}.get(case["mode"]) or case["model"].lower()
        panel = gui.model_panels[group]
        assert isinstance(job, StubJob) and not smoke.finished and smoke.report["stage"] == "running"
        assert main.state == "setup" and main.setup_model.state.model == key  # the model of «Модель расчёта»
        assert main.setup_view.current_panel() is panel and main.setup_view.pages.currentWidget() is panel and smoke.panel is panel
        assert stub_runs == [(panel, action)]  # one run, of that panel, by «Выполнить расчёт» / «Сравнить три теории»
        typed = panel.inputs()
        for k, v in case["inputs"].items():
            if k != "theory":
                assert typed[k] == v, k
        if group == "shear":
            assert panel.theory.currentData() == key and not panel.theory.isEnabled()
        assert smoke.report["model"].lower() == key
        # the separate windows of the earlier start page are not used
        assert gui.shear_window is None and gui.nonlinear_window is None and gui.vk_windows == {}
    finally:
        for panel in gui.model_panels.values():
            panel.job = None


def test_the_run_of_the_chosen_model_is_the_setup_run_button(qtbot, tmp_path, stub_runs):
    """«Выполнить расчёт» runs the panel of the chosen model only (the other panels are not started)."""
    gui = GuiApplication(Session(settings=None), protocol_dir=tmp_path / "runs")
    qtbot.addWidget(gui.main_window)
    smoke = SmokeTest(gui, QApplication.instance(), tmp_path / "smoke", CASES["r10"][0])
    panel = smoke._open_model("r12", {"n_x": 12, "n_y": 12}, tmp_path / "w")
    assert smoke._run_panel(panel) is panel.job and stub_runs == [(panel, "start")]
    panel.job = None


def test_finish_closes_the_panels_once_and_reports_a_failing_close(qtbot, tmp_path, monkeypatch):
    gui = GuiApplication(Session(settings=None), protocol_dir=tmp_path / "runs")
    qtbot.addWidget(gui.main_window)
    exits = []
    app = type("App", (), {"exit": lambda self, code: exits.append(code)})()
    smoke = SmokeTest(gui, app, tmp_path / "smoke", CASES["r11"][0])
    panel = smoke._open_model("r11", {}, tmp_path / "w")

    def broken():
        raise RuntimeError("close failed (test)")

    monkeypatch.setattr(panel, "close", broken)
    smoke._finish(0, "ok")
    smoke._finish(1, "second call")  # ignored: the run ends once
    report = json.loads((tmp_path / "smoke" / "smoke.json").read_text(encoding="utf-8"))
    assert exits == [3] and report["exit_code"] == 3 and "close failed" in report["cleanup_errors"][0]
    assert report["result"] == "ok"


def test_an_unexpected_exception_after_the_end_still_fails_the_run(qtbot, tmp_path):
    gui = GuiApplication(Session(settings=None), protocol_dir=tmp_path / "runs")
    qtbot.addWidget(gui.main_window)
    exits = []
    app = type("App", (), {"exit": lambda self, code: exits.append(code)})()
    guard = appmod.SmokeGuard(tmp_path / "smoke", 60)
    smoke = SmokeTest(gui, app, tmp_path / "smoke", None, guard)
    smoke._finish(0, "ok")
    try:
        raise ValueError("late (test)")
    except ValueError:
        guard.excepthook(*sys.exc_info())
    report = json.loads((tmp_path / "smoke" / "smoke.json").read_text(encoding="utf-8"))
    assert exits == [0, 3] and guard.code == 3 and report["exit_code"] == 3 and "late (test)" in report["exceptions"][0]


def run_helper(scenario, folder, *argv):
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    return subprocess.run([sys.executable, str(HELPER), scenario, str(folder), "--theme", "light",
                           "--protocol-dir", str(folder / "runs"), *argv],
                          capture_output=True, text=True, encoding="utf-8", errors="replace", env=env,
                          timeout=SUBPROCESS_TIMEOUT, stdin=subprocess.DEVNULL)


def smoke_json(folder):
    return json.loads((folder / "smoke.json").read_text(encoding="utf-8"))


def test_an_injected_callback_exception_ends_the_smoke_process_with_a_nonzero_code_and_no_dialog(tmp_path):
    out = run_helper("callback", tmp_path, "--smoke-test", str(tmp_path))
    report = smoke_json(tmp_path)
    assert out.returncode == 3, out.stderr[-2000:]
    assert not (tmp_path / "dialog_shown.txt").exists()
    assert report["exit_code"] == 3 and "injected interface exception" in report["exceptions"][0]
    assert "Traceback" in report["exceptions"][0] and "injected interface exception" in out.stderr


def test_an_exception_during_the_start_ends_the_smoke_process_with_a_nonzero_code(tmp_path):
    out = run_helper("startup", tmp_path, "--smoke-test", str(tmp_path))
    report = smoke_json(tmp_path)
    assert out.returncode == 3, out.stderr[-2000:]
    assert not (tmp_path / "dialog_shown.txt").exists()
    assert report["stage"] == "startup" and "injected interface exception" in report["exceptions"][0]


def test_a_waiting_modal_dialog_ends_by_the_time_limit(tmp_path):
    out = run_helper("modal", tmp_path, "--smoke-test", str(tmp_path), "--smoke-timeout", "3")
    assert out.returncode == 2, out.stderr[-2000:]
    assert smoke_json(tmp_path)["result"].startswith("timeout")


def test_a_frozen_interface_is_ended_by_the_watchdog(tmp_path):
    out = run_helper("frozen", tmp_path, "--smoke-test", str(tmp_path), "--smoke-timeout", "2")
    report = smoke_json(tmp_path)
    assert out.returncode == 4, out.stderr[-2000:]
    assert report["exit_code"] == 4 and "did not respond" in report["result"] and report["killed_pids"] == []


def test_outside_smoke_mode_the_error_is_still_shown_in_a_dialog(tmp_path):
    out = run_helper("interactive", tmp_path)
    assert out.returncode == 0, out.stderr[-2000:]
    shown = (tmp_path / "dialog_shown.txt").read_text(encoding="utf-8")
    assert shown.startswith("KK-VIM: ошибка интерфейса") and "injected interface exception" in shown
    assert not (tmp_path / "smoke.json").exists()
