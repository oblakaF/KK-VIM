"""KK-VIM-GUI-UX-RECOVERY-01: windows open only on request and are never doubled; no process outlives its window; the model windows
share the application header with the three separate statuses; the legend follows the figure language; the setup shows the
implementation and the scientific status of the chosen model apart.
"""

import time

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
pytest.importorskip("pyqtgraph")

from PySide6.QtCore import SIGNAL, Qt, Signal  # noqa: E402
from PySide6.QtWidgets import QApplication, QMainWindow  # noqa: E402

from kkvim_gui import app as app_module  # noqa: E402
from kkvim_gui.analysis.model_header import DETAILS_TITLE, ModelHeader  # noqa: E402
from kkvim_gui.analysis.vk_window import BANNER, VKAnalysisWindow, VKChart  # noqa: E402
from kkvim_gui.analysis.window import AnalysisWindow  # noqa: E402
from kkvim_gui.app import GuiApplication, type_case  # noqa: E402
from kkvim_gui.backend import vk_job as vj  # noqa: E402
from kkvim_gui.backend import vk_package as vpk  # noqa: E402
from kkvim_gui.main_window.setup_view import MODEL_IMPLEMENTATION, MODEL_SCIENCE, ROUTE_STATUS  # noqa: E402
from kkvim_gui.main_window.vk_view import VKRunWindow  # noqa: E402
from kkvim_gui.model.setup_state import MODEL_KEYS, MODEL_TEXTS  # noqa: E402
from kkvim_gui.session import Session  # noqa: E402
from kkvim_gui.widgets.header import AppHeader  # noqa: E402

CASE = dict(supports="SSSS", N=1, a=1.0, b=1.0, h=0.01, E=2.1e11, nu=0.3, q=1000, n_x=8, n_y=8)
R10_PROTECTIVE = {"a": 1.0, "b": 1.0, "t": 0.01, "E": 2.1e11, "nu": 0.3, "bc": "SS-M1", "q_bar_levels": [50.0], "n_x": 16,
                  "n_y": 16, "policy": {"n_max": 1}}


@pytest.fixture
def gui(qtbot, qapp, tmp_path):
    session = Session(settings=None)
    session.apply_theme()
    g = GuiApplication(session, protocol_dir=tmp_path / "runs")
    qtbot.addWidget(g.main_window)
    g.main_window.confirm_close = False
    g.main_window.show()
    g.main_window.set_state("setup")
    yield g
    for w in list(g.analysis_windows):
        w.close()
    g.main_window.runs.shutdown()
    g.help.close()
    qapp.processEvents()


def visible_windows():
    QApplication.processEvents()
    return {w for w in QApplication.topLevelWidgets() if w.isVisible() and w.isWindow()}


def run_case(qtbot, gui, **change):
    w = gui.main_window
    type_case(w.setup_model, {**CASE, **change})
    assert w.setup_view.try_run() is True
    run = w.runs.runs[-1]
    qtbot.waitUntil(lambda: not run.active and not w.runs.references_pending, timeout=300_000)
    assert run.status == "finished"
    return run


def click_analysis(gui, run):
    view = gui.main_window.run_view
    view.select(run.run_id)
    QApplication.processEvents()
    view.analysis_button.click()
    QApplication.processEvents()


# ------------------------------------------------------------------------------------------------ windows


def test_calculations_open_no_window_and_repeated_clicks_reuse_one(qtbot, gui):
    before = visible_windows()
    runs = [run_case(qtbot, gui, q=q) for q in (1000, 2000, 3000)]
    assert visible_windows() == before  # three calculations: no window of their own
    click_analysis(gui, runs[-1])
    first = gui.keyed_windows[("run", runs[-1].run_id)]
    for _ in range(2):
        click_analysis(gui, runs[-1])
        assert gui.keyed_windows[("run", runs[-1].run_id)] is first  # raised again, not rebuilt
    new = visible_windows() - before
    assert len(new) == 1 and isinstance(next(iter(new)), AnalysisWindow)  # three clicks: one window
    window = next(iter(new))
    assert window.run is runs[-1] and gui.analysis_windows == [window]
    # its signals are connected once (the reused window is not passed through _show again)
    assert window.receivers(SIGNAL("settingsRequested()")) == 1
    assert window.receivers(SIGNAL("helpRequested()")) == 1
    assert window.receivers(SIGNAL("runRequested(int)")) == 1
    click_analysis(gui, runs[0])  # another run: its own window
    assert len(visible_windows() - before) == 2
    click_analysis(gui, runs[0])
    assert len(visible_windows() - before) == 2


def test_main_window_signals_are_connected_once(gui):
    main = gui.main_window
    assert main.receivers(SIGNAL("analysisRequested()")) == 1
    assert main.run_view.receivers(SIGNAL("analysisRequested(int)")) == 1
    for name in ("seriesRequested(int)", "savedRunRequested()", "femRequested()"):
        assert main.receivers(SIGNAL(name)) == 1, name


def test_closing_the_analysis_window_keeps_the_application_and_reopens_once(qtbot, gui):
    run = run_case(qtbot, gui)
    click_analysis(gui, run)
    first = gui.keyed_windows[("run", run.run_id)]
    first.close()
    QApplication.processEvents()
    assert gui.main_window.isVisible() and not QApplication.closingDown()
    click_analysis(gui, run)  # reopened at once (the closed window is deleting itself): a new window, never the closed one
    second = gui.keyed_windows[("run", run.run_id)]
    assert second is not first and second.isVisible()
    qtbot.waitUntil(lambda: first not in gui.analysis_windows, timeout=5000)
    assert [w for w in gui.analysis_windows if w.isVisible()] == [second]


class Probe(QMainWindow):
    settingsRequested = Signal()
    helpRequested = Signal()

    def __init__(self):
        super().__init__()
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)


def test_outdated_window_is_replaced_in_place_never_doubled(qtbot, gui):
    made = []

    def factory():
        made.append(Probe())
        return made[-1]

    a = gui._open(("series", 7), factory, 0)
    assert gui._open(("series", 7), factory, 0) is a and len(made) == 1  # the same data: the open window
    a.setGeometry(120, 130, 640, 480)
    b = gui._open(("series", 7), factory, 1)  # the series changed: one new window in place of the old one
    assert b is not a and len(made) == 2 and not a.isVisible() and b.geometry() == a.geometry()
    qtbot.waitUntil(lambda: a not in gui.analysis_windows, timeout=5000)
    assert [w for w in gui.analysis_windows if isinstance(w, Probe) and w.isVisible()] == [b]


def test_series_change_marks_its_windows_outdated(gui):
    gui.main_window.runs.seriesChanged.emit(5)
    gui.main_window.runs.seriesChanged.emit(5)
    assert gui.series_revision[5] == 2


SPAWN_PROBE = """
import multiprocessing as mp, os, sys
from pathlib import Path
from kkvim_gui import app

MARK = Path(os.environ["KKVIM_UX_MARK"])


def no_interface(*_):  # records that main() went on to build an interface; the probe never shows one
    with MARK.open("a", encoding="utf-8") as f:
        f.write(mp.current_process().name + "\\n")
    raise SystemExit(7)


app.create_qapplication = no_interface
if __name__ == "__mp_main__":  # what an unguarded plain main() call does in the computing process, at its import
    app.main([])


def work(q):
    q.put(os.getpid())


if __name__ == "__main__":
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    p = ctx.Process(target=work, args=(q,))
    p.start()
    p.join(120)
    print("child_exit", p.exitcode)
    sys.exit(0 if p.exitcode == 0 else 3)
"""


def test_main_starts_no_interface_while_spawn_imports_the_main_module(tmp_path):
    """U-1: a real Windows "spawn" (no state of multiprocessing replaced): main() called while the computing process imports
    the main module again builds no interface and lets the calculation of that process run."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    script = tmp_path / "launcher_unguarded_plain.py"
    script.write_text(SPAWN_PROBE, encoding="utf-8")
    mark = tmp_path / "interface.txt"
    src = str(Path(app_module.__file__).resolve().parents[1])
    env = {**os.environ, "KKVIM_UX_MARK": str(mark), "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
    done = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, timeout=300)
    assert not mark.exists(), mark.read_text(encoding="utf-8")  # no interface in SpawnProcess-1
    assert done.returncode == 0 and "child_exit 0" in done.stdout, done.stdout + done.stderr


def test_main_runs_in_the_main_process(monkeypatch):
    import multiprocessing

    assert not app_module._in_computing_process(multiprocessing)  # pytest itself: the interface would be built

    def stop(*_):
        raise RuntimeError("interface")

    monkeypatch.setattr(app_module, "create_qapplication", stop)
    with pytest.raises(RuntimeError, match="interface"):
        app_module.main([])


class FakeJob:
    def __init__(self):
        self.terminated = False

    def poll(self):
        return None

    def terminate(self):
        self.terminated = True
        return True


def test_closing_the_analysis_window_stops_its_moment_reference(qtbot, gui):
    run = run_case(qtbot, gui)
    click_analysis(gui, run)
    window = gui.keyed_windows[("run", run.run_id)]
    job = FakeJob()
    window.moments.job = job
    window.moments.timer.start()
    window.close()
    assert job.terminated and window.moments.job is None and not window.moments.timer.isActive()


# ------------------------------------------------------------------------------------------------ model windows


@pytest.fixture(scope="module")
def r10_protective(tmp_path_factory, qapp):
    tmp = tmp_path_factory.mktemp("ux_r10")
    w = VKRunWindow(Session(settings=None), "R10", tmp / "runs")
    w.set_inputs(R10_PROTECTIVE)
    assert w.start() is not None
    t0 = time.monotonic()
    while w.job is not None and time.monotonic() - t0 < 600:
        qapp.processEvents()
        time.sleep(0.02)
    assert w.record["state"] == vj.SAVED
    yield vpk.load(w.record["folder"])
    w.close()
    w.deleteLater()
    qapp.processEvents()


def test_model_window_has_the_application_header_and_three_statuses(qtbot, r10_protective):
    session = Session(settings=None)
    win = VKAnalysisWindow(session, r10_protective)
    qtbot.addWidget(win)
    win.show()
    header = win.findChildren(ModelHeader)
    assert len(header) == 1 and header[0].findChildren(AppHeader)  # the dark-blue header of every application window
    h = header[0]
    doc = r10_protective.doc
    assert h.header.badge.isVisible() and doc["application_status"] in h.header._badge_full  # the status, unchanged
    assert h.implementation.text().endswith("Реализация модели: R10, исследовательская реализация (D-073)")
    assert "Выполнение:" in h.execution.text() and doc["status"] in h.execution.text()
    assert h.execution.property("status") == "error"  # no accepted level
    assert h.scientific.text().endswith(f"Научный статус: {doc['application_status']}")
    # the full status text is kept word for word; a protective stop shows it at once
    assert win.banner.text.text() == BANNER["R10"] and h.details_button.text() == DETAILS_TITLE
    assert h.details_button.isChecked() and win.banner.isVisible()
    with qtbot.waitSignal(win.settingsRequested, timeout=1000):
        h.header.settingsClicked.emit()
    with qtbot.waitSignal(win.helpRequested, timeout=1000):
        h.header.helpClicked.emit()


def legend_texts(fig):
    legend = fig.plot.getPlotItem().legend
    return [label.text for _, label in legend.items]


def test_legend_on_the_screen_follows_the_figure_language(qtbot, r10_protective):
    session = Session(settings=None)
    win = VKAnalysisWindow(session, r10_protective)
    qtbot.addWidget(win)
    fig = next(f for f in win.findChildren(VKChart) if "kkvim" in f.items)
    session.set_figure_language("en")
    en = legend_texts(fig)
    assert en and "KK-VIM N = 1" in en and not any("принятые уровни" in t for t in en)
    session.set_figure_language("ru")
    ru = legend_texts(fig)
    assert "КК-МВИ N = 1" in ru and len(ru) == len(en)
    names = [c.name for c in fig.curves()]  # the curve names of the menus, stored values and CSV are not changed
    assert "КК-МВИ N = 1 (принятые уровни)" in names


# ------------------------------------------------------------------------------------------------ setup


def test_setup_shows_implementation_and_scientific_status_apart(gui):
    view, model = gui.main_window.setup_view, gui.main_window.setup_model
    for key in MODEL_KEYS:
        model.set_choice(model=key)
        QApplication.processEvents()
        assert view.model_implementation.text().endswith(f"Реализация модели: {MODEL_IMPLEMENTATION[key]}")
        science = view.model_science.text()
        assert "Научный статус:" in science
        if key != "kirchhoff":
            status = MODEL_SCIENCE[key][0]
            assert status in science and status in MODEL_TEXTS[key]  # the status of the model text, word for word
            assert view.model_science.property("status") == "warning"
    model.set_choice(model="kirchhoff", supports="SSSS", N=1)
    QApplication.processEvents()
    assert view.model_science.text().endswith(f"Научный статус: {ROUTE_STATUS['r3'][1]}")
    model.set_choice(supports="CCCC")
    QApplication.processEvents()
    assert view.model_science.text().endswith(f"Научный статус: {ROUTE_STATUS['cccc'][1]}")
    assert view.model_science.property("status") == "warning"


# ------------------------------------------------------------------------------------------------ saved packages (U-2, U-3)


class FakePackageWindow(Probe):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.args = args + tuple(kwargs.values())


def route_patches(monkeypatch, route, state):
    """The loader (the existing validation) and the window of each package route replaced by fakes that count the calls."""
    from kkvim_gui.analysis import fem_view, nonlinear_window, shear_compare, shear_window, vk_window
    from kkvim_gui.backend import fem_job, nonlinear_package, saved_run, shear_package

    def loader(error):
        def load(*folders):
            state["loads"] += 1
            if state["bad"]:
                raise error("испорчен")
            return ("package", state["loads"])
        return load

    if route == "shear":
        monkeypatch.setattr(shear_package, "load", loader(shear_package.PackageError))
        monkeypatch.setattr(shear_window, "ShearAnalysisWindow", FakePackageWindow)
        return lambda gui, f: gui.open_shear_package(str(f))
    if route == "r11":
        monkeypatch.setattr(nonlinear_package, "load", loader(nonlinear_package.PackageError))
        monkeypatch.setattr(nonlinear_window, "NonlinearAnalysisWindow", FakePackageWindow)
        return lambda gui, f: gui.open_nonlinear_package(str(f))
    if route == "vk":
        monkeypatch.setattr(vpk, "load", loader(vpk.PackageError))
        monkeypatch.setattr(vpk, "family_of", lambda folder: "R10")
        monkeypatch.setattr(vk_window, "VKAnalysisWindow", FakePackageWindow)
        return lambda gui, f: gui.open_vk_package(str(f))
    if route == "fem":
        load = loader(fem_job.PackageError)
        monkeypatch.setattr(fem_job, "load_package", lambda folder: {"folder": str(folder), "load": load(folder)})
        monkeypatch.setattr(fem_view, "FemResultWindow", FakePackageWindow)
        return lambda gui, f: gui.open_fem_package(str(f))
    if route == "saved":
        monkeypatch.setattr(saved_run, "load", loader(saved_run.SavedRunError))
        monkeypatch.setattr(saved_run, "saved_record", lambda outcome, folder: outcome)
        monkeypatch.setattr(saved_run, "summary_rows", lambda outcome: ())
        monkeypatch.setattr(app_module, "AnalysisWindow", FakePackageWindow)
        return lambda gui, f: gui.open_saved(str(f))
    load = loader(shear_package.PackageError)  # the comparison: its window reads and validates the three packages itself

    def comparison(session, *folders):
        return FakePackageWindow(session, load(*folders))

    monkeypatch.setattr(shear_compare, "ComparisonWindow", comparison)
    return lambda gui, f: gui.open_shear_comparison(str(f), str(f), str(f))


@pytest.mark.parametrize("route", ["shear", "r11", "vk", "fem", "saved", "comparison"])
def test_an_open_window_never_bypasses_the_validation_of_its_package(qtbot, gui, monkeypatch, tmp_path, route):
    from PySide6.QtWidgets import QMessageBox

    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda parent, title, text, *a, **k: warnings.append(title)))
    state = {"loads": 0, "bad": False}
    open_ = route_patches(monkeypatch, route, state)
    folder = tmp_path / "package"
    folder.mkdir()
    (folder / "result.json").write_bytes(b'{"q": 1000}')
    first = open_(gui, folder)
    assert isinstance(first, FakePackageWindow) and first.isVisible()
    assert open_(gui, folder) is first and state["loads"] == 2  # unchanged bytes, validated again: the open window
    state["bad"] = True  # U-2: the package spoiled while its window is open
    assert open_(gui, folder) is None and state["loads"] == 3 and len(warnings) == 1  # refused with a message, not reused
    state["bad"] = False
    (folder / "result.json").write_bytes(b'{"q": 2000}')  # U-3: another valid package in the same folder
    second = open_(gui, folder)
    assert isinstance(second, FakePackageWindow) and second is not first and second.isVisible() and not first.isVisible()
    assert open_(gui, folder) is second
    assert [w for w in gui.analysis_windows if w.isVisible()] == [second]


def test_spoiled_r10_package_is_refused_although_its_window_is_open(qtbot, gui, monkeypatch, tmp_path, r10_protective):
    """U-2, the case of QA: a valid R10 package opened, its result.json spoiled, «Открыть» again."""
    import shutil

    from PySide6.QtWidgets import QMessageBox

    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda parent, title, text, *a, **k: warnings.append(title)))
    folder = tmp_path / "r10"
    shutil.copytree(r10_protective.folder, folder)
    first = gui.open_vk_package(str(folder))
    assert isinstance(first, VKAnalysisWindow) and gui.open_vk_package(str(folder)) is first
    good = (folder / "result.json").read_bytes()
    (folder / "result.json").write_bytes(b"{ corrupted")
    assert gui.open_vk_package(str(folder)) is None and warnings == ["Расчёт R10 / R12 не открыт"]
    (folder / "result.json").write_bytes(good)
    assert gui.open_vk_package(str(folder)) is first  # the same validated bytes again: the same window


def test_replaced_saved_package_shows_its_new_input(qtbot, gui, tmp_path):
    """U-3, the case of QA: a saved linear result (q = 1000) replaced in its folder by another valid one (q = 2000)."""
    import shutil

    from kkvim_gui.backend import export
    from kkvim_gui.backend import kkvim_adapter as ka
    from kkvim_gui.backend.request import RunRequest

    def saved(q, folder):
        shutil.rmtree(folder, ignore_errors=True)
        export.write_result(ka.execute(RunRequest((), 1.0, 1.0, 0.01, 2.1e11, 0.3, q, 8, 8, 1, tol_inf=1e-9, tol_E=1e-7,
                                                  s_min=3, s_max=50, strict=False)), folder)

    folder = tmp_path / "saved_r3"
    saved(1000.0, folder)
    first = gui.open_saved(str(folder))
    assert first.run.outcome.request.q == 1000.0 and gui.open_saved(str(folder)) is first
    saved(2000.0, folder)
    second = gui.open_saved(str(folder))
    assert second is not first and second.run.outcome.request.q == 2000.0 and not first.isVisible()


# ------------------------------------------------------------------------------------------------ badge (U-4)


def test_theory_comparison_badge_shows_the_scientific_status(qtbot):
    from kkvim_gui.analysis.model_header import short_status

    host = QMainWindow()
    qtbot.addWidget(host)
    full = "R8/R9: RESEARCH_ONLY"
    h = ModelHeader(host, Session(settings=None), "КК-ВИМ: сравнение теорий", "x", "impl", ("success", "ok"), full, "note")
    host.setCentralWidget(h)
    host.resize(360, 300)
    host.show()
    QApplication.processEvents()
    assert h.header._badge_short == "RESEARCH_ONLY" and h.header._badge_full == full
    assert full in h.header.badge.toolTip() and h.scientific.text().endswith(f"Научный статус: {full}")
    assert h.header.badge.text() in (full, "RESEARCH_ONLY") and h.header.badge.text() != "R8"
    assert short_status("RESEARCH_ONLY / NOT_QUALIFIED") == "RESEARCH_ONLY"
    assert short_status("R8/R9: RESEARCH_ONLY, PROVISIONAL / NOT_QUALIFIED") == "RESEARCH_ONLY · PROVISIONAL"
