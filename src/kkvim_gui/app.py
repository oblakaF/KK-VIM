"""Application entry point: `kkvim-gui` or `python -m kkvim_gui`.

Calculations run the KK-VIM solver in a separate process; the protocol of every run is written to
the application data folder (``runs/``). Kirchhoff–Love, uniform load: SSSS N = 1 (the accepted R3 solver, D-043),
SSSS N = 2–3 (R4, PROVISIONAL / NOT_QUALIFIED), SSSS N = 4–6 and CCCC N = 1–6 (research only, RESEARCH_ONLY /
PROVISIONAL / NOT_QUALIFIED), each on the domain and with the guards of its own solver. ``MainWindow(preview=True)``
remains the restricted functional preview (SSSS, N = 1).
Options:
  --demo               demonstration backend only (TEST DATA, the solver is not called)
  --protocol-dir DIR   folder for run protocols (default: application data folder)
  --smoke-test DIR     check of an installed application: run the default case through the windows, open the
                       analysis and its "Сравнение" tab, save the calculation package and screenshots to DIR, write
                       DIR/smoke.json, exit
  --smoke-case FILE    with --smoke-test: the case to type into the form instead of the default (JSON: supports, N,
                       a, b, h, E, nu, q in m and Pa, n_x, n_y, half_steps; optional series (loads in Pa: a load series
                       instead of one run), expect_status, expect_field_role, expect_comparison, expect_navier,
                       expect_series_points, screenshots (also the start, setup, help and every analysis tab);
                       CCCC D2 (GUI-MULTIMETHOD-CCCC-D2-01): d2 (the setup switch), expect_d2 (state of D2),
                       expect_series_status, expect_d2_points; failure checks of the check harness only:
                       d2_command (argv of an unavailable D2 worker), kill_solver_point (k: kill the KK-VIM process of
                       series point k, an abnormal termination), stop_d2_point (k: press «Стоп» while D2 of point k
                       runs); every process started is checked to be gone at the end ("processes_left");
                       CCCC N = 2-6 with half_steps 3...32 (D-075): optional cert_bits, cert_time_limit_s,
                       cert_memory_limit_mb (the engineering parameters of the certificate, typed into the form);
                       mode shear / nonlinear / vk: the model is chosen in «Настройка расчёта» and its embedded panel runs
  --smoke-timeout S    with --smoke-test: time limit of the whole run (default 1800 s). An unexpected interface
                       exception ends the run with exit code 3, the time limit with 2 (4 if the interface does not
                       respond); smoke.json records why. No error dialog is shown in this mode
Options for design review (do not change saved settings):
  --theme light|dark   start with this theme
  --state start|setup|running|finished
  --analysis           also open an analysis window
  --dev                developer mode: state selector and Ctrl+1..Ctrl+4 in the main window
Qt options (for example -platform offscreen) are passed through to Qt.
"""

import argparse
import json
import os
import signal
import sys
import threading
import time
import traceback
from pathlib import Path

from PySide6.QtCore import QLibraryInfo, QLocale, QStandardPaths, Qt, QTimer, QTranslator
from PySide6.QtGui import QFont, QGuiApplication
from PySide6.QtWidgets import QApplication, QMessageBox

from kkvim_gui.analysis.window import AnalysisWindow
from kkvim_gui.help.service import HelpService
from kkvim_gui.main_window.window import STATES, MainWindow
from kkvim_gui.session import Session, user_settings
from kkvim_gui.settings_dialog import SettingsDialog
from kkvim_gui.theme.tokens import THEMES

UI_FONT_FAMILIES = ["Segoe UI Variable Text", "Segoe UI"]
UI_FONT_POINT_SIZE = 9.5


def ui_font():
    font = QFont()
    font.setFamilies(UI_FONT_FAMILIES)
    font.setPointSizeF(UI_FONT_POINT_SIZE)
    return font


def install_qt_translations(app):
    """Russian texts of Qt's own widgets: context menus of fields, standard dialog buttons."""
    translator = QTranslator(app)
    path = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    if translator.load(QLocale(QLocale.Language.Russian), "qtbase", "_", path):
        app.installTranslator(translator)
        return True
    return False


class GuiApplication:
    """Owns the session, the help service, the main window and the open analysis windows."""

    def __init__(self, session, dev=False, demo=False, protocol_dir=None, preview=False):
        self.session = session
        self.help = HelpService(session)
        self.analysis_windows = []
        # One window per run, series, saved folder or package (GUI-UX-RECOVERY-01, ``keyed_windows``): a repeated request raises
        # the open window instead of a duplicate; a window whose data changed since it was built is replaced in place (``_open``).
        self.main_window = MainWindow(session, dev=dev, demo=demo, protocol_dir=protocol_dir, preview=preview)
        self.main_window.runs.seriesChanged.connect(self._series_changed)
        self.main_window.analysisRequested.connect(self.open_analysis)
        self.main_window.seriesRequested.connect(self.open_series)
        self.main_window.savedRunRequested.connect(self.open_saved)
        self.main_window.shearRequested.connect(self.open_shear)  # R8/R9 (D-072): the separate window of the plate theories
        self.shear_window = None
        self.shear_workspace = None if protocol_dir is None else Path(protocol_dir) / "r8_r9"
        self.main_window.nonlinearRequested.connect(self.open_nonlinear)
        self.nonlinear_window = None
        self.nonlinear_workspace = None if protocol_dir is None else Path(protocol_dir) / "r11"
        self.main_window.vkRequested.connect(self.open_vk)  # R10 / R12 (D-073, D-074): the separate large-deflection windows
        self.vk_windows = {}
        self.vk_workspace = {m: (None if protocol_dir is None else Path(protocol_dir) / m.lower()) for m in ("R10", "R12")}
        self.main_window.femRequested.connect(self.open_fem)  # the independent FEM (Morley) window
        self.fem_window = None
        self.main_window.panel_factory = self.model_panel  # the model panels of «Настройка расчёта» (KK-VIM-GUI-USER-WORKFLOW-01)
        self.model_panels = {}
        self.main_window.settingsRequested.connect(lambda: self.open_settings(self.main_window))
        self.main_window.helpRequested.connect(self.help.open_search)
        self.help.install(self.main_window)

    @property
    def keyed_windows(self):
        """key -> the open window of a run, series, saved folder or package (created on first use)."""
        return self.__dict__.setdefault("_keyed_windows", {})

    @property
    def series_revision(self):
        """series id -> number of changes of the series (a series window built before a change is outdated)."""
        return self.__dict__.setdefault("_series_revision", {})

    def series_of(self, run):
        """SeriesData of the finished load series of ``run`` (None if the run is not in a series or it still runs)."""
        from kkvim_gui.model.series import series_data

        runs = self.main_window.runs
        series_id = getattr(run, "series_id", None)
        series = None if series_id is None else runs.get_series(series_id)
        if series is not None and getattr(series, "kind", "load") == "approximations":
            return None  # a comparison mixes N: never a load series of one run (its window is «Сравнение приближений VIM-N»)
        return None if series is None or series.active else series_data(series, runs)

    def open_analysis(self):
        """«Открыть анализ результатов»: the analysis window of the selected run — the open one if there is (one per run)."""
        run = self.main_window.analysis_run()
        series = self.series_of(run)
        key = ("run", run.run_id) if run is not None else ("demo",)
        rows = self.main_window.run_rows()
        # the window follows its own references (Navier, D2, FEM); it is built again only when the finished series appears
        return self._open(key, lambda: AnalysisWindow(self.session, rows, run=run, series=series), series is not None)

    def _series_changed(self, series_id):
        self.series_revision[series_id] = self.series_revision.get(series_id, 0) + 1

    @staticmethod
    def _folder_key(kind, folder):
        return (kind, str(Path(folder).resolve()))

    @staticmethod
    def _content(*folders):
        """SHA-256 of the bytes of every file of the folders (relative names included), read BEFORE the package is validated:
        a window is reused only when its package is validated again and these bytes are equal; a change during the
        validation gives another value at the next opening, never the reuse of a window of other data. The digest of a
        manifest is not trusted as the identity of a package (GUI-UX-RECOVERY-FIX-01, U-2/U-3)."""
        import hashlib

        digest = hashlib.sha256()
        for folder in folders:
            root = Path(folder).resolve()
            digest.update(str(root).encode("utf-8") + b"\0")
            for path in sorted(p for p in root.rglob("*") if p.is_file()):
                data = path.read_bytes()
                digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0" + str(len(data)).encode() + b"\0")
                digest.update(data)
        return digest.hexdigest()

    def open_saved(self, folder=None):
        """«Открыть сохранённый расчёт…»: the analysis window of a saved result folder (GUI package or CLI folder); the
        values are read from the files and never recomputed (``backend.saved_run``)."""
        from PySide6.QtWidgets import QFileDialog, QMessageBox

        from kkvim_gui.backend import saved_run

        if folder is None:
            folder = QFileDialog.getExistingDirectory(self.main_window, "Папка сохранённого расчёта")
            if not folder:
                return None
        from kkvim_gui.backend import shear_package

        if shear_package.is_package(folder):  # R8/R9 (D-072): their own analysis window, never the linear one
            return self.open_shear_package(folder)
        from kkvim_gui.backend import nonlinear_package

        if nonlinear_package.is_package(folder):  # R11 (D-071): its own analysis window, never the linear one
            return self.open_nonlinear_package(folder)
        from kkvim_gui.backend import fem_job

        if fem_job.is_package(folder):  # a saved live FEM result: its own window (values read from the files)
            return self.open_fem_package(folder)
        from kkvim_gui.backend import vk_package

        if vk_package.is_package(folder):  # R10 / R12 (D-073, D-074): their own analysis window, never the linear one
            return self.open_vk_package(folder)
        try:
            content = self._content(folder)  # before the validation (see _content)
            outcome = saved_run.load(folder)
        except (saved_run.SavedRunError, OSError, KeyError, ValueError) as exc:
            QMessageBox.warning(self.main_window, "Расчёт не открыт", f"Папка не открыта как сохранённый расчёт: {exc}")
            return None
        record = saved_run.saved_record(outcome, folder)
        return self._open(self._folder_key("saved", folder),
                          lambda: AnalysisWindow(self.session, saved_run.summary_rows(outcome), run=record), content)

    def open_fem(self):
        """«Независимый МКЭ (Морли)…»: the FEM-only input-and-run window (linear Kirchhoff-Love, SSSS and CCCC)."""
        from kkvim_gui.main_window.fem_view import FemRunWindow

        if self.fem_window is None:
            self.fem_window = FemRunWindow(self.session)
            self.fem_window.resultRequested.connect(self.open_fem_result)
            self.fem_window.settingsRequested.connect(lambda: self.open_settings(self.fem_window))
            self.fem_window.helpRequested.connect(self.help.open_search)
            self.help.install(self.fem_window)
        self.fem_window.show()
        self.fem_window.raise_()
        self.fem_window.activateWindow()
        return self.fem_window

    def open_fem_result(self, record, content=None):
        """The window of one FEM record (computed in this session or read from a package; ``content``: the bytes of the
        validated package, see _content)."""
        from kkvim_gui.analysis.fem_view import FemResultWindow

        key = ("fem", str(Path(record["folder"]).resolve()) if record.get("folder") else id(record))
        return self._open(key, lambda: FemResultWindow(self.session, record), content)

    def open_fem_package(self, folder):
        from PySide6.QtWidgets import QMessageBox

        from kkvim_gui.backend import fem_job

        try:
            content = self._content(folder)  # before the validation (see _content)
            record = fem_job.load_package(folder)
        except (fem_job.PackageError, OSError, KeyError, ValueError) as exc:
            QMessageBox.warning(self.main_window, "Пакет МКЭ не открыт", f"Папка не открыта как пакет МКЭ: {exc}")
            return None
        return self.open_fem_result(record, ("package", content))

    def open_shear(self):
        """«Теории пластин (R8/R9)…»: the input-and-run window of Kirchhoff / Uflyand–Mindlin / Reddy (D-072)."""
        from kkvim_gui.main_window.shear_view import ShearRunWindow

        if self.shear_window is None:
            self.shear_window = ShearRunWindow(self.session, self.shear_workspace)
            self.shear_window.packageReady.connect(self.open_shear_package)
            self.shear_window.kirchhoffReady.connect(self.open_saved)
            self.shear_window.comparisonReady.connect(self.open_shear_comparison)
            self.shear_window.settingsRequested.connect(lambda: self.open_settings(self.shear_window))
            self.shear_window.helpRequested.connect(self.help.open_search)
            self.help.install(self.shear_window)
        self.shear_window.show()
        self.shear_window.raise_()
        self.shear_window.activateWindow()
        return self.shear_window

    def model_panel(self, key):
        """The input-and-run panel of a model other than Kirchhoff–Love, embedded in «Настройка расчёта»: the existing window of
        that model (its own input, process, progress, stop and analysis), used as a page; its results open as before."""
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QShortcut

        panel = self.model_panels.get(key)
        if panel is not None:
            return panel
        if key == "shear":
            from kkvim_gui.main_window.shear_view import ShearRunWindow

            panel = ShearRunWindow(self.session, self.shear_workspace)
            panel.packageReady.connect(self.open_shear_package)
            panel.kirchhoffReady.connect(self.open_saved)
            panel.comparisonReady.connect(self.open_shear_comparison)
            panel.theory.setEnabled(False)  # the theory is the model chosen in «Модель расчёта»
            panel.theory.setToolTip("Теория выбирается в «Модель расчёта»")
        elif key == "r11":
            from kkvim_gui.main_window.nonlinear_view import NonlinearRunWindow

            panel = NonlinearRunWindow(self.session, self.nonlinear_workspace)
            panel.packageReady.connect(self.open_nonlinear_package)
        elif key in ("r10", "r12"):
            from kkvim_gui.main_window.vk_view import VKRunWindow

            model = key.upper()
            panel = VKRunWindow(self.session, model, self.vk_workspace[model])
            panel.packageReady.connect(self.open_vk_package)
        else:
            return None
        panel.setWindowFlags(Qt.WindowType.Widget)  # a page of the main window, not a separate window
        from kkvim_gui.widgets.common import Note

        notes = panel.findChildren(Note)
        panel.banner_note = notes[0] if notes else None  # the long model note: collapsed under «Подробности модели»
        if panel.banner_note is not None:
            panel.banner_note.setVisible(False)
        for shortcut in panel.findChildren(QShortcut):  # F5 of the main window runs the chosen model (no ambiguous shortcut)
            shortcut.setEnabled(False)
        from PySide6.QtWidgets import QFormLayout

        for form in panel.findChildren(QFormLayout):  # a long label must not push its field out of the page
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self.model_panels[key] = panel
        return panel

    def open_shear_package(self, folder):
        """The analysis window of a saved R8/R9 package (values read from its files, nothing recomputed)."""
        from PySide6.QtWidgets import QMessageBox

        from kkvim_gui.analysis.shear_window import ShearAnalysisWindow
        from kkvim_gui.backend import shear_package

        try:  # validated at every opening, also when its window is open (U-2)
            content = self._content(folder)
            package = shear_package.load(folder)
        except (shear_package.PackageError, OSError, KeyError, ValueError) as exc:
            QMessageBox.warning(self.main_window, "Расчёт R8/R9 не открыт", f"Папка не открыта как пакет R8/R9: {exc}")
            return None
        return self._open(self._folder_key("shear", folder),
                          lambda: ShearAnalysisWindow(self.session, package, self.shear_workspace), content)

    def open_shear_comparison(self, kirchhoff_folder, fsdt_folder, tsdt_folder):
        """The comparison window of Kirchhoff, Uflyand–Mindlin and Reddy for one case (three saved packages)."""
        from PySide6.QtWidgets import QMessageBox

        from kkvim_gui.analysis.shear_compare import ComparisonWindow
        from kkvim_gui.backend import shear_package

        folders = (kirchhoff_folder, fsdt_folder, tsdt_folder)
        key = ("comparison", *(str(Path(f).resolve()) for f in folders))
        try:  # the three packages are read and validated by the window itself, at every opening (U-2)
            content = self._content(*folders)
            window = ComparisonWindow(self.session, *folders)
        except (shear_package.PackageError, OSError, KeyError, ValueError) as exc:
            QMessageBox.warning(self.main_window, "Сравнение не открыто", str(exc))
            return None
        existing = self._reusable(key, content)
        if existing is not None:  # the same validated bytes: the open window is raised, the new one is not shown
            window.deleteLater()
            return self._raise(existing)
        return self._open(key, lambda: window, content)

    def open_nonlinear(self):
        """«Физическая нелинейность (R11)…»: the one input-and-run window of the nonlinear mode (D-071)."""
        from kkvim_gui.main_window.nonlinear_view import NonlinearRunWindow

        if self.nonlinear_window is None:
            self.nonlinear_window = NonlinearRunWindow(self.session, self.nonlinear_workspace)
            self.nonlinear_window.packageReady.connect(self.open_nonlinear_package)
            self.nonlinear_window.settingsRequested.connect(lambda: self.open_settings(self.nonlinear_window))
            self.nonlinear_window.helpRequested.connect(self.help.open_search)
            self.help.install(self.nonlinear_window)
        self.nonlinear_window.show()
        self.nonlinear_window.raise_()
        self.nonlinear_window.activateWindow()
        return self.nonlinear_window

    def open_nonlinear_package(self, folder):
        """The analysis window of a saved R11 package (values read from its files, nothing recomputed)."""
        from PySide6.QtWidgets import QMessageBox

        from kkvim_gui.analysis.nonlinear_window import NonlinearAnalysisWindow
        from kkvim_gui.backend import nonlinear_package

        try:  # validated at every opening, also when its window is open (U-2)
            content = self._content(folder)
            package = nonlinear_package.load(folder)
        except (nonlinear_package.PackageError, OSError, KeyError, ValueError) as exc:
            QMessageBox.warning(self.main_window, "Расчёт R11 не открыт", f"Папка не открыта как пакет R11: {exc}")
            return None
        return self._open(self._folder_key("r11", folder),
                          lambda: NonlinearAnalysisWindow(self.session, package, self.nonlinear_workspace), content)

    def open_vk(self, model):
        """«Геометрическая нелинейность (R10)…» / «Физическая и геометрическая нелинейность (R12)…»: the input-and-run window."""
        from kkvim_gui.main_window.vk_view import VKRunWindow

        window = self.vk_windows.get(model)
        if window is None:
            window = VKRunWindow(self.session, model, self.vk_workspace[model])
            window.packageReady.connect(self.open_vk_package)
            window.settingsRequested.connect(lambda: self.open_settings(window))
            window.helpRequested.connect(self.help.open_search)
            self.help.install(window)
            self.vk_windows[model] = window
        window.show()
        window.raise_()
        window.activateWindow()
        return window

    def open_vk_package(self, folder):
        """The analysis window of a saved R10 / R12 package (values read from its files, nothing recomputed)."""
        from PySide6.QtWidgets import QMessageBox

        from kkvim_gui.analysis.vk_window import VKAnalysisWindow
        from kkvim_gui.backend import vk_package

        family = vk_package.family_of(folder)
        try:  # validated at every opening, also when its window is open (U-2)
            content = self._content(folder)
            package = vk_package.load(folder)
        except (vk_package.PackageError, OSError, KeyError, ValueError) as exc:
            QMessageBox.warning(self.main_window, "Расчёт R10 / R12 не открыт", f"Папка не открыта как пакет R10 / R12: {exc}")
            return None
        workspace = self.vk_workspace.get(family or "R10")
        window = self._open(self._folder_key("vk", folder), lambda: VKAnalysisWindow(self.session, package, workspace), content)
        if getattr(package, "field_errors", None):  # QA F-4: every field is checked at opening; a refused level is named here and not shown
            QMessageBox.warning(self.main_window, "Поля R10 / R12 открыты не полностью", package.field_error_text() + ".")
        return window

    def open_series(self, series_id):
        """The «Нагрузка — прогиб» window of a finished load series."""
        from kkvim_gui.analysis.series import SeriesWindow
        from kkvim_gui.model.series import series_data
        from kkvim_gui.model.setup_state import display_of

        runs = self.main_window.runs
        series = runs.get_series(series_id)
        if series is None or series.active:
            return None
        if getattr(series, "kind", "load") == "approximations":  # GUI-VIM-N16-COMPARISON-01
            from kkvim_gui.analysis.approximations import ApproximationWindow
            from kkvim_gui.model.approximations import approximation_data

            return self._open(("series", series_id), lambda: ApproximationWindow(self.session, approximation_data(series, runs)),
                              self.series_revision.get(series_id, 0))
        # the curves chosen for this series in «Результаты и сравнение» (its own snapshot): display only
        return self._open(("series", series_id),
                          lambda: SeriesWindow(self.session, series_data(series, runs), display=display_of(series.snapshot)),
                          self.series_revision.get(series_id, 0))

    def open_run(self, run_id):
        """The analysis window of a stored run of a series point («Открыть расчёт точки»): the run is selected in «Ход
        расчёта» and opened as any finished run; nothing is computed again (GUI-OWNER-UX-01)."""
        run = self.main_window.runs.get(run_id)
        if run is None or not (run.has_results or run.has_diagnostic_field):
            return None
        self.main_window.run_view.select(run_id)
        return self.open_analysis()

    def _reusable(self, key, fingerprint=None):
        """The open window of ``key`` if its data are still those it was built from, else None."""
        window = self.keyed_windows.get(key)
        if window is None or window not in self.analysis_windows or window.property("kkvimFingerprint") != repr(fingerprint):
            return None
        if not window.isVisible():  # closed by the user (or about to be deleted): a new window, appended last
            return None
        return window

    @staticmethod
    def _closing(window):
        """A closed window that deletes itself on close (it is gone at the next event loop pass): never shown again."""
        from PySide6.QtCore import Qt

        return window.testAttribute(Qt.WidgetAttribute.WA_DeleteOnClose) and not window.isVisible()

    @staticmethod
    def _raise(window):
        if window.isMinimized():
            window.showNormal()
        window.show()
        window.raise_()
        window.activateWindow()
        return window

    def _open(self, key, factory, fingerprint=None):
        """The window of ``key``: the open one (raised), or a new one from ``factory`` — in place of an outdated one."""
        existing = self._reusable(key, fingerprint)
        if existing is not None:
            return self._raise(existing)
        old = self.keyed_windows.pop(key, None)
        geometry = None
        if old is not None and old in self.analysis_windows:  # its data changed: replaced, never doubled
            geometry = old.geometry() if old.isVisible() else None
            if not self._closing(old):
                old.close()
            self._forget(old)
        window = factory()
        window.setProperty("kkvimFingerprint", repr(fingerprint))
        self.keyed_windows[key] = window
        self._show(window)
        if geometry is not None:
            window.setGeometry(geometry)
        return window

    def _show(self, window):
        if hasattr(window, "runRequested"):
            window.runRequested.connect(self.open_run)
        if hasattr(window, "femRequested"):  # the comparison window: a live FEM record to its own window
            window.femRequested.connect(self.open_fem_result)
        window.settingsRequested.connect(lambda: self.open_settings(window))
        window.helpRequested.connect(self.help.open_search)
        self.help.install(window)
        window.destroyed.connect(lambda *_: self._forget(window))
        self.analysis_windows.append(window)
        window.show()
        window.raise_()
        window.activateWindow()
        return window

    def _forget(self, window):
        if window in self.analysis_windows:
            self.analysis_windows.remove(window)
        for key in [k for k, w in self.keyed_windows.items() if w is window]:
            del self.keyed_windows[key]

    def open_settings(self, parent):
        SettingsDialog(self.session, parent).exec()


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="kkvim-gui", description="KK-VIM graphical interface")
    parser.add_argument("--theme", choices=sorted(THEMES), help="theme for this session only")
    parser.add_argument("--state", choices=STATES, default="start", help="initial main window state")
    parser.add_argument("--analysis", action="store_true", help="also open an analysis window")
    parser.add_argument("--dev", action="store_true", help="developer mode (state selector, Ctrl+1..4)")
    parser.add_argument("--demo", action="store_true", help="demonstration backend (TEST DATA, no solver)")
    parser.add_argument("--protocol-dir", help="folder for run protocols")
    parser.add_argument("--smoke-test", metavar="DIR", help="run, analyse and save the default case, then exit")
    parser.add_argument("--smoke-case", metavar="FILE", help="with --smoke-test: JSON case typed into the form")
    parser.add_argument("--smoke-timeout", metavar="SECONDS", type=float, default=SMOKE_TIMEOUT,
                        help=f"with --smoke-test: time limit of the whole run (default {SMOKE_TIMEOUT:g} s)")
    return parser.parse_known_args(argv)


SMOKE_TIMEOUT = 1800.0  # s: the longest case recorded so far took about 80 s


def show_unexpected_error(exc_type, exc, tb):
    """Uncaught exception of the interface: shown in a window (the installed GUI has no console), never hidden."""
    text = "".join(traceback.format_exception(exc_type, exc, tb))
    if sys.stderr is not None:
        sys.stderr.write(text)
    if QApplication.instance() is not None:
        QMessageBox.critical(None, "KK-VIM: ошибка интерфейса",
                             f"Непредвиденная ошибка интерфейса. Расчёт и сохранённые файлы не изменены.\n\n{text}")


def hard_exit(code):
    """End this process at once with ``code`` (the smoke watchdog). On Windows the process is terminated by the system, without
    the unloading of the Qt libraries that ``os._exit`` from another thread would start while the interface thread runs."""
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        kernel32.TerminateProcess.argtypes = (ctypes.c_void_p, ctypes.c_uint)
        kernel32.TerminateProcess(kernel32.GetCurrentProcess(), code)
    os._exit(code)


class SmokeGuard:
    """--smoke-test runs unattended: an unexpected exception of the interface or an overrun ends the run with a non-zero exit
    code and a smoke.json that says why — never a dialog that waits for a click (the interactive ``show_unexpected_error``).

    Exit codes: 3 an unexpected exception (also during the start of the application); 2 the time limit, handled in the
    interface (also while a modal dialog is open: ``QApplication.exit`` ends every event loop); 4 the time limit plus
    ``GRACE`` seconds with the interface not responding: the processes of the check are killed and the process ends at once."""

    GRACE = 60.0

    def __init__(self, folder, timeout):
        self.folder, self.timeout = Path(folder), float(timeout)
        self.smoke, self.code, self.exceptions = None, 0, []
        self.done = threading.Event()

    def attach(self, smoke):
        self.smoke = smoke

    def _write(self, record):
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            (self.folder / "smoke.json").write_text(json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        except Exception:  # noqa: BLE001 - nothing more can be reported; the exit code still says it failed
            pass

    def excepthook(self, exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        try:
            if sys.stderr is not None:
                sys.stderr.write(text)
            self.code = 3
            self.exceptions.append(text)
            if self.smoke is not None:
                self.smoke.fail(text)
            else:  # before the check began (the start of the application)
                self._write({"stage": "startup", "exit_code": 3, "result": "unexpected interface exception", "exceptions": self.exceptions})
                if QApplication.instance() is not None:
                    QApplication.instance().exit(3)
        except Exception:  # noqa: BLE001 - the handler itself failed: end now rather than hang
            hard_exit(3)

    def start(self):
        """The time limit of the whole run: in the interface first, then, if it does not respond, from a separate thread."""
        QTimer.singleShot(int(self.timeout * 1000), self._soft_timeout)
        threading.Thread(target=self._hard_timeout, name="kkvim-smoke-watchdog", daemon=True).start()

    def _soft_timeout(self):
        if self.smoke is not None:
            self.smoke._finish(2, f"timeout: the smoke run exceeded {self.timeout:g} s")
        else:
            self._write({"stage": "startup", "exit_code": 2, "result": f"timeout: the start exceeded {self.timeout:g} s"})
            QApplication.instance().exit(2)

    def _hard_timeout(self):
        if self.done.wait(self.timeout + self.GRACE):
            return
        record = dict(self.smoke.report) if self.smoke is not None else {"stage": "startup"}
        record.update(exit_code=4, result=f"timeout: the interface did not respond {self.timeout + self.GRACE:g} s after the start; "
                                          "the processes of the check were killed")
        killed = []
        try:
            for pid in (self.smoke.owned_pids() if self.smoke is not None else []):
                try:
                    os.kill(pid, signal.SIGTERM)
                    killed.append(pid)
                except OSError:
                    pass
        except Exception:  # noqa: BLE001 - the list of processes is not available; the exit is still forced
            record["kill_error"] = traceback.format_exc()
        record["killed_pids"] = killed
        self._write(record)
        hard_exit(4)


class SmokeTest:
    """--smoke-test: the user workflow of the installed application, driven through its own windows."""

    TIMEOUT = 600.0

    def __init__(self, gui, app, folder, case=None, guard=None):
        self.gui, self.app, self.folder = gui, app, Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.t0 = time.monotonic()
        self.case = case
        self.report = {"stage": "start", "case": case}
        self.finished, self.panel = False, None
        if guard is not None:
            guard.attach(self)
        self.timer = QTimer()
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._poll)
        self.jobs, self.actions = [], []
        manager = gui.main_window.runs
        factory, command = manager.d2_factory, (case or {}).get("d2_command")
        if factory is not None:
            def recording(inputs):  # every D2 process is kept to check that none is left at the end
                job = factory(inputs, command=[sys.executable if a == "{python}" else a for a in command]) if command \
                    else factory(inputs)
                self.jobs.append(job)
                return job

            manager.d2_factory = recording

    def _shot(self, widget, name):
        if self.case is not None and self.case.get("screenshots"):
            QApplication.processEvents()
            widget.grab().save(str(self.folder / name))

    def start(self):
        main = self.gui.main_window
        if self.case is not None and self.case.get("mode") == "shear":
            return self._start_shear()
        if self.case is not None and self.case.get("mode") == "nonlinear":
            return self._start_nonlinear()
        if self.case is not None and self.case.get("mode") == "vk":
            return self._start_vk()
        self._shot(main, "screen_start.png")
        main.set_state("setup")
        if self.case is not None:
            type_case(main.setup_model, self.case)
        QApplication.processEvents()
        self._shot(main, "screen_setup.png")
        if self.case is not None and self.case.get("screenshots"):
            main.setup_view.advanced_toggle.setChecked(True)
            main.setup_view.details_toggle.setChecked(True)
            self._shot(main, "screen_setup_details.png")
            main.setup_view.advanced_toggle.setChecked(False)
            main.setup_view.details_toggle.setChecked(False)
        self.report.update(installation=installation_record(), preview=main.preview, demo=main.demo,
                           route=main.setup_model.state.route, route_status=main.setup_view.route_status.text(),
                           n_items=[main.setup_view.N.itemText(i) for i in range(main.setup_view.N.count())],
                           series_preview=main.setup_view.series_preview.text() if self.series else None)
        main.setup_view.try_run()
        self.report["stage"] = "running"
        if main.runs.active is None:
            return self._finish(1, "the run did not start: " + main.setup_view.check_text.text())
        self.timer.start()

    @property
    def series(self):
        return self.case is not None and bool(self.case.get("series"))

    def _act(self, main):
        """Failure checks of a case: kill the KK-VIM process of a series point; «Стоп» while D2 of a point runs."""
        run, case = main.runs.active, self.case or {}
        if run is None or run.series_id is None:
            return
        series = main.runs.get_series(run.series_id)
        point = series.run_ids.index(run.run_id) + 1
        process = getattr(run._process, "_process", None)
        if case.get("kill_solver_point") == point and run.outcome is None and process is not None and process.is_alive() \
                and ("kill", point) not in self.actions:
            process.kill()  # abnormal termination: the process ends without a message (O-1)
            self.actions.append(("kill", point))
        if case.get("stop_d2_point") == point and run._d2_job is not None and ("stop_d2", point) not in self.actions:
            main.run_view.select(run.run_id)
            QApplication.processEvents()
            self._shot(main, "screen_main_d2_running.png")
            self.actions.append(("stop_d2", point))
            QTimer.singleShot(400, self._confirm)  # the user answers «Yes» in the confirmation
            main.run_view.stop_button.click()  # the user's «Стоп» while D2 runs (a modal confirmation opens)

    def _confirm(self):
        from PySide6.QtWidgets import QMessageBox

        box = QApplication.activeModalWidget()
        if isinstance(box, QMessageBox):
            self._shot(box, "screen_stop_confirmation.png")
            self.actions.append(("confirmation", box.text()))
            box.button(QMessageBox.StandardButton.Yes).click()
        else:
            self.actions.append(("confirmation", None))

    def processes_left(self):
        """pids of KK-VIM and D2 processes of this session that are still alive (should be none)."""
        left = []
        for run in self.gui.main_window.runs.runs:
            process = getattr(run._process, "_process", None)
            if process is not None and process.is_alive():
                left.append(("kkvim", process.pid))
        left += [("d2", job.pid) for job in self.jobs if job._process.poll() is None]
        return left

    def _poll(self):
        main = self.gui.main_window
        self._act(main)
        busy = main.runs.active is not None or main.runs.references_pending or (
            self.series and main.runs.series and main.runs.series[-1].active)
        if busy:
            if time.monotonic() - self.t0 > self.TIMEOUT:
                self._finish(2, "timeout")
            return
        self.timer.stop()
        try:
            if self.series:
                self._after_series()
            else:
                self._after_run()
        except Exception:  # noqa: BLE001 - reported in smoke.json and by the exit code
            self._finish(1, traceback.format_exc())

    def _after_series(self):
        from kkvim_gui.model.series import series_data

        main = self.gui.main_window
        series = main.runs.series[-1]
        main.run_view.select(series.run_ids[-1])
        QApplication.processEvents()
        main.grab().save(str(self.folder / "screen_main.png"))
        window = self.gui.open_series(series.series_id)
        QApplication.processEvents()
        window.grab().save(str(self.folder / "screen_series.png"))
        kx, ky, nx, ny = window.tab.figure.curves()
        dx, dy = window.tab.figure.d2_curve()
        cycle_curves = {f"cycle_{k}": dict(zip(("q_kPa", "w_mm"), window.tab.figure.cycle_curve(k), strict=True))
                        for k in window.tab.figure.cycle_items}
        paths = window.tab.save(self.folder)
        data = series_data(series, main.runs)
        self.report["cycle_curves"] = cycle_curves
        self.report["series_toggles"] = [str(k) for k in window.tab.toggles]
        self.report["series_cycles"] = [None if p.cycles is None else _cycles_record(p.cycles, p.run_id) for p in data.points]
        package_q = self.case.get("package_q")
        if package_q is not None:  # the calculation package of the run at this q: report.html with both graphs
            run = next(main.runs.get(i) for i in series.run_ids if main.runs.get(i).request.q == float(package_q))
            main.run_view.select(run.run_id)
            analysis = self.gui.open_analysis()
            QApplication.processEvents()
            analysis.tabs.setCurrentWidget(analysis.cycles)
            self._shot(analysis, "screen_series_run_cycles.png")
            run_paths = analysis.save_package(self.folder)
            run_manifest = json.loads(Path(run_paths["manifest"]).read_text(encoding="utf-8"))
            self.report["series_run_package"] = {k: str(v) for k, v in run_paths.items()}
            self.report["series_run_vim_cycles"] = run_manifest.get("vim_cycles")
        manifest = json.loads(Path(paths["manifest"]).read_text(encoding="utf-8"))
        points = [{"q": p.q, "run_id": p.run_id, "run_status": p.run_status, "solver_status": p.solver_status,
                   "field_role": p.field_role, "included": p.included, "reason": p.reason, "w_centre_m": p.w_centre_m,
                   "w_at_max_abs_m": p.w_at_max_abs_m, "navier_state": p.navier_state, "navier_w_m": p.navier_w_m,
                   "delta_w_m": p.delta_w_m, "rel_pct": p.rel_pct, "scientific_status": p.scientific_status,
                   "d2_state": p.d2_state, "d2_reason": p.d2_reason, "d2_w_m": p.d2_w_m, "d2_beta_a": p.d2_beta_a,
                   "d2_e_m": p.d2_e_m, "d2_delta_w_m": p.d2_delta_w_m, "d2_rel_pct": p.d2_rel_pct,
                   "kkvim_solver_s": p.kkvim_solver_s, "kkvim_wall_s": p.kkvim_wall_s, "d2_solve_s": p.d2_solve_s,
                   "d2_wall_s": p.d2_wall_s}
                  for p in data.points]
        logs = {run_id: [list(e) for e in main.runs.get(run_id).important] for run_id in series.run_ids}
        self.report.update(stage="finished", series_status=series.status, series_points=points,
                           curves={"kkvim_q_kPa": kx, "kkvim_w_mm": ky, "navier_q_kPa": nx, "navier_w_mm": ny,
                                   "d2_q_kPa": dx, "d2_w_mm": dy},
                           navier_state=None if series.navier is None else series.navier.get("state"),
                           package={k: str(v) for k, v in paths.items()}, manifest_files=manifest["files"],
                           manifest_independent_d2=manifest.get("independent_d2"), actions=self.actions,
                           important_logs=logs, processes_left=self.processes_left())
        expected = self.case.get("expect_series_points", len(points))
        ok = (series.status == self.case.get("expect_series_status", "finished") and len(data.included) == expected
              and self.case.get("expect_d2_points", len(data.d2_included)) == len(data.d2_included)
              and self.case.get("expect_navier", self.report["navier_state"]) == self.report["navier_state"]
              and not self.report["processes_left"])
        self._finish(0 if ok else 1, "ok" if ok else "unexpected series result")

    def _after_run(self):
        main = self.gui.main_window
        run = main.runs.runs[-1]
        o = run.outcome
        self.report.update(stage="finished", run_status=run.status, solver_status=None if o is None else o.status)
        main.grab().save(str(self.folder / "screen_main.png"))
        if o is None or not o.has_field:
            return self._finish(1, "no field")
        main.run_view.select(run.run_id)
        window = self.gui.open_analysis()
        QApplication.processEvents()
        window.grab().save(str(self.folder / "screen_analysis_overview.png"))
        window.tabs.setCurrentWidget(window.fields)
        window.fields.set_view("surface")
        QApplication.processEvents()
        window.grab().save(str(self.folder / "screen_analysis_surface.png"))
        window.fields.set_view("map")
        QApplication.processEvents()
        window.grab().save(str(self.folder / "screen_analysis_map.png"))
        for name, tab in (("sections", window.sections), ("history", window.history), ("diagnostics", window.energy)):
            window.tabs.setCurrentWidget(tab)
            self._shot(window, f"screen_analysis_{name}.png")
        comparison = self._comparison(window)
        self.report["overview_comparison"] = window.overview.comparison_rows
        self._cycles(window)
        if window.d2_tab is not None:
            window.tabs.setCurrentWidget(window.d2_tab)
            QApplication.processEvents()
            window.grab().save(str(self.folder / "screen_analysis_d2.png"))
            self.report["d2_tab"] = {"title": window.tabs.tabText(window.tabs.indexOf(window.d2_tab)),
                                     "state_text": window.d2_tab.state_label.text(),
                                     "result_rows": window.d2_tab.result_rows,
                                     "timing_rows": [list(r) for r in window.d2_tab.timing],
                                     "difference": window.d2_tab.difference}
        from kkvim_gui.backend import d2_job

        self.report["d2"] = d2_job.plain(run.d2)
        self.report["d2_requested"] = run.d2_requested
        self.report["timing"] = run.timing
        self.report["important_log"] = [list(e) for e in run.important]
        self.report["setup_d2_visible"] = main.setup_view.d2.isVisibleTo(main.setup_view)
        self.report["setup_d2_checked"] = main.setup_view.d2.isChecked()
        self.report["navier"] = run.navier
        self.report["tab_titles"] = [window.tabs.tabText(i) for i in range(window.tabs.count())]
        self.report["statuses"] = [window.status_run.text(), window.status_stop.text(), window.status_accept.text()]
        if self.case is not None and self.case.get("screenshots"):
            help_window = self.gui.help.open("verification.navier")
            self._shot(help_window, "screen_help_navier.png")
            help_window.show_search("Навье")
            self._shot(help_window, "screen_help_search.png")
            self.report["help_search_navier"] = help_window.topics_in_index()
            self.report["help_search_shown_highlighted"] = [help_window.current_topic, help_window.highlighted_topic()]
            help_window.show_topic("method.overview")
            self._shot(help_window, "screen_help_method.png")
            help_window.show_topic("param.stop.s_min")
            self._shot(help_window, "screen_help_stop_s_min.png")
            help_window.show_search("остановка")
            self._shot(help_window, "screen_help_search_stop.png")
            self.report["help_search_stop_shown_highlighted"] = [help_window.current_topic, help_window.highlighted_topic()]
            help_window.show_topic("verification.d2")
            self._shot(help_window, "screen_help_d2.png")
        self._moments(window)
        paths = window.save_package(self.folder)
        self._publication_and_report(window)
        e = o.extremum()
        manifest = json.loads(Path(paths["manifest"]).read_text(encoding="utf-8"))
        self.report.update(N=o.request.N, supports=o.request.supports, grid=[o.request.n_x, o.request.n_y], s=o.s,
                           s_requested=o.s_requested, route=o.route, solver=o.solver, call=o.call, mark=o.mark,
                           field_role=o.field_role, requested_completed=o.requested_completed, w_max=e["w"],
                           w_bar_at_max=e["w_bar"], x=e["x"], y=e["y"], analysis_badge=window.header.badge.text(),
                           analysis_badge_visible=not window.header.badge.isHidden(),
                           package={k: str(v) for k, v in paths.items()},
                           manifest_statuses=manifest["statuses"], manifest_marks=manifest["marks"],
                           manifest_files=manifest["files"], comparison=comparison,
                           manifest_independent_d2=manifest.get("independent_d2"), manifest_timing=manifest.get("timing"),
                           manifest_vim_cycles=manifest.get("vim_cycles"),
                           actions=self.actions, processes_left=self.processes_left())
        if self.case is None:
            ok = o.status == "CONVERGED"
        else:
            navier_state = None if run.navier is None else run.navier.get("state")
            ok = (self.case.get("expect_status", o.status) == o.status
                  and self.case.get("expect_field_role", o.field_role) == o.field_role
                  and self.case.get("expect_comparison", comparison["state"]) == comparison["state"]
                  and self.case.get("expect_navier", navier_state) == navier_state
                  and ("comparison" in manifest["files"]) == (comparison["state"] == "available")
                  and manifest["statuses"]["solver_status"] == o.status
                  and manifest["statuses"]["field_role"] == o.field_role
                  and self.case.get("expect_d2", (run.d2 or {}).get("state")) == (run.d2 or {}).get("state")
                  and not self.report["processes_left"])
        ok = ok and self.report.get("report_source_unchanged") is True  # the report only read the run (18.4 R5)
        moments = self.report.get("moments", {})
        ok = ok and moments.get("available") is True  # R6 research: the moments of every field with a solver field
        not_compared = o.diagnostic_only or o.is_error or not o.requested_completed  # R6-1: as the main comparison
        comparison_files = [f for f in self.report.get("report_files", []) if "moments_comparison" in f]
        if not_compared:  # the diagnostic moments are shown; their reference comparison is unavailable on every path
            ok = ok and bool(moments.get("reference_refused")) and moments.get("reference_state") is None \
                and not moments.get("button_enabled") and not moments.get("references") \
                and not moments.get("comparison") and not comparison_files
        else:
            ok = ok and moments.get("reference_state") == "ok" and bool(comparison_files)
        self._finish(0 if ok else 1, "ok" if ok else "unexpected status or field role")

    def _moments(self, window):
        """R6 of the installed application: «Моменты и напряжения» (M_x, M_xy, sigma_x bottom), the moment reference in
        its own process (Navier and Levy for SSSS; D2 and Ritz for CCCC), screenshots and the values in smoke.json."""
        import time as _time

        tab = window.moments
        window.tabs.setCurrentWidget(tab)
        QApplication.processEvents()
        record = {"available": not tab.unavailable_reason, "reason": tab.unavailable_reason}
        if tab.unavailable_reason:
            self.report["moments"] = record
            return
        values = {}
        for key, surface in (("Mx", "bottom"), ("Mxy", "bottom"), ("sigma_x", "bottom")):
            tab.quantity.setCurrentIndex(tab.quantity.findData(key))
            tab.surface.setCurrentIndex(tab.surface.findData(surface))
            QApplication.processEvents()
            window.grab().save(str(self.folder / f"screen_moments_{key}.png"))
            values[key] = tab.data.summary(key, surface)
        values["My"] = tab.data.summary("My")
        record["button_enabled"] = tab.compare_button.isEnabled()
        t0 = _time.monotonic()
        tab.start_reference()  # called directly also for a diagnostic field: it must refuse (R6-1)
        while tab.job is not None and _time.monotonic() - t0 < 300:
            QApplication.processEvents()
            _time.sleep(0.05)
        tab.quantity.setCurrentIndex(tab.quantity.findData("Mx"))
        QApplication.processEvents()
        window.grab().save(str(self.folder / "screen_moments_reference.png"))
        ref = tab.record or {}
        record.update(status=tab.data.texts["status"], field_role=window.outcome.field_role,
                      diagnostic=tab.data.diagnostic, summary=values, reference_state=ref.get("state"),
                      reference_reason=ref.get("reason"), references=list(tab.refs),
                      reference_refused=tab.reference_refusal, reference_info=tab.ref_info.text(),
                      reference_s=round(_time.monotonic() - t0, 3),
                      comparison=[list(r) for r in tab.comparison_rows()][:40],
                      rounding_model_N=tab.data.moments.rounding_model)
        self.report["moments"] = record

    def _publication_and_report(self, window):
        """P6–P7 of the installed application: a publication figure of the sections (PNG 300 dpi, SVG, PDF) and the
        report folder with every available component (``analysis.report_dialog``), recorded in smoke.json."""
        from kkvim_gui.analysis import report_dialog
        from kkvim_gui.figures import publication

        tools = window.sections.tools_x
        figures = self.folder / "publication"
        figures.mkdir(exist_ok=True)
        saved = []
        for fmt in publication.FORMATS:
            name = publication.file_name(window.export_base(), "section_x", "en", window.outcome.is_demo, fmt)
            saved.append(publication.save(tools.spec("en"), figures / name, fmt, 300).name)
        chosen = {c.id for c in report_dialog.components(window) if c.available}
        result = report_dialog.build_report(window, self.folder, chosen, "en", formats=("png", "svg", "pdf"))
        manifest = json.loads(result["manifest"].read_text(encoding="utf-8"))
        self.report["publication_files"] = saved
        self.report["report_folder"] = str(result["folder"])
        self.report["report_files"] = [f["path"] for f in manifest["files"]]
        self.report["report_unavailable"] = manifest["report"]["unavailable"]
        self.report["report_source_unchanged"] = manifest["source_data"]["unchanged"]

    def _cycles(self, window):
        """Open «Циклы 1–3» as a user would: screenshots with every state and with Цикл 2 hidden, the shown table."""
        tab = window.cycles
        window.tabs.setCurrentWidget(tab)
        QApplication.processEvents()
        self._shot(window, "screen_analysis_cycles.png")
        drawn, ref = tab.figure.drawn()
        model = tab.model
        shown = [[model.data(model.index(i, j)) for j in range(model.columnCount())] for i in range(model.rowCount())]
        hidden = None
        if tab.toggles[2].isEnabled():
            tab.toggles[2].setChecked(False)
            QApplication.processEvents()
            self._shot(window, "screen_analysis_cycles_vim2_hidden.png")
            hidden = sorted(tab.figure.drawn()[0])
            tab.toggles[2].setChecked(True)
        self.report["vim_cycles"] = _cycles_record(tab.table, window.run.run_id)
        self.report["cycles_tab"] = {"title": window.tabs.tabText(window.tabs.indexOf(tab)),
                                     "drawn_mm": {str(k): v for k, v in drawn.items()}, "reference_mm": ref,
                                     "table_shown": shown, "drawn_with_vim2_hidden": hidden,
                                     "toggles_enabled": {str(k): b.isEnabled() for k, b in tab.toggles.items()}}

    def _comparison(self, window):
        """Open "Сравнение" as a user would: screenshot, the comparison record and the texts shown in its table."""
        from kkvim_gui.backend import benchmarks

        tab = window.comparison
        window.tabs.setCurrentWidget(tab)
        QApplication.processEvents()
        window.grab().save(str(self.folder / "screen_analysis_comparison.png"))
        shown, tips = [], []
        if tab.table is not None:
            model = tab.table.model()
            shown = [[model.data(model.index(i, j)) for j in range(model.columnCount())] for i in range(model.rowCount())]
            tips = [model.data(model.index(i, benchmarks.DETAIL_COLUMN), Qt.ItemDataRole.ToolTipRole)
                    for i in range(model.rowCount())]
        return {**benchmarks.as_record(tab.comparison), "tab_enabled": window.tabs.isTabEnabled(window.tabs.indexOf(tab)),
                "state_text": tab.state_label.text(), "table_shown": shown, "provenance_tooltips": tips}

    # --- R8/R9 (D-072): the plate theories through their own windows ------------------------------------------------------------

    def _open_model(self, key, inputs, workspace):
        """The user's way to a model other than Kirchhoff–Love (KK-VIM-GUI-USER-WORKFLOW-01): «Новый расчёт» on the start page,
        the model in «Модель расчёта» of «Настройка расчёта», then its input in the panel embedded there. Returns that panel."""
        main = self.gui.main_window
        self._shot(main, "screen_start.png")
        main.start_view.new_button.click()  # «+  Новый расчёт»
        QApplication.processEvents()
        combo = main.setup_view.model_combo
        index = combo.findData(key)
        if main.state != "setup" or index < 0 or not combo.isEnabled():
            raise RuntimeError(f"the model {key!r} cannot be chosen in «Настройка расчёта» (state {main.state!r})")
        combo.setCurrentIndex(index)  # «Модель расчёта»
        QApplication.processEvents()
        panel = main.setup_view.current_panel()
        if panel is None or main.setup_view.pages.currentWidget() is not panel:
            raise RuntimeError(f"the panel of the model {key!r} is not shown in «Настройка расчёта»")
        panel.workspace = workspace
        panel.set_inputs(inputs)
        QApplication.processEvents()
        self.panel = panel
        return panel

    def _run_panel(self, panel, comparison=False):
        """The run of the chosen model: «Выполнить расчёт» of «Настройка расчёта» (or the panel's «Сравнить три теории»)."""
        main = self.gui.main_window
        (panel.compare_button if comparison else main.setup_view.run_button).click()
        QApplication.processEvents()
        return panel.job

    def _start_shear(self):
        inputs = dict(self.case.get("inputs", {}))
        theory = inputs.pop("theory", "fsdt")  # the theory is the model chosen in «Модель расчёта»
        self.gui.shear_workspace = self.folder / "shear_work"
        w = self._open_model(theory, inputs, self.folder / "shear_runs")
        tag = self.case.get("tag", "shear")
        self._shot(self.gui.main_window, f"screen_{tag}_input.png")
        self.report.update(installation=installation_record(), mode="shear", model=theory, shear_inputs=w.inputs(),
                           theory=w.theory.currentData())
        job = self._run_panel(w, comparison=bool(self.case.get("comparison")))
        if job is None:
            return self._finish(1, "the R8/R9 run did not start: " + w.state.text())
        self.shear_jobs = [job]
        self.report.update(stage="running", shear_argv=job.argv[1:])
        self.timer.timeout.disconnect()
        self.timer.timeout.connect(self._poll_shear)
        self.timer.start()
        return job

    def _poll_shear(self):
        w = self.panel
        cancel_after = self.case.get("cancel_after_events")
        if w.job is not None:
            if w.job not in self.shear_jobs:
                self.shear_jobs.append(w.job)
            if cancel_after is not None and len(w.job.events) >= cancel_after:
                self._shot(w, f"screen_{self.case.get('tag', 'shear')}_running.png")
                w.cancel()
            elif time.monotonic() - self.t0 > self.TIMEOUT:
                self._finish(2, "timeout")
            return
        self.timer.stop()
        try:
            self._after_shear()
        except Exception:  # noqa: BLE001 - reported in smoke.json and by the exit code
            self._finish(1, traceback.format_exc())

    def _after_shear(self):
        import hashlib

        w, case = self.panel, self.case
        tag = case.get("tag", "shear")
        expect = case.get("expect", {})
        rec = w.record
        out = {"state": rec["state"], "exit_code": rec["exit_code"], "events": len(rec["events"]), "wall_s": round(rec["wall_s"], 2),
               "state_text": w.state.text(), "stderr_tail": rec["stderr"][-400:]}
        QApplication.processEvents()
        self._shot(w, f"screen_{tag}_finished.png")
        checks = {"state": rec["state"] == expect.get("state", "saved")}
        if rec["state"] != "cancelled":  # the code of a terminated process is not a result of the command
            checks["exit_code"] = rec["exit_code"] == expect.get("exit_code", 1)
        if rec["state"] == "cancelled":
            runs = self.folder / "shear_runs"
            checks["no_package_after_stop"] = not any(runs.glob("*/result.json"))
            checks["no_partial_folder"] = not any(runs.glob(".*kkvim-partial*"))
        elif case.get("comparison"):
            comp = [x for x in self.gui.analysis_windows if type(x).__name__ == "ComparisonWindow"]
            checks["comparison_window"] = len(comp) == 1
            if comp:
                out["comparison"] = [list(r) for r in comp[0].rows]
                QApplication.processEvents()
                self._shot(comp[0], f"screen_{tag}_comparison.png")
        else:
            folder = Path(rec["folder"])

            def digests():
                return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir()) if p.is_file()}

            before = digests()
            win = self.gui.open_shear_package(str(folder))
            doc = win.pkg.doc
            out.update(status=doc["status"], s=doc["s"], warnings=doc.get("warnings"), result=doc.get("result"),
                       second_grid=doc.get("second_grid"), tabs=[win.tabs.tabText(i) for i in range(win.tabs.count())], package=str(folder))
            checks["status"] = doc["status"] == expect.get("status", "MAX_HALFSTEPS")
            checks["has_result"] = win.pkg.has_result == expect.get("has_result", True)
            for i in range(win.tabs.count()):
                win.tabs.setCurrentIndex(i)
                QApplication.processEvents()
                self._shot(win, f"screen_{tag}_tab{i}.png")
            if case.get("reference") and win.pkg.has_result:
                win.tabs.setCurrentIndex([win.tabs.tabText(i) for i in range(win.tabs.count())].index("Эталоны"))
                win.reference_button.click()
                self._wait_for(lambda: win.reference_job is None)
                ref = win.reference
                out["reference"] = None if ref is None else {"separation": ref["separation"], "continuum": ref["continuum"]["w_bar_centre"],
                                                             "full2d": ref["full2d"]["w_bar_centre"], "three_d": ref["three_d"]["w_bar_centre"]}
                checks["reference"] = ref is not None and ref["full2d"]["residual"] < 1e-8
                QApplication.processEvents()
                self._shot(win, f"screen_{tag}_reference.png")
            if win.pkg.has_result:
                win.tabs.setCurrentIndex(1)
            report = win.build_report(self.folder / "report", case.get("report_lang", "ru"))
            files = sorted(p.relative_to(report["folder"]).as_posix() for p in report["folder"].rglob("*") if p.is_file())
            out["report"] = {"folder": str(report["folder"]), "files": files, "pdf_bytes": report["pdf"].stat().st_size}
            checks["report"] = "report.pdf" in files and "manifest.json" in files and "tables/result.json" in files
            saved = win.save_package(self.folder / "saved")
            again = self.gui.open_saved(str(saved))
            checks["reopened"] = type(again).__name__ == "ShearAnalysisWindow" and again.pkg.doc == doc
            checks["source_unchanged"] = digests() == before
            out["saved"] = str(saved)
        checks["no_processes_left"] = not self.processes_left() and all(j._process.poll() is not None for j in self.shear_jobs)
        out["checks"] = checks
        self.report["shear"] = out
        ok = all(checks.values())
        self._finish(0 if ok else 1, "ok" if ok else f"R8/R9 checks failed: {[k for k, v in checks.items() if not v]}")

    def _wait_for(self, condition, seconds=600.0):
        t0 = time.monotonic()
        while not condition() and time.monotonic() - t0 < seconds and not self.finished:  # the run ended (timeout): stop waiting
            QApplication.processEvents()
            time.sleep(0.05)
        return condition()

    # --- R11 (D-071): the nonlinear workflow through its own windows --------------------------------------------------------------

    def _start_nonlinear(self):
        self.gui.nonlinear_workspace = self.folder / "r11_work"  # the reference files of the analysis windows
        w = self._open_model("r11", self.case.get("inputs", {}), self.folder / "r11_runs")
        self._shot(self.gui.main_window, "screen_r11_input.png")
        self.report.update(installation=installation_record(), mode="nonlinear", model="r11", r11_inputs=w.inputs())
        job = self._run_panel(w)
        if job is None:
            return self._finish(1, "the R11 run did not start: " + w.state.text())
        self.r11_jobs = [job]
        self.report.update(stage="running", r11_argv=job.argv[1:])
        self.timer.timeout.disconnect()
        self.timer.timeout.connect(self._poll_nonlinear)
        self.timer.start()
        return job

    def _poll_nonlinear(self):
        w = self.panel
        cancel_after = self.case.get("cancel_after_events")
        if w.job is not None:
            if cancel_after is not None and len(w.job.events) >= cancel_after:
                self._shot(w, "screen_r11_running.png")
                w.cancel()  # the confirmed «Стоп»
            elif time.monotonic() - self.t0 > self.TIMEOUT:
                self._finish(2, "timeout")
            return
        self.timer.stop()
        try:
            self._after_nonlinear()
        except Exception:  # noqa: BLE001 - reported in smoke.json and by the exit code
            self._finish(1, traceback.format_exc())

    def _after_nonlinear(self):
        import hashlib

        w, case = self.panel, self.case
        expect = case.get("expect", {})
        rec = w.record
        out = {"state": rec["state"], "exit_code": rec["exit_code"], "events": len(rec["events"]), "wall_s": round(rec["wall_s"], 2),
               "state_text": w.state.text(), "stderr_tail": rec["stderr"][-400:]}
        QApplication.processEvents()
        self._shot(w, "screen_r11_finished.png")
        checks = {"state": rec["state"] == expect.get("state", "saved"), "exit_code": rec["exit_code"] == expect.get("exit_code", 0)}
        if rec["state"] == "cancelled":
            runs = self.folder / "r11_runs"
            checks["no_package_after_stop"] = not any(runs.glob("r11_*/result.json"))
            checks["no_partial_folder"] = not any(runs.glob(".*kkvim-partial*"))
        else:
            folder = Path(rec["folder"])

            def digests():
                return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir()) if p.is_file()}

            before = digests()
            win = self.gui.open_nonlinear_package(str(folder))
            doc = win.pkg.doc
            out.update(status=doc["status"], levels=[lv["status"] for lv in doc["levels"]], accepted=doc["levels_accepted"],
                       w_centre=[lv["w_centre"] for lv in doc["levels"]], q=[lv["q"] for lv in doc["levels"]],
                       tabs=[win.tabs.tabText(i) for i in range(win.tabs.count())], package=str(folder))
            checks["status"] = doc["status"] == expect.get("status", "COMPLETED_ALL_LEVELS")
            if "levels" in expect:
                checks["levels"] = out["levels"] == expect["levels"]
            for i in range(win.tabs.count()):
                win.tabs.setCurrentIndex(i)
                QApplication.processEvents()
                self._shot(win, f"screen_r11_tab{i}.png")
            if case.get("reference"):
                win.tabs.setCurrentIndex(1)
                win.reference_button.click()
                self._wait_for(lambda: win.reference_job is None)
                ref = win.reference
                out["reference_info"] = win.reference_info.text()
                out["reference"] = None if ref is None else [{k: r[k] for k in ("level", "q", "w_centre_n1", "w_centre_full2d",
                                                                                 "centre_relative_difference", "full2d_converged")}
                                                             for r in ref["levels"]]
                checks["reference"] = ref is not None and all(r["full2d_converged"] for r in ref["levels"]) and                     {r["level"] for r in ref["levels"]} == {lv["level"] for lv in doc["levels"] if lv["accepted"]}
                QApplication.processEvents()
                self._shot(win, "screen_r11_reference.png")
            win.tabs.setCurrentIndex(3 if win.field_levels else 0)
            report = win.build_report(self.folder / "report", case.get("report_lang", "ru"))
            files = sorted(p.relative_to(report["folder"]).as_posix() for p in report["folder"].rglob("*") if p.is_file())
            out["report"] = {"folder": str(report["folder"]), "files": files, "pdf_bytes": report["pdf"].stat().st_size}
            checks["report"] = "report.pdf" in files and "manifest.json" in files and "tables/load_deflection.csv" in files
            saved = win.save_package(self.folder / "saved")
            again = self.gui.open_saved(str(saved))
            checks["reopened"] = type(again).__name__ == "NonlinearAnalysisWindow" and again.pkg.doc == doc
            checks["source_unchanged"] = digests() == before
            out["saved"] = str(saved)
        checks["no_processes_left"] = not self.processes_left() and all(j._process.poll() is not None for j in self.r11_jobs)
        out["checks"] = checks
        self.report["r11"] = out
        ok = all(checks.values())
        self._finish(0 if ok else 1, "ok" if ok else f"R11 checks failed: {[k for k, v in checks.items() if not v]}")


    # --- R10 / R12 (D-073, D-074): the large-deflection workflows through their own windows --------------------------------------

    def _start_vk(self):
        main = self.gui.main_window
        model = self.case.get("model", "R10")
        tag = self.case.get("tag", model.lower())
        if model not in ("R10", "R12"):
            raise ValueError(f"smoke case: model {model!r} is not R10 or R12")
        self.gui.vk_workspace[model] = self.folder / f"{model.lower()}_work"
        w = self._open_model(model.lower(), self.case.get("inputs", {}), self.folder / f"{model.lower()}_runs")
        self._shot(main, f"screen_{tag}_input.png")
        self.report.update(installation=installation_record(), mode="vk", model=model, vk_inputs=w.inputs())
        job = self._run_panel(w)
        if job is None:
            return self._finish(1, f"the {model} run did not start: " + w.state.text())
        self.vk_jobs = [job]
        self.report.update(stage="running", vk_argv=job.argv[1:])
        self.timer.timeout.disconnect()
        self.timer.timeout.connect(self._poll_vk)
        self.timer.start()
        return job

    def _poll_vk(self):
        model = self.case.get("model", "R10")
        w = self.panel
        cancel_after = self.case.get("cancel_after_events")
        if w.job is not None:
            if cancel_after is not None and len(w.job.events) >= cancel_after:
                self._shot(w, f"screen_{self.case.get('tag', model.lower())}_running.png")
                w.cancel()  # the confirmed «Стоп»
            elif time.monotonic() - self.t0 > self.TIMEOUT:
                self._finish(2, "timeout")
            return
        self.timer.stop()
        try:
            self._after_vk()
        except Exception:  # noqa: BLE001 - reported in smoke.json and by the exit code
            self._finish(1, traceback.format_exc())

    def _after_vk(self):
        import hashlib

        model, case = self.case.get("model", "R10"), self.case
        tag = case.get("tag", model.lower())
        w = self.panel
        expect = case.get("expect", {})
        rec = w.record
        out = {"state": rec["state"], "exit_code": rec["exit_code"], "events": len(rec["events"]), "wall_s": round(rec["wall_s"], 2),
               "state_text": w.state.text(), "stderr_tail": rec["stderr"][-400:]}
        QApplication.processEvents()
        self._shot(w, f"screen_{tag}_finished.png")
        checks = {"state": rec["state"] == expect.get("state", "saved"), "exit_code": rec["exit_code"] == expect.get("exit_code", 0)}
        if rec["state"] == "cancelled":
            runs = self.folder / f"{model.lower()}_runs"
            checks["no_package_after_stop"] = not any(runs.glob("*/result.json"))
            checks["no_partial_folder"] = not any(runs.glob(".*kkvim-partial*"))
        else:
            folder = Path(rec["folder"])

            def digests():
                return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir()) if p.is_file()}

            before = digests()
            win = self.gui.open_vk_package(str(folder))
            doc = win.pkg.doc
            out.update(status=doc["status"], levels=[lv["status"] for lv in doc["levels"]], accepted=doc["levels_accepted"],
                       q_bar=[lv["q_bar"] for lv in doc["levels"]], w_centre_over_t=[lv.get("w_centre_over_t") for lv in doc["levels"]],
                       boundary=doc["model"]["boundary"]["label"], tabs=[win.tabs.tabText(i) for i in range(win.tabs.count())], package=str(folder))
            checks["status"] = doc["status"] == expect.get("status", "COMPLETED_ALL_LEVELS")
            if "levels" in expect:
                checks["levels"] = out["levels"] == expect["levels"]
            for i in range(win.tabs.count()):
                win.tabs.setCurrentIndex(i)
                QApplication.processEvents()
                self._shot(win, f"screen_{tag}_tab{i}.png")
            if case.get("reference"):
                win.tabs.setCurrentIndex(1)
                win.reference_button.click()
                self._wait_for(lambda: win.reference_job is None, case.get("reference_timeout", 300))
                ref = win.reference
                out["reference_info"] = win.reference_info.text()
                out["reference"] = None if ref is None else ref["levels"]
                checks["reference"] = ref is not None and {r["level"] for r in ref["levels"]} == {lv["level"] for lv in doc["levels"] if lv["accepted"]}
                QApplication.processEvents()
                self._shot(win, f"screen_{tag}_reference.png")
            if win.field_levels:
                win.tabs.setCurrentIndex([win.tabs.tabText(i) for i in range(win.tabs.count())].index("Поля"))
            report = win.build_report(self.folder / "report", case.get("report_lang", "ru"))
            files = sorted(p.relative_to(report["folder"]).as_posix() for p in report["folder"].rglob("*") if p.is_file())
            out["report"] = {"folder": str(report["folder"]), "files": files, "pdf_bytes": report["pdf"].stat().st_size}
            checks["report"] = "report.pdf" in files and "manifest.json" in files and "tables/load_deflection.csv" in files
            saved = win.save_package(self.folder / "saved")
            again = self.gui.open_saved(str(saved))
            checks["reopened"] = type(again).__name__ == "VKAnalysisWindow" and again.pkg.doc == doc
            checks["source_unchanged"] = digests() == before
            out["saved"] = str(saved)
        checks["no_processes_left"] = not self.processes_left() and all(j._process.poll() is not None for j in self.vk_jobs)
        out["checks"] = checks
        self.report[model.lower()] = out
        ok = all(checks.values())
        self._finish(0 if ok else 1, "ok" if ok else f"{model} checks failed: {[k for k, v in checks.items() if not v]}")

    def _write_report(self):
        (self.folder / "smoke.json").write_text(json.dumps(self.report, ensure_ascii=False, indent=2, default=str),
                                                encoding="utf-8")

    def fail(self, text):
        """An unexpected exception of the interface (``SmokeGuard.excepthook``): recorded, the run ends with code 3."""
        self.report.setdefault("exceptions", []).append(text)
        if not self.finished:
            return self._finish(3, "unexpected interface exception: " + text.strip().splitlines()[-1])
        self.report.update(exit_code=3, result="unexpected interface exception after the end of the check")
        self._write_report()
        self.app.exit(3)

    def owned_pids(self):
        """pids of every process this check started that is still alive: KK-VIM runs, D2, and the jobs of the model panels."""
        pids = [pid for _, pid in self.processes_left()]
        for job in [*getattr(self, "shear_jobs", []), *getattr(self, "r11_jobs", []), *getattr(self, "vk_jobs", []),
                    *[getattr(p, "job", None) for p in self.gui.model_panels.values()]]:
            process = getattr(job, "_process", None)
            if process is not None and process.poll() is None:
                pids.append(process.pid)
        return sorted(set(pids))

    def _finish(self, code, text):
        """The end of the check (once): smoke.json, every window and process of the check closed, exit code."""
        if self.finished:
            return
        self.finished = True
        self.report.update(exit_code=code, result=text, seconds=round(time.monotonic() - self.t0, 2))
        self._write_report()
        problems = []
        closers = [w.close for w in list(self.gui.analysis_windows)]
        closers += [p.close for p in self.gui.model_panels.values()]  # the panels: closing stops a running calculation
        closers += [w.close for w in (self.gui.shear_window, self.gui.nonlinear_window, *self.gui.vk_windows.values()) if w]
        closers.append(self.gui.main_window.runs.shutdown)
        for close in closers:
            try:
                close()
            except Exception:  # noqa: BLE001 - one failing window must not keep the others or the process alive
                problems.append(traceback.format_exc())
        if problems:
            code = code or 3
            self.report.update(exit_code=code, cleanup_errors=problems)
            self._write_report()
        self.app.exit(code)


def create_qapplication(qt_args):
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication([sys.argv[0], *qt_args])
    app.setOrganizationName("KK-VIM")
    app.setApplicationName("kkvim-gui")
    app.setStyle("Fusion")
    app.setFont(ui_font())
    install_qt_translations(app)
    return app


def default_protocol_dir():
    """<application data>/runs (for example %LOCALAPPDATA%/KK-VIM/kkvim-gui/runs on Windows)."""
    base = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
    return Path(base) / "runs" if base else None


def _cycles_record(table, run_id):
    from kkvim_gui.backend import vim_cycles

    return vim_cycles.plain(table, run_id)


def type_case(model, case):
    """Type a smoke case into the setup form as a user would (values in m and Pa); research choices only if asked."""
    model.set_choice(supports=case["supports"], N=int(case["N"]))
    for key in ("a", "b", "h", "E", "nu", "q", "n_x", "n_y"):
        model.set_text(key, str(case[key]))
    for key, unit in (("a", "m"), ("b", "m"), ("h", "m"), ("E", "Pa"), ("q", "Pa")):
        model.set_unit(key, unit)
    if case.get("series"):
        model.set_choice(load_mode="series")
        model.set_text("q_series", "; ".join(repr(float(q)) for q in case["series"]))
    if case["supports"] == "CCCC":
        model.set_choice(cccc_half_steps=int(case["half_steps"]))
        for key, kind in (("cert_bits", int), ("cert_time_limit_s", float), ("cert_memory_limit_mb", float)):
            if key in case:  # the certificate parameters of D-075.2, only if the case sets them
                model.set_choice(**{key: kind(case[key])})
        if "d2" in case:
            model.set_choice(with_d2=bool(case["d2"]))
    else:
        if "fd" in case:  # SSSS: the full discrete solution of Pi_h (KK-VIM-LIVE-LINEAR-COMPARISON-01)
            model.set_choice(with_fd_ssss=bool(case["fd"]))
    if case["supports"] != "CCCC" and "half_steps" in case:
        model.set_text("half_steps", str(case["half_steps"]))
        if int(case["N"]) >= 4:
            model.set_choice(ssss_research=bool(case.get("ssss_research", False)))
    for key in ("tol_inf", "tol_E", "s_min", "s_max"):  # R3 stopping parameters, only if the case sets them
        if key in case:
            model.set_text(key, str(case[key]))


def installation_record():
    """Where the running program and its modules come from (the check of an installed application).

    The location of kkvim is looked up without importing it: only the adapter imports kkvim (test_gui_independence)."""
    import importlib.util

    import kkvim_gui
    from kkvim_gui.backend import benchmarks
    from kkvim_gui.help.articles import load_articles

    return {"executable": sys.executable, "prefix": sys.prefix, "kkvim": importlib.util.find_spec("kkvim").origin,
            "kkvim_gui": kkvim_gui.__file__,
            "kkvim_navier_worker": importlib.util.find_spec("kkvim_navier_worker").origin,
            "kkvim_d2_worker": importlib.util.find_spec("kkvim_d2_worker").origin,
            "kkvim_reference_r5_cccc_d2": str(Path(importlib.util.find_spec("kkvim_reference").origin)
                                              .with_name("r5_cccc_d2.py")),
            "kkvim_reference": importlib.util.find_spec("kkvim_reference").origin,
            "help_articles": len(load_articles()), "benchmarks_payload_ok": bool(benchmarks.load())}


def _in_computing_process(multiprocessing):
    """True in a process started by multiprocessing, already while "spawn" imports the main module again: the name of the
    process and ``_inheriting`` are set before that import, ``parent_process()`` only after it (GUI-UX-RECOVERY-FIX-01, U-1)."""
    process = multiprocessing.current_process()
    return process.name != "MainProcess" or bool(getattr(process, "_inheriting", False))


def main(argv=None):
    import multiprocessing

    if _in_computing_process(multiprocessing):
        # The computing process (multiprocessing, "spawn") imports the main module again; a launcher that calls main() without
        # the ``if __name__ == "__main__"`` guard would otherwise open one more application per calculation (GUI-UX-RECOVERY-01).
        # Returning helps only a plain ``main()`` call: an unguarded ``sys.exit(main())`` still ends the computing process at
        # the import, so its calculation fails; the supported launchers (``python -m kkvim_gui``, kkvim-gui.exe) are guarded.
        return 0
    args, qt_args = parse_args(sys.argv[1:] if argv is None else argv)
    app = create_qapplication(qt_args)
    session = Session(user_settings())
    if args.theme:
        session.set_theme(args.theme, persist=False)
    else:
        session.apply_theme()
    protocol_dir = args.protocol_dir or default_protocol_dir()
    guard = SmokeGuard(args.smoke_test, args.smoke_timeout) if args.smoke_test else None
    sys.excepthook = guard.excepthook if guard is not None else show_unexpected_error  # unattended: no dialog
    if guard is not None:
        guard.start()
    try:
        gui = GuiApplication(session, dev=args.dev, demo=args.demo, protocol_dir=None if args.demo else protocol_dir)
        gui.main_window.confirm_close = not args.smoke_test  # unsaved project changes: ask before closing (P2.3)
        gui.main_window.set_state(args.state)
        gui.main_window.show()
        if args.analysis:
            gui.open_analysis()
        if guard is not None:
            case = json.loads(Path(args.smoke_case).read_text(encoding="utf-8")) if args.smoke_case else None
            smoke = SmokeTest(gui, app, args.smoke_test, case, guard)
            QTimer.singleShot(500, smoke.start)
    except Exception:
        if guard is None:
            raise
        guard.excepthook(*sys.exc_info())
        guard.done.set()
        return 3
    code = app.exec()
    if guard is not None:
        guard.done.set()
        code = code or guard.code
    return code
