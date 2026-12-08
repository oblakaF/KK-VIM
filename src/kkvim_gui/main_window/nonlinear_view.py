"""«Физическая нелинейность (R11)»: input, run, progress and cancellation of the R11 calculation (D-071). RESEARCH / NOT_QUALIFIED.

A separate window: the linear setup, its runs and its analysis are untouched. The input is the physical SI input of
``python -m kkvim run-nonlinear-cccc-n1``; the calculation is that command in its own process (``backend.nonlinear_job``), so the
GUI and the command line compute the same thing and save the same package. Progress: the level, the outer step n, delta_n, rho_hat
and w at the centre after every outer step. «Стоп» terminates the process; nothing is saved then. The finished package opens in
``analysis.nonlinear_window``. The numbers of the policy: empty fields keep the PROPOSED values of the review (6.2) for tau_out,
rho_max, n_max, s_max, and NOT_SET for the others — the window never invents a threshold.
"""

import math
import tempfile
import time
from pathlib import Path

from PySide6.QtCore import QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from kkvim_gui.backend import nonlinear_job as nj
from kkvim_gui.backend import nonlinear_package as npk
from kkvim_gui.widgets.common import Card, Note, fit_to_screen, label

TITLE = "КК-ВИМ — физическая нелинейность (R11)"
BANNER = ("Исследовательский режим R11 (D-071): CCCC, приближение VIM-1 (N = 1; N ≥ 2 не реализуется), модель ILY-INC-EXP (деформационная теория Ильюшина, μ = ½, c_J = 4/3, "
          "закон σᵢ = σ_s(1 − exp(−eᵢ/e_s))), МППУ → КК-МВИ, монотонное нагружение. Результат всегда RESEARCH / NOT_QUALIFIED. "
          "Пустые поля численной политики: τ_out, ρ_max, n_max, s_max — предложенные рецензией числа (PROPOSED, не утверждены); "
          "остальные — NOT_SET (величина записывается, критерий не применяется).")
SE = 4.2e7, 2e-4  # the benchmark of OD-7 with E_0 = sigma_s / e_s = 210 GPa: beta = e_s a^2/t^2 = 0.5 at a = 1 m, t = 0.02 m
DEFAULTS = {"a": "1.0", "b": "1.0", "t": "0.02", "sigma_s": repr(SE[0]), "e_s": repr(SE[1]),
            "q_levels": "16800; 33600; 67200; 100800; 134400", "n_x": 24, "n_y": 24}  # q_bar = 0.5, 1, 2, 3, 4
POLICY_FIELDS = (("tau_out", "τ_out (8a)", "1e-8 (PROPOSED)"), ("rho_max", "ρ_max", "0.95 (PROPOSED)"), ("n_max", "n_max", "1000 (PROPOSED)"),
                 ("s_max", "s_max", "400 (PROPOSED)"), ("tau_res", "τ_res (8b)", "NOT_SET"), ("tau_J", "τ_J (8c)", "NOT_SET"),
                 ("m_diverging", "m (DIVERGING)", "NOT_SET"), ("j_floor", "j_floor", "NOT_SET"), ("eps_lim", "ε_lim", "NOT_SET"),
                 ("tau_P", "τ_P (разгрузка)", "NOT_SET"), ("unloading_noise", "порог шума P", "NOT_SET"), ("c_R", "c_R (округление)", "NOT_SET"))


def parse_float(text):
    text = text.strip().replace(",", ".").replace(" ", "")
    if not text:
        return None
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(text)
    return value


def parse_loads(text):
    parts = [p for p in text.replace("\n", ";").split(";") if p.strip()]
    return [parse_float(p) for p in parts]


class NonlinearRunWindow(QMainWindow):
    settingsRequested = Signal()
    helpRequested = Signal()
    packageReady = Signal(str)  # folder of a saved package (a finished run)

    def __init__(self, session, workspace=None, parent=None):
        super().__init__(parent)
        self.session = session
        self.workspace = Path(workspace) if workspace else Path(tempfile.gettempdir()) / "kkvim-gui-r11"
        self.job, self.record, self.last_folder = None, None, None
        self.runs = 0
        self.setWindowTitle(TITLE)
        central = QWidget()
        central.setObjectName("Page")
        outer = QVBoxLayout(central)
        outer.setContentsMargins(16, 12, 16, 12)
        outer.addWidget(Note(BANNER, "info"))
        row = QHBoxLayout()
        outer.addLayout(row, 1)
        form_card = Card("Пластина, материал, нагрузка")
        form = QFormLayout()
        self.fields = {}
        for key, text, unit in (("a", "a — сторона вдоль x", "м"), ("b", "b — сторона вдоль y", "м"), ("t", "t — толщина", "м"),
                                ("sigma_s", "σ_s закона", "Па"), ("e_s", "e_s закона", "1")):
            edit = QLineEdit(DEFAULTS[key])
            edit.setToolTip(f"{text}, {unit}")
            self.fields[key] = edit
            form.addRow(f"{text}, {unit}", edit)
        self.loads = QLineEdit(DEFAULTS["q_levels"])
        self.loads.setToolTip("Уровни нагрузки q, Па, строго возрастают, через «;»")
        form.addRow("Уровни q, Па (через «;»)", self.loads)
        self.n_x, self.n_y = QSpinBox(), QSpinBox()
        for spin, value in ((self.n_x, DEFAULTS["n_x"]), (self.n_y, DEFAULTS["n_y"])):
            spin.setRange(7, 512)
            spin.setValue(value)
        form.addRow("n_x (интервалов по x)", self.n_x)
        form.addRow("n_y (интервалов по y)", self.n_y)
        form_card.body.addLayout(form)
        form_card.body.addWidget(label("По умолчанию — бенчмарк OD-7: квадрат 1 × 1 м, t/a = 0,02, β = e_s a²/t² = 0,5, E₀ = σ_s/e_s = 210 ГПа; "
                                       "q̄ = q a⁴/(E₀t⁴) = 0,5; 1; 2; 3; 4 (q̄ > 2,31 — выше q_c полосы, ABOVE_SAFE_RANGE).", "secondary", wrap=True))
        policy_card = Card("Численная политика (рецензия R11, 6.2)")
        grid = QGridLayout()
        self.policy = {}
        for k, (key, text, hint) in enumerate(POLICY_FIELDS):
            edit = QLineEdit()
            edit.setPlaceholderText(hint)
            edit.setToolTip(f"{text}: пусто — {hint}; заданное значение записывается как USER_SUPPLIED (исследовательский расчёт)")
            self.policy[key] = edit
            grid.addWidget(label(text, "fieldLabel"), k // 2, 2 * (k % 2))
            grid.addWidget(edit, k // 2, 2 * (k % 2) + 1)
        policy_card.body.addLayout(grid)
        self.elastic = QCheckBox("Вариант A (OD-3): упругий J в начале каждого уровня (по умолчанию — тёплый старт, вариант B)")
        self.relax = QCheckBox("Релаксация 6.3 при ρ̂ ≥ 1 (защитная мера; по умолчанию выключена)")
        policy_card.body.addWidget(self.elastic)
        policy_card.body.addWidget(self.relax)
        left = QVBoxLayout()
        left.addWidget(form_card)
        left.addWidget(policy_card)
        left.addStretch(1)
        lw = QWidget()
        lw.setLayout(left)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(lw)
        row.addWidget(scroll, 3)
        run_card = Card("Ход расчёта")
        buttons = QHBoxLayout()
        self.run_button = QPushButton("Рассчитать (F5)")
        self.run_button.setProperty("variant", "primary")
        self.run_button.clicked.connect(self.start)
        self.stop_button = QPushButton("Стоп")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop)
        self.analysis_button = QPushButton("Открыть анализ")
        self.analysis_button.setEnabled(False)
        self.analysis_button.clicked.connect(lambda: self.packageReady.emit(str(self.last_folder)))
        self.open_button = QPushButton("Открыть сохранённый расчёт R11…")
        self.open_button.clicked.connect(self.choose_saved)
        for b in (self.run_button, self.stop_button, self.analysis_button, self.open_button):
            buttons.addWidget(b)
        run_card.body.addLayout(buttons)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        run_card.body.addWidget(self.progress)
        self.state = label("Расчёт не запускался.", wrap=True)
        run_card.body.addWidget(self.state)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMinimumHeight(260)
        run_card.body.addWidget(self.log, 1)
        row.addWidget(run_card, 2)
        self.setCentralWidget(central)
        self.timer = QTimer(self)
        self.timer.setInterval(200)
        self.timer.timeout.connect(self._poll)
        QShortcut(QKeySequence("F5"), self, activated=self.start)
        fit_to_screen(self, design=(1360, 860))

    # ------------------------------------------------------------------------------------------------ input
    def inputs(self) -> dict:
        """The typed input (SI); raises ValueError with the field name for a value that is not a number."""
        out = {}
        for key, edit in self.fields.items():
            try:
                out[key] = parse_float(edit.text())
            except ValueError as exc:
                raise ValueError(f"{key}: не число ({edit.text()!r})") from exc
            if out[key] is None:
                raise ValueError(f"{key}: значение не задано")
        try:
            out["q_levels"] = parse_loads(self.loads.text())
        except (ValueError, TypeError) as exc:
            raise ValueError(f"уровни нагрузки: не числа ({self.loads.text()!r})") from exc
        out["n_x"], out["n_y"] = self.n_x.value(), self.n_y.value()
        policy = {}
        for key, edit in self.policy.items():
            try:
                value = parse_float(edit.text())
            except ValueError as exc:
                raise ValueError(f"{key}: не число ({edit.text()!r})") from exc
            if value is not None:
                policy[key] = int(value) if key in nj.INTEGER_OPTIONS else value
        out["policy"] = policy
        out["elastic_restart"] = self.elastic.isChecked()
        out["relaxation"] = self.relax.isChecked()
        return out

    def set_inputs(self, values: dict):
        """Type an input into the form (the smoke test and the tests; values as the user would type them)."""
        for key, edit in self.fields.items():
            if key in values:
                edit.setText(repr(float(values[key])))
        if "q_levels" in values:
            self.loads.setText("; ".join(repr(float(q)) for q in values["q_levels"]))
        for key, spin in (("n_x", self.n_x), ("n_y", self.n_y)):
            if key in values:
                spin.setValue(int(values[key]))
        for edit in self.policy.values():
            edit.clear()
        for key, value in (values.get("policy") or {}).items():
            self.policy[key].setText(repr(value))
        self.elastic.setChecked(bool(values.get("elastic_restart")))
        self.relax.setChecked(bool(values.get("relaxation")))

    # ------------------------------------------------------------------------------------------------ run
    def start(self):
        if self.job is not None:
            return None
        try:
            inputs = self.inputs()
            self.workspace.mkdir(parents=True, exist_ok=True)
            self.runs += 1
            out = self.workspace / f"r11_{time.strftime('%Y%m%d_%H%M%S')}_{self.runs}"
            self.job = nj.NonlinearJob(inputs, out)
        except (ValueError, OSError) as exc:
            self.state.setText(f"Расчёт не запущен: {exc}")
            return None
        self.record = None
        self.levels = len(inputs["q_levels"])
        self.progress.setRange(0, self.levels)
        self.progress.setValue(0)
        self.log.clear()
        self.log.appendPlainText(f"Запуск: python {' '.join(self.job.argv[1:])}")
        self.state.setText("Расчёт выполняется в отдельном процессе…")
        self.run_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self.analysis_button.setEnabled(False)
        self._seen = 0
        self.timer.start()
        return self.job

    def stop(self):
        if self.job is None:
            return
        answer = QMessageBox.question(self, "Остановить расчёт", "Остановить расчёт R11? Результаты этого запуска не сохраняются.",
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if answer == QMessageBox.StandardButton.Yes:
            self.cancel()

    def cancel(self):
        """Stop without asking (the confirmed «Стоп», closing the window)."""
        if self.job is None:
            return None
        self.job.terminate()
        record = self.job.poll()
        self._finished(record)
        return record

    def _poll(self):
        if self.job is None:
            self.timer.stop()
            return
        events = self.job.events
        for event in events[self._seen:]:
            self._show_event(event)
        self._seen = len(events)
        record = self.job.poll()
        if record is not None:
            for event in record["events"][self._seen:]:
                self._show_event(event)
            self._finished(record)

    def _show_event(self, e):
        if e["event"] == "level_start":
            self.log.appendPlainText(f"Уровень {e['level']} из {e['levels']}: q = {e['q']!r} Па")
        elif e["event"] == "outer":
            w = "—" if e.get("w_centre") is None else f"{e['w_centre'] * 1e3:.6g} мм"
            rho = "—" if e.get("rho_hat") is None else f"{e['rho_hat']:.4f}"
            self.state.setText(f"Уровень {e['level']}: внешний шаг n = {e['n']}, δₙ = {e['delta']:.3e}, ρ̂ = {rho}, s = {e['s']}, "
                               f"w в центре = {w}, e_max/e_s = {e['e_max_ratio']:.3g}")
        elif e["event"] == "level_end":
            self.progress.setValue(e["level"])
            self.log.appendPlainText(f"  → {e['status']}, n = {e['n']}")

    def _finished(self, record):
        self.timer.stop()
        self.job = None
        self.record = record
        self.run_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        state = record["state"]
        doc = None
        if state == nj.SAVED:
            try:
                doc = npk.load(record["folder"]).doc
            except npk.PackageError as exc:  # an invalid or incomplete package is reported, never opened for analysis
                text = f"Пакет результатов не прочитан (код {record['exit_code']}): {exc}. Папка: {record['folder']}"
        if doc is not None:
            self.last_folder = Path(record["folder"])
            self.analysis_button.setEnabled(True)
            text = (f"Расчёт завершён: {doc['status']}; принято уровней {doc['levels_accepted']} из {doc['levels_requested']} "
                    f"(код {record['exit_code']}). {doc['application_status']}. Пакет: {self.last_folder}")
            if doc.get("reason"):
                text += f". {doc['reason']}"
            if npk.user_supplied(doc):
                text += f". {npk.policy_note(doc)}"
            if record.get("stop_requested"):
                text += ". «Стоп» нажат после завершения расчёта: пакет сохранён"
        elif state == nj.SAVED:
            pass
        elif state == nj.CANCELLED:
            text = "Расчёт остановлен пользователем; результаты не сохранены."
        elif state == nj.REFUSED:
            text = f"Расчёт не выполнен (код {record['exit_code']}): {record['stderr'].strip()}"
        else:
            text = f"Процесс расчёта завершился без пакета (код {record['exit_code']}): {record['stderr'][-600:]}"
        self.state.setText(text)
        self.log.appendPlainText(text)

    def choose_saved(self):
        folder = QFileDialog.getExistingDirectory(self, "Папка сохранённого расчёта R11")
        if folder:
            self.packageReady.emit(folder)

    def closeEvent(self, event):
        if self.job is not None:
            self.cancel()
        super().closeEvent(event)
