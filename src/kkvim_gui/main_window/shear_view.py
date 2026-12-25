"""«Теории пластин (R8/R9)»: choice of the plate theory, input, run, progress and cancellation (D-072).

Theories: Kirchhoff–Love (the existing accepted solver: SSH -> ``run`` SSSS, CC -> ``run-cccc-n1``; its package opens in the
existing analysis window), Uflyand–Mindlin (R8, ``run-fsdt``) and Reddy (R9, ``run-tsdt``) — RESEARCH_ONLY / NOT_QUALIFIED.
Every calculation is the command of the command line in its own process (``backend.shear_job``), so the GUI and the CLI compute
the same thing and save the same package. «Сравнить три теории» runs the three commands one after another for the same case and
opens the comparison window. Empty policy fields keep the PROPOSED values (s_max = 20, m = 16) and NOT_SET (eps_E, eps_w,
tau_solve) — the window never invents a threshold. The R11 extension stays a separate window (no shared state).
"""

import math
import tempfile
import time
from pathlib import Path

from PySide6.QtCore import QTimer, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFormLayout,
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

from kkvim_gui.backend import shear_job as sj
from kkvim_gui.backend import shear_package as spk
from kkvim_gui.widgets.common import Card, Note, fit_to_screen, label

TITLE = "КК-ВИМ — теории пластин: Кирхгоф, Уфлянд–Миндлин (R8), Редди (R9)"
BANNER = ("R8 (FSDT Уфлянда–Миндлина, κ² по умолчанию 5/6) и R9 (TSDT Редди) — исследовательская реализация D-072: RESEARCH_ONLY / "
          "NOT_QUALIFIED; КК-МВИ для трёх полей w, ψx, ψy со своими множителями (расширение проекта, Q-R89-1). Кирхгоф–Лав — существующий "
          "решатель без изменений. Пустые поля политики: s_max = 20 и m = 16 — значения проверок рецензии (PROPOSED); ε_E, ε_w, τ_solve — "
          "NOT_SET: без них расчёт заканчивается MAX_HALFSTEPS (результат с меткой). R9 CC всегда считается на сетках n и 2n.")
THEORIES = (("kirchhoff", "Кирхгоф–Лав (существующий решатель)"), ("fsdt", "Уфлянд–Миндлин (R8, FSDT)"), ("tsdt", "Редди (R9, TSDT)"))
DEFAULTS = {"a": "1.0", "b": "1.0", "t": "0.1", "E": "2.1e11", "nu": "0.3", "q": "10000.0", "n_x": 32, "n_y": 32}
POLICY = (("s_max", "s_max", "20 (PROPOSED)"), ("eps_E", "ε_E", "NOT_SET"), ("eps_w", "ε_w", "NOT_SET"), ("m_eval", "m (округление)", "16 (PROPOSED)"),
          ("tau_solve", "τ_solve", "NOT_SET"), ("kappa2", "κ² (R8)", "5/6 (OD-R8-2)"))


def parse_float(text):
    text = text.strip().replace(",", ".").replace(" ", "")
    if not text:
        return None
    if text in ("5/6",):
        return 5 / 6
    if text in ("pi^2/12", "π²/12"):
        return math.pi ** 2 / 12
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(text)
    return value


class ShearRunWindow(QMainWindow):
    settingsRequested = Signal()
    helpRequested = Signal()
    packageReady = Signal(str)       # R8/R9 package
    kirchhoffReady = Signal(str)     # existing linear package (opens in the existing analysis window)
    comparisonReady = Signal(str, str, str)

    def __init__(self, session, workspace=None, parent=None):
        super().__init__(parent)
        self.session = session
        self.workspace = Path(workspace) if workspace else Path(tempfile.gettempdir()) / "kkvim-gui-shear"
        self.job, self.record, self.last_folder, self.last_theory = None, None, None, None
        self.queue, self.compare_folders, self.comparing = [], {}, False
        self.runs = 0
        self.setWindowTitle(TITLE)
        central = QWidget()
        central.setObjectName("Page")
        outer = QVBoxLayout(central)
        outer.setContentsMargins(16, 12, 16, 12)
        outer.addWidget(Note(BANNER, "info"))
        row = QHBoxLayout()
        outer.addLayout(row, 1)
        card = Card("Теория, пластина, материал, нагрузка")
        form = QFormLayout()
        self.theory = QComboBox()
        for key, text in THEORIES:
            self.theory.addItem(text, key)
        self.theory.setCurrentIndex(1)
        self.theory.currentIndexChanged.connect(self._theory_changed)
        form.addRow("Теория пластин", self.theory)
        self.fields = {}
        for key, text, unit in (("a", "a — сторона вдоль x", "м"), ("b", "b — сторона вдоль y", "м"), ("t", "t — полная толщина", "м"),
                                ("E", "E — модуль упругости", "Па"), ("nu", "ν — коэффициент Пуассона", "1"), ("q", "q — нагрузка (вниз)", "Па")):
            edit = QLineEdit(DEFAULTS[key])
            self.fields[key] = edit
            form.addRow(f"{text}, {unit}", edit)
        self.bc = QComboBox()
        self.bc.addItem("SSH — жёсткий шарнир: w = ψ_s = 0 (Кирхгоф: SSSS)", "SSH")
        self.bc.addItem("CC — защемление (R8: w = ψ_n = ψ_s = 0; R9: + ∂w/∂n = 0; Кирхгоф: CCCC)", "CC")
        form.addRow("Опирание (все кромки)", self.bc)
        self.n_x, self.n_y, self.N = QSpinBox(), QSpinBox(), QSpinBox()
        for spin, v, lo, hi in ((self.n_x, DEFAULTS["n_x"], 8, 256), (self.n_y, DEFAULTS["n_y"], 8, 256), (self.N, 1, 1, 3)):
            spin.setRange(lo, hi)
            spin.setValue(v)
        self.n_x.setSingleStep(2)
        self.n_y.setSingleStep(2)
        form.addRow("n_x (чётное)", self.n_x)
        form.addRow("n_y (чётное)", self.n_y)
        form.addRow("Приближение VIM-N: N — число членов (N = 2–3 только в режиме research, D-072; VIM-4…6 недоступны)", self.N)
        self.mode = QComboBox()
        self.mode.addItem("standard", "standard")
        self.mode.addItem("research (N = 2–3)", "research")
        form.addRow("Режим", self.mode)
        card.body.addLayout(form)
        pcard = Card("Численная политика (D-072.2)")
        pform = QFormLayout()
        self.policy = {}
        for key, text, hint in POLICY:
            edit = QLineEdit()
            edit.setPlaceholderText(hint)
            edit.setToolTip(f"{text}: пусто — {hint}; заданное значение записывается как USER_SUPPLIED")
            self.policy[key] = edit
            pform.addRow(text, edit)
        pcard.body.addLayout(pform)
        left = QVBoxLayout()
        left.addWidget(card)
        left.addWidget(pcard)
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
        self.compare_button = QPushButton("Сравнить три теории")
        self.compare_button.setToolTip("Кирхгоф, Уфлянд–Миндлин и Редди для этого же случая, затем окно сравнения")
        self.compare_button.clicked.connect(self.start_comparison)
        self.stop_button = QPushButton("Стоп")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop)
        self.analysis_button = QPushButton("Открыть анализ")
        self.analysis_button.setEnabled(False)
        self.analysis_button.clicked.connect(self.open_last)
        self.open_button = QPushButton("Открыть сохранённый расчёт R8/R9…")
        self.open_button.clicked.connect(self.choose_saved)
        for b in (self.run_button, self.compare_button, self.stop_button, self.analysis_button, self.open_button):
            buttons.addWidget(b)
        run_card.body.addLayout(buttons)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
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
        self._theory_changed()
        fit_to_screen(self, design=(1400, 880))

    def _theory_changed(self, *_):
        th = self.theory.currentData()
        self.policy["kappa2"].setEnabled(th == "fsdt")
        for k in ("s_max", "eps_E", "eps_w", "m_eval", "tau_solve"):
            self.policy[k].setEnabled(th != "kirchhoff")
        self.N.setEnabled(th != "kirchhoff")
        self.mode.setEnabled(th != "kirchhoff")

    # ------------------------------------------------------------------------------------------------------------ input
    def inputs(self) -> dict:
        out = {}
        for key, edit in self.fields.items():
            try:
                out[key] = parse_float(edit.text())
            except ValueError as exc:
                raise ValueError(f"{key}: не число ({edit.text()!r})") from exc
            if out[key] is None:
                raise ValueError(f"{key}: значение не задано")
        out.update(bc=self.bc.currentData(), n_x=self.n_x.value(), n_y=self.n_y.value(), N=self.N.value(), mode=self.mode.currentData())
        for key, edit in self.policy.items():
            try:
                value = parse_float(edit.text())
            except ValueError as exc:
                raise ValueError(f"{key}: не число ({edit.text()!r})") from exc
            out[key] = int(value) if (key == "s_max" and value is not None) else value
        return out

    def set_inputs(self, values: dict):
        if "theory" in values:
            self.theory.setCurrentIndex(self.theory.findData(values["theory"]))
        for key, edit in self.fields.items():
            if key in values:
                edit.setText(repr(float(values[key])))
        if "bc" in values:
            self.bc.setCurrentIndex(self.bc.findData(values["bc"]))
        for key, spin in (("n_x", self.n_x), ("n_y", self.n_y), ("N", self.N)):
            if key in values:
                spin.setValue(int(values[key]))
        if "mode" in values:
            self.mode.setCurrentIndex(self.mode.findData(values["mode"]))
        for key, edit in self.policy.items():
            edit.setText("" if values.get(key) is None else repr(values[key]))

    # -------------------------------------------------------------------------------------------------------------- run
    def _new_folder(self, theory):
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.runs += 1
        return self.workspace / f"{theory}_{time.strftime('%Y%m%d_%H%M%S')}_{self.runs}"

    def _launch(self, theory, inputs):
        out = self._new_folder(theory)
        job = sj.KirchhoffJob(inputs, out) if theory == "kirchhoff" else sj.ShearJob(theory, inputs, out)
        self.job, self.job_theory = job, theory
        self._seen = 0
        self.log.appendPlainText(f"Запуск ({dict(THEORIES)[theory]}): python {' '.join(job.argv[1:])}")
        self.state.setText("Расчёт выполняется в отдельном процессе…")
        per = (inputs.get("s_max") or 20) * (2 if (theory == "tsdt" and inputs["bc"] == "CC") else 1)
        self.progress.setRange(0, per if theory != "kirchhoff" else 0)
        self.progress.setValue(0)
        return job

    def start(self):
        if self.job is not None:
            return None
        try:
            inputs = self.inputs()
            self.log.clear()
            self.queue, self.comparing, self.compare_folders = [], False, {}
            job = self._launch(self.theory.currentData(), inputs)
        except (ValueError, OSError) as exc:
            self.state.setText(f"Расчёт не запущен: {exc}")
            return None
        self._running(True)
        return job

    def start_comparison(self):
        if self.job is not None:
            return None
        try:
            inputs = self.inputs()
            inputs.update(N=1, mode="standard", kappa2=inputs.get("kappa2"))
            self.log.clear()
            self.compare_folders, self.comparing = {}, True
            self.queue = [("fsdt", inputs), ("tsdt", {**inputs, "kappa2": None})]
            job = self._launch("kirchhoff", inputs)
        except (ValueError, OSError) as exc:
            self.state.setText(f"Сравнение не запущено: {exc}")
            self.queue, self.comparing = [], False
            return None
        self._running(True)
        return job

    def _running(self, on):
        self.run_button.setEnabled(not on)
        self.compare_button.setEnabled(not on)
        self.stop_button.setEnabled(on)
        if on:
            self.analysis_button.setEnabled(False)
            self.timer.start()

    def stop(self):
        if self.job is None:
            return
        answer = QMessageBox.question(self, "Остановить расчёт", "Остановить расчёт? Результаты этого запуска не сохраняются.",
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if answer == QMessageBox.StandardButton.Yes:
            self.cancel()

    def cancel(self):
        if self.job is None:
            return None
        self.queue = []
        self.job.terminate()
        record = self.job.poll()
        self._finished(record)
        return record

    def _poll(self):
        if self.job is None:
            self.timer.stop()
            return
        events = self.job.events
        for e in events[self._seen:]:
            self._show_event(e)
        self._seen = len(events)
        record = self.job.poll()
        if record is not None:
            for e in record["events"][self._seen:]:
                self._show_event(e)
            self._finished(record)

    def _show_event(self, e):
        self.progress.setValue(min(self.progress.maximum(), self.progress.value() + 1))
        rel = "—" if e.get("rel_dPi_cycle") is None else f"{e['rel_dPi_cycle']:.3e}"
        grid = "сетка 2n" if e.get("phase") == "second_grid" else "сетка n"
        self.state.setText(f"{grid}: полушаг s = {e['s']} ({e['direction']}), w̄ в центре = {e['w_bar_centre']:.8g}, |ΔΠ|/|Π| за цикл = {rel}, "
                           f"cond = {e['cond_orth']:.3g}")

    def _finished(self, record):
        self.timer.stop()
        theory, self.job = self.job_theory, None
        self.record = record
        state = record["state"]
        text = None
        if state == sj.SAVED and theory == "kirchhoff":
            text = f"Кирхгоф: пакет сохранён (код {record['exit_code']}): {record['folder']}"
            self.last_folder, self.last_theory = Path(record["folder"]), theory
        elif state == sj.SAVED:
            try:
                doc = spk.load(record["folder"]).doc
                self.last_folder, self.last_theory = Path(record["folder"]), theory
                text = (f"{doc['theory_name']}: {doc['status']}, s = {doc['s']} (код {record['exit_code']}). {doc['application_status']}. "
                        + ("" if doc.get("result") else "Числового результата нет (защитная остановка). ") + f"Пакет: {self.last_folder}")
                if doc.get("warnings"):
                    text += f". Предупреждения: {', '.join(doc['warnings'])}"
                if spk.status_note(doc):
                    text += f". {spk.status_note(doc)}"
            except spk.PackageError as exc:
                text = f"Пакет не прочитан (код {record['exit_code']}): {exc}"
        elif state == sj.CANCELLED:
            text = "Расчёт остановлен пользователем; результаты не сохранены."
        elif state == sj.REFUSED:
            text = f"Расчёт не выполнен (код {record['exit_code']}): {record['stderr'].strip()[-600:]}"
        else:
            text = f"Процесс расчёта завершился без пакета (код {record['exit_code']}): {record['stderr'][-600:]}"
        self.state.setText(text)
        self.log.appendPlainText(text)
        if state == sj.SAVED and self.comparing:
            self.compare_folders[theory] = record["folder"]
        if self.queue and state == sj.SAVED:
            th, inputs = self.queue.pop(0)
            try:
                self._launch(th, inputs)
                self.timer.start()
                return
            except (ValueError, OSError) as exc:
                self.log.appendPlainText(f"Сравнение прервано: {exc}")
                self.queue = []
        self.queue = []
        self._running(False)
        self.analysis_button.setEnabled(self.last_folder is not None)
        complete = self.comparing and set(self.compare_folders) == {"kirchhoff", "fsdt", "tsdt"}
        self.comparing = False
        if complete:
            folders = self.compare_folders
            self.compare_folders = {}
            self.comparisonReady.emit(folders["kirchhoff"], folders["fsdt"], folders["tsdt"])

    def open_last(self):
        if self.last_folder is None:
            return
        if self.last_theory == "kirchhoff":
            self.kirchhoffReady.emit(str(self.last_folder))
        else:
            self.packageReady.emit(str(self.last_folder))

    def choose_saved(self):
        folder = QFileDialog.getExistingDirectory(self, "Папка сохранённого расчёта R8/R9")
        if folder:
            self.packageReady.emit(folder)

    def closeEvent(self, event):
        if self.job is not None:
            self.cancel()
        super().closeEvent(event)
