"""«Геометрическая нелинейность (R10)» and «Физическая и геометрическая нелинейность (R12)»: input, run, progress and cancellation
(D-073, D-074). RESEARCH / NOT_QUALIFIED.

One window class for both models (``model`` = "R10" | "R12"); the linear, shear and R11 windows are untouched. The input is the
physical SI input of the command of the model (``python -m kkvim run-vk-n1`` / ``run-vk-ilyushin-n1``); the calculation is that command
in its own process (``backend.vk_job``). Load levels are typed as q̄ (dimensionless) or as q in Pa. Boundary conditions are the
complete (bending + membrane) pairs authorised for the model; their full text is shown. Empty policy fields keep the
PROPOSED_RESEARCH numbers of D-073 / D-074 and the engineering defaults; a typed value is USER_SUPPLIED — the window never invents a
threshold. «Стоп» terminates the process; nothing is saved then. The finished package opens in ``analysis.vk_window``.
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

from kkvim_gui.backend import vk_job as vj
from kkvim_gui.backend import vk_package as vpk
from kkvim_gui.widgets.common import Card, Note, fit_to_screen, label

SPEC = {
    "R10": {
        "title": "КК-ВИМ — геометрическая нелинейность (R10, фон Карман)",
        "banner": ("Исследовательский режим R10 (D-073): пластина Кирхгофа–Лява с деформациями фон Кармана, смешанная форма (w, F), приближение VIM-1 (N_w = N_F = 1; VIM-N при N ≥ 2 не реализуется); "
                   "алгоритм II: Ньютон–Канторович → КК-МВИ линеаризованной связанной системы (Y¹, X², …); монотонное нагружение с тёплым "
                   "стартом. Результат всегда RESEARCH / NOT_QUALIFIED. Пустые поля политики: τ_out, τ_res, τ_in — PROPOSED_RESEARCH (D-073), "
                   "остальные — инженерные значения; τ_in = 10⁻¹¹ достижимо на сетках до ≈ 32–40 (Q-118)."),
        "fields": (("a", "a — сторона вдоль x", "м", "1.0"), ("b", "b — сторона вдоль y", "м", "1.0"), ("t", "t — толщина", "м", "0.01"),
                   ("E", "E — модуль Юнга", "Па", "2.1e11"), ("nu", "ν — коэффициент Пуассона", "1", "0.3")),
        "bcs": ("SS-M1", "CC-M2"),
        "loads": "1; 10; 25; 50; 100; 175; 250",
        "grid": 32,
        "policy": (("tau_out", "τ_out", "1e-10 (PROPOSED_RESEARCH)"), ("tau_res", "τ_res", "1e-10 (PROPOSED_RESEARCH)"),
                   ("tau_in", "τ_in", "1e-11 (PROPOSED_RESEARCH)"), ("n_max", "n_max (шаги НК)", "50 (ENGINEERING)"),
                   ("s_max", "s_max (полушаги)", "400 (ENGINEERING)"), ("m_diverging", "m (DIVERGING)", "3 (ENGINEERING)"),
                   ("max_halvings", "делений шага", "6 (ENGINEERING)")),
        "qbar": "q̄ = q a⁴/(E t⁴)",
        "note": "По умолчанию — рецензированный случай: квадрат, t/a = 0,01, ν = 0,3, сетка 32 × 32, q̄ = 1…250 (R10r 6.3).",
    },
    "R12": {
        "title": "КК-ВИМ — физическая и геометрическая нелинейность (R12)",
        "banner": ("Исследовательский режим R12 (D-074): модель проекта ILY-INC-EXP-VK — Кирхгоф–Ляв, деформации фон Кармана ε = ε₀ + zκ, "
                   "деформационная теория Ильюшина (μ = ½), закон σᵢ = σ_s(1 − exp(−eᵢ/e_s)) по полной деформации в каждой точке толщины; "
                   "перемещения (u, v, w), приближение VIM-1 (N = 1; VIM-N при N ≥ 2 не реализуется); вложенность V-1: нагрузка → МППУ → КК-МВИ → Ньютон полушага с линейным поиском; условия "
                   "спуска C1–C7. Результат всегда RESEARCH / NOT_QUALIFIED; остановка решателя не означает предельной нагрузки."),
        "fields": (("a", "a — сторона вдоль x", "м", "1.0"), ("b", "b — сторона вдоль y", "м", "1.0"), ("t", "t — толщина", "м", "0.02"),
                   ("sigma_s", "σ_s закона", "Па", "4.2e7"), ("e_s", "e_s закона", "1", "0.0008")),
        "bcs": ("CC-IMM", "SS-M1"),
        "loads": "1; 2; 5; 10; 20",
        "grid": 16,
        "policy": (("tau_out", "τ_out", "1e-8 (PROPOSED_RESEARCH)"), ("tau_res", "τ_res", "1e-7 (PROPOSED_RESEARCH)"),
                   ("tau_E", "τ_E", "1e-6 (PROPOSED_RESEARCH)"), ("j_floor", "j_floor", "1e-3 (PROPOSED_RESEARCH)"),
                   ("eps_lim", "ε_lim", "50 (PROPOSED_RESEARCH)"), ("n_z", "n_z на слой", "6 (ENGINEERING)"),
                   ("n_max", "n_max (МППУ)", "ENGINEERING"), ("s_max", "s_max (полушаги)", "ENGINEERING"),
                   ("newton_max", "Ньютон полушага", "ENGINEERING"), ("max_halvings", "делений шага", "ENGINEERING")),
        "qbar": "q̄ = q a⁴/(E₀ t⁴), E₀ = σ_s/e_s",
        "note": "По умолчанию — случай рецензии (полоса S2): t/a = 0,02, β = e_s a²/t² = 2, E₀ = σ_s/e_s = 52,5 ГПа; q̄ = 1…20.",
    },
}


def parse_float(text):
    text = text.strip().replace(",", ".").replace(" ", "")
    if not text:
        return None
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(text)
    return value


def parse_loads(text):
    return [parse_float(p) for p in text.replace("\n", ";").split(";") if p.strip()]


class VKRunWindow(QMainWindow):
    settingsRequested = Signal()
    helpRequested = Signal()
    packageReady = Signal(str)

    def __init__(self, session, model="R10", workspace=None, parent=None):
        super().__init__(parent)
        self.session, self.model = session, model
        spec = SPEC[model]
        self.workspace = Path(workspace) if workspace else Path(tempfile.gettempdir()) / f"kkvim-gui-{model.lower()}"
        self.job, self.record, self.last_folder = None, None, None
        self.runs = 0
        self.setWindowTitle(spec["title"])
        central = QWidget()
        central.setObjectName("Page")
        outer = QVBoxLayout(central)
        outer.setContentsMargins(16, 12, 16, 12)
        outer.addWidget(Note(spec["banner"], "info"))
        row = QHBoxLayout()
        outer.addLayout(row, 1)
        form_card = Card("Пластина, материал, закрепление, нагрузка")
        form = QFormLayout()
        self.fields = {}
        for key, text, unit, default in spec["fields"]:
            edit = QLineEdit(default)
            edit.setToolTip(f"{text}, {unit}")
            self.fields[key] = edit
            form.addRow(f"{text}, {unit}", edit)
        self.bc = QComboBox()
        for name in spec["bcs"]:
            self.bc.addItem(name, name)
        self.bc_text = label("", "secondary", wrap=True)
        self.bc.currentIndexChanged.connect(self._show_bc)
        form.addRow("Граничные условия (изгиб + мембрана)", self.bc)
        form.addRow("", self.bc_text)
        self.load_unit = QComboBox()
        self.load_unit.addItem(spec["qbar"], "q_bar")
        self.load_unit.addItem("q, Па", "q")
        form.addRow("Единица уровней нагрузки", self.load_unit)
        self.loads = QLineEdit(spec["loads"])
        self.loads.setToolTip("Уровни нагрузки, строго возрастают, через «;» (монотонное нагружение, D-013)")
        form.addRow("Уровни нагрузки (через «;»)", self.loads)
        self.n_x, self.n_y = QSpinBox(), QSpinBox()
        for spin in (self.n_x, self.n_y):
            spin.setRange(4, 512)
            spin.setSingleStep(2)
            spin.setValue(spec["grid"])
        form.addRow("n_x (интервалов по x, чётное)", self.n_x)
        form.addRow("n_y (интервалов по y, чётное)", self.n_y)
        self.linearisation = None
        if model == "R10":
            self.linearisation = QComboBox()
            self.linearisation.addItem("NK — полный Ньютон–Канторович (по умолчанию)", "NK")
            self.linearisation.addItem("MMNK_LEVEL_START — якобиан на начало уровня (интерпретация проекта, с делением шага)", "MMNK_LEVEL_START")
            form.addRow("Линеаризация", self.linearisation)
        form_card.body.addLayout(form)
        form_card.body.addWidget(label(spec["note"], "secondary", wrap=True))
        policy_card = Card("Численная политика (D-073 / D-074)")
        grid = QGridLayout()
        self.policy = {}
        for k, (key, text, hint) in enumerate(spec["policy"]):
            edit = QLineEdit()
            edit.setPlaceholderText(hint)
            edit.setToolTip(f"{text}: пусто — {hint}; заданное значение записывается как USER_SUPPLIED (исследовательский расчёт)")
            self.policy[key] = edit
            grid.addWidget(label(text, "fieldLabel"), k // 2, 2 * (k % 2))
            grid.addWidget(edit, k // 2, 2 * (k % 2) + 1)
        policy_card.body.addLayout(grid)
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
        self.open_button = QPushButton(f"Открыть сохранённый расчёт {model}…")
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
        self._show_bc()
        fit_to_screen(self, design=(1360, 880))

    def _show_bc(self, *_):
        from kkvim_gui.backend.vk_texts import BOUNDARY_TEXT
        self.bc_text.setText(BOUNDARY_TEXT[self.model].get(self.bc.currentData(), ""))

    # ------------------------------------------------------------------------------------------------ input
    def inputs(self) -> dict:
        out = {"model": self.model}
        for key, edit in self.fields.items():
            try:
                out[key] = parse_float(edit.text())
            except ValueError as exc:
                raise ValueError(f"{key}: не число ({edit.text()!r})") from exc
            if out[key] is None:
                raise ValueError(f"{key}: значение не задано")
        out["bc"] = self.bc.currentData()
        out["load_unit"] = self.load_unit.currentData()
        try:
            loads = parse_loads(self.loads.text())
        except (ValueError, TypeError) as exc:
            raise ValueError(f"уровни нагрузки: не числа ({self.loads.text()!r})") from exc
        out["q_bar_levels" if out["load_unit"] == "q_bar" else "q_levels"] = loads
        out["n_x"], out["n_y"] = self.n_x.value(), self.n_y.value()
        policy = {}
        for key, edit in self.policy.items():
            try:
                value = parse_float(edit.text())
            except ValueError as exc:
                raise ValueError(f"{key}: не число ({edit.text()!r})") from exc
            if value is not None:
                policy[key] = int(value) if key in vj.INTEGER_OPTIONS else value
        out["policy"] = policy
        if self.linearisation is not None:
            out["linearisation"] = self.linearisation.currentData()
        return out

    def set_inputs(self, values: dict):
        """Type an input into the form (the smoke test and the tests)."""
        for key, edit in self.fields.items():
            if key in values:
                edit.setText(repr(float(values[key])))
        if "bc" in values:
            self.bc.setCurrentIndex(self.bc.findData(values["bc"]))
        if "q_bar_levels" in values:
            self.load_unit.setCurrentIndex(self.load_unit.findData("q_bar"))
            self.loads.setText("; ".join(repr(float(q)) for q in values["q_bar_levels"]))
        elif "q_levels" in values:
            self.load_unit.setCurrentIndex(self.load_unit.findData("q"))
            self.loads.setText("; ".join(repr(float(q)) for q in values["q_levels"]))
        for key, spin in (("n_x", self.n_x), ("n_y", self.n_y)):
            if key in values:
                spin.setValue(int(values[key]))
        for edit in self.policy.values():
            edit.clear()
        for key, value in (values.get("policy") or {}).items():
            self.policy[key].setText(repr(value))
        if self.linearisation is not None and values.get("linearisation"):
            self.linearisation.setCurrentIndex(self.linearisation.findData(values["linearisation"]))

    # ------------------------------------------------------------------------------------------------ run
    def start(self):
        if self.job is not None:
            return None
        try:
            inputs = self.inputs()
            self.workspace.mkdir(parents=True, exist_ok=True)
            self.runs += 1
            out = self.workspace / f"{self.model.lower()}_{time.strftime('%Y%m%d_%H%M%S')}_{self.runs}"
            while out.exists():
                self.runs += 1
                out = self.workspace / f"{self.model.lower()}_{time.strftime('%Y%m%d_%H%M%S')}_{self.runs}"
            self.job = vj.VKJob(inputs, out)
        except (ValueError, OSError) as exc:
            self.state.setText(f"Расчёт не запущен: {exc}")
            return None
        self.record = None
        loads = inputs.get("q_bar_levels") or inputs.get("q_levels")
        self.progress.setRange(0, len(loads))
        self.progress.setValue(0)
        self.requested = len(loads)
        self.done_levels = 0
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
        answer = QMessageBox.question(self, "Остановить расчёт", f"Остановить расчёт {self.model}? Результаты этого запуска не сохраняются.",
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if answer == QMessageBox.StandardButton.Yes:
            self.cancel()

    def cancel(self):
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
        kind = e.get("event")
        if kind == "level_start":
            self.log.appendPlainText(f"Уровень {e['level']} ({e.get('role', 'requested')}): q̄ = {e['q_bar']:.6g}")
        elif kind == "outer":
            w = "—" if e.get("w_bar_centre") is None else f"{e['w_bar_centre']:.8g}"
            parts = [f"Уровень {e['level']}: шаг n = {e['n']}", f"δₙ = {e['delta']:.3e}" if e.get("delta") is not None else "δₙ = —",
                     f"w_c/t = {w}"]
            for key, name in (("rho_X", "ρ_X"), ("rho_Y", "ρ_Y"), ("Pi_h", "Π_h"), ("e_max_over_e_s", "e_max/e_s")):
                if e.get(key) is not None:
                    parts.append(f"{name} = {e[key]:.3e}")
            self.state.setText(", ".join(parts))
        elif kind == "subdivide":
            self.log.appendPlainText(f"  попытка q = {e['q']!r} Па отклонена ({e['status']}); шаг делится: q = {e['new_q']!r} Па")
        elif kind == "level_end":
            if e.get("accepted"):
                self.done_levels += 1
            self.progress.setValue(min(self.done_levels, self.requested))
            self.log.appendPlainText(f"  → {e['status']}" + ("" if e.get("accepted") else " (уровень не принят)"))

    def _finished(self, record):
        self.timer.stop()
        self.job = None
        self.record = record
        self.run_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        state = record["state"]
        doc, text = None, ""
        if state == vj.SAVED:
            try:
                doc = vpk.load(record["folder"]).doc
            except vpk.PackageError as exc:
                text = f"Пакет результатов не прочитан (код {record['exit_code']}): {exc}. Папка: {record['folder']}"
        if doc is not None:
            self.last_folder = Path(record["folder"])
            self.analysis_button.setEnabled(True)
            text = (f"Расчёт завершён: {doc['status']}; принято уровней {doc['levels_accepted']} (запрошено {doc['levels_requested']}; "
                    f"код {record['exit_code']}). {doc['application_status']}. Пакет: {self.last_folder}")
            if doc.get("reason"):
                text += f". {doc['reason']}"
            if vpk.user_supplied(doc):
                text += f". {vpk.policy_note(doc)}"
            if record.get("stop_requested"):
                text += ". «Стоп» нажат после завершения расчёта: пакет сохранён"
        elif state == vj.CANCELLED:
            text = "Расчёт остановлен пользователем; результаты не сохранены."
        elif state == vj.REFUSED:
            text = f"Расчёт не выполнен (код {record['exit_code']}): {record['stderr'].strip()}"
        elif state != vj.SAVED:
            text = f"Процесс расчёта завершился без пакета (код {record['exit_code']}): {record['stderr'][-600:]}"
        self.state.setText(text)
        self.log.appendPlainText(text)

    def choose_saved(self):
        folder = QFileDialog.getExistingDirectory(self, f"Папка сохранённого расчёта {self.model}")
        if folder:
            self.packageReady.emit(folder)

    def closeEvent(self, event):
        if self.job is not None:
            self.cancel()
        super().closeEvent(event)
