"""«Независимый МКЭ (Морли)»: the input-and-run window of FEM-only calculations (GUI-VIM-N16-COMPARISON-01, FEM extension).

Linear Kirchhoff-Love plates only (SSSS, CCCC). Every (load q, mesh m) is one FEM job in its own process
(``backend.fem_job.FEMJob`` → ``python -I -m kkvim_fem_worker``), run one after another; «Стоп» terminates the running job and
does not start the rest (their rows say «не выполнялся»). Failures are rows with their reason, never values.

The table lists every job; «Нагрузка — прогиб» draws w_c(q) for each mesh, «Сходимость по сетке» β(m) for each load, with
stored benchmark values (exact inputs only, labelled stored) as horizontal lines. Nothing is extrapolated or fitted: the
mesh-refinement differences β(m) − β(2m) are listed as observations.
FSDT, TSDT and nonlinear FEM are not available (no matching formulation is established or authorized).
"""

import csv
import io
import time
from pathlib import Path

import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFormLayout, QHBoxLayout, QLineEdit, QMainWindow, QMessageBox,
                               QPushButton, QTabWidget, QVBoxLayout, QWidget)

from kkvim_gui.analysis.results import RowsModel, padded, page, table_view, toolbar
from kkvim_gui.backend import fem_job
from kkvim_gui.widgets.common import Card, Note, fit_to_screen, label
from kkvim_gui.widgets.header import AppHeader, app_icon

TITLE = "Независимый МКЭ — элемент Морли (линейная пластина Кирхгофа — Лява)"
BANNER = ("Независимый эталон МКЭ (D-015): scikit-fem 12.0.2, несогласованный треугольник Морли, своя сетка m_x × m_y ячеек по "
          "два треугольника, отдельный процесс без доступа к КК-ВИМ и D2. Только линейная пластина Кирхгофа — Лява, SSSS и CCCC; "
          "МКЭ для FSDT, TSDT и нелинейных моделей недоступен. Результат — наблюдение, не научная квалификация.")
DEFAULTS = {"a": "1", "b": "1", "t": "0.01", "E": "2.1e11", "nu": "0.3", "loads": "1000", "meshes": "16; 32; 64"}
HEADERS = ("№", "q, Pa", "Сетка", "Состояние", "w в центре, m", "β = w_c D/(q a⁴)", "Невязка (отн.)", "Степени свободы",
           "Закреплено w / dw/dn", "Время решения, с", "Полное время, с", "Причина / примечание")
MM, KPA = 1e3, 1e-3


def parse_list(text, kind=float):
    values = []
    for part in text.replace(",", ";").split(";"):
        part = part.strip()
        if part:
            values.append(kind(part))
    return values


class FemRunWindow(QMainWindow):
    settingsRequested = Signal()
    helpRequested = Signal()
    resultRequested = Signal(object)  # an OK FEM record to open in FemResultWindow

    def __init__(self, session, workspace=None, parent=None, factory=fem_job.FEMJob):
        super().__init__(parent)
        self.setWindowIcon(app_icon())
        self.session, self.factory = session, factory
        self.workspace = Path(workspace) if workspace else None
        self.queue, self.records, self.job, self.cancelled = [], [], None, False
        self.setWindowTitle(TITLE)
        central = QWidget()
        central.setObjectName("Page")
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        self.header = AppHeader(session, "Независимый МКЭ (Морли)", show_badge=True)
        self.header.set_badge("МКЭ: эталон D-015, наблюдение", "RESEARCH", BANNER)
        self.header.settingsClicked.connect(self.settingsRequested)
        self.header.helpClicked.connect(self.helpRequested)
        outer.addWidget(self.header)
        outer.addWidget(Note(BANNER, "info"))
        row = QHBoxLayout()
        row.setContentsMargins(16, 8, 16, 8)
        outer.addLayout(row, 1)
        card = Card("Пластина, материал, нагрузки, сетки МКЭ")
        form = QFormLayout()
        self.supports = QComboBox()
        self.supports.addItem("SSSS — шарнирное опирание (w = 0; M_n = 0 естественное)", "SSSS")
        self.supports.addItem("CCCC — защемление (w = 0, dw/dn = 0)", "CCCC")
        form.addRow("Опирание", self.supports)
        self.fields = {}
        for key, text in (("a", "a — сторона вдоль x, м"), ("b", "b — сторона вдоль y, м"), ("t", "t — толщина, м"),
                          ("E", "E — модуль упругости, Па"), ("nu", "ν — коэффициент Пуассона"),
                          ("loads", "q — нагрузки, Па (через «;»)"), ("meshes", "Сетки МКЭ m (m × m ячеек, через «;»)")):
            edit = QLineEdit(DEFAULTS[key])
            self.fields[key] = edit
            form.addRow(text, edit)
        card.body.addLayout(form)
        self.error = label("", "error", wrap=True)
        card.body.addWidget(self.error)
        self.run_button = QPushButton("▶  Рассчитать МКЭ")
        self.run_button.setProperty("variant", "primary")
        self.run_button.clicked.connect(self.start)
        self.stop_button = QPushButton("■  Стоп")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop)
        buttons = QHBoxLayout()
        buttons.addWidget(self.run_button)
        buttons.addWidget(self.stop_button)
        card.body.addLayout(buttons)
        self.state = label("Готово к расчёту", "secondary", wrap=True)
        card.body.addWidget(self.state)
        card.body.addStretch(1)
        row.addWidget(card, 2)
        self.tabs = QTabWidget()
        row.addWidget(self.tabs, 5)
        self.rows = []
        self.model = RowsModel(HEADERS, 0, lambda r: self.rows[r], digits=10)
        self.table = table_view(self.model)
        self.open_button = QPushButton("Открыть результат (сетка, поля, моменты)")
        self.open_button.clicked.connect(self.open_selected)
        self.csv_button = QPushButton("Таблица CSV…")
        self.csv_button.clicked.connect(self.choose_csv)
        self.pdf_button = QPushButton("Отчёт PDF…")
        self.pdf_button.clicked.connect(self.choose_report)
        col = QVBoxLayout()
        col.addWidget(self.table, 1)
        self.tabs.addTab(page(toolbar(self.open_button, trailing=(self.csv_button, self.pdf_button)), padded(col)), "Таблица")
        self.ld_plot = self._plot("q, кПа", "w в центре, мм", "Нагрузка — прогиб (МКЭ, по сеткам)")
        self.mr_plot = self._plot("m (m × m ячеек)", "β = w_c D/(q a⁴)", "Сходимость по сетке (МКЭ) и сохранённые данные")
        self.mr_note = label("", "secondary", wrap=True)
        col = QVBoxLayout()
        col.addWidget(self.ld_plot, 1)
        col.addWidget(self.mr_plot, 1)
        col.addWidget(self.mr_note)
        self.tabs.addTab(page(toolbar(), padded(col)), "Графики")
        self.setCentralWidget(central)
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.tick)
        fit_to_screen(self, design=(1360, 860))

    def help_context(self):
        return "results.series"

    def _plot(self, xl, yl, title):
        w = pg.PlotWidget()
        w.setBackground(self.session.tokens.get("surface", "#FFFFFF"))
        w.setTitle(title)
        w.setLabel("bottom", xl)
        w.setLabel("left", yl)
        w.showGrid(x=True, y=True, alpha=0.2)
        w.addLegend()
        return w

    # ------------------------------------------------------------------------------------------------ input
    def inputs(self):
        """[(worker request)] in the order load-major, then mesh; raises ValueError with the reason."""
        try:
            plate = {k: float(self.fields[k].text().strip().replace(",", ".")) for k in ("a", "b", "t", "E", "nu")}
            loads = parse_list(self.fields["loads"].text().replace(",", "."), float)  # «;» separates, «,» is a decimal comma
            meshes = parse_list(self.fields["meshes"].text(), int)
        except ValueError as exc:
            raise ValueError(f"ввод не прочитан: {exc}") from exc
        if not loads or not meshes:
            raise ValueError("нужны хотя бы одна нагрузка и одна сетка")
        if any(not fem_job.MESH_MIN <= m <= fem_job.MESH_MAX for m in meshes):
            raise ValueError(f"сетка m: от {fem_job.MESH_MIN} до {fem_job.MESH_MAX}")
        if len(loads) * len(meshes) > 60:
            raise ValueError("не более 60 расчётов за один запуск")
        supports = self.supports.currentData()
        return [fem_job.worker_input(supports, plate, q, m, m) for q in loads for m in meshes]

    # ------------------------------------------------------------------------------------------------ run
    def start(self):
        if self.job is not None:
            return False
        try:
            requests = self.inputs()
        except ValueError as exc:
            self.error.setText(str(exc))
            return False
        self.error.setText("")
        self.queue = list(requests)
        self.records = [fem_job.not_run_record("ожидает очереди") | {"inputs": r} for r in requests]
        self.cancelled = False
        self.run_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self._next()
        self.timer.start()
        self.refresh()
        return True

    def _next(self):
        k = len(self.records) - len(self.queue)
        if not self.queue:
            self.job = None
            return
        inputs = self.queue.pop(0)
        self.records[k] = fem_job.pending_record(inputs)
        self._k = k
        try:
            self.job = self.factory(inputs)
        except OSError as exc:
            self.records[k] = {"state": fem_job.FAILED, "reason": f"процесс МКЭ не запущен: {exc}", "inputs": inputs}
            self._next()

    def tick(self):
        if self.job is None:
            self._finish()
            return
        record = self.job.poll()
        if record is None:
            self.state.setText(f"МКЭ: расчёт {self._k + 1} из {len(self.records)} — {fem_job.STATE_TEXT[fem_job.PENDING]}")
            return
        self.records[self._k] = fem_job.fem_record(record) if record.get("state") == fem_job.OK else \
            fem_job.fem_record(record) | {"inputs": record.get("inputs", self.records[self._k].get("inputs"))}
        self._next()
        self.refresh()
        if self.job is None:
            self._finish()

    def _finish(self):
        self.timer.stop()
        self.run_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        done = sum(r.get("state") == fem_job.OK for r in self.records)
        self.state.setText(("Остановлено пользователем. " if self.cancelled else "Готово. ") + f"Рассчитано {done} из {len(self.records)}.")
        self.refresh()

    def stop(self):
        """«Стоп»: the running job is terminated (no process left); the queued ones are not started."""
        if self.job is None:
            return
        self.job.terminate()
        self.records[self._k] = fem_job.cancelled_record(self.job.inputs)
        for k in range(self._k + 1, len(self.records)):
            self.records[k] = fem_job.not_run_record("расчёты остановлены пользователем") | {"inputs": self.records[k]["inputs"]}
        self.queue, self.job, self.cancelled = [], None, True
        self._finish()

    @property
    def running(self):
        return self.job is not None

    # ------------------------------------------------------------------------------------------------ results
    def table_rows(self):
        out = []
        for n, r in enumerate(self.records, start=1):
            i = r.get("inputs") or {}
            grid = f"{i.get('m_x')}×{i.get('m_y')}"
            if r.get("state") == fem_job.OK:
                b, c, tm = r["boundary"], r["checks"], r["timing"]
                out.append((n, i["q"], grid, fem_job.STATE_TEXT[fem_job.OK], r["w_centre_m"], r["beta_a"], c["rel_residual_condensed"],
                            r["mesh"]["ndofs"], f"{b['constrained_w']} / {b['constrained_w_n']}", tm.get("solve_s"), tm.get("wall_s"),
                            r["centre_reason"]))
            else:
                out.append((n, i.get("q"), grid, fem_job.STATE_TEXT.get(r.get("state"), r.get("state")), None, None, None, None, None,
                            None, None, r.get("reason", "")))
        return out

    def ok_records(self):
        return [r for r in self.records if r.get("state") == fem_job.OK]

    def refresh(self):
        self.rows = self.table_rows()
        self.model.beginResetModel()
        self.model._count = len(self.rows)
        self.model.endResetModel()
        self._draw()

    def series(self):
        """{"load_deflection": {m: [(q, w)]}, "refinement": {q: [(m, beta)]}} of the OK records with a centre value."""
        ld, mr = {}, {}
        for r in self.ok_records():
            if r["w_centre_m"] is None:
                continue
            i = r["inputs"]
            ld.setdefault(i["m_x"], []).append((i["q"], r["w_centre_m"]))
            if r["beta_a"] is not None:  # q = 0: beta is undefined (load-normalized), the point is not drawn
                mr.setdefault(i["q"], []).append((i["m_x"], r["beta_a"]))
        return {"load_deflection": {m: sorted(v) for m, v in ld.items()}, "refinement": {q: sorted(v) for q, v in mr.items()}}

    def refinement_rows(self):
        """Observed differences of successive meshes β(m) − β(m') for each load (no extrapolation)."""
        rows = []
        for q, pts in self.series()["refinement"].items():
            for (m0, b0), (m1, b1) in zip(pts, pts[1:]):
                rows.append((q, m0, m1, b0 - b1))
        return rows

    def _draw(self):
        s = self.series()
        colours = ("#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9")
        self.ld_plot.clear()
        for k, (m, pts) in enumerate(sorted(s["load_deflection"].items())):
            self.ld_plot.plot([q * KPA for q, _ in pts], [w * MM for _, w in pts], pen=pg.mkPen(colours[k % 6], width=2), symbol="o",
                              symbolBrush=colours[k % 6], name=f"МКЭ {m}×{m} (рассчитан)")
        self.mr_plot.clear()
        for k, (q, pts) in enumerate(s["refinement"].items()):
            self.mr_plot.plot([m for m, _ in pts], [b for _, b in pts], pen=pg.mkPen(colours[k % 6], width=2), symbol="s",
                              symbolBrush=colours[k % 6], name=f"МКЭ, q = {q:.6g} Па (рассчитан)")
        ok = self.ok_records()
        stored = {}
        for r in ok:
            for kind, title, w, beta in fem_job.stored_references(r["inputs"]):
                if kind != "FEM_stored":
                    stored[title] = beta
        for k, (title, beta) in enumerate(stored.items()):
            self.mr_plot.addItem(pg.InfiniteLine(pos=beta, angle=0, pen=pg.mkPen("#777777", width=1, style=Qt.PenStyle.DashLine),
                                                 label=title, labelOpts={"position": 0.2 + 0.2 * k}))
        diffs = self.refinement_rows()
        self.mr_note.setText("Разности соседних сеток β(m) − β(m′) (наблюдение, без экстраполяции): " +
                             ("; ".join(f"q = {q:.6g} Па, {m0}→{m1}: {d:+.6e}" for q, m0, m1, d in diffs) if diffs else "—"))

    def selected_record(self):
        idx = self.table.currentIndex()
        if not idx.isValid():
            return None
        r = self.records[idx.row()]
        return r if r.get("state") == fem_job.OK else None

    def open_selected(self):
        r = self.selected_record()
        if r is not None:
            self.resultRequested.emit(r)
        return r

    # ------------------------------------------------------------------------------------------------ export
    def csv_text(self):
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        buf.write(f"# {fem_job.ROLE}\n")
        w.writerow(HEADERS)
        for r in self.rows:
            w.writerow(["" if v is None else repr(v) if isinstance(v, float) else v for v in r])
        buf.write("# stored data (benchmarks_v1.json, exact inputs only; not computed)\n")
        seen = set()
        for r in self.ok_records():
            for kind, title, wv, beta in fem_job.stored_references(r["inputs"]):
                if (title, wv) not in seen:
                    seen.add((title, wv))
                    w.writerow(("stored", kind, title, repr(wv), repr(beta)))
        buf.write("# mesh refinement: beta(m) - beta(m'), observation only\n")
        for q, m0, m1, d in self.refinement_rows():
            w.writerow(("refinement", repr(q), m0, m1, repr(d)))
        return buf.getvalue()

    def save_csv(self, path):
        Path(path).write_text(self.csv_text(), encoding="utf-8")
        return Path(path)

    def choose_csv(self):
        path, _ = QFileDialog.getSaveFileName(self, "Таблица МКЭ", "fem_runs.csv", "CSV (*.csv)")
        if path:
            self.save_csv(path)

    def refinement_spec(self):
        from kkvim_gui.figures import publication as pub

        series = tuple(pub.Series(f"МКЭ, q = {q:.6g} Па", tuple(float(m) for m, _ in pts), tuple(b for _, b in pts),
                                  pub.CurveStyle(colour=pub.OKABE_ITO[k % 8], width=1.2, marker="s"))
                       for k, (q, pts) in enumerate(self.series()["refinement"].items()))
        refs = []
        for r in self.ok_records()[:1]:
            for kind, title, _, beta in fem_job.stored_references(r["inputs"]):
                if kind != "FEM_stored":
                    refs.append(pub.RefLine(beta, title))
        return pub.XYSpec(title="Сходимость МКЭ по сетке", x_label="m (m × m ячеек)", y_label="β = w_c D/(q a⁴)", series=series,
                          ref_lines=tuple(refs), lang="ru")

    def choose_report(self):
        folder = QFileDialog.getExistingDirectory(self, "Папка для отчёта")
        if folder:
            self.build_report(Path(folder))

    def build_report(self, parent):
        from kkvim_gui.analysis.fem_view import build_report

        ok = self.ok_records()
        if not ok:
            QMessageBox.information(self, "Отчёт", "Нет рассчитанных результатов МКЭ")
            return None
        rep = build_report(ok, parent, self, widgets={"window": self}, extra_xy=((self.refinement_spec(), "mesh_refinement",
                                                                                  "β по сеткам МКЭ; штриховые линии — сохранённые данные."),))
        if rep is not None:
            (rep["folder"] / "fem_runs.csv").write_text(self.csv_text(), encoding="utf-8")
        return rep

    def closeEvent(self, event):
        if self.job is not None:
            self.stop()
        super().closeEvent(event)

    def save_all(self, folder):
        """Every OK record as a package under ``folder``; returns the package folders."""
        out = []
        for n, r in enumerate(self.ok_records(), start=1):
            i = r["inputs"]
            out.append(fem_job.save_package(r, Path(folder) / f"fem_{n:02d}_{i['supports']}_q{i['q']:g}_m{i['m_x']}"))
        return out


def stamp():
    return time.strftime("%Y%m%d_%H%M%S")
