"""«Сравнение приближений VIM-N»: the comparison of approximations with different N (GUI-VIM-N16-COMPARISON-01).

Every value is read from the runs of the comparison (``model.approximations.approximation_data``); nothing is computed,
scaled or substituted here:

- VIM-N is the approximation with N separated terms (D-003); each point of a VIM-N curve is the centre deflection of the
  run with THAT N at that q, only if the run ended as requested with a result field and the centre is a grid node; any
  other run stays in the table with its reason (no point is manufactured);
- «Прогиб — N»: the centre deflection of every VIM-N at the chosen q, with the references at that q;
- references: Navier (SSSS), D2 (CCCC) and, when chosen, the full discrete SSSS solution of Pi_h (``kkvim_ssss_fd_worker``,
  named «МКР SSSS (Π_h)», never «D2») were COMPUTED for these inputs in separate processes (a two-dimensional FD result
  reused within the comparison names the run it was computed in); stored benchmark data (FEM Morley, published, stored D2 or Navier of
  ``benchmarks_v1.json``) appear only for exactly matching inputs and are labelled as stored, never as executed;
- the live FEM (Morley, ``kkvim_fem_worker``), when chosen, was COMPUTED for these inputs on its own mesh after the KK-VIM
  runs (one process per load); «Эталоны и время» lists every reference with its state and the timers with their boundaries;
- visibility of every VIM-N and reference is a display choice only; «Открыть расчёт» opens the ordinary analysis window of
  the selected run (fields, cycles, report).
No agreement threshold exists: differences are signed, and a larger N is not claimed to be more accurate.
"""

import csv
import io
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QMainWindow, QMessageBox,
                               QPushButton, QTabWidget, QVBoxLayout, QWidget)

from kkvim_gui.analysis.plot_tools import (FIGURE_MIN_HEIGHT, ChartInfo, ChartTools, Curve, default_style, outcome_identity,
                                           outcome_meta, relabel_legend)
from kkvim_gui.analysis.results import Figure, RowsModel, labelled, padded, page, scrolled, table_view, toolbar
from kkvim_gui.backend import d2_job, export, fem_job
from kkvim_gui.model import approximations as ap
from kkvim_gui.widgets.common import FigureLanguageSwitch, Note, fit_to_screen, label
from kkvim_gui.widgets.header import AppHeader, app_icon

TITLE = "КК-ВИМ — сравнение приближений VIM-N"
MM, KPA = 1e3, 1e-3
COLOURS = {1: "accent", 2: "status.success", 3: "status.error", 4: "status.warning", 5: "text.secondary", 6: "text.primary"}
SYMBOLS = {1: "o", 2: "s", 3: "d", 4: "t", 5: "+", 6: "x"}
RESEARCH_MARK = "VIM-N ≥ 2 / CCCC: RESEARCH_ONLY / PROVISIONAL / NOT_QUALIFIED"
HEADERS = ("Расчёт №", "VIM-N", "q, kPa", "Решатель (решения)", "Запрошено полушагов", "Выполнено s", "k", "Статус решателя",
           "Роль поля", "На кривой", "Сетка", "Время, с", "w в центре, mm", "Навье (рассчитан), mm", "Δ к Навье, %",
           "D2 (рассчитан), mm", "Δ к D2, %", "МКЭ (рассчитан), mm", "Δ к МКЭ, %", "Сохранённые данные, mm", "Δ к сохранённым, %", "Причина / примечание")


REF_HEADERS = ("q, kPa", "Эталон", "Происхождение", "Состояние", "w в центре, mm", "β = w_c D/(q a⁴)", "Сетка",
               "Невязка (отн.)", "Время решения, с", "Полное время процесса, с", "Примечание")
TIMING_HEADERS = ("Расчёт", "q, kPa", "Таймер", "Время, с", "Граница таймера")


def headers_of(data):
    """HEADERS with the name of the comparison's two-dimensional FD (D2 for CCCC, МКР SSSS (Π_h) for SSSS)."""
    name = data.fd_name
    return tuple(h.replace("D2", name) if h in ("D2 (рассчитан), mm", "Δ к D2, %") else h for h in HEADERS)


def _pct(a, b):
    return None if a is None or b is None else (a - b) / b * 100.0


def _mm(v):
    return None if v is None else v * MM


class _View:
    """The comparison as the 'outcome' of its graphs (marks and identity of the chart tools)."""

    def __init__(self, data):
        self.is_error = self.is_demo = self.diagnostic_only = False
        self.mark = None
        self.solver = "КК-ВИМ, сравнение приближений VIM-N"
        self.origin = "kkvim"
        self.status = data.status
        self.field_role = "research"
        self.s = None
        self.request = SimpleNamespace(supports=data.supports, N=data.approximations, n_x=data.grid[0], n_y=data.grid[1],
                                       q=data.loads[0] if data.loads else None, t=data.plate["t"])


class ApproxChart(Figure):
    def __init__(self, session, view, figure_id, title, axes, columns, axis_units, marks, parent=None):
        super().__init__(session, view, "field.w.title", parent=parent)
        self._title_fn, self._axes_fn, self.columns, self.axis_units, self._marks = title, axes, columns, axis_units, marks
        self.items, self.specs = {}, []
        self.plot.addLegend(offset=(10, 10))
        self.setMinimumHeight(FIGURE_MIN_HEIGHT)
        self.figure_id = figure_id
        self.tools = None
        self.retranslate()

    def texts(self, lang):
        return (self._title_fn(lang), *self._axes_fn(lang))

    def retranslate(self, *_):
        super().retranslate()
        if getattr(self, "_title_fn", None) is None:
            return
        lang = self.session.figure_language
        title, xl, yl = self.texts(lang)
        self.title.setText(title)
        self.plot.setLabel("bottom", xl)
        self.plot.setLabel("left", yl)
        self.mark.setText(" · ".join(self._marks(lang)))
        self.mark.setVisible(bool(self._marks(lang)))
        self.relabel()

    def relabel(self):
        """The legend on the screen: the short legend of every curve in the figure language (GUI-D03)."""
        lang = self.session.figure_language
        relabel_legend(self.plot, {self.items[key]: legend(lang) for key, _, legend, *_ in getattr(self, "specs", ())})

    def add_curve(self, key, name, legend, xy, rows, colour, symbol="o", dash="solid", index=0, width=2):
        t = self.session.tokens
        style = Qt.PenStyle.DashLine if dash == "dash" else Qt.PenStyle.SolidLine
        pen = None if dash == "none" else pg.mkPen(t.get(colour, colour), width=width, style=style)
        item = self.plot.plot(pen=pen, symbol=symbol, symbolSize=8, symbolBrush=t.get(colour, colour), name=name)
        self.items[key] = item
        self.specs.append((key, name, legend, xy, rows, default_style(index, dash, symbol)))
        self.relabel()
        return item

    def redraw(self):
        for key, _, _, xy, _, _ in self.specs:
            x, y = xy()
            self.items[key].setData(np.asarray(x, dtype=float), np.asarray(y, dtype=float), connect="finite")

    def set_visible(self, key, on):
        if key in self.items:
            self.items[key].setVisible(on)

    def curves(self):
        return [Curve(key, self.items[key], name, legend, rows, style) for key, name, legend, xy, rows, style in self.specs
                if self.items[key].isVisible()]

    def attach(self):
        self.redraw()
        info = ChartInfo(self.figure_id, self.texts, lambda: self.axis_units, self.columns, self._marks, False,
                         outcome_identity(self.outcome), outcome_meta(self.outcome))
        self.tools = ChartTools(self.session, self, self.plot, self.title, info, self.curves)
        return self.tools


class ApproximationWindow(QMainWindow):
    """The comparison window; ``runRequested(run_id)`` asks the application for the analysis window of one run."""

    settingsRequested = Signal()
    helpRequested = Signal()
    runRequested = Signal(int)
    femRequested = Signal(object)  # an answered live FEM record to open in its own window

    def __init__(self, session, data, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowIcon(app_icon())
        self.session, self.data = session, data
        self.setWindowTitle(f"{TITLE} — сравнение № {data.series_id}")
        self.view = _View(data)
        self.shown = {ap.curve_key(n): True for n in data.approximations}
        self.shown.update(navier=True, d2=True, fem=True, stored=True)
        central = QWidget()
        central.setObjectName("Page")
        lay = QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        research = any(p.research for p in data.points)
        self.header = AppHeader(session, TITLE, show_badge=research)  # real runs, never TEST DATA
        if research:
            self.header.set_badge(RESEARCH_MARK, "RESEARCH", "Исследовательские приближения: " + RESEARCH_MARK)
        self.header.set_project(f"сравнение {data.series_id} · {data.started}")
        self.header.settingsClicked.connect(self.settingsRequested)
        self.header.helpClicked.connect(self.helpRequested)
        lay.addWidget(self.header)
        lay.addWidget(Note(ap.OWNER_NOTE + ". " + ("Исследовательские приближения: " + RESEARCH_MARK + ". " if research else "")
                           + "Разности знаковые; порога согласия нет; большее N не объявляется более точным.", "info"))
        self.report_button = QPushButton("Отчёт PDF…")
        self.report_button.clicked.connect(self.choose_report_folder)
        self.csv_button = QPushButton("Таблица CSV…")
        self.csv_button.clicked.connect(self.choose_csv)
        identity = (f"{data.supports}, a = {data.plate['a']!r} m, b = {data.plate['b']!r} m, h = {data.plate['t']!r} m, "
                    f"E = {data.plate['E']!r} Pa, ν = {data.plate['nu']!r}; сетка {data.grid[0]} × {data.grid[1]}; "
                    f"q = {'; '.join(f'{q!r}' for q in data.loads)} Pa; статус: {data.status}")
        lay.addWidget(toolbar(label(identity, "secondary"), trailing=(FigureLanguageSwitch(session), self.csv_button, self.report_button)))
        self.boxes = {}
        row = QHBoxLayout()
        row.setContentsMargins(16, 6, 16, 6)
        row.addWidget(label("Показать:", "fieldLabel"))
        for n in data.approximations:
            self._add_box(row, ap.curve_key(n), ap.label(n))
        if data.supports == "SSSS":
            self._add_box(row, "navier", "Навье (рассчитан)")
        if data.d2:
            self._add_box(row, "d2", f"{data.fd_name} (рассчитан)")
        if data.fem_mesh:
            self._add_box(row, "fem", f"МКЭ Морли (рассчитан, {data.fem_mesh[0]}×{data.fem_mesh[1]})")
        if data.stored_kinds:
            self._add_box(row, "stored", "Сохранённые данные (" + ", ".join(data.stored_kinds) + ")")
        row.addStretch(1)
        bar = QWidget()
        bar.setLayout(row)
        lay.addWidget(bar)
        self.tabs = QTabWidget()
        lay.addWidget(self.tabs, 1)
        self.setCentralWidget(central)
        self._build_graphs()
        self._build_table()
        self._build_references()
        fit_to_screen(self, design=(1360, 900))

    def help_context(self):
        return "results.series"

    def _add_box(self, row, key, text):
        box = QCheckBox(text)
        box.setChecked(True)
        box.toggled.connect(lambda on, k=key: self.set_shown(k, on))
        self.boxes[key] = box
        row.addWidget(box)

    def marks(self, lang):
        return (RESEARCH_MARK,) if any(p.research for p in self.data.points) else ()

    # ------------------------------------------------------------------------------------------------ graphs
    def _build_graphs(self):
        d = self.data

        def t_ld(lang):
            return "Нагрузка — прогиб: приближения VIM-N" if lang == "ru" else "Load–deflection: approximations VIM-N"

        def a_ld(lang):
            return ("q, кПа", "w в центре, мм") if lang == "ru" else ("q, kPa", "w at the centre, mm")

        ld = ApproxChart(self.session, self.view, "vim_n_load_deflection", t_ld, a_ld, (("curve", ""), ("q", "Pa"), ("w", "m")),
                         (("q", "kPa"), ("w", "mm")), self.marks)
        for i, n in enumerate(d.approximations):
            ld.add_curve(ap.curve_key(n), ap.label(n), lambda lang, n=n: f"{'КК-ВИМ' if lang == 'ru' else 'KK-VIM'} {ap.label(n)}",
                         lambda n=n: ([q * KPA for q, _ in d.curve(n)], [w * MM for _, w in d.curve(n)]),
                         lambda n=n: [(ap.label(n), q, w) for q, w in d.curve(n)], COLOURS[n], SYMBOLS[n], index=i)
        self._add_references(ld, x_of=lambda q: q * KPA, by_q=True)
        ld.attach()
        self.ld_figure = ld
        self.q_choice = QComboBox()
        for q in d.loads:
            self.q_choice.addItem(f"q = {q * KPA:.6g} кПа", q)

        def t_n(lang):
            q = self.q_choice.currentData()
            return (f"Прогиб в центре — N (q = {q * KPA:.6g} кПа)" if lang == "ru" else f"Centre deflection vs N (q = {q * KPA:.6g} kPa)")

        def a_n(lang):
            return ("N — число членов (VIM-N)", "w в центре, мм") if lang == "ru" else ("N — number of terms (VIM-N)", "w at the centre, mm")

        nf = ApproxChart(self.session, self.view, "vim_n_deflection_vs_n", t_n, a_n, (("N", ""), ("w", "m")), (("N", ""), ("w", "mm")),
                         self.marks)

        def by_n():
            q = self.q_choice.currentData()
            pts = [(p.N, p.w_m) for p in d.points if p.q == q and p.on_curve and self.shown.get(ap.curve_key(p.N), True)]
            return pts

        nf.add_curve("kkvim_n", "КК-ВИМ VIM-N", lambda lang: "KK-VIM VIM-N" if lang == "en" else "КК-ВИМ VIM-N",
                     lambda: ([n for n, _ in by_n()], [w * MM for _, w in by_n()]), lambda: [(n, w) for n, w in by_n()], "accent", "o",
                     "dash", index=0)
        self._add_references(nf, x_of=None, by_q=False)
        nf.attach()
        self.n_figure = nf
        self.q_choice.currentIndexChanged.connect(lambda _: (nf.redraw(), nf.retranslate(), nf.tools.rehome()))
        col = QVBoxLayout()
        col.addWidget(ld)
        col.addWidget(nf)
        self.tabs.addTab(page(toolbar(labelled("Нагрузка для графика «Прогиб — N»", self.q_choice)), scrolled(padded(col))), "Графики")

    def _add_references(self, fig, x_of, by_q):
        d = self.data
        refs = []
        if d.supports == "SSSS":
            refs.append(("navier", "Навье", "Navier", d.navier_at, "status.warning", "t"))
        if d.d2:
            refs.append(("d2", "МКР", "FDM", d.d2_at,
                         "text.secondary", "s"))
        if d.fem_mesh:
            m = f"{d.fem_mesh[0]}×{d.fem_mesh[1]}"
            refs.append(("fem", f"МКЭ {m}", f"FEM {m}", d.fem_at,
                         "status.success", "o"))
        for kind in d.stored_kinds:
            refs.append((f"stored_{kind}", f"{kind} (архив)", f"{kind} (archive)",
                         lambda q, kind=kind: d.stored_at(q, kind), "status.error", "d"))
        for idx, (key, ru, en, fn, colour, sym) in enumerate(refs, start=6):
            if by_q:
                def xy(fn=fn):
                    pts = [(q, fn(q)) for q in d.loads if fn(q) is not None]
                    return [x_of(q) for q, _ in pts], [w * MM for _, w in pts]

                def rows(fn=fn):
                    return [(key, q, fn(q)) for q in d.loads if fn(q) is not None]
            else:
                def xy(fn=fn):
                    w = fn(self.q_choice.currentData())
                    ns = d.approximations
                    return ([min(ns), max(ns)], [w * MM, w * MM]) if w is not None and ns else ([], [])

                def rows(fn=fn):
                    w = fn(self.q_choice.currentData())
                    return [] if w is None else [(n, w) for n in d.approximations]
            fig.add_curve(key, ru, lambda lang, ru=ru, en=en: en if lang == "en" else ru, xy, rows, colour, sym, "dash", index=idx % 8, width=1)

    def set_shown(self, key, on):
        self.shown[key] = on
        for fig in (self.ld_figure, self.n_figure):
            if key == "stored":
                for k in list(fig.items):
                    if k.startswith("stored_"):
                        fig.set_visible(k, on)
            else:
                fig.set_visible(key, on)
        self.n_figure.redraw()
        for fig in (self.ld_figure, self.n_figure):
            fig.tools.rehome()

    # ------------------------------------------------------------------------------------------------ table
    def rows(self):
        d = self.data
        out = []
        for p in d.points:
            sp = p.point
            w = p.w_m
            nav, d2w, femw = d.navier_at(p.q), d.d2_at(p.q), d.fem_at(p.q)
            stored = [(k, sw) for k, _, sw in p.stored]
            stored_text = "; ".join(f"{k} {sw * MM:.9g}" for k, sw in stored) if stored else None
            stored_pct = "; ".join(f"{k} {_pct(w, sw):+.4g}" for k, sw in stored) if stored and w is not None else None
            note = sp.reason if sp is not None and sp.reason else ""
            if p.d2_reused_from is not None:
                note = (note + "; " if note else "") + f"{d.fd_name} — результат расчёта № {p.d2_reused_from} (те же входные данные)"
            out.append((p.run_id, ap.label(p.N), p.q * KPA, f"{p.solver} ({', '.join(p.decisions)})", p.budget, p.s, p.k,
                        None if sp is None else (sp.solver_status or sp.run_status), None if sp is None else sp.field_role,
                        "да" if p.on_curve else "нет", f"{p.grid[0]}×{p.grid[1]}", None if p.runtime_s is None else round(p.runtime_s, 2),
                        _mm(w), _mm(nav), _pct(w, nav), _mm(d2w), _pct(w, d2w), _mm(femw), _pct(w, femw), stored_text, stored_pct,
                        note))
        return out

    def _build_table(self):
        self.table_rows = self.rows()
        self.headers = headers_of(self.data)
        self.model = RowsModel(self.headers, len(self.table_rows), lambda r: self.table_rows[r], digits=10)
        self.table = table_view(self.model)
        self.open_button = QPushButton("Открыть расчёт (поле, циклы, отчёт)")
        self.open_button.setToolTip("Обычное окно анализа выбранного расчёта: поле, сечения, «Циклы 1–3», сравнение, отчёт")
        self.open_button.clicked.connect(self.open_selected)
        col = QVBoxLayout()
        col.addWidget(label("Каждая строка — отдельный расчёт со своим N (VIM-N) и своим маршрутом. «Запрошено» — предел или точное "
                            "число полушагов маршрута; s — выполненные полушаги, k = ⌊s/2⌋ — завершённые циклы (D-030).",
                            "secondary", wrap=True))
        col.addWidget(self.table, 1)
        self.tabs.addTab(page(toolbar(self.open_button), padded(col)), "Таблица")

    # ------------------------------------------------------------------------------------------------ references and timers
    def reference_rows(self):
        """Every reference per load: executed (Navier, D2, live FEM) and stored data, with state, grid/mesh and timers.
        The last item of a row is the q of an answered live FEM row (to open it), else None."""
        d = self.data
        out = []
        for q in d.loads:
            first = next((p for p in d.points if p.q == q), None)
            if d.supports == "SSSS":
                nav = d.navier_at(q)
                out.append((q * KPA, "Навье", "рассчитан (отдельный процесс)", "ok" if nav is not None else "нет значения", _mm(nav),
                            None, "ряд, M = 2559", None, None, None, "", None))
            if d.d2:
                d2w = d.d2_at(q)
                run = None if first is None else first.run_id
                role = ("точное решение той же дискретной задачи Π_h SSSS, что решает КК-ВИМ (R4_NUMERICAL_SPEC 2.1); "
                        "МКР SSSS − Навье — сеточная погрешность" if d.supports == "SSSS" else
                        "тот же дискретный оператор, что КК-ВИМ CCCC (D-049.1)")
                out.append((q * KPA, "МКР SSSS (Π_h)" if d.supports == "SSSS" else "МКР D2", "рассчитан (отдельный процесс)",
                            "ok" if d2w is not None else "нет значения", _mm(d2w), None, f"{d.grid[0]}×{d.grid[1]}", None, None, None,
                            f"{role}; расчёт № {run}", None))
            if d.fem_mesh:
                r = d.fem_record(q) or {}
                ok = r.get("state") == fem_job.OK
                tm = r.get("timing") or {}
                out.append((q * KPA, "МКЭ Морли", "рассчитан (kkvim_fem_worker)", fem_job.STATE_TEXT.get(r.get("state"), r.get("state")),
                            _mm(r.get("w_centre_m")) if ok else None, r.get("beta_a") if ok else None,
                            f"{d.fem_mesh[0]}×{d.fem_mesh[1]} ячеек × 2", (r.get("checks") or {}).get("rel_residual_condensed"),
                            tm.get("solve_s"), tm.get("wall_s"), r.get("reason") or r.get("centre_reason", ""), q if ok else None))
            for kind in d.stored_kinds:
                w = d.stored_at(q, kind)
                if w is not None:
                    out.append((q * KPA, kind, "сохранённые данные (не рассчитывались)", "данные", _mm(w), None,
                                f"{d.grid[0]}×{d.grid[1]}" if kind in ("FEM", "D2") else "—", None, None, None,
                                "benchmarks_v1.json, точное совпадение входных данных", None))
        return out

    def timing_rows(self):
        d = self.data
        out = []
        for p in d.points:
            if p.run_id is not None:
                out.append((f"№ {p.run_id} · {ap.label(p.N)}", p.q * KPA, "kkvim_wall_s", p.kkvim_wall_s, d2_job.TIMER_TEXT["kkvim_wall_s"]))
        for q in d.loads:
            r = d.fem_record(q) or {}
            if r.get("state") == fem_job.OK:
                for key, value in fem_job.timers(r).items():
                    out.append(("МКЭ", q * KPA, key, value, fem_job.TIMER_TEXT.get(key, "")))
        return out

    def _build_references(self):
        rows = self.reference_rows()
        self.ref_rows = [r[:11] for r in rows]
        self._ref_q = [r[11] for r in rows]
        self.ref_model = RowsModel(REF_HEADERS, len(self.ref_rows), lambda r: self.ref_rows[r], digits=10)
        self.ref_table = table_view(self.ref_model)
        self.time_rows = self.timing_rows()
        self.time_model = RowsModel(TIMING_HEADERS, len(self.time_rows), lambda r: self.time_rows[r], digits=6)
        self.time_table = table_view(self.time_model)
        self.fem_button = QPushButton("Открыть результат МКЭ (сетка, поля, моменты, напряжения)")
        self.fem_button.setEnabled(bool(self.data.fem_mesh))
        self.fem_button.clicked.connect(lambda: self.open_fem())
        col = QVBoxLayout()
        col.addWidget(label("«Рассчитан» — вычислен для этих входных данных в отдельном процессе; «сохранённые данные» — значения "
                            "benchmarks_v1.json при точном совпадении входных данных, не вычислялись. МКЭ — другая дискретизация "
                            "той же модели на своей сетке; D2 — тот же дискретный оператор, что КК-ВИМ CCCC; МКР SSSS (Π_h) — "
                            "точное решение той же дискретной задачи SSSS. Порога согласия нет.",
                            "secondary", wrap=True))
        col.addWidget(self.ref_table, 2)
        col.addWidget(label("Время: одно исполнение каждого метода — наблюдение, не сравнение быстродействия. Границы таймеров "
                            "разные (столбец «Граница таймера»); МКЭ запускается после окончания всех расчётов КК-ВИМ.",
                            "secondary", wrap=True))
        col.addWidget(self.time_table, 1)
        self.tabs.addTab(page(toolbar(self.fem_button), padded(col)), "Эталоны и время")

    def open_fem(self, q=None):
        """The live FEM record of the selected reference row (or of ``q``) to its own window."""
        if q is None:
            idx = self.ref_table.currentIndex()
            q = self._ref_q[idx.row()] if idx.isValid() else None
            if q is None:
                q = next((x for x in self._ref_q if x is not None), None)
        record = self.data.fem_record(q) if q is not None else None
        if record is None or record.get("state") != fem_job.OK:
            return None
        self.femRequested.emit(record)
        return record

    def selected_run_id(self):
        idx = self.table.currentIndex()
        if not idx.isValid():
            return None
        return self.table_rows[idx.row()][0]

    def open_selected(self):
        run_id = self.selected_run_id()
        if run_id is None:
            return None
        self.runRequested.emit(run_id)  # the application opens the ordinary analysis window of that run
        return run_id

    # ------------------------------------------------------------------------------------------------ export
    def csv_text(self):
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        buf.write(f"# {ap.OWNER_NOTE}\n# references: 'рассчитан' = computed for these inputs in a separate process; 'сохранённые' = "
                  "stored data of benchmarks_v1.json, exact inputs only\n")
        w.writerow(headers_of(self.data))
        for r in self.table_rows:
            w.writerow(["" if v is None else repr(v) if isinstance(v, float) else v for v in r])
        buf.write("# references per load (executed and stored)\n")
        w.writerow(REF_HEADERS)
        for r in self.ref_rows:
            w.writerow(["" if v is None else repr(v) if isinstance(v, float) else v for v in r])
        buf.write("# timers (one execution each; boundaries in the last column)\n")
        w.writerow(TIMING_HEADERS)
        for r in self.time_rows:
            w.writerow(["" if v is None else repr(v) if isinstance(v, float) else v for v in r])
        return buf.getvalue()

    def save_csv(self, path):
        Path(path).write_text(self.csv_text(), encoding="utf-8")
        return Path(path)

    def choose_csv(self):
        path, _ = QFileDialog.getSaveFileName(self, "Таблица сравнения", f"vim_n_comparison_{self.data.series_id}.csv", "CSV (*.csv)")
        if path:
            self.save_csv(path)

    def choose_report_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Папка для отчёта")
        if folder:
            self.build_report(Path(folder))

    def build_report(self, parent, lang=None):
        import hashlib

        from kkvim_gui.figures import publication as pub
        from kkvim_gui.figures.report_pdf import PdfReport

        lang = lang or self.session.figure_language
        try:
            folder = export.allocate_folder(Path(parent), f"vim_n_comparison_{self.data.series_id}_{time.strftime('%Y%m%d_%H%M%S')}")
            (folder / "figures").mkdir()
            d = self.data
            report = PdfReport(folder / "report.pdf", "Сравнение приближений VIM-N", f"сравнение № {d.series_id}",
                               list(self.marks(lang)), meta={"kind": "kkvim-vim-n-comparison", "series": d.series_id})
            report.heading("1. Обозначения и статус")
            report.paragraph(ap.OWNER_NOTE + ".")
            executed = (["Навье"] if d.supports == "SSSS" else []) + ([d.fd_name] if d.d2 else []) + (["МКЭ Морли"] if d.fem_mesh else [])
            computed = (", ".join(executed) + (" рассчитан" if len(executed) == 1 else " рассчитаны")
                        + " для этих входных данных в отдельных процессах; " if executed else "")
            report.paragraph("Каждое VIM-N — отдельный расчёт со своим N; точки кривых — только расчёты, завершённые как запрошено, с "
                             f"узлом в центре. {computed + 'сохранённые' if computed else 'Сохранённые'} данные "
                             "(benchmarks_v1.json) показаны только при точном совпадении входных данных и не рассчитывались. Разности "
                             "знаковые, порога согласия нет.")
            report.heading("2. Графики")
            for fig, name, cap in ((self.ld_figure, "load_deflection", "Нагрузка — прогиб, VIM-N и эталоны."),
                                   (self.n_figure, "deflection_vs_N", "Прогиб в центре — N при выбранной нагрузке.")):
                spec = fig.tools.spec(lang)
                pub.save(spec, folder / "figures" / f"{name}.png")
                report.figure(spec, cap)
            report.heading("3. Таблица")
            report.table(HEADERS[:13], [tuple("—" if v is None else (f"{v:.9g}" if isinstance(v, float) else str(v)) for v in r[:13])
                                        for r in self.table_rows], size=5.5)
            report.heading("4. Эталоны (рассчитанные и сохранённые) и время")
            report.table(REF_HEADERS[:10], [tuple("—" if v is None else (f"{v:.9g}" if isinstance(v, float) else str(v)) for v in r[:10])
                                            for r in self.ref_rows], size=5.5)
            report.table(TIMING_HEADERS[:4], [tuple("—" if v is None else (f"{v:.6g}" if isinstance(v, float) else str(v)) for v in r[:4])
                                              for r in self.time_rows], size=6.0)
            bounds = {"kkvim_wall_s": d2_job.TIMER_TEXT["kkvim_wall_s"], **fem_job.TIMER_TEXT}
            report.paragraph("Границы таймеров: " + "; ".join(f"{k} — {v}" for k, v in bounds.items()), 6.5)
            (folder / "comparison.csv").write_text(self.csv_text(), encoding="utf-8")
            for k, q in enumerate(d.loads, start=1):
                r = d.fem_record(q)
                if r is not None and r.get("state") == fem_job.OK:
                    fem_job.save_package(r, folder / f"fem_q{k}_package")
            report.close()
            files = sorted(p for p in folder.rglob("*") if p.is_file())
            manifest = {"kind": "kkvim-vim-n-comparison-report/1", "series_id": d.series_id, "status": d.status, "language": lang,
                        "runs": [{"run_id": p.run_id, "N": p.N, "q": p.q, "on_curve": p.on_curve} for p in d.points],
                        "fem": {repr(q): fem_job.plain(r) for q, r in (d.fem or {}).items()},
                        "files": {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
            (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        except OSError as exc:
            QMessageBox.warning(self, "Отчёт не создан", str(exc))
            return None
        return {"folder": folder, "pdf": folder / "report.pdf", "manifest": folder / "manifest.json"}
