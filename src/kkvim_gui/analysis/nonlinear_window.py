"""Analysis window of a saved R11 package (physically nonlinear CCCC, N = 1; D-071). RESEARCH / NOT_QUALIFIED.

Everything is read from the package (``backend.nonlinear_package``); nothing is recomputed here. Tabs:

- «Обзор»: model, statuses, the numerical policy with the status of every number (PROPOSED / USER_SUPPLIED / NOT_SET), the levels,
  the limitations;
- «Нагрузка — прогиб»: w at the centre and max|w| over q for every computed level (a level that is not accepted is drawn apart and
  marked DIAGNOSTIC); «Полный 2D МППУ (эталон)» runs ``kkvim_reference.r11_nl_full2d`` on the saved files in its own process — the
  same discrete problem: the difference is the N = 1 method error, not the accuracy of the model; only accepted levels are compared;
- «Итерации»: lg delta_n and the contraction estimate of the outer MPPU steps; lg of the projected residual of the inner KK-VIM pairs;
- «Поля»: the colour field of w, J, J/J_0, P, curvatures, moments, e_i and the stresses (bottom z = +t/2, top z = -t/2) of the chosen
  level, with the sections along x and y through the chosen node;
- «Значения»: all stored node values of the chosen level.
Every X–Y graph has the chart tools of P5–P8 (Snap, projections, stored values, CSV, publication figure); the field has the
publication export. «Отчёт…» writes the complete report (``analysis.nonlinear_report``).
"""

import shutil
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from kkvim_gui.analysis.plot_tools import (
    FIGURE_MIN_HEIGHT,
    ChartInfo,
    ChartTools,
    Curve,
    FieldPublisher,
    default_style,
    outcome_identity,
    outcome_meta,
    relabel_legend,
)
from kkvim_gui.analysis.results import Figure, FieldFigure, NodeSelector, RowsModel, fmt, labelled, padded, page, scrolled, table_view, toolbar
from kkvim_gui.backend import nonlinear_job as nj
from kkvim_gui.backend import nonlinear_package as npk
from kkvim_gui.widgets.common import FigureLanguageSwitch, fit_to_screen, label

TITLE = "КК-ВИМ — физическая нелинейность (R11), анализ"
STATUS_BANNER = ("R11, исследовательская реализация (D-071): RESEARCH / NOT_QUALIFIED. Модель ILY-INC-EXP, МППУ → КК-МВИ N = 1. "
                 "STOP_CRITERIA_MET означает только выполнение применённых критериев — предложенных (числа 6.2, PROPOSED_6_2) или заданных "
                 "пользователем (USER_SUPPLIED); ни те, ни другие не утверждены — а не сходимость, точность или квалификацию. Уровень с другим статусом — только диагностика.")
KPA, MM = 1e-3, 1e3


def _lg(values):
    values = np.asarray(values, dtype=float)
    out = np.full(values.shape, np.nan)
    good = np.isfinite(values) & (values > 0)
    out[good] = np.log10(values[good])
    return out


class PackageView:
    """The package as an 'outcome' of the whole calculation (marks and identity of the X–Y graphs)."""

    def __init__(self, pkg):
        self.pkg = pkg
        self.is_error = False
        self.is_demo = False
        self.diagnostic_only = False
        self.mark = None  # see npk.figure_marks
        self.solver = npk.SOLVER
        self.origin = "kkvim"
        self.status = pkg.doc["status"]
        self.field_role = "research"
        self.s = sum(lv["half_steps"] for lv in pkg.levels)
        from types import SimpleNamespace

        self.request = SimpleNamespace(supports="CCCC", N=1, n_x=pkg.value("n_x"), n_y=pkg.value("n_y"),
                                       q=pkg.levels[-1]["q"] if pkg.levels else None, t=pkg.t)


def show_marks(figure, lang):
    marks = npk.figure_marks(figure.outcome, lang)
    figure.mark.setText(" · ".join(marks))
    figure.mark.setVisible(True)


def r11_tools(figure, figure_id, curves, columns, axes):
    """The chart tools of P5–P8 with the marks of R11 (``npk.figure_marks``) instead of the linear catalog marks."""
    o = figure.outcome
    info = ChartInfo(figure_id, figure.texts, axes, columns, lambda lang: npk.figure_marks(figure.outcome, lang), False,
                     outcome_identity(o), outcome_meta(o))
    figure.tools = ChartTools(figure.session, figure, figure.plot, figure.title, info, curves)
    return figure.tools


class NLChart(Figure):
    """An X–Y graph with its own texts (RU/EN) and the chart tools."""

    def __init__(self, session, view, figure_id, title, axes, columns, axis_units, parent=None):
        super().__init__(session, view, "field.w.title", parent=parent)
        self._title_fn, self._axes_fn, self.columns, self.axis_units = title, axes, columns, axis_units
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
        show_marks(self, lang)
        self.relabel()

    def relabel(self):
        """The legend on the screen: the short legend of every curve in the figure language (GUI-D03)."""
        lang = self.session.figure_language
        relabel_legend(self.plot, {self.items[key]: legend(lang) for key, _, legend, *_ in getattr(self, "specs", ())})

    def add_curve(self, key, name, legend, xy, rows, colour, symbol="o", dash="solid", index=0, width=2):
        t = self.session.tokens
        style = Qt.PenStyle.DashLine if dash == "dash" else Qt.PenStyle.SolidLine
        pen = None if dash == "none" else pg.mkPen(t.get(colour, colour), width=width, style=style)
        item = self.plot.plot(pen=pen, symbol=symbol, symbolSize=7, symbolBrush=t.get(colour, colour), name=name)
        self.items[key] = item
        self.specs.append((key, name, legend, xy, rows, default_style(index, "solid" if dash == "none" else dash, symbol)))
        self.relabel()
        return item

    def redraw(self):
        for key, _, _, xy, _, _ in self.specs:
            x, y = xy()
            self.items[key].setData(np.asarray(x, dtype=float), np.asarray(y, dtype=float), connect="finite")

    def curves(self):
        return [Curve(key, self.items[key], name, legend, rows, style) for key, name, legend, xy, rows, style in self.specs]

    def attach(self):
        self.redraw()
        self.tools = r11_tools(self, self.figure_id, self.curves, self.columns, lambda: self.axis_units)
        return self.tools


class NLField(FieldFigure):
    """The colour field of one quantity of one level (display units; the stored values are only scaled)."""

    def __init__(self, session, view, parent=None):
        super().__init__(session, view, isolines=True, parent=parent)
        self.key = "w"
        self.setMinimumHeight(FIGURE_MIN_HEIGHT)
        self.update_image()
        self.retranslate()

    def values(self):
        key = getattr(self, "key", None)
        if key is None:
            return super().values()
        view = self.outcome
        return npk.display_values(view.pkg, view.level["level"], key)

    def set_view(self, view, key=None):
        self.outcome = view
        if key is not None:
            self.key = key
            self.quantity = key
        self.update_image()
        self.retranslate()

    def field_texts(self, lang):
        q = npk.QUANTITIES[self.key]
        lv = self.outcome.level
        name = q[0] if lang == "ru" else q[1]
        level = f"уровень {lv['level']}, q = {lv['q'] * KPA:.6g} кПа" if lang == "ru" else f"level {lv['level']}, q = {lv['q'] * KPA:.6g} kPa"
        return (f"{name}: {level}", f"{name.split(' (')[0]}, {q[3]}")

    def extra_marks(self, lang):
        return (npk.FIGURE_MARK,)  # with the catalog's DIAGNOSTIC of a level that is not accepted (figure_marks of the publisher)

    def extra_meta(self):
        q = npk.QUANTITIES[self.key]
        return {"quantity": self.key, "unit": q[3], "level": self.outcome.level["level"], "level_status": self.outcome.status,
                "r11_status": npk.MARK}

    def retranslate(self, *_):
        super().retranslate()
        if getattr(self, "key", None) is None:
            return
        lang = self.session.figure_language
        title, bar = self.field_texts(lang)
        self.title.setText(title)
        show_marks(self, lang)
        if self.bar is not None:
            self.bar.axis.setLabel(bar)

    def update_image(self):
        super().update_image()
        if getattr(self, "key", None) is not None and self.bar is not None:
            self.bar.axis.setLabel(self.field_texts(self.session.figure_language)[1])


class NLSection(Figure):
    """A section of the chosen quantity along a node line, with the chart tools; stored values in SI."""

    def __init__(self, session, view, direction, parent=None):
        super().__init__(session, view, "field.w.title", parent=parent)
        self.direction, self.key, self.index = direction, "w", 0
        t = session.tokens
        self.curve = self.plot.plot(pen=pg.mkPen(t["accent"], width=2), symbol="o", symbolSize=4, symbolBrush=t["accent"])
        self.setMinimumHeight(FIGURE_MIN_HEIGHT)
        self.tools = r11_tools(self, f"r11_section_{direction}", self.curves, self.columns_of(),
                               lambda: ((self.direction, "m"), (self.key, npk.QUANTITIES[self.key][3])))
        self.update_data()

    def columns_of(self):
        return ((self.direction, "m"), (self.key, npk.QUANTITIES[getattr(self, "key", "w")][2]))

    def curves(self):
        name = npk.QUANTITIES[self.key][0]
        return [Curve("r11", self.curve, name, lambda lang: npk.QUANTITIES[self.key][0 if lang == "ru" else 1], self.rows,
                      default_style(0, "solid", "o"))]

    def line(self):
        view = self.outcome
        values = npk.display_values(view.pkg, view.level["level"], self.key)
        raw = view.pkg.fields(view.level["level"]).get(self.key)
        if raw is None:
            raw = view.pkg.fields(view.level["level"])["J"] / view.pkg.J0
        if self.direction == "x":
            return view.x, values[:, self.index], raw[:, self.index]
        return view.y, values[self.index, :], raw[self.index, :]

    def rows(self):
        coords, _, raw = self.line()
        return [(float(c), float(v)) for c, v in zip(coords, raw)]

    def texts(self, lang):
        q = npk.QUANTITIES[getattr(self, "key", "w")]
        view = self.outcome
        idx = getattr(self, "index", 0)
        if getattr(self, "direction", "x") == "x":
            at = f"y = {float(view.y[idx]):.6g} m"
            axis = "x, m"
        else:
            at = f"x = {float(view.x[idx]):.6g} m"
            axis = "y, m"
        name = q[0] if lang == "ru" else q[1]
        sec = "сечение" if lang == "ru" else "section"
        return (f"{name}: {sec} {at}", axis, f"{name.split(' (')[0]}, {q[3]}")

    def retranslate(self, *_):
        super().retranslate()
        if getattr(self, "direction", None) is None:
            return
        lang = self.session.figure_language
        title, xl, yl = self.texts(lang)
        self.title.setText(title)
        self.plot.setLabel("bottom", xl)
        self.plot.setLabel("left", yl)
        show_marks(self, lang)

    def update_data(self, view=None, key=None, index=None):
        if view is not None:
            self.outcome = view
        if key is not None:
            self.key = key
        if index is not None:
            self.index = index
        coords, values, _ = self.line()
        self.curve.setData(np.asarray(coords, dtype=float), np.asarray(values, dtype=float))
        self.tools.info.columns = self.columns_of()
        self.retranslate()
        self.tools.rehome()


class NonlinearAnalysisWindow(QMainWindow):
    settingsRequested = Signal()
    helpRequested = Signal()

    def __init__(self, session, pkg, workspace=None, parent=None):
        super().__init__(parent)
        self.session, self.pkg = session, pkg
        self.workspace = Path(workspace) if workspace else pkg.folder.parent
        self.setWindowTitle(f"{TITLE} — {pkg.folder.name}")
        self.view = PackageView(pkg)
        self.reference_job, self.reference = None, None
        self.timer = QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(self._poll_reference)
        central = QWidget()
        central.setObjectName("Page")
        lay = QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        from kkvim_gui.analysis.model_header import ModelHeader

        doc = pkg.doc
        accepted = doc.get("levels_accepted") or 0
        execution = ("success" if doc["status"] == "COMPLETED_ALL_LEVELS" else "warning" if accepted else "error",
                     f"{doc['status']} · принято уровней {accepted} из {doc.get('levels_requested', '—')}")
        self.model_header = ModelHeader(self, session, "КК-ВИМ: анализ R11", pkg.folder.name,
                                        "R11 ILY-INC-EXP, исследовательская реализация (D-071)", execution, doc["application_status"],
                                        STATUS_BANNER, protective=not accepted)
        self.banner = self.model_header.banner
        lay.addWidget(self.model_header)
        self.report_button = QPushButton("Отчёт…")
        self.report_button.setToolTip("Полный отчёт расчёта: PDF, рисунки, таблицы CSV и манифест с SHA-256")
        self.report_button.clicked.connect(self.choose_report_folder)
        self.save_button = QPushButton("Сохранить пакет…")
        self.save_button.setToolTip("Копия папки сохранённого расчёта (все файлы CSV и result.json без изменений)")
        self.save_button.clicked.connect(self.choose_save_folder)
        bar = toolbar(label(npk.identity(pkg), "secondary"), trailing=(FigureLanguageSwitch(session), self.report_button, self.save_button))
        lay.addWidget(bar)
        self.tabs = QTabWidget()
        lay.addWidget(self.tabs, 1)
        self.setCentralWidget(central)
        self.field_levels = [lv["level"] for lv in pkg.field_levels]
        self._build_overview()
        self._build_load_deflection()
        self._build_iterations()
        if self.field_levels:
            self._build_fields()
            self._build_values()
        fit_to_screen(self)

    def export_base(self):
        return f"r11_{self.pkg.folder.name}"

    # ------------------------------------------------------------------------------------------------ overview
    def _build_overview(self):
        doc = self.pkg.doc
        col = QVBoxLayout()
        derived = doc.get("derived") or {}
        rows = [("Статус расчёта", doc["status"]), ("Причина", doc.get("reason") or "—"),
                ("Принято уровней", f"{doc['levels_accepted']} из {doc['levels_requested']}"),
                ("Не вычислены после остановки", ", ".join(f"{q:.6g} Па" for q in doc.get("not_run", [])) or "—"),
                ("Научный статус", doc["application_status"]), ("Решение", doc["decision"]),
                ("Модель", doc["nonlinear"]["model_text"]), ("Схема", doc["nonlinear"]["scheme"]),
                ("Дискретизация", doc["nonlinear"]["discretization"]), ("Гипотеза E", doc["nonlinear"]["E_hypothesis"]),
                ("Тёплый старт", doc["nonlinear"]["warm_start"])]
        for key, title in (("E0", "E₀ = σ_s/e_s"), ("J0", "J₀"), ("q_strip", "q_c полосы (нижняя граница, БК-3)")):
            if key in derived:
                rows.append((title, f"{fmt(derived[key]['value'], 8)} {derived[key]['unit']}"))
        self.summary_model = RowsModel(("Параметр", "Значение"), len(rows), lambda r: rows[r])
        col.addWidget(label("Расчёт", "cardTitle"))
        col.addWidget(self._fixed(table_view(self.summary_model), len(rows)))
        levels = doc["levels"]
        heads = ("Уровень", "q, Па", "q̄", "Статус", "Роль", "n", "Полушагов", "w в центре, м", "w/t", "e_max/e_s", "λ_max", "J_min/J₀", "ρ̂",
                 "Оценка ошибки 8a", "Невязка Y (J(w))", "Невязка X (J(w))", "max|ΔJ|/J₀", "Полная 2D невязка (диагн.)", "Выше q_c полосы")
        keys = ("level", "q", "q_bar", "status", "role", "n", "half_steps", "w_centre", "w_centre_over_t", "e_max_over_e_s", "lambda_max",
                "J_min_over_J0", "rho_hat", "error_estimate", "residual_Y", "residual_X", "dJ_max_over_J0", "full_residual", "above_safe_range")
        self.levels_model = RowsModel(heads, len(levels), lambda r: tuple(levels[r].get(k) for k in keys), digits=8)
        col.addWidget(label("Уровни нагрузки", "cardTitle"))
        self.levels_view = self._fixed(table_view(self.levels_model), len(levels))
        col.addWidget(self.levels_view)
        policy = doc["numerical_policy"]
        prow = [(k, v.get("value") if isinstance(v, dict) else v, v.get("status") if isinstance(v, dict) else "", v.get("meaning", "")
                 if isinstance(v, dict) else "") for k, v in policy.items() if k not in ("note", "exploratory")]
        self.policy_model = RowsModel(("Параметр", "Значение", "Статус", "Смысл"), len(prow), lambda r: prow[r])
        col.addWidget(label("Численная политика (рецензия R11, 6.2)", "cardTitle"))
        col.addWidget(label(policy.get("note", ""), "secondary", wrap=True))
        col.addWidget(self._fixed(table_view(self.policy_model), len(prow)))
        col.addWidget(label("Ограничения", "cardTitle"))
        for text in doc.get("limits", []):
            col.addWidget(label("• " + text, wrap=True))
        col.addStretch(1)
        self.tabs.addTab(page(None, scrolled(padded(col))), "Обзор")

    @staticmethod
    def _fixed(view, n):
        view.setMinimumHeight(min(60 + 26 * n, 420))
        return view

    # ------------------------------------------------------------------------------------------------ load–deflection
    def _ld_points(self, accepted, key):
        return [lv for lv in self.pkg.levels if lv["accepted"] == accepted and lv.get(key) is not None]

    def _build_load_deflection(self):
        def title(lang):
            return "Нагрузка — прогиб (R11, CCCC, N = 1)" if lang == "ru" else "Load–deflection (R11, CCCC, N = 1)"

        def axes(lang):
            return ("q, кПа", "w, мм") if lang == "ru" else ("q, kPa", "w, mm")

        cols = (("level", ""), ("q", "Pa"), ("w", "m"))
        fig = NLChart(self.session, self.view, "r11_load_deflection", title, axes, cols, (("q", "kPa"), ("w", "mm")))

        def series(accepted, key):
            pts = self._ld_points(accepted, key)
            if accepted and self.pkg.levels and self.pkg.levels[0]["accepted"]:
                pts = [{"q": 0.0, key: 0.0, "level": 0}] + pts  # the unloaded state w(0) = 0 of the elastic start
            return pts

        def xy(accepted, key):
            pts = series(accepted, key)
            return [p["q"] * KPA for p in pts], [p[key] * MM for p in pts]

        def rows(accepted, key):
            return [(p["level"], p["q"], p[key]) for p in series(accepted, key)]

        fig.add_curve("centre", "w в центре (принятые уровни)", lambda lang: "w at the centre" if lang == "en" else "w в центре",
                      lambda: xy(True, "w_centre"), lambda: rows(True, "w_centre"), "accent", "o", index=0)
        fig.add_curve("max", "max|w| (принятые уровни)", lambda lang: "max|w|", lambda: self._wmax_xy(True), lambda: self._wmax_rows(True),
                      "status.success", "s", "dash", index=1, width=1)
        fig.add_curve("diagnostic", "w в центре — ДИАГНОСТИКА (уровень не принят)",
                      lambda lang: "w at the centre — DIAGNOSTIC" if lang == "en" else "w в центре — ДИАГНОСТИКА",
                      lambda: xy(False, "w_centre"), lambda: rows(False, "w_centre"), "status.error", "x", "none", index=2)
        fig.add_curve("full2d", "Полный 2D МППУ (эталон той же дискретной задачи)",
                      lambda lang: "Full 2D MPPU (same discrete problem)" if lang == "en" else "Полный 2D МППУ (эталон)",
                      self._reference_xy, self._reference_rows, "status.warning", "t", "dash", index=3)
        fig.attach()
        self.ld_figure = fig
        self.reference_button = QPushButton("Полный 2D МППУ (эталон)")
        self.reference_button.setToolTip("kkvim_reference.r11_nl_full2d в отдельном процессе по сохранённым файлам: та же дискретная задача, "
                                         "разность — ошибка метода N = 1, а не точность модели; сравниваются только принятые уровни")
        self.reference_button.clicked.connect(self.start_reference)
        self.reference_info = label("Эталон не запрошен.", "secondary", wrap=True)
        if not self.pkg.accepted:
            self.reference_button.setEnabled(False)
            self.reference_info.setText("Сравнение не выполняется: нет принятых уровней (диагностические значения с эталоном не сравниваются).")
        heads = ("Уровень", "q, Па", "w N = 1, м", "w 2D, м", "Отн. разность в центре", "max отн. разность поля", "Итераций 2D",
                 "Невязка 2D", "Невязка Y: эталон", "Невязка Y: решатель", "Полная невязка N = 1: эталон", "решатель")
        self.reference_rows = []
        self.reference_model = RowsModel(heads, 0, lambda r: self.reference_rows[r], digits=8)
        self.reference_view = table_view(self.reference_model)
        self.reference_view.setMinimumHeight(160)
        col = QVBoxLayout()
        col.addWidget(fig)
        col.addWidget(self.reference_info)
        col.addWidget(self.reference_view)
        self.tabs.addTab(page(toolbar(self.reference_button), scrolled(padded(col))), "Нагрузка — прогиб")

    def _wmax_points(self, accepted):
        return [lv for lv in self.pkg.levels if lv["accepted"] == accepted and lv.get("w_max")]

    def _wmax_xy(self, accepted):
        pts = self._wmax_points(accepted)
        return [p["q"] * KPA for p in pts], [p["w_max"]["value"] * MM for p in pts]

    def _wmax_rows(self, accepted):
        return [(p["level"], p["q"], p["w_max"]["value"]) for p in self._wmax_points(accepted)]

    def _reference_levels(self):
        return [] if not self.reference else [r for r in self.reference["levels"] if r["w_centre_full2d"] is not None]

    def _reference_xy(self):
        pts = self._reference_levels()
        return [p["q"] * KPA for p in pts], [p["w_centre_full2d"] * MM for p in pts]

    def _reference_rows(self):
        return [(p["level"], p["q"], p["w_centre_full2d"]) for p in self._reference_levels()]

    def start_reference(self):
        if self.reference_job is not None or not self.pkg.accepted:
            return
        out = self.workspace / f"reference_full2d_{self.pkg.folder.name}.json"
        try:
            self.workspace.mkdir(parents=True, exist_ok=True)
            self.reference_job = nj.ReferenceJob(self.pkg.folder, out)
        except OSError as exc:
            self.reference_info.setText(f"Эталон не запущен: {exc}")
            return
        self.reference_button.setEnabled(False)
        self.reference_info.setText("Полный 2D МППУ вычисляется в отдельном процессе…")
        self.timer.start()

    def _poll_reference(self):
        if self.reference_job is None:
            self.timer.stop()
            return
        record = self.reference_job.poll()
        if record is None:
            return
        self.timer.stop()
        self.reference_job = None
        self.reference_button.setEnabled(True)
        if record["state"] != "ok":
            self.reference_info.setText(f"Эталон не получен: {record['state']}. {record.get('stderr', '')[-400:]}")
            return
        self.set_reference(record["data"])

    def set_reference(self, data):
        accepted = {lv["level"] for lv in self.pkg.accepted}
        data = dict(data, levels=[r for r in data["levels"] if r["level"] in accepted])  # diagnostic levels are never compared
        self.reference = data
        self.reference_rows = [(r["level"], r["q"], r["w_centre_n1"], r["w_centre_full2d"], r["centre_relative_difference"],
                                r["field_max_relative_difference"], r["full2d_iterations"], r["full2d_residual"],
                                r["n1_residual_Y_reference"], r["n1_residual_Y_solver"], r["n1_full_residual_reference"],
                                r["n1_full_residual_solver"]) for r in data["levels"]]
        self.reference_model.beginResetModel()
        self.reference_model._count = len(self.reference_rows)
        self.reference_model.endResetModel()
        self.ld_figure.redraw()
        self.reference_info.setText("Эталон получен: та же дискретная задача (вариант E) без разделения переменных. Разность — ошибка "
                                    "метода N = 1 на этой сетке; согласие не проверяет точность модели (D-025).")

    # ------------------------------------------------------------------------------------------------ iterations
    def _build_iterations(self):
        outer = self.pkg.history(self.pkg.outer) if self.pkg.outer else []
        for k, r in enumerate(outer, start=1):
            r["step"] = k

        def t_outer(lang):
            return "Внешний цикл МППУ: lg δₙ и lg оценки ошибки" if lang == "ru" else "Outer MPPU: lg δn and lg error estimate"

        def a_outer(lang):
            return ("внешний шаг (сквозной номер)", "lg") if lang == "ru" else ("outer step (running number)", "lg")

        fig = NLChart(self.session, self.view, "r11_outer_history", t_outer, a_outer, (("level", ""), ("n", ""), ("value", "1")),
                      (("step", ""), ("lg", "")))
        fig.add_curve("delta", "δₙ = ‖wⁿ − wⁿ⁻¹‖∞/‖wⁿ‖∞", lambda lang: "δn",
                      lambda: ([r["step"] for r in outer], _lg([r["delta"] for r in outer])),
                      lambda: [(r["level"], r["n"], r["delta"]) for r in outer], "accent", "o", index=0)
        fig.add_curve("estimate", "оценка δₙρ̂/(1 − ρ̂)", lambda lang: "error estimate" if lang == "en" else "оценка ошибки",
                      lambda: ([r["step"] for r in outer], _lg([r["error_estimate"] for r in outer])),
                      lambda: [(r["level"], r["n"], r["error_estimate"]) for r in outer], "status.warning", "t", "dash", index=1)
        fig.add_curve("residual", "проектированная невязка с J(w)", lambda lang: "projected residual" if lang == "en" else "проект. невязка",
                      lambda: ([r["step"] for r in outer], _lg([max(r["residual_Y"], r["residual_X"]) for r in outer])),
                      lambda: [(r["level"], r["n"], max(r["residual_Y"], r["residual_X"])) for r in outer], "status.success", "s", "dash",
                      index=2, width=1)
        fig.attach()
        self.outer_figure = fig
        self.inner_level = QComboBox()
        for lv in self.pkg.levels:
            self.inner_level.addItem(f"уровень {lv['level']}: q = {lv['q']:.6g} Па, {lv['status']}", lv["level"])

        def t_inner(lang):
            return "Внутренний КК-МВИ: lg проектированной невязки пар полушагов" if lang == "ru" else "Inner KK-VIM: lg projected residual"

        def a_inner(lang):
            return ("полушаг уровня (сквозной номер)", "lg ρₛ") if lang == "ru" else ("half-step of the level (running)", "lg ρs")

        ifig = NLChart(self.session, self.view, "r11_inner_history", t_inner, a_inner, (("n", ""), ("s", ""), ("rho_s", "1")),
                       (("half-step", ""), ("lg", "")))

        def inner_rows():
            level = self.inner_level.currentData()
            rows = [r for r in (self.pkg.history(self.pkg.inner, level) if self.pkg.inner else [])]
            for k, r in enumerate(rows, start=1):
                r["running"] = k
            return [r for r in rows if isinstance(r["projected_residual"], float) and np.isfinite(r["projected_residual"])]

        ifig.add_curve("rho", "ρₛ после пары полушагов", lambda lang: "ρs",
                       lambda: ([r["running"] for r in inner_rows()], _lg([r["projected_residual"] for r in inner_rows()])),
                       lambda: [(r["n"], r["s"], r["projected_residual"]) for r in inner_rows()], "accent", "o", index=0, width=1)
        ifig.attach()
        self.inner_figure = ifig
        self.inner_level.currentIndexChanged.connect(lambda _: (ifig.redraw(), ifig.tools.rehome()))
        col = QVBoxLayout()
        col.addWidget(fig)
        col.addWidget(ifig)
        self.tabs.addTab(page(toolbar(labelled("Уровень (внутренний цикл)", self.inner_level)), scrolled(padded(col))), "Итерации")

    # ------------------------------------------------------------------------------------------------ fields
    def _build_fields(self):
        self.level_choice = QComboBox()
        for index in self.field_levels:
            lv = self.pkg.level(index)
            tag = "" if lv["accepted"] else " — ДИАГНОСТИКА"
            self.level_choice.addItem(f"уровень {index}: q = {lv['q']:.6g} Па, {lv['status']}{tag}", index)
        accepted = [i for i in self.field_levels if self.pkg.level(i)["accepted"]]
        start = accepted[-1] if accepted else self.field_levels[-1]
        self.level_choice.setCurrentIndex(self.field_levels.index(start))
        self.quantity = QComboBox()
        for key, q in npk.QUANTITIES.items():
            self.quantity.addItem(f"{q[0]}, {q[3]}", key)
        view = npk.LevelView(self.pkg, start)
        self.field = NLField(self.session, view)
        self.publisher = FieldPublisher(self.session, self.field, identity=npk.identity(self.pkg, start), figure_id="r11_field")
        self.at_y = NodeSelector("y", view.y, view.w.shape[1] // 2)  # the middle node lines (the centre for even n_x, n_y)
        self.at_x = NodeSelector("x", view.x, view.w.shape[0] // 2)
        self.sec_x = NLSection(self.session, view, "x")
        self.sec_y = NLSection(self.session, view, "y")
        self.field_note = label("", "secondary", wrap=True)
        for signal in (self.level_choice.currentIndexChanged, self.quantity.currentIndexChanged, self.at_x.spin.valueChanged,
                       self.at_y.spin.valueChanged):
            signal.connect(lambda *_: self.update_fields())
        self.field.nodeSelected.connect(lambda i, j: (self.at_x.set_index(i), self.at_y.set_index(j)))
        col = QVBoxLayout()
        for w in (self.field_note, self.field, self.sec_x, self.sec_y):
            col.addWidget(w)
        bar1 = toolbar(labelled("Уровень", self.level_choice), labelled("Величина", self.quantity))
        bar2 = toolbar(labelled("сечение по x при", self.at_y), labelled("по y при", self.at_x))
        bars = QWidget()
        bl = QVBoxLayout(bars)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(0)
        bl.addWidget(bar1)
        bl.addWidget(bar2)
        self.tabs.addTab(page(bars, scrolled(padded(col))), "Поля")
        self.update_fields()

    def current_level(self):
        return self.level_choice.currentData()

    def update_fields(self):
        index, key = self.current_level(), self.quantity.currentData()
        view = npk.LevelView(self.pkg, index)
        self.field.set_view(view, key)
        self.field.select_node(self.at_x.index(), self.at_y.index())
        self.publisher.info.identity = npk.identity(self.pkg, index)
        self.sec_x.update_data(view, key, self.at_y.index())
        self.sec_y.update_data(view, key, self.at_x.index())
        lv = self.pkg.level(index)
        text = (f"Уровень {index}: {lv['status']}. " + ("Принятый уровень: исследовательский результат RESEARCH / NOT_QUALIFIED." if lv["accepted"]
                else "ДИАГНОСТИКА: уровень не принят (защитный статус), значения не являются результатом расчёта.")
                + " Напряжения — по определяющим соотношениям модели (K-7) поточечно; линейные формулы R6 не применяются.")
        self.field_note.setText(text)
        if hasattr(self, "values_model"):
            self._fill_values()

    # ------------------------------------------------------------------------------------------------ values
    def _build_values(self):
        self.values_rows = []
        self.values_headers = ["i", "j", "x, м", "y, м"] + [f"{k}, {q[2]}" for k, q in npk.QUANTITIES.items() if k != "J_ratio"]
        self.values_model = RowsModel(self.values_headers, 0, lambda r: self.values_rows[r], digits=10)
        self.values_view = table_view(self.values_model)
        self.values_note = label("", "secondary", wrap=True)
        col = QVBoxLayout()
        col.addWidget(self.values_note)
        col.addWidget(self.values_view, 1)
        self.tabs.addTab(page(None, padded(col)), "Значения")
        self._fill_values()

    def _fill_values(self):
        index = self.current_level()
        f = self.pkg.fields(index)
        keys = [k for k in npk.QUANTITIES if k != "J_ratio"]
        nx, ny = f["w"].shape
        self.values_rows = [(i, j, float(f["x"][i]), float(f["y"][j]), *(float(f[k][i, j]) for k in keys)) for i in range(nx) for j in range(ny)]
        self.values_model.beginResetModel()
        self.values_model._count = len(self.values_rows)
        self.values_model.endResetModel()
        lv = self.pkg.level(index)
        self.values_note.setText(f"Сохранённые значения уровня {index} ({lv['status']}) в единицах СИ, без пересчёта; файл "
                                 f"{lv['files']['nonlinear_fields']}.")

    # ------------------------------------------------------------------------------------------------ export
    def choose_report_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Папка для отчёта")
        if folder:
            self.build_report(Path(folder))

    def build_report(self, folder, lang=None):
        from kkvim_gui.analysis import nonlinear_report

        try:
            result = nonlinear_report.build(self, Path(folder), lang or self.session.figure_language)
        except OSError as exc:
            QMessageBox.warning(self, "Отчёт не создан", str(exc))
            return None
        return result

    def choose_save_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Куда сохранить пакет")
        if folder:
            self.save_package(Path(folder))

    def save_package(self, folder):
        target = Path(folder) / self.pkg.folder.name
        if target.exists():
            QMessageBox.warning(self, "Пакет не сохранён", f"{target} уже существует; выберите другую папку")
            return None
        shutil.copytree(self.pkg.folder, target)
        return target

    def closeEvent(self, event):
        if self.reference_job is not None:
            self.reference_job.terminate()
            self.reference_job = None
        super().closeEvent(event)


def open_package(session, folder, workspace=None):
    return NonlinearAnalysisWindow(session, npk.load(folder), workspace)
