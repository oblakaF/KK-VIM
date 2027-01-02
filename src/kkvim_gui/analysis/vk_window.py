"""Analysis window of a saved R10 or R12 package (D-073, D-074). RESEARCH / NOT_QUALIFIED.

Everything is read from the package (``backend.vk_package``); nothing is recomputed. Tabs:
- «Обзор»: model, the complete boundary conditions, statuses, the numerical policy with the status of every number, the levels, all
  attempts (including those rejected by step subdivision), the limitations;
- «Нагрузка — прогиб»: w_c/t over q̄ for the accepted levels (from the unloaded state), diagnostic points of levels that were not
  accepted, the linear plate of the same grid (R10); «Эталоны» runs the full 2D reference of the package in its own process (R10:
  the same discrete J_h by an independent assembly plus the continuum mixed Galerkin; R12: the same discrete potential by full
  tangent Newton) — error separation, not a criterion; only accepted levels are compared;
- «Итерации»: lg δ_n and the projected residuals of the outer steps; lg ρ of the inner KK-VIM of a chosen level; for R12 also the
  energies Π_h and the frozen-descent record (energy plots only where an energy statement applies: never for the saddle R10);
- «Материал» (R12): the law σ_i(e_i) and the (e_i, σ_i) points of the faces of the chosen level;
- «Поля»: the colour field of every quantity of the package with sections along x and y;
- «Значения»: all stored node values of the chosen level.
Every X–Y graph has the chart tools of P5–P8 (stored values, CSV, publication figure: PNG / SVG); «Отчёт…» writes the PDF report
(``analysis.vk_report``); «Сохранить пакет…» copies the package unchanged (the bytes validated at opening; refused if the files changed on disk since).
"""

from pathlib import Path
from types import SimpleNamespace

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
from kkvim_gui.analysis.results import (
    FieldFigure,
    Figure,
    NodeSelector,
    RowsModel,
    fmt,
    labelled,
    padded,
    page,
    scrolled,
    table_view,
    toolbar,
)
from kkvim_gui.backend import vk_job as vj
from kkvim_gui.backend import vk_package as vpk
from kkvim_gui.widgets.common import FigureLanguageSwitch, fit_to_screen, label

BANNER = {
    "R10": ("R10, исследовательская реализация (D-073): RESEARCH / NOT_QUALIFIED. Фон Карман, смешанная форма (w, F), алгоритм II "
            "(НК → КК-МВИ), N = 1. CONVERGED — операционный статус остановки по числам PROPOSED_RESEARCH или USER_SUPPLIED, не квалификация. "
            "Энергетических критериев нет: функционал седловой. Непринятый уровень — только диагностика."),
    "R12": ("R12, исследовательская реализация (D-074): RESEARCH / NOT_QUALIFIED. Модель проекта ILY-INC-EXP-VK, вложенность V-1 "
            "(МППУ → КК-МВИ → Ньютон полушага), N = 1. Спуск Π_h доказан только при условиях C1–C7; остановка решателя не означает "
            "предельной нагрузки (NEAR_LIMIT_LOAD — предупреждение). Непринятый уровень — только диагностика."),
}


def _lg(values):
    values = np.asarray(values, dtype=float)
    out = np.full(values.shape, np.nan)
    good = np.isfinite(values) & (values > 0)
    out[good] = np.log10(values[good])
    return out


def _f(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return np.nan
    return v


class PackageView:
    def __init__(self, pkg):
        self.pkg = pkg
        self.is_error = self.is_demo = self.diagnostic_only = False
        self.mark = None
        self.solver = vpk.SOLVER[pkg.family]
        self.origin = "kkvim"
        self.status = pkg.doc["status"]
        self.field_role = "research"
        self.s = sum(lv["half_steps"] for lv in pkg.levels)
        self.request = SimpleNamespace(supports=pkg.boundary["label"], N=1, n_x=pkg.value("n_x"), n_y=pkg.value("n_y"),
                                       q=pkg.levels[-1]["q"] if pkg.levels else None, t=pkg.t)


def show_marks(figure, lang):
    figure.mark.setText(" · ".join(vpk.figure_marks(figure.outcome, lang)))
    figure.mark.setVisible(True)


def vk_tools(figure, figure_id, curves, columns, axes):
    o = figure.outcome
    info = ChartInfo(figure_id, figure.texts, axes, columns, lambda lang: vpk.figure_marks(figure.outcome, lang), False,
                     outcome_identity(o), outcome_meta(o))
    figure.tools = ChartTools(figure.session, figure, figure.plot, figure.title, info, curves)
    return figure.tools


class VKChart(Figure):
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
        self.specs.append((key, name, legend, xy, rows, default_style(index, dash, symbol)))  # "none": points only (also in the publication figure)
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
        self.tools = vk_tools(self, self.figure_id, self.curves, self.columns, lambda: self.axis_units)
        return self.tools


class VKField(FieldFigure):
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
        return vpk.display_values(self.outcome.pkg, self.outcome.level["level"], key)

    def set_view(self, view, key=None):
        self.outcome = view
        if key is not None:
            self.key = key
            self.quantity = key
        self.update_image()
        self.retranslate()

    def field_texts(self, lang):
        q = vpk.label_of(self.key)
        lv = self.outcome.level
        name = q[0] if lang == "ru" else q[1]
        level = f"уровень {lv['level']}, q̄ = {lv['q_bar']:.6g}" if lang == "ru" else f"level {lv['level']}, q̄ = {lv['q_bar']:.6g}"
        return (f"{name}: {level}", f"{name}, {q[2]}")

    def extra_marks(self, lang):
        return (vpk.FIGURE_MARK[self.outcome.pkg.family],)

    def extra_meta(self):
        q = vpk.label_of(self.key)
        return {"quantity": self.key, "unit": q[2], "level": self.outcome.level["level"], "level_status": self.outcome.status,
                "status": vpk.MARK[self.outcome.pkg.family]}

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


class VKSection(Figure):
    def __init__(self, session, view, direction, parent=None):
        super().__init__(session, view, "field.w.title", parent=parent)
        self.direction, self.key, self.index = direction, "w", 0
        t = session.tokens
        self.curve = self.plot.plot(pen=pg.mkPen(t["accent"], width=2), symbol="o", symbolSize=4, symbolBrush=t["accent"])
        self.setMinimumHeight(FIGURE_MIN_HEIGHT)
        self.tools = vk_tools(self, f"vk_section_{direction}", self.curves, self.columns_of(),
                              lambda: ((self.direction, "m"), (self.key, vpk.label_of(self.key)[2])))
        self.update_data()

    def columns_of(self):
        return ((self.direction, "m"), (self.key, "SI"))

    def curves(self):
        return [Curve("vk", self.curve, vpk.label_of(self.key)[0], lambda lang: vpk.label_of(self.key)[0 if lang == "ru" else 1], self.rows,
                      default_style(0, "solid", "o"))]

    def line(self):
        view = self.outcome
        values = vpk.display_values(view.pkg, view.level["level"], self.key)
        raw = view.pkg.fields(view.level["level"])[self.key]
        if self.direction == "x":
            return view.x, values[:, self.index], raw[:, self.index]
        return view.y, values[self.index, :], raw[self.index, :]

    def rows(self):
        coords, _, raw = self.line()
        return [(float(c), float(v)) for c, v in zip(coords, raw)]

    def texts(self, lang):
        q = vpk.label_of(getattr(self, "key", "w"))
        view = self.outcome
        idx = getattr(self, "index", 0)
        if getattr(self, "direction", "x") == "x":
            at, axis = f"y = {float(view.y[idx]):.6g} m", "x, m"
        else:
            at, axis = f"x = {float(view.x[idx]):.6g} m", "y, m"
        name = q[0] if lang == "ru" else q[1]
        return (f"{name}: {'сечение' if lang == 'ru' else 'section'} {at}", axis, f"{name}, {q[2]}")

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


class VKAnalysisWindow(QMainWindow):
    settingsRequested = Signal()
    helpRequested = Signal()

    def __init__(self, session, pkg, workspace=None, parent=None):
        super().__init__(parent)
        self.session, self.pkg, self.family = session, pkg, pkg.family
        self.workspace = Path(workspace) if workspace else pkg.folder.parent
        self.setWindowTitle(f"КК-ВИМ — {vpk.TITLE[self.family]}, анализ — {pkg.folder.name}")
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
                     f"{doc['status']} · принято уровней {accepted} (запрошено {doc.get('levels_requested', '—')})")
        decision = {"R10": "D-073", "R12": "D-074"}[self.family]
        self.model_header = ModelHeader(self, session, f"КК-ВИМ: анализ {self.family}", pkg.folder.name,
                                        f"{self.family}, исследовательская реализация ({decision})", execution,
                                        doc["application_status"], BANNER[self.family], protective=not accepted)
        self.banner = self.model_header.banner
        lay.addWidget(self.model_header)
        self.report_button = QPushButton("Отчёт…")
        self.report_button.setToolTip("Полный отчёт расчёта: PDF, рисунки PNG, таблицы CSV и манифест с SHA-256")
        self.report_button.clicked.connect(self.choose_report_folder)
        self.save_button = QPushButton("Сохранить пакет…")
        self.save_button.setToolTip("Копия папки сохранённого расчёта (все файлы без изменений)")
        self.save_button.clicked.connect(self.choose_save_folder)
        lay.addWidget(toolbar(label(vpk.identity(pkg), "secondary"), trailing=(FigureLanguageSwitch(session), self.report_button, self.save_button)))
        self.field_error_note = None
        if pkg.field_errors:  # QA F-4: a refused level is named, never shown, selected or exported
            rest = "Остальные уровни показаны." if pkg.field_levels else "Полей для показа нет."
            self.field_error_note = label("ОШИБКА ПОЛЯ: " + pkg.field_error_text() + ". " + rest, "fieldError", wrap=True)
            self.field_error_note.setContentsMargins(24, 4, 24, 4)
            lay.addWidget(self.field_error_note)
        self.tabs = QTabWidget()
        lay.addWidget(self.tabs, 1)
        self.setCentralWidget(central)
        self.field_levels = [lv["level"] for lv in pkg.field_levels]
        self._build_overview()
        self._build_load_deflection()
        self._build_iterations()
        self.material_figure = None
        if self.family == "R12" and self.field_levels:
            self._build_material()
        if self.field_levels:
            self._build_fields()
            self._build_values()
        fit_to_screen(self)

    # ------------------------------------------------------------------------------------------------ overview
    @staticmethod
    def _fixed(view, n):
        view.setMinimumHeight(min(60 + 26 * n, 420))
        return view

    def _build_overview(self):
        doc = self.pkg.doc
        model, bc = doc["model"], doc["model"]["boundary"]
        rows = [("Статус расчёта", doc["status"]), ("Причина", doc.get("reason") or "—"),
                ("Принято уровней", f"{doc['levels_accepted']} (запрошено {doc['levels_requested']}, попыток {doc.get('attempts', '—')})"),
                ("Не вычислены после остановки", ", ".join(f"{q:.6g} Па" for q in doc.get("not_run", [])) or "—"),
                ("Научный статус", doc["application_status"]), ("Решение", doc["decision"]), ("Модель", model["text"]),
                ("ГУ", bc["label"]), ("ГУ: изгиб", bc["bending"]), ("ГУ: мембрана", bc["membrane"]),
                ("Алгоритм", model.get("algorithm", "—"))]
        for key, title in (("linearisation", "Линеаризация"), ("discretization", "Дискретизация"), ("half_step_solver", "Решатель полушага"),
                           ("thickness", "Интегрирование по толщине"), ("descent_conditions", "Условия спуска")):
            if key in model:
                v = model[key]
                rows.append((title, v if isinstance(v, str) else "; ".join(f"{k}: {x}" for k, x in v.items()) if isinstance(v, dict) else str(v)))
        for key, value in (doc.get("derived") or {}).items():
            if isinstance(value, dict) and "value" in value:
                rows.append((key, f"{fmt(value['value'], 8)} {value.get('unit', '')}"))
        self.summary_model = RowsModel(("Параметр", "Значение"), len(rows), lambda r: rows[r])
        col = QVBoxLayout()
        col.addWidget(label("Расчёт", "cardTitle"))
        col.addWidget(self._fixed(table_view(self.summary_model), len(rows)))
        levels = doc["levels"]
        keys = ("level", "role", "q", "q_bar", "status", "accepted", "n", "half_steps", "w_centre", "w_centre_over_t", "delta", "rho_X",
                "rho_Y")
        heads = ("Уровень", "Роль", "q, Па", "q̄", "Статус", "Принят", "n", "Полушагов", "w в центре, м", "w/t", "δₙ", "ρ_X", "ρ_Y")
        self.levels_model = RowsModel(heads, len(levels), lambda r: tuple(levels[r].get(k) for k in keys), digits=8)
        col.addWidget(label("Уровни нагрузки", "cardTitle"))
        col.addWidget(self._fixed(table_view(self.levels_model), len(levels)))
        att = self.pkg.history(self.pkg.attempts) if self.pkg.attempts else []
        if att:
            ah = list(att[0].keys())
            self.attempts_model = RowsModel(ah, len(att), lambda r: tuple(att[r][k] for k in ah), digits=8)
            col.addWidget(label("Попытки уровней (включая отклонённые при делении шага)", "cardTitle"))
            col.addWidget(self._fixed(table_view(self.attempts_model), len(att)))
        policy = doc["numerical_policy"]
        prow = [(k, v.get("value") if isinstance(v, dict) else v, v.get("status", "") if isinstance(v, dict) else "",
                 v.get("meaning", "") if isinstance(v, dict) else "") for k, v in policy.items() if k not in ("note", "exploratory")]
        self.policy_model = RowsModel(("Параметр", "Значение", "Статус", "Смысл"), len(prow), lambda r: prow[r])
        col.addWidget(label("Численная политика", "cardTitle"))
        col.addWidget(label(policy.get("note", ""), "secondary", wrap=True))
        col.addWidget(self._fixed(table_view(self.policy_model), len(prow)))
        col.addWidget(label("Ограничения", "cardTitle"))
        for text in doc.get("limits", []):
            col.addWidget(label("• " + text, wrap=True))
        col.addStretch(1)
        self.tabs.addTab(page(None, scrolled(padded(col))), "Обзор")

    # ------------------------------------------------------------------------------------------------ load–deflection
    def _series(self, accepted):
        pts = [lv for lv in self.pkg.levels if lv["accepted"] == accepted and lv.get("w_centre_over_t") is not None]
        if accepted and pts:
            pts = [{"q_bar": 0.0, "w_centre_over_t": 0.0, "level": 0, "q": 0.0}] + pts
        return pts

    def _linear(self):
        if not self.pkg.load_deflection:
            return []
        rows = self.pkg.history(self.pkg.load_deflection)
        key = next((k for k in (rows[0].keys() if rows else []) if k.startswith("linear_w_centre_over_t")), None)
        return [] if key is None else [(r["q_bar [1]"], r[key]) for r in rows if np.isfinite(_f(r[key]))]

    def _build_load_deflection(self):
        def title(lang):
            bc = self.pkg.boundary["label"]
            return (f"Нагрузка — прогиб ({self.family}, {bc}, N = 1)" if lang == "ru" else f"Load–deflection ({self.family}, {bc}, N = 1)")

        def axes(lang):
            return ("q̄", "w_c / t")

        fig = VKChart(self.session, self.view, f"{self.family.lower()}_load_deflection", title, axes, (("level", ""), ("q_bar", "1"), ("w_over_t", "1")),
                      (("q_bar", "1"), ("w_over_t", "1")))

        def xy(acc):
            pts = self._series(acc)
            return [p["q_bar"] for p in pts], [p["w_centre_over_t"] for p in pts]

        def rows(acc):
            return [(p["level"], p["q_bar"], p["w_centre_over_t"]) for p in self._series(acc)]

        fig.add_curve("kkvim", "КК-МВИ N = 1 (принятые уровни)", lambda lang: "KK-VIM N = 1" if lang == "en" else "КК-МВИ N = 1",
                      lambda: xy(True), lambda: rows(True), "accent", "o", index=0)
        fig.add_curve("diagnostic", "ДИАГНОСТИКА (уровень не принят)", lambda lang: "DIAGNOSTIC (not accepted)" if lang == "en" else "ДИАГНОСТИКА",
                      lambda: xy(False), lambda: rows(False), "status.error", "x", "none", index=1)
        lin = self._linear()
        if lin:
            fig.add_curve("linear", "линейная пластина той же сетки", lambda lang: "linear plate" if lang == "en" else "линейная пластина",
                          lambda: ([0.0] + [a for a, _ in lin], [0.0] + [b for _, b in lin]), lambda: [(None, a, b) for a, b in lin],
                          "text.secondary", "d", "dash", index=2, width=1)
        fig.add_curve("full2d", "2D той же дискретной задачи (эталон)", lambda lang: "2D, same discrete problem" if lang == "en" else "2D (эталон)",
                      self._ref_xy("full2d_w_bar_centre"), self._ref_rows("full2d_w_bar_centre"), "status.warning", "t", "dash", index=3)
        if self.family == "R10":
            fig.add_curve("continuum", "континуум: смешанный Галёркин", lambda lang: "continuum: mixed Galerkin" if lang == "en" else "континуум (Галёркин)",
                          self._ref_xy("continuum_w_bar_centre"), self._ref_rows("continuum_w_bar_centre"), "status.success", "s", "dash", index=4, width=1)
        fig.attach()
        self.ld_figure = fig
        self.reference_button = QPushButton("Эталоны (отдельный процесс)")
        self.reference_button.setToolTip("R10: kkvim_reference.vk_full2d — та же дискретная задача (независимая сборка, 2D Ньютон) и континуальный "
                                         "смешанный Галёркин; R12: kkvim_reference.r12_full2d — тот же дискретный потенциал, касательный Ньютон. "
                                         "Сравниваются только принятые уровни; разности — наблюдения")
        self.reference_button.clicked.connect(self.start_reference)
        self.reference_info = label("Эталоны не запрошены.", "secondary", wrap=True)
        if not self.pkg.accepted:
            self.reference_button.setEnabled(False)
            self.reference_info.setText("Сравнение не выполняется: нет принятых уровней (диагностические значения не сравниваются).")
        self.reference_rows, self.reference_heads = [], ("Уровень", "q̄", "КК-МВИ N = 1", "2D", "статус 2D", "N = 1 / 2D − 1")
        self.reference_model = RowsModel(self.reference_heads, 0, lambda r: self.reference_rows[r], digits=9)
        self.reference_view = table_view(self.reference_model)
        self.reference_view.setMinimumHeight(170)
        col = QVBoxLayout()
        col.addWidget(fig)
        col.addWidget(self.reference_info)
        col.addWidget(self.reference_view)
        self.tabs.addTab(page(toolbar(self.reference_button), scrolled(padded(col))), "Нагрузка — прогиб")

    def _ref_levels(self, key):
        return [] if not self.reference else [r for r in self.reference["levels"] if r.get(key) is not None]

    def _ref_xy(self, key):
        return lambda: ([r["q_bar"] for r in self._ref_levels(key)], [r[key] for r in self._ref_levels(key)])

    def _ref_rows(self, key):
        return lambda: [(r["level"], r["q_bar"], r[key]) for r in self._ref_levels(key)]

    def start_reference(self):
        if self.reference_job is not None or not self.pkg.accepted:
            return
        try:  # QA N-2: the reference process reads the package from disk; it must hold the bytes validated at opening
            self.pkg.require_unchanged("расчёт эталонов")
        except vpk.PackageError as exc:
            self.reference_info.setText(f"Эталон не запущен: {exc}")
            QMessageBox.warning(self, "Эталон не запущен", str(exc))
            return
        out = self.workspace / f"reference_{self.family.lower()}_{self.pkg.folder.name}.json"
        try:
            self.workspace.mkdir(parents=True, exist_ok=True)
            self.reference_job = vj.ReferenceJob(self.family, self.pkg.folder, out)
        except OSError as exc:
            self.reference_info.setText(f"Эталон не запущен: {exc}")
            return
        self.reference_button.setEnabled(False)
        self.reference_info.setText("Эталоны вычисляются в отдельном процессе…")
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
            self.reference_info.setText(f"Эталон не получен: {record['state']} (код {record.get('exit_code')}). {record.get('stderr', '')[-400:]}")
            return
        try:  # QA N-2: a package changed while the reference ran is not compared with the values shown
            self.pkg.require_unchanged("сравнение с эталонами")
        except vpk.PackageError as exc:
            self.reference_info.setText(f"Эталон не принят: {exc}")
            QMessageBox.warning(self, "Эталон не принят", str(exc))
            return
        self.set_reference(record["data"])

    def set_reference(self, data):
        accepted = {lv["level"] for lv in self.pkg.accepted}
        data = dict(data, levels=[r for r in data["levels"] if r["level"] in accepted])
        self.reference = data
        rows = []
        for r in data["levels"]:
            row = [r["level"], r["q_bar"], r.get("kkvim_N1_w_bar_centre"), r.get("full2d_w_bar_centre"), r.get("full2d_status"),
                   r.get("relative_difference")]
            if self.family == "R10":
                row += [r.get("continuum_w_bar_centre"), r.get("mesh_error_2d_vs_continuum"), r.get("total_kkvim_vs_continuum")]
            rows.append(tuple(row))
        heads = self.reference_heads + (("континуум", "2D / континуум − 1", "N = 1 / континуум − 1") if self.family == "R10" else ())
        self.reference_rows = rows
        self.reference_model = RowsModel(heads, len(rows), lambda r: self.reference_rows[r], digits=9)
        self.reference_view.setModel(self.reference_model)
        self.ld_figure.redraw()
        self.reference_info.setText(data.get("independence", "") + ". " + data.get("role", ""))

    # ------------------------------------------------------------------------------------------------ iterations
    def _build_iterations(self):
        outer = self.pkg.history(self.pkg.outer) if self.pkg.outer else []
        for k, r in enumerate(outer, start=1):
            r["step"] = k
        cols = list(outer[0].keys()) if outer else []

        def t_outer(lang):
            return ("Внешний цикл: lg δₙ и проектированных невязок" if lang == "ru" else "Outer loop: lg δn and projected residuals")

        def a_outer(lang):
            return ("внешний шаг (сквозной номер)", "lg") if lang == "ru" else ("outer step (running number)", "lg")

        fig = VKChart(self.session, self.view, f"{self.family.lower()}_outer_history", t_outer, a_outer,
                      (("level", ""), ("n", ""), ("value", "1")), (("step", ""), ("lg", "")))
        series = [("delta", "δₙ = |Δw_c|/|w_c|", "accent", "o", "solid"), ("rho_X", "ρ_X (нелинейная, X)", "status.success", "s", "dash"),
                  ("rho_Y", "ρ_Y (нелинейная, Y)", "status.warning", "t", "dash"), ("estimate", "оценка по сжатию", "text.secondary", "d", "dash")]
        for idx, (key, name, colour, sym, dash) in enumerate(series):
            if key in cols:
                fig.add_curve(key, name, lambda lang, name=name: name,
                              lambda key=key: ([r["step"] for r in outer], _lg([_f(r[key]) for r in outer])),
                              lambda key=key: [(r["level"], r["n"], _f(r[key])) for r in outer], colour, sym, dash, index=idx, width=1)
        fig.attach()
        self.outer_figure = fig
        self.inner_level = QComboBox()
        for lv in self.pkg.levels:
            self.inner_level.addItem(f"уровень {lv['level']}: q̄ = {lv['q_bar']:.6g}, {lv['status']}", lv["level"])

        def t_inner(lang):
            return "Внутренний КК-МВИ: lg ρ полушагов выбранного уровня" if lang == "ru" else "Inner KK-VIM: lg ρ of the half-steps"

        def a_inner(lang):
            return ("полушаг уровня (сквозной номер)", "lg ρ") if lang == "ru" else ("half-step of the level (running)", "lg ρ")

        ifig = VKChart(self.session, self.view, f"{self.family.lower()}_inner_history", t_inner, a_inner, (("n", ""), ("s", ""), ("rho", "1")),
                       (("half-step", ""), ("lg", "")))

        def inner_rows():
            level = self.inner_level.currentData()
            rows = self.pkg.history(self.pkg.inner, level) if self.pkg.inner else []
            for k, r in enumerate(rows, start=1):
                r["running"] = k
            return [r for r in rows if np.isfinite(_f(r.get("rho_in")))]

        ifig.add_curve("rho", "ρ_in (следующее направление)", lambda lang: "ρ_in",
                       lambda: ([r["running"] for r in inner_rows()], _lg([_f(r["rho_in"]) for r in inner_rows()])),
                       lambda: [(r["n"], r["s"], _f(r["rho_in"])) for r in inner_rows()], "accent", "o", index=0, width=1)
        ifig.attach()
        self.inner_figure = ifig
        self.inner_level.currentIndexChanged.connect(lambda _: (ifig.redraw(), ifig.tools.rehome()))
        col = QVBoxLayout()
        col.addWidget(fig)
        col.addWidget(ifig)
        self.energy_figure = None
        if "Pi_h [J]" in cols:
            def t_e(lang):
                return ("Энергии R12: Π_h(zⁿ) и убывание замороженной Π_s за шаг МППУ" if lang == "ru"
                        else "R12 energies: Π_h(z^n) and the frozen descent of Π_s per MPPU step")

            def a_e(lang):
                return ("шаг МППУ (сквозной номер)", "значение") if lang == "ru" else ("MPPU step (running)", "value")

            efig = VKChart(self.session, self.view, "r12_energy_history", t_e, a_e, (("level", ""), ("n", ""), ("value", "J")),
                           (("step", ""), ("value", "")))
            efig.add_curve("Pi_h", "Π_h(zⁿ), Дж", lambda lang: "Π_h", lambda: ([r["step"] for r in outer], [_f(r["Pi_h [J]"]) for r in outer]),
                           lambda: [(r["level"], r["n"], _f(r["Pi_h [J]"])) for r in outer], "accent", "o", index=0)
            if "dPi_s_frozen [J]" in cols:
                efig.add_curve("dPi_s", "Π_s(zⁿ⁺¹; Ēⁿ) − Π_s(zⁿ; Ēⁿ) ≤ 0 (C5)", lambda lang: "frozen descent (C5)" if lang == "en" else "спуск Π_s (C5)",
                               lambda: ([r["step"] for r in outer], [_f(r["dPi_s_frozen [J]"]) for r in outer]),
                               lambda: [(r["level"], r["n"], _f(r["dPi_s_frozen [J]"])) for r in outer], "status.warning", "t", "dash", index=1, width=1)
            efig.attach()
            self.energy_figure = efig
            col.addWidget(efig)
        self.tabs.addTab(page(toolbar(labelled("Уровень (внутренний цикл)", self.inner_level)), scrolled(padded(col))), "Итерации")

    # ------------------------------------------------------------------------------------------------ material (R12)
    def _build_material(self):
        doc = self.pkg.doc
        ss, es = self.pkg.value("sigma_s"), self.pkg.value("e_s")
        self.material_level = QComboBox()
        for index in self.field_levels:
            lv = self.pkg.level(index)
            self.material_level.addItem(f"уровень {index}: q̄ = {lv['q_bar']:.6g}, {lv['status']}", index)
        self.material_level.setCurrentIndex(self.material_level.count() - 1)

        def t_m(lang):
            return ("Материал: закон σᵢ(eᵢ) и точки граней уровня" if lang == "ru" else "Material: law σi(ei) and the face points of the level")

        def a_m(lang):
            return ("eᵢ", "σᵢ, МПа") if lang == "ru" else ("e_i", "σ_i, MPa")

        fig = VKChart(self.session, self.view, "r12_material", t_m, a_m, (("e_i", "1"), ("sigma_i", "Pa")), (("e_i", "1"), ("sigma_i", "MPa")))

        def points():
            f = self.pkg.fields(self.material_level.currentData())
            e = np.concatenate([f["e_i_bottom"].ravel(), f["e_i_top"].ravel()])
            s = np.concatenate([f["sigma_i_bottom"].ravel(), f["sigma_i_top"].ravel()])
            return e, s

        def law():
            emax = max(float(points()[0].max()), 3 * es) * 1.05
            e = np.linspace(0.0, emax, 200)
            return e, ss * (1 - np.exp(-e / es))

        fig.add_curve("law", "σᵢ = σ_s(1 − exp(−eᵢ/e_s)) (A12)", lambda lang: "law A12", lambda: (law()[0], law()[1] * 1e-6),
                      lambda: [(float(a), float(b)) for a, b in zip(*law())], "text.secondary", None, "solid", index=0, width=2)
        fig.add_curve("points", "узлы: низ и верх", lambda lang: "nodes: bottom and top" if lang == "en" else "узлы: низ и верх",
                      lambda: (points()[0], points()[1] * 1e-6), lambda: [(float(a), float(b)) for a, b in zip(*points())],
                      "accent", "o", "none", index=1)
        fig.attach()
        self.material_figure = fig
        self.material_level.currentIndexChanged.connect(lambda _: (fig.redraw(), fig.tools.rehome()))
        col = QVBoxLayout()
        col.addWidget(label(f"σ_s = {ss!r} Па, e_s = {es!r}; E₀ = σ_s/e_s. Интенсивность — по полной деформации ε₀ + zκ (OD-R12-1); "
                            f"точки — узлы граней z = ±t/2. {doc['model'].get('thickness', '')}", "secondary", wrap=True))
        col.addWidget(fig)
        self.tabs.addTab(page(toolbar(labelled("Уровень", self.material_level)), scrolled(padded(col))), "Материал")

    # ------------------------------------------------------------------------------------------------ fields
    def _build_fields(self):
        self.level_choice = QComboBox()
        for index in self.field_levels:
            lv = self.pkg.level(index)
            tag = "" if lv["accepted"] else " — ДИАГНОСТИКА"
            self.level_choice.addItem(f"уровень {index}: q̄ = {lv['q_bar']:.6g}, {lv['status']}{tag}", index)
        accepted = [i for i in self.field_levels if self.pkg.level(i)["accepted"]]
        start = accepted[-1] if accepted else self.field_levels[-1]
        self.level_choice.setCurrentIndex(self.field_levels.index(start))
        self.quantity = QComboBox()
        for key in self.pkg.quantities():
            q = vpk.label_of(key)
            self.quantity.addItem(f"{q[0]}, {q[2]}", key)
        view = vpk.LevelView(self.pkg, start)
        self.field = VKField(self.session, view)
        self.publisher = FieldPublisher(self.session, self.field, identity=vpk.identity(self.pkg, start), figure_id=f"{self.family.lower()}_field")
        self.at_y = NodeSelector("y", view.y, view.w.shape[1] // 2)
        self.at_x = NodeSelector("x", view.x, view.w.shape[0] // 2)
        self.sec_x = VKSection(self.session, view, "x")
        self.sec_y = VKSection(self.session, view, "y")
        self.field_note = label("", "secondary", wrap=True)
        for signal in (self.level_choice.currentIndexChanged, self.quantity.currentIndexChanged, self.at_x.spin.valueChanged,
                       self.at_y.spin.valueChanged):
            signal.connect(lambda *_: self.update_fields())
        self.field.nodeSelected.connect(lambda i, j: (self.at_x.set_index(i), self.at_y.set_index(j)))
        col = QVBoxLayout()
        for w in (self.field_note, self.field, self.sec_x, self.sec_y):
            col.addWidget(w)
        bars = QWidget()
        bl = QVBoxLayout(bars)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(0)
        bl.addWidget(toolbar(labelled("Уровень", self.level_choice), labelled("Величина", self.quantity)))
        bl.addWidget(toolbar(labelled("сечение по x при", self.at_y), labelled("по y при", self.at_x)))
        self.tabs.addTab(page(bars, scrolled(padded(col))), "Поля")
        self.update_fields()

    def current_level(self):
        return self.level_choice.currentData()

    def update_fields(self):
        index, key = self.current_level(), self.quantity.currentData()
        try:
            view = vpk.LevelView(self.pkg, index)
        except vpk.PackageError as exc:  # QA F-4: never the field of another level under this label; back to the level shown
            shown = getattr(self.field.outcome, "level", {}).get("level")
            self.level_choice.blockSignals(True)
            self.level_choice.setCurrentIndex(self.level_choice.findData(shown))
            self.level_choice.blockSignals(False)
            QMessageBox.warning(self, "Поле уровня не показано", f"Уровень {index} не показан: {exc}. Показан уровень {shown}.")
            return
        self.field.set_view(view, key)
        self.field.select_node(self.at_x.index(), self.at_y.index())
        self.publisher.info.identity = vpk.identity(self.pkg, index)
        self.sec_x.update_data(view, key, self.at_y.index())
        self.sec_y.update_data(view, key, self.at_x.index())
        lv = self.pkg.level(index)
        self.field_note.setText(f"Уровень {index}: {lv['status']}. " + (
            "Принятый уровень: исследовательский результат RESEARCH / NOT_QUALIFIED." if lv["accepted"] else
            "ДИАГНОСТИКА: уровень не принят (защитный статус), значения не являются результатом расчёта."))
        if hasattr(self, "values_model"):
            self._fill_values()

    # ------------------------------------------------------------------------------------------------ values
    def _build_values(self):
        self.values_rows = []
        keys = self.pkg.quantities()
        self.values_headers = ["i", "j", "x, м", "y, м"] + keys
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
        keys = self.pkg.quantities()
        nx, ny = f["w"].shape
        self.values_rows = [(i, j, float(f["x"][i]), float(f["y"][j]), *(float(f[k][i, j]) for k in keys)) for i in range(nx) for j in range(ny)]
        self.values_model.beginResetModel()
        self.values_model._count = len(self.values_rows)
        self.values_model.endResetModel()
        lv = self.pkg.level(index)
        self.values_note.setText(f"Сохранённые значения уровня {index} ({lv['status']}) в единицах СИ, без пересчёта; файл {lv['files']['fields']}.")

    # ------------------------------------------------------------------------------------------------ export
    def choose_report_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Папка для отчёта")
        if folder:
            self.build_report(Path(folder))

    def build_report(self, folder, lang=None):
        from kkvim_gui.analysis import vk_report

        try:
            return vk_report.build(self, Path(folder), lang or self.session.figure_language)
        except (OSError, vpk.PackageError) as exc:
            QMessageBox.warning(self, "Отчёт не создан", str(exc))
            return None

    def choose_save_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Куда сохранить пакет")
        if folder:
            self.save_package(Path(folder))

    def save_package(self, folder):
        target = Path(folder) / self.pkg.folder.name
        if target.exists():
            QMessageBox.warning(self, "Пакет не сохранён", f"{target} уже существует; выберите другую папку")
            return None
        try:  # QA N-2: the copy is written from the validated bytes, and refused if the files on disk changed since opening
            return self.pkg.write_copy(target)
        except (OSError, vpk.PackageError) as exc:
            QMessageBox.warning(self, "Пакет не сохранён", str(exc))
            return None

    def closeEvent(self, event):
        if self.reference_job is not None:
            self.reference_job.terminate()
            self.reference_job = None
        super().closeEvent(event)


def open_package(session, folder, workspace=None):
    return VKAnalysisWindow(session, vpk.load(folder), workspace)
