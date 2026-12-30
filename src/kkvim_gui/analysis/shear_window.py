"""Analysis window of a saved R8/R9 package (Uflyand–Mindlin FSDT / Reddy TSDT; D-072). RESEARCH_ONLY / NOT_QUALIFIED.

Everything is read from the package (``backend.shear_package``); nothing is recomputed here. Tabs:

- «Обзор»: model, scheme, method, status and warnings, the numerical policy with the status of every number, the start, the
  two-grid estimate, the limitations;
- «Поля»: the colour field of w, psi_x, psi_y, moments, shear forces (R9: also P, R), stresses on the faces and tau at z = 0 (two
  labelled methods), with the sections along x and y through the chosen node (Snap, stored values, CSV, publication figure);
- «По толщине»: sigma_x, sigma_y, tau_xy and tau_xz, tau_yz (kinematic and 3D equilibrium) over z at the chosen node;
- «Итерации»: the changes per full cycle and the condition number of every half-step (main grid and, if any, the grid 2n);
- «Эталоны»: ``kkvim_reference.shear_full2d`` on the saved files in its own process: KK-VIM error vs the 2D solution of the same
  scheme, mesh error vs Navier/Ritz, model error vs 3D, shear effect vs Kirchhoff — recorded numbers, no PASS/FAIL;
- «Значения»: all stored node values.
A package with a protective status has no numerical result: only «Обзор» and «Итерации» are shown, marked accordingly.
"""

import shutil
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import QComboBox, QFileDialog, QMainWindow, QMessageBox, QPushButton, QTabWidget, QVBoxLayout, QWidget

from kkvim_gui.analysis.plot_tools import FIGURE_MIN_HEIGHT, ChartInfo, ChartTools, Curve, FieldPublisher, default_style, outcome_identity, outcome_meta, relabel_legend
from kkvim_gui.analysis.results import (Figure, FieldFigure, NodeSelector, RowsModel, expander, fmt, labelled, padded, page, scrolled,
                                     table_view, toolbar)
from kkvim_gui.backend import shear_job as sj
from kkvim_gui.backend import shear_package as spk
from kkvim_gui.widgets.common import FigureLanguageSwitch, fit_to_screen, label

TITLE = "КК-ВИМ — теории со сдвигом (R8/R9), анализ"
BANNER = ("R8/R9, исследовательская реализация (D-072): RESEARCH_ONLY / NOT_QUALIFIED. КК-МВИ для трёх полей (w, ψx, ψy) — расширение "
          "проекта (OD-C1, Q-R89-1 открыт). MAX_HALFSTEPS означает, что сделано s_max полушагов без утверждённого критерия остановки "
          "(ε_E, ε_w — NOT_SET); это не сходимость и не квалификация. CONVERGED возможен только с критериями, заданными "
          "пользователем (USER_SUPPLIED): это не утверждённые критерии и не квалификация.")
MM = 1e3


def _lg(values):
    v = np.asarray([np.nan if x is None or isinstance(x, str) else x for x in values], dtype=float)
    out = np.full(v.shape, np.nan)
    good = np.isfinite(v) & (v > 0)
    out[good] = np.log10(v[good])
    return out


def show_marks(figure, lang):
    figure.mark.setText(" · ".join(spk.figure_marks(figure.outcome, lang)))
    figure.mark.setVisible(True)


def shear_tools(figure, figure_id, curves, columns, axes):
    o = figure.outcome
    info = ChartInfo(figure_id, figure.texts, axes, columns, lambda lang: spk.figure_marks(figure.outcome, lang), False,
                     outcome_identity(o), outcome_meta(o))
    figure.tools = ChartTools(figure.session, figure, figure.plot, figure.title, info, curves)
    return figure.tools


class PackageView:
    """The package as an 'outcome' (marks and identity of X–Y graphs), also without a numerical result."""

    def __init__(self, pkg):
        from types import SimpleNamespace

        doc = pkg.doc
        self.pkg = pkg
        self.is_error = not pkg.has_result
        self.is_demo = False
        self.diagnostic_only = not pkg.has_result
        self.mark = None
        self.solver = f"КК-ВИМ {spk.SHORT[doc['theory']]}: N = {doc['input']['N']}"
        self.origin = "kkvim"
        self.status = doc["status"]
        self.field_role = "research" if pkg.has_result else None
        self.s = doc["s"]
        self.request = SimpleNamespace(supports=doc["input"]["bc"], N=doc["input"]["N"], n_x=pkg.value("nx"), n_y=pkg.value("ny"),
                                       q=pkg.value("q"), t=pkg.t)


class ShearChart(Figure):
    """An X–Y graph with its own texts (RU/EN) and the chart tools of P5–P8."""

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
        item = self.plot.plot(pen=pen, symbol=symbol, symbolSize=6, symbolBrush=t.get(colour, colour), name=name)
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
        self.tools = shear_tools(self, self.figure_id, self.curves, self.columns, lambda: self.axis_units)
        return self.tools


class ShearField(FieldFigure):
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
        return spk.display_values(self.outcome.pkg, key)

    def set_key(self, key):
        self.key = key
        self.quantity = key
        self.update_image()
        self.retranslate()

    def field_texts(self, lang):
        q = spk.QUANTITIES[self.key]
        name = q[0] if lang == "ru" else q[1]
        theory = spk.NAMES[self.outcome.pkg.theory][0 if lang == "ru" else 1]
        return (f"{name}: {theory}, {self.outcome.pkg.doc['input']['bc']}", f"{name.split(' (')[0]}, {q[3]}")

    def extra_marks(self, lang):
        return spk.figure_marks(self.outcome, lang)

    def extra_meta(self):
        q = spk.QUANTITIES[self.key]
        return {"quantity": self.key, "unit": q[3], "theory": self.outcome.pkg.theory, "status": self.outcome.status, "r8_r9": spk.MARK}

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


class ShearSection(Figure):
    def __init__(self, session, view, direction, parent=None):
        super().__init__(session, view, "field.w.title", parent=parent)
        self.direction, self.key, self.index = direction, "w", view.w.shape[1 if direction == "x" else 0] // 2
        t = session.tokens
        self.curve = self.plot.plot(pen=pg.mkPen(t["accent"], width=2), symbol="o", symbolSize=4, symbolBrush=t["accent"])
        self.setMinimumHeight(FIGURE_MIN_HEIGHT)
        self.tools = shear_tools(self, f"shear_section_{direction}", self.curves, self.columns_of(),
                                 lambda: ((self.direction, "m"), (self.key, spk.QUANTITIES[self.key][3])))
        self.update_data()

    def columns_of(self):
        return ((self.direction, "m"), (self.key, spk.QUANTITIES[getattr(self, "key", "w")][2]))

    def curves(self):
        return [Curve("shear", self.curve, spk.QUANTITIES[self.key][0], lambda lang: spk.QUANTITIES[self.key][0 if lang == "ru" else 1],
                      self.rows, default_style(0, "solid", "o"))]

    def line(self):
        pkg = self.outcome.pkg
        values, raw = spk.display_values(pkg, self.key), pkg.values(self.key)
        if self.direction == "x":
            return self.outcome.x, values[:, self.index], raw[:, self.index]
        return self.outcome.y, values[self.index, :], raw[self.index, :]

    def rows(self):
        coords, _, raw = self.line()
        return [(float(c), float(v)) for c, v in zip(coords, raw)]

    def texts(self, lang):
        q = spk.QUANTITIES[getattr(self, "key", "w")]
        idx = getattr(self, "index", 0)
        view = self.outcome
        if getattr(self, "direction", "x") == "x":
            at, axis = f"y = {float(view.y[idx]):.6g} m", "x, m"
        else:
            at, axis = f"x = {float(view.x[idx]):.6g} m", "y, m"
        name = q[0] if lang == "ru" else q[1]
        return (f"{name}: {'сечение' if lang == 'ru' else 'section'} {at}", axis, f"{name.split(' (')[0]}, {q[3]}")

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

    def update_data(self, key=None, index=None):
        if key is not None:
            self.key = key
        if index is not None:
            self.index = index
        coords, values, _ = self.line()
        self.curve.setData(np.asarray(coords, dtype=float), np.asarray(values, dtype=float))
        self.tools.info.columns = self.columns_of()
        self.retranslate()
        self.tools.rehome()


class ShearAnalysisWindow(QMainWindow):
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
        note = BANNER if pkg.has_result else BANNER + f" Этот пакет — защитная остановка {doc['status']}: числового " \
            "результата нет, показаны только статус и история."
        execution = ("success", f"пакет сохранён · {doc['status']}, s = {doc['s']}") if pkg.has_result else \
            ("error", f"защитная остановка {doc['status']}: числового результата нет")
        self.model_header = ModelHeader(self, session, "КК-ВИМ: анализ R8/R9", f"{spk.NAMES[doc['theory']][0]} · {pkg.folder.name}",
                                        "КК-МВИ R8/R9, исследовательская реализация (D-072)", execution, doc["application_status"],
                                        note, protective=not pkg.has_result)
        self.banner = self.model_header.banner
        lay.addWidget(self.model_header)
        self.report_button = QPushButton("Отчёт…")
        self.report_button.setToolTip("Полный отчёт: PDF, рисунки, таблицы и манифест с SHA-256")
        self.report_button.clicked.connect(self.choose_report_folder)
        self.save_button = QPushButton("Сохранить пакет…")
        self.save_button.setToolTip("Копия папки сохранённого расчёта (файлы без изменений)")
        self.save_button.clicked.connect(self.choose_save_folder)
        lay.addWidget(toolbar(label(spk.identity(pkg), "secondary"), trailing=(FigureLanguageSwitch(session), self.report_button, self.save_button)))
        self.tabs = QTabWidget()
        lay.addWidget(self.tabs, 1)
        self.setCentralWidget(central)
        self._build_overview()
        if pkg.has_result:
            self.fview = spk.FieldView(pkg)
            self._build_fields()
            self._build_profiles()
        self._build_iterations()
        if pkg.has_result:
            self._build_references()
            self._build_values()
        fit_to_screen(self)

    def export_base(self):
        return f"shear_{self.pkg.folder.name}"

    # -------------------------------------------------------------------------------------------------------- overview
    def _build_overview(self):
        doc = self.pkg.doc
        col = QVBoxLayout()
        r = doc.get("result") or {}
        rows = [("Теория", doc["theory_name"]), ("Модель", doc["model"]), ("Схема", doc["scheme"]), ("Метод", doc["method"]),
                ("Статус", doc["status"]), ("Полушагов s", doc["s"]), ("Пояснение", doc.get("detail") or r.get("label") or "—"),
                ("Предупреждения", ", ".join(doc.get("warnings", [])) or "—"), ("Научный статус", doc["application_status"]),
                ("Решение", doc["decision"]), ("Старт", f"{doc['start'].get('kind')}: {doc['start'].get('compatibility', '—')}")]
        for key, title in (("w_centre", "w в центре, м"), ("w_bar_centre", "w̄ = wD/(qa⁴) в центре"), ("w_max_abs", "max|w|, м"),
                           ("M_bar_x_centre", "M̄x = Mx/(qa²) в центре"), ("Q_bar_x_max_abs", "max|Q̄x| = max|Qx|/(qa)"),
                           ("rel_dPi_cycle", "изменение Π за последний цикл (отн.)"), ("rel_dw_cycle", "изменение w за последний цикл (отн.)"),
                           ("max_cond_orth", "max cond ортонормированной матрицы полушага")):
            if r.get(key) is not None:
                rows.append((title, fmt(r[key], 10)))
        sg = doc.get("second_grid")
        if sg:
            rows.append(("Сетка 2n", f"{sg['nx']} × {sg['ny']}, {sg['status']}, s = {sg['s']}"))
            if sg.get("richardson_w_bar_centre") is not None:
                rows += [("w̄ на сетке 2n", fmt(sg["w_bar_centre"], 10)), ("w̄ по Ричардсону (порядок 2)", fmt(sg["richardson_w_bar_centre"], 10)),
                         ("Оценка ошибки дискретизации (отн.)", fmt(sg["estimate_relative"], 4))]
        self.summary_model = RowsModel(("Параметр", "Значение"), len(rows), lambda k: rows[k])
        col.addWidget(label("Расчёт", "cardTitle"))
        col.addWidget(self._fixed(table_view(self.summary_model), len(rows)))
        inp = doc["input"]
        irows = [(k, f"{v['value']!r} {v['unit']}" if isinstance(v, dict) else str(v)) for k, v in inp.items()]
        irows += [(k, f"{v['value']} {v['unit']} — {v['definition']}") for k, v in doc.get("derived", {}).items()]
        self.input_model = RowsModel(("Вход и производные", "Значение"), len(irows), lambda k: irows[k])
        col.addWidget(self._fixed(table_view(self.input_model), len(irows)))
        policy = doc["numerical_policy"]
        prow = [(k, v.get("value"), v.get("status"), v.get("source")) for k, v in policy.items() if isinstance(v, dict)]
        self.policy_model = RowsModel(("Параметр", "Значение", "Статус", "Источник"), len(prow), lambda k: prow[k])
        col.addWidget(label("Численная политика", "cardTitle"))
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

    # ---------------------------------------------------------------------------------------------------------- fields
    def _build_fields(self):
        self.quantity = QComboBox()
        for key, q in self.pkg.quantities().items():
            self.quantity.addItem(f"{q[0]}, {q[3]}", key)
        self.field = ShearField(self.session, self.fview)
        self.publisher = FieldPublisher(self.session, self.field, identity=spk.identity(self.pkg), figure_id="shear_field")
        self.at_y = NodeSelector("y", self.fview.y, self.fview.w.shape[1] // 2)
        self.at_x = NodeSelector("x", self.fview.x, self.fview.w.shape[0] // 2)
        self.sec_x = ShearSection(self.session, self.fview, "x")
        self.sec_y = ShearSection(self.session, self.fview, "y")
        self.field_note = label("", "secondary", wrap=True)
        for signal in (self.quantity.currentIndexChanged, self.at_x.spin.valueChanged, self.at_y.spin.valueChanged):
            signal.connect(lambda *_: self.update_fields())
        self.field.nodeSelected.connect(lambda i, j: (self.at_x.set_index(i), self.at_y.set_index(j)))
        col = QVBoxLayout()
        # the explanation of the shown values (cells to nodes, the two tau at z = 0): collapsed above the field; the status itself is
        # in the header, in the strip and on every figure
        self.field_note_button, note_box = expander("Пояснения к величинам поля", self.field_note)
        for w in (note_box, self.field, self.sec_x, self.sec_y):
            col.addWidget(w)
        bar1 = toolbar(labelled("Величина", self.quantity))
        bar2 = toolbar(labelled("сечение по x при", self.at_y), labelled("по y при", self.at_x))
        bars = QWidget()
        bl = QVBoxLayout(bars)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(0)
        bl.addWidget(bar1)
        bl.addWidget(bar2)
        self.tabs.addTab(page(bars, scrolled(padded(col))), "Поля")
        self.update_fields()

    def update_fields(self):
        key = self.quantity.currentData()
        self.field.set_key(key)
        self.field.select_node(self.at_x.index(), self.at_y.index())
        self.sec_x.update_data(key, self.at_y.index())
        self.sec_y.update_data(key, self.at_x.index())
        note = (f"{self.pkg.doc['status']}: исследовательский результат {self.pkg.doc['application_status']}. Величины с ячеек схемы "
                "перенесены в узлы (среднее, линейная экстраполяция на краях). τ при z = 0: «кинематика» и «равновесие 3D» — две разные "
                "величины (R8r 3.7, R9-13).")
        self.field_note.setText(note)
        if hasattr(self, "profile_figure"):
            self.update_profiles()

    # -------------------------------------------------------------------------------------------------------- profiles
    def _build_profiles(self):
        f = self.pkg.fields()
        z = f["z"]

        def title(lang):
            i, j = self.at_x.index(), self.at_y.index()
            node = f"x = {self.fview.x[i]:.4g} m, y = {self.fview.y[j]:.4g} m"
            return (f"Распределения по толщине в узле {node}" if lang == "ru" else f"Through-thickness distributions at {node}")

        def axes(lang):
            return ("z, мм (вниз)", "напряжение, МПа") if lang == "ru" else ("z, mm (downward)", "stress, MPa")

        fig = ShearChart(self.session, self.view, "shear_profiles", title, axes, (("z", "m"), ("value", "Pa")), (("z", "mm"), ("stress", "MPa")))
        colours = ("accent", "status.success", "status.warning", "status.error", "text.secondary", "accent", "status.success")
        for k, (key, (ru, en)) in enumerate(spk.PROFILES.items()):
            dash = "dash" if "equilibrium" in key else "solid"

            def xy(key=key):
                p = f["profile_" + key][self.at_x.index(), self.at_y.index()]
                return z * MM, p * 1e-6

            def rows(key=key):
                p = f["profile_" + key][self.at_x.index(), self.at_y.index()]
                return [(float(a), float(b)) for a, b in zip(z, p)]

            fig.add_curve(key, ru, lambda lang, ru=ru, en=en: ru if lang == "ru" else en, xy, rows, colours[k], "o", dash, index=k, width=2)
        fig.attach()
        self.profile_figure = fig
        col = QVBoxLayout()
        col.addWidget(label("Узел выбирается на вкладке «Поля» (щелчок по полю или номера узлов). z направлена вниз, верх z = −t/2. "
                            "Кинематика: τ = Q/(κ²t) (R8, постоянно по z) или G(1 − 4z²/t²)γ (R9); равновесие 3D: интегрирование "
                            "уравнений равновесия по z от верхней грани.", "secondary", wrap=True))
        col.addWidget(fig)
        self.tabs.addTab(page(None, scrolled(padded(col))), "По толщине")

    def update_profiles(self):
        self.profile_figure.redraw()
        self.profile_figure.retranslate()
        self.profile_figure.tools.rehome()

    # ------------------------------------------------------------------------------------------------------ iterations
    def _build_iterations(self):
        rows = self.pkg.history_rows

        def series(phase, key):
            sel = [r for r in rows if r["phase"] == phase and r.get("visible") not in (False,)]
            return [r["s"] for r in sel], _lg([r.get(key) for r in sel]), [(r["s"], r.get(key)) for r in sel]

        def title(lang):
            return "КК-МВИ: изменения за полный цикл (s, s − 2)" if lang == "ru" else "KK-VIM: changes per full cycle (s, s - 2)"

        def axes(lang):
            return ("полушаг s", "lg") if lang == "ru" else ("half-step s", "lg")

        fig = ShearChart(self.session, self.view, "shear_history", title, axes, (("s", ""), ("value", "1")), (("s", ""), ("lg", "")))
        spec = (("main", "rel_dPi_cycle", "|ΔΠ|/|Π| за цикл", "accent", "o", "solid"), ("main", "rel_dw_cycle", "max|Δw|/max|w| за цикл", "status.success", "s", "dash"),
                ("second_grid", "rel_dPi_cycle", "|ΔΠ|/|Π|, сетка 2n", "status.warning", "t", "solid"),
                ("second_grid", "rel_dw_cycle", "max|Δw|/max|w|, сетка 2n", "status.error", "x", "dash"))
        for k, (phase, key, name, colour, sym, dash) in enumerate(spec):
            if not any(r["phase"] == phase for r in rows):
                continue
            fig.add_curve(f"{phase}_{key}", name, lambda lang, name=name: name, lambda phase=phase, key=key: series(phase, key)[:2],
                          lambda phase=phase, key=key: series(phase, key)[2], colour, sym, dash, index=k)
        fig.attach()
        self.history_figure = fig

        def t2(lang):
            return "Обусловленность ортонормированной матрицы полушага" if lang == "ru" else "Condition of the orthonormalised half-step matrix"

        cfig = ShearChart(self.session, self.view, "shear_cond", t2, lambda lang: (("полушаг s", "lg cond") if lang == "ru" else ("half-step s", "lg cond")),
                          (("s", ""), ("cond", "1")), (("s", ""), ("lg", "")))
        for k, phase in enumerate(("main", "second_grid")):
            if any(r["phase"] == phase for r in rows):
                cfig.add_curve(phase, f"cond ({'сетка n' if phase == 'main' else 'сетка 2n'})", lambda lang, phase=phase: phase,
                               lambda phase=phase: series(phase, "cond_orth")[:2], lambda phase=phase: series(phase, "cond_orth")[2],
                               "accent" if phase == "main" else "status.warning", "o", "solid", index=k)
        cfig.attach()
        self.cond_figure = cfig
        heads = ("фаза", "s", "направление", "Π", "оценка округления", "δ_s", "ΔΠ к s − 1", "граница роста", "|ΔΠ|/|Π| цикла",
                 "Δw цикла", "cond", "w в центре")
        keys = ("phase", "s", "direction", "Pi", "delta_eval", "delta_s", "dPi_prev", "increase_bound", "rel_dPi_cycle", "rel_dw_cycle",
                "cond_orth", "w_centre")
        self.history_model = RowsModel(heads, len(rows), lambda k: tuple(rows[k].get(c) for c in keys), digits=8)
        col = QVBoxLayout()
        col.addWidget(fig)
        col.addWidget(cfig)
        col.addWidget(label("История всех полушагов (history.csv). Рост энергии выше границы R8r 6.5 — остановка ERROR_ENERGY_INCREASE.",
                            "secondary", wrap=True))
        tv = table_view(self.history_model)
        tv.setMinimumHeight(260)
        col.addWidget(tv)
        self.tabs.addTab(page(None, scrolled(padded(col))), "Итерации")

    # ------------------------------------------------------------------------------------------------------ references
    def _build_references(self):
        self.reference_button = QPushButton("Вычислить эталоны (отдельный процесс)")
        self.reference_button.setToolTip("kkvim_reference.shear_full2d: 2D той же схемы, Навье (SSH) или Ритц (CC), 3D (SSH), Кирхгоф")
        self.reference_button.clicked.connect(self.start_reference)
        self.reference_info = label("Эталоны не запрошены.", "secondary", wrap=True)
        self.reference_rows = []
        self.reference_model = RowsModel(("Величина", "Значение", "Источник"), 0, lambda k: self.reference_rows[k], digits=10)
        tv = table_view(self.reference_model)
        tv.setMinimumHeight(420)
        col = QVBoxLayout()
        col.addWidget(self.reference_info)
        col.addWidget(tv)
        self.tabs.addTab(page(toolbar(self.reference_button), scrolled(padded(col))), "Эталоны")

    def start_reference(self):
        # A package without a numerical result (protective stop) is diagnostic: no reference process is started and nothing is
        # compared, also when the method is called directly (its reference tab is not built).
        if self.reference_job is not None or not self.pkg.has_result:
            return
        out = self.workspace / f"reference_shear_{self.pkg.folder.name}.json"
        try:
            self.workspace.mkdir(parents=True, exist_ok=True)
            self.reference_job = sj.ReferenceJob(self.pkg.folder, out)
        except OSError as exc:
            self.reference_info.setText(f"Эталоны не запущены: {exc}")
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
            self.reference_info.setText(f"Эталоны не получены (код {record.get('exit_code')}): {record.get('stderr', '')[-400:]}")
            return
        self.set_reference(record["data"])

    def set_reference(self, data):
        self.reference = data
        sep = data["separation"]
        rows = [("w̄ КК-МВИ (пакет)", data["kkvim"]["w_bar_centre"], f"N = {data['N']}, s = {data['s']}, {data['status']}"),
                ("w̄ 2D той же схемы", data["full2d"]["w_bar_centre"], "kkvim_reference.shear_full2d (не независим от схемы)"),
                ("max отн. разность поля w (КК-МВИ − 2D)", data["full2d"]["field_max_relative_difference"], "той же сетки"),
                ("w̄ теории (континуум)", data["continuum"]["w_bar_centre"], data["continuum"]["source"]),
                ("w̄ 3D", data["three_d"]["w_bar_centre"], data["three_d"].get("source") or data["three_d"].get("reason")),
                ("w̄ Кирхгофа", data["kirchhoff"]["w_bar_centre"], data["kirchhoff"]["source"]),
                ("ошибка КК-МВИ (N, s) против 2D", sep["kkvim_error"], "та же сетка, та же схема"),
                ("ошибка сетки: 2D против континуума", sep["mesh_error"], "схема против решения теории"),
                ("ошибка модели: континуум против 3D", sep["model_error"], "только SSH, a/t в [2, 20]"),
                ("эффект сдвига: теория против Кирхгофа", sep["shear_effect"], "SSSS / CCCC")]
        if "two_grid" in data:
            tg = data["two_grid"]
            rows += [("w̄ по Ричардсону (n, 2n)", tg["richardson_w_bar_centre"], "оценка с порядком 2"),
                     ("Ричардсон против континуума", tg["richardson_vs_continuum"], "содержит ошибку КК-МВИ N"),
                     ("сетка n против континуума", tg["coarse_vs_continuum"], "")]
        self.reference_rows = rows
        self.reference_model.beginResetModel()
        self.reference_model._count = len(rows)
        self.reference_model.endResetModel()
        self.reference_info.setText("Эталоны получены. Числа записаны как наблюдения; критерии сравнения OD-C10 не утверждены (D-072.2). "
                                    "Опубликованные таблицы (L-040, L-042) — только информативно.")

    # ---------------------------------------------------------------------------------------------------------- values
    def _build_values(self):
        f = self.pkg.fields()
        keys = list(self.pkg.quantities())
        nx, ny = f["w"].shape
        vals = {k: self.pkg.values(k) for k in keys}
        self.values_rows = [(i, j, float(f["x"][i]), float(f["y"][j]), *(float(vals[k][i, j]) for k in keys)) for i in range(nx) for j in range(ny)]
        self.values_model = RowsModel(["i", "j", "x, м", "y, м"] + [f"{k}, {spk.QUANTITIES[k][2]}" for k in keys], len(self.values_rows),
                                      lambda r: self.values_rows[r], digits=10)
        col = QVBoxLayout()
        col.addWidget(label("Сохранённые значения в узлах (fields.npz) в единицах СИ, без пересчёта.", "secondary", wrap=True))
        tv = table_view(self.values_model)
        col.addWidget(tv, 1)
        self.tabs.addTab(page(None, padded(col)), "Значения")

    # ---------------------------------------------------------------------------------------------------------- export
    def choose_report_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Папка для отчёта")
        if folder:
            self.build_report(Path(folder))

    def build_report(self, folder, lang=None):
        from kkvim_gui.analysis import shear_report

        try:
            return shear_report.build(self, Path(folder), lang or self.session.figure_language)
        except OSError as exc:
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
        shutil.copytree(self.pkg.folder, target)
        return target

    def closeEvent(self, event):
        if self.reference_job is not None:
            self.reference_job.terminate()
            self.reference_job = None
        super().closeEvent(event)


def open_package(session, folder, workspace=None):
    return ShearAnalysisWindow(session, spk.load(folder), workspace)
