"""«МКЭ — элемент Морли»: the window of one live FEM result (GUI-VIM-N16-COMPARISON-01, FEM extension).

Every value comes from a FEM record (``backend.fem_job.fem_record``: computed by ``kkvim_fem_worker`` in its own process,
or read back from a saved FEM package); nothing is computed again here except display conversions (mm, kPa, MPa).

- «Сетка»: the triangles m_x × m_y × 2 with the boundary DOF counts (w at the boundary vertices; dw/dn at the edge
  midpoints constrained for CCCC, free for SSSS);
- «Прогиб»: the vertex DOFs w (a Morley FEM unknown) as a colour field; centre value and the largest |w| over the vertex
  DOFs (never the maximum of the piecewise quadratic);
- «Сечения»: w along y = b/2 and x = a/2 from the vertex DOFs on those mesh lines (even m_x, m_y);
- «Моменты и напряжения»: ELEMENT values (constant per triangle, drawn at the triangle centroids) or RECOVERED vertex values
  (area-weighted average, post-processing; labelled so); sigma and tau on the bottom surface z = +t/2 (the top surface has
  the opposite sign);
- «Значения»: inputs, mesh, boundary DOFs, checks (residual, load, mesh, energy of quadratics), extrema and the timers with
  their definitions.
Exports: CSV of the scalars and the element values, a PDF report, and the package (manifest + arrays) for reopening.
"""

import csv
import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QComboBox, QFileDialog, QMainWindow, QMessageBox, QPushButton, QTabWidget, QVBoxLayout,
                               QWidget)

from kkvim_gui.analysis.results import RowsModel, labelled, padded, page, table_view, toolbar
from kkvim_gui.backend import export, fem_job
from kkvim_gui.widgets.common import Note, fit_to_screen, label
from kkvim_gui.widgets.header import AppHeader, app_icon

TITLE = "МКЭ — элемент Морли (scikit-fem)"
MM = 1e3
QUANTITIES = (  # key, title, unit, scale to the display unit
    ("Mx", "M_x", "Н·м/м", 1.0), ("My", "M_y", "Н·м/м", 1.0), ("Mxy", "M_xy (векторное соглашение L-107)", "Н·м/м", 1.0),
    ("sigma_x_bottom", "σ_x, нижняя поверхность z = +t/2", "МПа", 1e-6),
    ("sigma_y_bottom", "σ_y, нижняя поверхность z = +t/2", "МПа", 1e-6),
    ("tau_xy_bottom", "τ_xy, нижняя поверхность z = +t/2", "МПа", 1e-6),
)
MARK = "МКЭ: независимый эталон (D-015); RESEARCH-наблюдение, не квалификация"


def describe(record):
    i = record["inputs"]
    return (f"{i['supports']}, a = {i['a']!r} m, b = {i['b']!r} m, t = {i['t']!r} m, E = {i['E']!r} Pa, ν = {i['nu']!r}, "
            f"q = {i['q']!r} Pa; сетка МКЭ {i['m_x']} × {i['m_y']} ячеек ({record['mesh']['triangles']} треугольников)")


def scalar_rows(record):
    """(name, value, unit / note) of everything scalar in the record: the «Значения» table and the CSV."""
    i, m, b, c = record["inputs"], record["mesh"], record["boundary"], record["checks"] or {}
    rows = [("Опирание", i["supports"], b["text"]), ("a", i["a"], "m"), ("b", i["b"], "m"), ("t", i["t"], "m"), ("E", i["E"], "Pa"),
            ("ν", i["nu"], ""), ("q", i["q"], "Pa"), ("D = E t³/(12(1−ν²))", record["D"], "N·m"),
            ("Сетка m_x × m_y", f"{m['m_x']} × {m['m_y']}", m["diagonals"]), ("Треугольники", m["triangles"], ""),
            ("Вершины", m["vertices"], ""), ("Рёбра", m["edges"], ""), ("Степени свободы", m["ndofs"], "w в вершинах + dw/dn на рёбрах"),
            ("Свободные степени свободы", m["free_dofs"], ""), ("Ненулевые элементы K", m["nnz_K"], ""),
            ("Граничные вершины / рёбра", f"{b['boundary_vertices']} / {b['boundary_edges']}", ""),
            ("Закреплено w (вершины)", b["constrained_w"], ""), ("Закреплено dw/dn (рёбра)", b["constrained_w_n"], ""),
            ("Свободные граничные dw/dn", b["free_boundary_w_n"], "SSSS: M_n = 0 — естественное условие"),
            ("Граничные условия", b["note"], ""),
            ("w в центре", record["w_centre_m"], "m" if record["w_centre_m"] is not None else record["centre_reason"]),
            ("β = w_c D/(q a⁴)", record["beta_a"], record.get("beta_reason", "")),
            ("max |w| по вершинам", record["w_max_abs_vertex"]["w_m"],
             f"m при x = {record['w_max_abs_vertex']['x']:.6g}, y = {record['w_max_abs_vertex']['y']:.6g}; "
             + record["w_max_abs_vertex"]["definition"])]
    for key, ext in (record["element_extrema"] or {}).items():
        rows.append((f"max |{key}| по элементам", ext["value"], f"центр треугольника x = {ext['x']:.6g}, y = {ext['y']:.6g}"))
    for key, value in c.items():
        rows.append((f"проверка: {key}", value if not isinstance(value, dict) else json.dumps(value), ""))
    for key, value in fem_job.timers(record).items():
        rows.append((f"время: {key}", value, fem_job.TIMER_TEXT.get(key, "")))
    rows.append(("Соглашения", record["conventions"], ""))
    rows.append(("Метод", record["method"], ""))
    rows.append(("Версии", json.dumps(record.get("versions", {})), ""))
    return rows


def csv_text(record):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    buf.write(f"# {fem_job.ROLE}\n# {fem_job.ELEMENT_NOTE}\n")
    w.writerow(("name", "value", "unit_or_note"))
    for name, value, note in scalar_rows(record):
        w.writerow((name, repr(value) if isinstance(value, float) else value, note))
    return buf.getvalue()


class FemResultWindow(QMainWindow):
    """One FEM result (live or reopened)."""

    settingsRequested = Signal()
    helpRequested = Signal()

    def __init__(self, session, record, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowIcon(app_icon())
        self.session, self.record = session, record
        self.setWindowTitle(f"{TITLE} — {record['inputs']['supports']}, {record['inputs']['m_x']}×{record['inputs']['m_y']}")
        central = QWidget()
        central.setObjectName("Page")
        lay = QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.header = AppHeader(session, TITLE, show_badge=True)
        self.header.set_badge(MARK, "RESEARCH", MARK)
        origin = f"открыт из {record['saved_from']}" if record.get("saved_from") else "рассчитан в этом сеансе"
        self.header.set_project(origin)
        self.header.settingsClicked.connect(self.settingsRequested)
        self.header.helpClicked.connect(self.helpRequested)
        lay.addWidget(self.header)
        lay.addWidget(Note(fem_job.ROLE + " " + fem_job.ELEMENT_NOTE, "info"))
        self.save_button = QPushButton("Сохранить пакет МКЭ…")
        self.save_button.clicked.connect(self.choose_package)
        self.csv_button = QPushButton("Таблица CSV…")
        self.csv_button.clicked.connect(self.choose_csv)
        self.pdf_button = QPushButton("Отчёт PDF…")
        self.pdf_button.clicked.connect(self.choose_report)
        lay.addWidget(toolbar(label(describe(record), "secondary"), trailing=(self.save_button, self.csv_button, self.pdf_button)))
        self.tabs = QTabWidget()
        lay.addWidget(self.tabs, 1)
        self.setCentralWidget(central)
        self._mesh_tab()
        self._deflection_tab()
        self._sections_tab()
        self._moments_tab()
        self._values_tab()
        fit_to_screen(self, design=(1280, 900))

    def help_context(self):
        return "results.series"

    # ------------------------------------------------------------------------------------------------ tabs
    def _plot(self, xl, yl, title):
        w = pg.PlotWidget()
        w.setBackground(self.session.tokens.get("surface", "#FFFFFF"))
        w.setTitle(title)
        w.setLabel("bottom", xl)
        w.setLabel("left", yl)
        w.showGrid(x=True, y=True, alpha=0.2)
        return w

    def _mesh_tab(self):
        a = self.record["arrays"]
        p, t = a["p"], a["t"]
        xs, ys = [], []
        for k in range(t.shape[1]):
            for i, j in ((0, 1), (1, 2), (2, 0)):
                xs += [p[0, t[i, k]], p[0, t[j, k]], np.nan]
                ys += [p[1, t[i, k]], p[1, t[j, k]], np.nan]
        self.mesh_plot = self._plot("x, м", "y, м", "Сетка МКЭ: треугольники Морли")
        self.mesh_plot.plot(np.array(xs), np.array(ys), pen=pg.mkPen("#555555", width=1), connect="finite")
        self.mesh_plot.setAspectLocked(True)
        self.mesh_edges = len(xs) // 3
        b = self.record["boundary"]
        text = (f"{self.record['mesh']['triangles']} треугольников, {self.record['mesh']['vertices']} вершин, "
                f"{self.record['mesh']['ndofs']} степеней свободы. Граница: {b['text']}; закреплено w — {b['constrained_w']}, "
                f"dw/dn — {b['constrained_w_n']}, свободных граничных dw/dn — {b['free_boundary_w_n']}. {b['note']}.")
        col = QVBoxLayout()
        col.addWidget(label(text, "secondary", wrap=True))
        col.addWidget(self.mesh_plot, 1)
        self.tabs.addTab(page(toolbar(), padded(col)), "Сетка")

    def _image(self, values, title, unit):
        i = self.record["inputs"]
        w = self._plot("x, м", "y, м", f"{title}, {unit}")
        img = pg.ImageItem(np.asarray(values, dtype=float))
        img.setRect(0.0, 0.0, i["a"], i["b"])
        cmap = pg.colormap.get("viridis")
        img.setColorMap(cmap)
        w.addItem(img)
        bar = pg.ColorBarItem(values=(float(np.nanmin(values)), float(np.nanmax(values))), colorMap=cmap)
        bar.setImageItem(img, insert_in=w.getPlotItem())
        w.setAspectLocked(True)
        return w, img

    def _deflection_tab(self):
        r = self.record
        field = r["arrays"]["field"] * MM
        self.w_plot, self.w_image = self._image(field, "w в вершинах (степени свободы Морли)", "мм")
        wc = r["w_centre_m"]
        mx = r["w_max_abs_vertex"]
        beta = (f"β = {r['beta_a']:.10g}" if r.get("beta_a") is not None else
                "β не определён (q = 0: коэффициент нормирован нагрузкой)")
        text = (f"w в центре = {wc * MM:.9g} мм; {beta}" if wc is not None else r["centre_reason"])
        text += f". max |w| по вершинам = {mx['w_m'] * MM:.9g} мм при x = {mx['x']:.6g} м, y = {mx['y']:.6g} м ({mx['definition']})."
        col = QVBoxLayout()
        col.addWidget(label(text, "secondary", wrap=True))
        col.addWidget(self.w_plot, 1)
        self.tabs.addTab(page(toolbar(), padded(col)), "Прогиб")

    def _sections_tab(self):
        self.sections = fem_job.sections(self.record)
        self.section_plot = self._plot("координата вдоль сечения, м", "w, мм", "Сечения по степеням свободы w в вершинах")
        self.section_plot.addLegend()
        for k, (key, (s, w)) in enumerate(self.sections.items()):
            self.section_plot.plot(s, w * MM, pen=pg.mkPen(("#0072B2", "#D55E00")[k % 2], width=2), symbol="o", symbolSize=4,
                                   name=key)
        col = QVBoxLayout()
        col.addWidget(label("Значения — степени свободы w в вершинах на линиях сетки y = b/2 и x = a/2 (при чётных m_x, m_y); "
                            "между вершинами ничего не интерполируется.", "secondary", wrap=True))
        col.addWidget(self.section_plot, 1)
        self.tabs.addTab(page(toolbar(), padded(col)), "Сечения")

    def _moments_tab(self):
        self.quantity = QComboBox()
        for key, title, unit, _ in QUANTITIES:
            self.quantity.addItem(f"{title}, {unit}", key)
        self.kind = QComboBox()
        self.kind.addItem("По элементам (постоянные в треугольнике) — величина МКЭ", "element")
        self.kind.addItem("Восстановленные в вершинах (среднее по площади) — постобработка", "recovered")
        self.moment_plot = self._plot("x, м", "y, м", "")
        self.moment_plot.setAspectLocked(True)
        self.moment_note = label("", "secondary", wrap=True)
        self.quantity.currentIndexChanged.connect(self.draw_moments)
        self.kind.currentIndexChanged.connect(self.draw_moments)
        col = QVBoxLayout()
        col.addWidget(self.moment_note)
        col.addWidget(self.moment_plot, 1)
        self.tabs.addTab(page(toolbar(labelled("Величина", self.quantity), labelled("Представление", self.kind)), padded(col)),
                         "Моменты и напряжения")
        self.draw_moments()

    def moment_values(self, key=None, kind=None):
        """(values in the display unit, title, unit, kind) of the chosen quantity."""
        key = key or self.quantity.currentData()
        kind = kind or self.kind.currentData()
        _, title, unit, scale = next(q for q in QUANTITIES if q[0] == key)
        a = self.record["arrays"]
        if kind == "element":
            return a["element_" + key] * scale, title, unit, kind
        if key in fem_job.RECOVERED_KEYS:
            return a["recovered_" + key] * scale, title, unit, kind
        # stresses are linear in the moments: recovered sigma from the recovered moments (same post-processing)
        t = self.record["inputs"]["t"]
        z = t / 2.0
        mx, my, mxy = (a["recovered_" + k] for k in ("Mx", "My", "Mxy"))
        values = {"sigma_x_bottom": 12 * mx * z / t ** 3, "sigma_y_bottom": 12 * my * z / t ** 3,
                  "tau_xy_bottom": -12 * mxy * z / t ** 3}[key]
        return values * scale, title, unit, kind

    def draw_moments(self, *_):
        values, title, unit, kind = self.moment_values()
        self.moment_plot.clear()
        self.moment_plot.setTitle(f"{title}, {unit} — {'по элементам' if kind == 'element' else 'восстановленные в вершинах'}")
        if kind == "element":
            a = self.record["arrays"]
            lo, hi = float(values.min()), float(values.max())
            cmap = pg.colormap.get("viridis")
            span = hi - lo if hi > lo else 1.0
            brushes = [pg.mkBrush(cmap.map((v - lo) / span, mode="qcolor")) for v in values]
            n = self.record["inputs"]["m_x"]
            size = max(2.0, 360.0 / n)
            self.moment_plot.addItem(pg.ScatterPlotItem(a["element_cx"], a["element_cy"], brush=brushes, pen=None, size=size,
                                                        symbol="s"))
            self.moment_note.setText(f"Значения МКЭ постоянны в каждом треугольнике и показаны в центрах треугольников; "
                                     f"min = {lo:.6g}, max = {hi:.6g} {unit}. {fem_job.ELEMENT_NOTE}")
        else:
            i = self.record["inputs"]
            img = pg.ImageItem(np.asarray(values, dtype=float))
            img.setRect(0.0, 0.0, i["a"], i["b"])
            img.setColorMap(pg.colormap.get("viridis"))
            self.moment_plot.addItem(img)
            self.moment_note.setText(f"Восстановленные значения (среднее по площади треугольников у вершины): постобработка, "
                                     f"не неизвестные МКЭ; min = {np.nanmin(values):.6g}, max = {np.nanmax(values):.6g} {unit}.")

    def _values_tab(self):
        self.value_rows = scalar_rows(self.record)
        self.values_model = RowsModel(("Величина", "Значение", "Единица / примечание"), len(self.value_rows),
                                      lambda r: self.value_rows[r], digits=12)
        view = table_view(self.values_model)
        col = QVBoxLayout()
        col.addWidget(view, 1)
        self.tabs.addTab(page(toolbar(), padded(col)), "Значения")

    # ------------------------------------------------------------------------------------------------ export
    def save_csv(self, path):
        Path(path).write_text(csv_text(self.record), encoding="utf-8")
        return Path(path)

    def choose_csv(self):
        path, _ = QFileDialog.getSaveFileName(self, "Таблица МКЭ", "fem_values.csv", "CSV (*.csv)")
        if path:
            self.save_csv(path)

    def save_package(self, folder):
        return fem_job.save_package(self.record, folder)

    def choose_package(self):
        folder = QFileDialog.getExistingDirectory(self, "Папка для пакета МКЭ")
        if folder:
            try:
                target = export.allocate_folder(Path(folder), f"kkvim_fem_{time.strftime('%Y%m%d_%H%M%S')}")
                self.save_package(target)
            except OSError as exc:
                QMessageBox.warning(self, "Пакет не сохранён", str(exc))

    def choose_report(self):
        folder = QFileDialog.getExistingDirectory(self, "Папка для отчёта")
        if folder:
            self.build_report(Path(folder))

    def build_report(self, parent):
        return build_report([self.record], parent, self, widgets={"mesh": self.mesh_plot})


def field_spec(record, values, title, unit, lang="ru"):
    from kkvim_gui.figures import publication as pub

    i = record["inputs"]
    return pub.FieldSpec(title=title, x_label="x, м", y_label="y, м", colorbar_label=unit,
                         x=tuple(np.linspace(0.0, i["a"], i["m_x"] + 1)), y=tuple(np.linspace(0.0, i["b"], i["m_y"] + 1)),
                         values=np.asarray(values, dtype=float), marks=(MARK,), lang=lang)


def build_report(records, parent, owner=None, widgets=None, extra_xy=(), title="Независимый МКЭ (элемент Морли)"):
    """A PDF report of FEM records: fields, sections, scalar tables, CSV files and a manifest with SHA-256."""
    from kkvim_gui.figures import publication as pub
    from kkvim_gui.figures.report_pdf import PdfReport

    try:
        folder = export.allocate_folder(Path(parent), f"fem_report_{time.strftime('%Y%m%d_%H%M%S')}")
        (folder / "figures").mkdir()
        report = PdfReport(folder / "report.pdf", title, f"{len(records)} расчётов МКЭ", [MARK],
                           meta={"kind": "kkvim-fem", "count": len(records)})
        report.heading("1. Метод и роль")
        report.paragraph(fem_job.ROLE)
        report.paragraph(fem_job.ELEMENT_NOTE)
        for widget_name, widget in (widgets or {}).items():
            widget.grab().save(str(folder / "figures" / f"{widget_name}.png"))
        for spec, name, caption in extra_xy:
            pub.save(spec, folder / "figures" / f"{name}.png")
            report.figure(spec, caption)
        for n, rec in enumerate(records, start=1):
            report.heading(f"{n + 1}. {describe(rec)}")
            spec = field_spec(rec, rec["arrays"]["field"] * MM, "w в вершинах (степени свободы Морли)", "мм")
            pub.save(spec, folder / "figures" / f"fem_{n}_w.png")
            report.figure(spec, "Прогиб: степени свободы w в вершинах.")
            spec = field_spec(rec, rec["arrays"]["recovered_Mx"], "M_x, восстановленные в вершинах (постобработка)", "Н·м/м")
            pub.save(spec, folder / "figures" / f"fem_{n}_Mx_recovered.png")
            report.figure(spec, "M_x: восстановленные значения (среднее по площади постоянных значений треугольников).")
            secs = fem_job.sections(rec)
            if secs:
                xy = pub.XYSpec(title="Сечения w по вершинам", x_label="координата, м", y_label="w, мм",
                                series=tuple(pub.Series(k, tuple(s), tuple(w * MM),
                                                        pub.CurveStyle(colour=pub.OKABE_ITO[j], width=1.2, marker="o"))
                                             for j, (k, (s, w)) in enumerate(secs.items())), marks=(MARK,), lang="ru")
                pub.save(xy, folder / "figures" / f"fem_{n}_sections.png")
                report.figure(xy, "Сечения y = b/2 и x = a/2 по степеням свободы w в вершинах.")
            rows = [(name, "—" if v is None else (f"{v:.10g}" if isinstance(v, float) else str(v)), note[:90])
                    for name, v, note in scalar_rows(rec)]
            report.table(("Величина", "Значение", "Единица / примечание"), rows, size=6.0)
            (folder / f"fem_{n}_values.csv").write_text(csv_text(rec), encoding="utf-8")
            fem_job.save_package(rec, folder / f"fem_{n}_package")
        report.close()
        files = sorted(p for p in folder.rglob("*") if p.is_file())
        manifest = {"kind": "kkvim-fem-report/1", "records": [fem_job.plain(r) for r in records],
                    "files": {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
        (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    except OSError as exc:
        if owner is not None:
            QMessageBox.warning(owner, "Отчёт не создан", str(exc))
        return None
    return {"folder": folder, "pdf": folder / "report.pdf", "manifest": folder / "manifest.json"}
