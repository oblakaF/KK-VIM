"""Direct comparison of Kirchhoff–Love, Uflyand–Mindlin (R8) and Reddy (R9) for one equivalent admissible case (D-072).

The three packages are read from their folders (nothing recomputed): the existing Kirchhoff package of ``run`` (SSSS) or
``run-cccc-n1`` (CCCC), and the R8 and R9 packages of the same a, b, t, E, nu, q, grid and support (SSH <-> SSSS, CC <-> CCCC).
Shown: the centre deflection and w_bar = w D/(q a^4) of each, the ratio to Kirchhoff, and w along the middle line y = b/2. The
comparison of TSDT with FSDT(5/6) checks the O((t/a)^2) limit, it is not a mutual check of accuracy (OD-R9-5); each model keeps
its own status (Kirchhoff CCCC N = 1: FIXED_HALF_STEPS_RESEARCH of D-061, 8 half-steps).
"""

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QMainWindow, QVBoxLayout, QWidget

from kkvim_gui.analysis.results import RowsModel, padded, scrolled, table_view
from kkvim_gui.analysis.shear_window import PackageView, ShearChart
from kkvim_gui.backend import shear_package as spk
from kkvim_gui.widgets.common import fit_to_screen, label

TITLE = "КК-ВИМ — сравнение теорий: Кирхгоф, Уфлянд–Миндлин, Редди"
NOTE = ("Сравнение одного допустимого случая тремя моделями. Кирхгоф — существующий решатель (SSSS: run; CCCC: run-cccc-n1, 8 полушагов, "
        "D-061); R8 и R9 — RESEARCH_ONLY / NOT_QUALIFIED (D-072). Сравнение TSDT с FSDT(5/6) — проверка предела O((t/a)²), не взаимная "
        "проверка точности (OD-R9-5). Разности сеточных решений включают ошибки дискретизации и метода каждой модели.")


class ComparisonWindow(QMainWindow):
    settingsRequested = Signal()
    helpRequested = Signal()

    def __init__(self, session, kirchhoff_folder, fsdt_folder, tsdt_folder, parent=None):
        super().__init__(parent)
        self.session = session
        self.setWindowTitle(TITLE)
        self.kirchhoff = spk.kirchhoff_field(kirchhoff_folder)
        if self.kirchhoff["role"] == "diagnostic":  # the rule of benchmarks.compare: a diagnostic field is never compared
            raise spk.PackageError(f"поле Кирхгофа диагностическое ({self.kirchhoff['file']}, статус {self.kirchhoff['status']}): "
                                   "расчёт не завершён так, как запрошено; сравнение теорий не выполняется")
        self.packages = {"fsdt": spk.load(fsdt_folder), "tsdt": spk.load(tsdt_folder)}
        for p in self.packages.values():
            if not p.has_result:
                raise spk.PackageError(f"{p.folder.name}: нет числового результата ({p.doc['status']})")
        ref = self.packages["fsdt"]
        a, q, D = ref.value("a"), ref.value("q"), ref.doc["derived"]["D"]["value"]
        k = self.kirchhoff
        ic, jc = k["w"].shape[0] // 2, k["w"].shape[1] // 2
        self.rows = [("Кирхгоф–Лав (существующий решатель)", k["status"], float(k["w"][ic, jc]), float(k["w"][ic, jc]) * D / (q * a ** 4), 1.0)]
        for th, p in self.packages.items():
            w = p.doc["result"]["w_centre"]
            self.rows.append((spk.NAMES[th][0], spk.status_note(p.doc) or p.doc["status"], w, p.doc["result"]["w_bar_centre"], w / float(k["w"][ic, jc])))
        central = QWidget()
        central.setObjectName("Page")
        col = QVBoxLayout()
        col.addWidget(label(spk.identity(ref).split("; статус")[0].replace(spk.NAMES["fsdt"][0], "Случай"), "secondary", wrap=True))
        self.model = RowsModel(("Теория", "Статус", "w в центре, м", "w̄ = wD/(qa⁴)", "w / w Кирхгофа"), len(self.rows), lambda r: self.rows[r], digits=10)
        tv = table_view(self.model)
        tv.setMinimumHeight(150)
        col.addWidget(tv)
        view = PackageView(ref)

        def title(lang):
            return "Прогиб вдоль средней линии y = b/2" if lang == "ru" else "Deflection along the middle line y = b/2"

        def axes(lang):
            return ("x, м", "w, мм") if lang == "ru" else ("x, m", "w, mm")

        fig = ShearChart(session, view, "shear_theory_comparison", title, axes, (("x", "m"), ("w", "m")), (("x", "m"), ("w", "mm")))
        line = {"kirchhoff": (k["x"], k["w"][:, jc])}
        for th, p in self.packages.items():
            f = p.fields()
            line[th] = (f["x"], f["w"][:, f["w"].shape[1] // 2])
        names = {"kirchhoff": "Кирхгоф–Лав", "fsdt": "Уфлянд–Миндлин (R8)", "tsdt": "Редди (R9)"}
        names_en = {"kirchhoff": "Kirchhoff–Love", "fsdt": "Uflyand–Mindlin (R8)", "tsdt": "Reddy (R9)"}
        for idx, (key, colour, sym, dash) in enumerate((("kirchhoff", "text.secondary", "o", "dash"), ("fsdt", "accent", "s", "solid"),
                                                        ("tsdt", "status.warning", "t", "solid"))):
            x, w = line[key]
            fig.add_curve(key, names[key], lambda lang, key=key: names_en[key] if lang == "en" else names[key], lambda x=x, w=w: (np.asarray(x), np.asarray(w) * 1e3),
                          lambda x=x, w=w: [(float(a_), float(b_)) for a_, b_ in zip(x, w)], colour, sym, dash, index=idx)
        fig.attach()
        self.figure = fig
        col.addWidget(fig)
        col.addStretch(1)
        lay = QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        from kkvim_gui.analysis.model_header import ModelHeader

        statuses = ", ".join(sorted({p.doc["application_status"] for p in self.packages.values()}))
        self.model_header = ModelHeader(self, session, "КК-ВИМ: сравнение теорий", "Кирхгоф · Уфлянд–Миндлин · Редди",
                                        "Кирхгоф — существующий решатель; R8/R9 — исследовательская реализация (D-072)",
                                        ("success", "три пакета прочитаны; ничего не пересчитано"), f"R8/R9: {statuses}", NOTE)
        lay.addWidget(self.model_header)
        lay.addWidget(scrolled(padded(col)), 1)
        self.setCentralWidget(central)
        fit_to_screen(self, design=(1200, 860))
