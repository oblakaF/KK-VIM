"""The complete report of an R11 calculation (D-071): one folder with report.pdf, figures, tables and a manifest.

Written from the open ``NonlinearAnalysisWindow``: its figures give the publication specifications (``figures.publication``), the
tables are the CSV files of the saved package copied byte for byte, and the PDF (``figures.report_pdf``) holds the model, the input,
the numerical policy with the status of every number, the levels, the figures, the reference comparison (if it was computed — only
accepted levels), the limitations and the SHA-256 of every file. No value is computed here. A level that is not accepted is
marked DIAGNOSTIC wherever it appears.
"""

import hashlib
import json
import shutil
import time
from pathlib import Path

from kkvim_gui.backend import export
from kkvim_gui.backend import nonlinear_package as npk
from kkvim_gui.figures import publication as pub
from kkvim_gui.figures.report_pdf import PdfReport

TABLES = ("load_deflection.csv", "history_outer.csv", "history_inner.csv", "result.json")
FIELD_KEYS = ("w", "J_ratio", "sigma_i_bottom", "Mx", "e_i")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _figure(window, report, spec, caption, folder, name):
    pub.save(spec, folder / "figures" / f"{name}.png")
    report.figure(spec, caption)


def build(window, parent: Path, lang="ru") -> dict:
    pkg = window.pkg
    stamp = time.strftime("%Y%m%d_%H%M%S")
    folder = export.allocate_folder(parent, f"R11_report_{pkg.folder.name}_{stamp}")
    (folder / "figures").mkdir()
    (folder / "tables").mkdir()
    doc = pkg.doc
    diagnostic = any(not lv["accepted"] for lv in doc["levels"])
    marks = ["RESEARCH / NOT_QUALIFIED", "R11, D-071"] + (["ДИАГНОСТИКА: есть непринятый уровень"] if diagnostic else [])
    marks.append(npk.policy_note(doc))
    report = PdfReport(folder / "report.pdf", "Отчёт R11: физически нелинейная пластина CCCC, N = 1", npk.identity(pkg), marks,
                       meta={"kind": "kkvim-r11-report", "package": str(pkg.folder)})
    report.heading("1. Модель и научный статус")
    report.paragraph(doc["application_status"] + ". " + doc["nonlinear"]["model_text"] + ".")
    report.key_values([("Схема", doc["nonlinear"]["scheme"]), ("Дискретизация", doc["nonlinear"]["discretization"]),
                       ("Начальное состояние", doc["nonlinear"]["initial_state"]), ("Тёплый старт", doc["nonlinear"]["warm_start"]),
                       ("Гипотеза E", doc["nonlinear"]["E_hypothesis"]), ("Решатель полушага", doc["nonlinear"]["half_step_solver"]),
                       ("Решение", doc["decision"]), ("Спецификация", f"{doc['specification']['file']} (SHA-256 {doc['specification']['sha256']})")])
    report.paragraph("Источники: " + "; ".join(doc["nonlinear"]["references"]) + ".")
    report.heading("2. Входные данные")
    inp = doc["input"]
    rows = [(k, f"{v['value']!r} {v['unit']}") for k, v in inp.items() if isinstance(v, dict)]
    rows += [("n_x × n_y", f"{inp['n_x']} × {inp['n_y']}")]
    for key, value in (doc.get("derived") or {}).items():
        if isinstance(value, dict):
            rows.append((key, f"{value['value']!r} {value['unit']} — {value['definition']}"))
    report.key_values(rows)
    report.heading("3. Численная политика (рецензия R11, 6.2)")
    policy = doc["numerical_policy"]
    report.paragraph(policy["note"])
    report.table(("Параметр", "Значение", "Статус"), [(k, repr(v["value"]) if not isinstance(v["value"], str) else v["value"], v["status"])
                                                       for k, v in policy.items() if isinstance(v, dict)])
    report.heading("4. Уровни нагрузки")
    report.paragraph(f"Статус расчёта: {doc['status']}" + (f"; {doc['reason']}" if doc.get("reason") else "") +
                     f". Принято уровней: {doc['levels_accepted']} из {doc['levels_requested']}.")
    report.table(("ℓ", "q, Па", "q̄", "Статус", "n", "s", "w центр, м", "e_max/e_s", "J_min/J₀", "ρ̂", "оценка 8a"),
                 [(lv["level"], repr(lv["q"]), f"{lv['q_bar']:.6g}", lv["status"] + ("" if lv["accepted"] else " (ДИАГНОСТИКА)"), lv["n"],
                   lv["half_steps"], repr(lv["w_centre"]) if lv["w_centre"] is not None else "—",
                   f"{lv['e_max_over_e_s']:.6g}" if lv["e_max_over_e_s"] is not None else "—",
                   f"{lv['J_min_over_J0']:.6g}" if lv["J_min_over_J0"] is not None else "—",
                   f"{lv['rho_hat']:.4g}" if lv["rho_hat"] is not None else "—",
                   f"{lv['error_estimate']:.3g}" if lv["error_estimate"] is not None else "—") for lv in doc["levels"]], size=6.0)
    report.heading("5. Нагрузка — прогиб и итерации")
    caption = "Прогиб в центре и max|w| по уровням нагрузки" + ("; непринятый уровень — ДИАГНОСТИКА." if diagnostic else "; все уровни приняты.")
    _figure(window, report, window.ld_figure.tools.spec(lang), caption, folder, "load_deflection")
    _figure(window, report, window.outer_figure.tools.spec(lang), "Внешний цикл МППУ: lg δₙ, оценка ошибки по сжатию (модельная, не строгая), "
            "проектированная невязка с J(w).", folder, "outer_history")
    _figure(window, report, window.inner_figure.tools.spec(lang), "Внутренний КК-МВИ выбранного уровня: lg проектированной невязки.",
            folder, "inner_history")
    figures = []
    if window.field_levels:
        report.heading("6. Поля")
        original = window.quantity.currentIndex()
        for key in FIELD_KEYS:
            window.quantity.setCurrentIndex(list(npk.QUANTITIES).index(key))
            spec = window.publisher.spec(lang)
            name = f"field_{key}_level_{window.current_level()}"
            _figure(window, report, spec, f"{npk.QUANTITIES[key][0]}, уровень {window.current_level()}; узлы сетки, значения пакета.", folder, name)
            figures.append(name)
        window.quantity.setCurrentIndex(original)
    report.heading("7. Независимый эталон")
    if window.reference:
        rows = [(r["level"], repr(r["q"]), repr(r["w_centre_n1"]), repr(r["w_centre_full2d"]), f"{r['centre_relative_difference']:.4g}",
                 f"{r['full2d_residual']:.3g}") for r in window.reference["levels"]]
        report.paragraph("Полный 2D МППУ той же дискретной задачи (kkvim_reference.r11_nl_full2d): разность — ошибка метода N = 1 на этой "
                         "сетке; согласие проверяет реализацию, а не точность модели. Сравниваются только принятые уровни.")
        report.table(("ℓ", "q, Па", "w N = 1, м", "w 2D, м", "отн. разность", "невязка 2D"), rows)
        (folder / "tables" / "reference_full2d.json").write_text(json.dumps(window.reference, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        report.paragraph("Эталон не запрашивался в этом окне (кнопка «Полный 2D МППУ (эталон)»).")
    report.heading("8. Ограничения")
    for text in doc["limits"]:
        report.paragraph("• " + text)
    for name in TABLES:
        shutil.copyfile(pkg.folder / name, folder / "tables" / name)
    for lv in pkg.field_levels:
        for name in lv["files"].values():
            shutil.copyfile(pkg.folder / name, folder / "tables" / name)
    report.heading("9. Файлы")
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != "report.pdf")
    report.table(("Файл", "SHA-256"), [(p.relative_to(folder).as_posix(), sha256(p)) for p in files], size=5.5)
    report.close()
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    manifest = {"kind": "kkvim-r11-report/1", "package": str(pkg.folder), "package_result_sha256": sha256(pkg.folder / "result.json"),
                "status": doc["status"], "application_status": doc["application_status"], "language": lang, "diagnostic_levels":
                [lv["level"] for lv in doc["levels"] if not lv["accepted"]], "reference_compared_levels":
                [r["level"] for r in window.reference["levels"]] if window.reference else [],
                "files": {p.relative_to(folder).as_posix(): sha256(p) for p in files}}
    (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"folder": folder, "pdf": folder / "report.pdf", "manifest": folder / "manifest.json", "figures": figures}
