"""The complete report of an R10 or R12 calculation (D-073, D-074): one folder with report.pdf, figures (PNG), tables and a manifest.

Written from the open ``VKAnalysisWindow``: its figures give the publication specifications, the tables are the files of the saved
package copied byte for byte from the bytes validated when the package was opened (``Package.snapshot``; QA N-2: a report is refused
if the files on disk changed since then, so figures, tables, manifest and integrity status refer to one content), and the PDF holds the model, the complete boundary conditions, the input, the numerical policy with the
status of every number, the levels and attempts, the figures, the references (if computed — only accepted levels), the retained
limitations and the SHA-256 of every file. No value is computed here. A level that is not accepted is marked DIAGNOSTIC.
"""

import hashlib
import json
import time
from pathlib import Path

from kkvim_gui.backend import export
from kkvim_gui.backend import vk_package as vpk
from kkvim_gui.figures import publication as pub
from kkvim_gui.figures.report_pdf import PdfReport

TABLES = ("load_deflection.csv", "history_outer.csv", "history_inner.csv", "attempts.csv", "result.json")
FIELD_KEYS = {"R10": ("w", "F", "Nx", "Mx", "sigma_vm_bottom"), "R12": ("w", "u", "Nx", "Mx", "e_i_max", "Es_over_E0_min", "sigma_i_bottom")}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _figure(report, spec, caption, folder, name):
    pub.save(spec, folder / "figures" / f"{name}.png")
    report.figure(spec, caption)


def _r(v, fmt=".6g"):
    return "—" if v is None else (format(v, fmt) if isinstance(v, float) else str(v))


def build(window, parent: Path, lang="ru") -> dict:
    pkg, fam = window.pkg, window.family
    doc = pkg.doc
    pkg.require_unchanged("отчёт")  # QA N-2: before anything is written
    folder = export.allocate_folder(parent, f"{fam}_report_{pkg.folder.name}_{time.strftime('%Y%m%d_%H%M%S')}")
    (folder / "figures").mkdir()
    (folder / "tables").mkdir()
    diagnostic = any(not lv["accepted"] for lv in doc["levels"])
    marks = ["RESEARCH / NOT_QUALIFIED", f"{fam}, {doc['decision']}", vpk.policy_note(doc)] + (["ДИАГНОСТИКА: есть непринятый уровень"] if diagnostic else [])
    report = PdfReport(folder / "report.pdf", f"Отчёт {fam}: {vpk.TITLE[fam]}, {pkg.boundary['label']}, N = 1", vpk.identity(pkg), marks,
                       meta={"kind": f"kkvim-{fam.lower()}-report", "package": str(pkg.folder)})
    model, bc = doc["model"], doc["model"]["boundary"]
    report.heading("1. Модель и научный статус")
    report.paragraph(doc["application_status"] + ". " + model["text"] + ".")
    kv = [("ГУ", bc["label"]), ("ГУ: изгиб", bc["bending"]), ("ГУ: мембрана", bc["membrane"]), ("Алгоритм", model.get("algorithm", "—")),
          ("Решение", doc["decision"]), ("Спецификация", f"{doc['specification']['file']} (SHA-256 {doc['specification']['sha256']})")]
    for key, title in (("linearisation", "Линеаризация"), ("discretization", "Дискретизация"), ("half_step_solver", "Решатель полушага"),
                       ("thickness", "Толщина"), ("descent_conditions", "Условия спуска C1–C7")):
        if key in model:
            v = model[key]
            kv.append((title, v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)))
    report.key_values(kv)
    report.paragraph("Источники: " + "; ".join(model.get("references", [])) + ".")
    report.heading("2. Входные данные")
    inp = doc["input"]
    rows = [(k, f"{v['value']!r} {v['unit']}") for k, v in inp.items() if isinstance(v, dict)]
    rows += [("ГУ", inp["boundary"]), ("n_x × n_y", f"{inp['n_x']} × {inp['n_y']}")]
    for key, value in (doc.get("derived") or {}).items():
        if isinstance(value, dict) and "value" in value:
            rows.append((key, f"{value['value']!r} {value.get('unit', '')} — {value.get('definition', '')}"))
    report.key_values(rows)
    report.heading("3. Численная политика")
    policy = doc["numerical_policy"]
    report.paragraph(policy.get("note", ""))
    report.table(("Параметр", "Значение", "Статус"), [(k, repr(v["value"]) if not isinstance(v["value"], str) else v["value"], v["status"])
                                                       for k, v in policy.items() if isinstance(v, dict) and "status" in v], size=6.0)
    report.heading("4. Уровни нагрузки и попытки")
    report.paragraph(f"Статус расчёта: {doc['status']}" + (f"; {doc['reason']}" if doc.get("reason") else "")
                     + f". Принято уровней: {doc['levels_accepted']} (запрошено {doc['levels_requested']}).")
    report.table(("ℓ", "роль", "q̄", "статус", "n", "s", "w_c/t", "δₙ", "ρ_X", "ρ_Y"),
                 [(lv["level"], lv["role"], f"{lv['q_bar']:.6g}", lv["status"] + ("" if lv["accepted"] else " (ДИАГНОСТИКА)"), lv["n"],
                   lv["half_steps"], _r(lv.get("w_centre_over_t"), ".9g"), _r(lv.get("delta"), ".3g"), _r(lv.get("rho_X"), ".3g"),
                   _r(lv.get("rho_Y"), ".3g")) for lv in doc["levels"]], size=6.0)
    att = pkg.history(pkg.attempts) if pkg.attempts else []
    if att:
        report.table(("попытка", "q цели, Па", "из q, Па", "статус", "n", "s"),
                     [(a["attempt"], _r(a["target_q [Pa]"]), _r(a["from_q [Pa]"]), a["status"], _r(a["n"], ".0f"), _r(a["s"], ".0f")) for a in att], size=6.0)
    report.heading("5. Нагрузка — прогиб и итерации")
    _figure(report, window.ld_figure.tools.spec(lang), "Прогиб в центре w_c/t по q̄" + ("; непринятый уровень — ДИАГНОСТИКА." if diagnostic else "."),
            folder, "load_deflection")
    _figure(report, window.outer_figure.tools.spec(lang), "Внешний цикл: lg δₙ и проектированных невязок.", folder, "outer_history")
    _figure(report, window.inner_figure.tools.spec(lang), "Внутренний КК-МВИ выбранного уровня: lg ρ_in.", folder, "inner_history")
    if window.energy_figure is not None:
        _figure(report, window.energy_figure.tools.spec(lang), "Энергии R12 (спуск доказан только при C1–C7).", folder, "energy_history")
    if window.material_figure is not None:
        _figure(report, window.material_figure.tools.spec(lang), "Материал: закон A12 и точки граней выбранного уровня.", folder, "material")
    figures = []
    if pkg.field_errors:  # QA F-4: the refused levels are named; nothing of them is exported
        report.paragraph("ОШИБКА ПОЛЯ: " + pkg.field_error_text() + ".")
    if window.field_levels:
        report.heading("6. Поля")
        original = window.quantity.currentIndex()
        for key in FIELD_KEYS[fam]:
            idx = window.quantity.findData(key)
            if idx < 0:
                continue
            window.quantity.setCurrentIndex(idx)
            name = f"field_{key}_level_{window.current_level()}"
            _figure(report, window.publisher.spec(lang), f"{vpk.label_of(key)[0]}, уровень {window.current_level()}; узлы сетки, значения пакета.",
                    folder, name)
            figures.append(name)
        window.quantity.setCurrentIndex(original)
    report.heading("7. Эталоны")
    if window.reference:
        report.paragraph(window.reference.get("independence", "") + ". " + window.reference.get("role", ""))
        report.table(window.reference_model.headers if hasattr(window.reference_model, "headers") else
                     ("ℓ", "q̄", "N = 1", "2D", "статус 2D", "N = 1/2D − 1") + (("континуум", "2D/конт. − 1", "N = 1/конт. − 1") if fam == "R10" else ()),
                     [tuple("—" if v is None else (f"{v:.9g}" if isinstance(v, float) else str(v)) for v in row) for row in window.reference_rows], size=6.0)
        (folder / "tables" / "references.json").write_text(json.dumps(window.reference, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        report.paragraph("Эталоны не запрашивались в этом окне (кнопка «Эталоны» на вкладке «Нагрузка — прогиб»).")
    report.heading("8. Ограничения и сохранённые расхождения")
    for text in doc.get("limits", []):
        report.paragraph("• " + text)
    if doc.get("open_questions"):
        report.paragraph("Открытые вопросы: " + ", ".join(doc["open_questions"]) + ".")
    for name in TABLES:
        if name in pkg.snapshot:
            pkg.write_file(name, folder / "tables" / name)
    for lv in pkg.field_levels:
        for name in lv["files"].values():
            pkg.write_file(name, folder / "tables" / name)
    report.heading("9. Файлы")
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != "report.pdf")
    report.table(("Файл", "SHA-256"), [(p.relative_to(folder).as_posix(), sha256(p)) for p in files], size=5.5)
    report.close()
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    manifest = {"kind": f"kkvim-{fam.lower()}-report/1", "package": str(pkg.folder),
                "package_result_sha256": hashlib.sha256(pkg.snapshot[vpk.RESULT]).hexdigest(),
                "package_content": "bytes validated when the package was opened; unchanged on disk when the report was written",
                "status": doc["status"], "application_status": doc["application_status"], "language": lang,
                "diagnostic_levels": [lv["level"] for lv in doc["levels"] if not lv["accepted"]],
                "field_levels_not_read": {str(k): v for k, v in sorted(pkg.field_errors.items())},
                "package_integrity": pkg.integrity,
                "reference_compared_levels": [r["level"] for r in window.reference["levels"]] if window.reference else [],
                "files": {p.relative_to(folder).as_posix(): sha256(p) for p in files}}
    (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"folder": folder, "pdf": folder / "report.pdf", "manifest": folder / "manifest.json", "figures": figures}
