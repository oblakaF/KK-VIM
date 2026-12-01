"""The complete report of an R8/R9 calculation (D-072): one folder with report.pdf, figures, tables and a manifest.

Written from the open ``ShearAnalysisWindow``: its figures give the publication specifications, the tables are the files of the
saved package copied byte for byte, the PDF holds the model, the input, the numerical policy with the status of every number, the
status and warnings, the figures, the references (if computed), the limitations and the SHA-256 of every file. No value is
computed here. A package without a numerical result is reported as DIAGNOSTIC.
"""

import hashlib
import json
import shutil
import time
from pathlib import Path

from kkvim_gui.backend import export
from kkvim_gui.backend import shear_package as spk
from kkvim_gui.figures import publication as pub
from kkvim_gui.figures.report_pdf import PdfReport

FIELD_KEYS = ("w", "psi_x", "Mx", "Qx", "sigma_x_bottom", "tau_xz_kinematic_mid", "tau_xz_equilibrium_mid")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _figure(report, spec, caption, folder, name):
    pub.save(spec, folder / "figures" / f"{name}.png")
    report.figure(spec, caption)


def build(window, parent: Path, lang="ru") -> dict:
    pkg = window.pkg
    doc = pkg.doc
    folder = export.allocate_folder(parent, f"{spk.SHORT[doc['theory']]}_report_{pkg.folder.name}_{time.strftime('%Y%m%d_%H%M%S')}")
    (folder / "figures").mkdir()
    (folder / "tables").mkdir()
    marks = ["RESEARCH_ONLY / NOT_QUALIFIED", f"{spk.SHORT[doc['theory']]}, D-072"]
    if not pkg.has_result:
        marks.append(f"ДИАГНОСТИКА: {doc['status']}, нет числового результата")
    elif doc["status"] == "MAX_HALFSTEPS":
        marks.append("MAX_HALFSTEPS: критерии остановки не заданы")
    if spk.status_note(doc):
        marks.append(spk.status_note(doc))
    report = PdfReport(folder / "report.pdf", f"Отчёт {doc['theory_name']}: пластина {doc['input']['bc']}, N = {doc['input']['N']}",
                       spk.identity(pkg), marks, meta={"kind": "kkvim-shear-report", "package": str(pkg.folder)})
    report.heading("1. Модель и научный статус")
    report.paragraph(f"{doc['application_status']}. {doc['model']}.")
    report.key_values([("Схема", doc["scheme"]), ("Метод", doc["method"]), ("Решение", doc["decision"]),
                       ("Спецификация", f"{doc['specification']['file']} (SHA-256 {doc['specification']['sha256']})"),
                       ("Решения владельца (рецензия)", f"{doc['specification']['owner_decisions']} ({doc['specification']['owner_decisions_sha256']})"),
                       ("Старт", f"{doc['start'].get('kind')}: {doc['start'].get('compatibility', '—')}")])
    report.heading("2. Входные данные")
    rows = [(k, f"{v['value']!r} {v['unit']}" if isinstance(v, dict) else str(v)) for k, v in doc["input"].items()]
    rows += [(k, f"{v['value']} {v['unit']} — {v['definition']}") for k, v in doc.get("derived", {}).items()]
    report.key_values(rows)
    report.heading("3. Численная политика")
    policy = doc["numerical_policy"]
    report.paragraph(policy["note"])
    report.table(("Параметр", "Значение", "Статус"), [(k, str(v["value"]), v["status"]) for k, v in policy.items() if isinstance(v, dict)])
    report.heading("4. Статус и результат")
    report.paragraph(f"Статус: {doc['status']}; полушагов s = {doc['s']}" + (f"; {doc['detail']}" if doc.get("detail") else "")
                     + (f". Предупреждения: {', '.join(doc['warnings'])}" if doc.get("warnings") else "") + ".")
    r = doc.get("result")
    if r:
        report.key_values([(k, repr(v)) for k, v in r.items() if not isinstance(v, str) and v is not None] + [("метка", r.get("label", "—"))])
        sg = doc.get("second_grid")
        if sg and sg.get("richardson_w_bar_centre") is not None:
            report.paragraph(f"Сетка 2n = {sg['nx']} × {sg['ny']}: w̄ = {sg['w_bar_centre']!r}; Ричардсон (порядок 2) {sg['richardson_w_bar_centre']!r}; "
                             f"оценка ошибки дискретизации {sg['estimate_relative']:.3g} (DISCRETIZATION_ERROR_ESTIMATE, оценка, не граница).")
    else:
        report.paragraph("ДИАГНОСТИКА: защитная остановка, числового результата нет (R8r 9.3).")
    report.heading("5. Итерации")
    _figure(report, window.history_figure.tools.spec(lang), "Изменения за полный цикл (s, s − 2): энергия и прогиб.", folder, "history")
    _figure(report, window.cond_figure.tools.spec(lang), "Обусловленность ортонормированной матрицы полушага (диагностика R8r 6.4).", folder, "cond")
    figures = []
    if pkg.has_result:
        report.heading("6. Поля и напряжения")
        original = window.quantity.currentIndex()
        keys = [k for k in FIELD_KEYS if k in pkg.quantities()]
        for key in keys:
            window.quantity.setCurrentIndex(window.quantity.findData(key))
            name = f"field_{key}"
            _figure(report, window.publisher.spec(lang), f"{spk.QUANTITIES[key][0]}; узлы сетки, значения пакета.", folder, name)
            figures.append(name)
        window.quantity.setCurrentIndex(original)
        _figure(report, window.profile_figure.tools.spec(lang), "Распределения по толщине в выбранном узле (две версии τ с метками).",
                folder, "profiles")
        report.heading("7. Эталоны и разделение погрешностей")
        if window.reference:
            report.table(("Величина", "Значение", "Источник"), [(a, "—" if b is None else repr(b), str(c)) for a, b, c in window.reference_rows])
            (folder / "tables" / "references.json").write_text(json.dumps(window.reference, ensure_ascii=False, indent=2), encoding="utf-8")
            report.paragraph("Числа — наблюдения; критерии OD-C10 не утверждены. 2D той же схемы не независим от схемы (R8-E5).")
        else:
            report.paragraph("Эталоны не запрашивались в этом окне (вкладка «Эталоны»).")
    report.heading("8. Ограничения")
    for text in doc.get("limits", []):
        report.paragraph("• " + text)
    for name in doc.get("files", []):
        shutil.copyfile(pkg.folder / name, folder / "tables" / name)
    report.heading("9. Файлы")
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != "report.pdf")
    report.table(("Файл", "SHA-256"), [(p.relative_to(folder).as_posix(), sha256(p)) for p in files], size=5.5)
    report.close()
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    manifest = {"kind": "kkvim-shear-report/1", "package": str(pkg.folder), "package_result_sha256": sha256(pkg.folder / "result.json"),
                "theory": doc["theory"], "status": doc["status"], "application_status": doc["application_status"], "language": lang,
                "has_result": pkg.has_result, "references": bool(window.reference),
                "files": {p.relative_to(folder).as_posix(): sha256(p) for p in files}}
    (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"folder": folder, "pdf": folder / "report.pdf", "manifest": folder / "manifest.json", "figures": figures}
