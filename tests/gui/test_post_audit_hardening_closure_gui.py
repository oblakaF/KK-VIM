"""KK-VIM-POST-AUDIT-HARDENING-CLOSURE-01, finding N-2 in the R10 / R12 analysis window: a report, a saved copy and the references
are made only from the bytes validated when the package was opened. If a file of the package changed on disk since then (the QA
case: fields_1.csv and history_outer.csv), the operation is refused with the user's explanation and nothing is written; an unchanged
package is reported and saved byte for byte under its own integrity status (SHA256_VERIFIED or LEGACY_NO_CHECKSUMS, never promoted).
"""

import hashlib
import json
import shutil

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
pytest.importorskip("pyqtgraph")

from PySide6.QtWidgets import QMessageBox  # noqa: E402

from kkvim.cli import main as kkvim_main  # noqa: E402
from kkvim_gui.analysis.vk_window import VKAnalysisWindow  # noqa: E402
from kkvim_gui.backend import vk_package as vpk  # noqa: E402
from kkvim_gui.session import Session  # noqa: E402


@pytest.fixture(scope="module")
def packages(tmp_path_factory):
    root = tmp_path_factory.mktemp("vk_n2")
    assert kkvim_main(["run-vk-n1", "--a", "1.1", "--b", "0.7", "--t", "0.01", "--E", "2.1e11", "--nu", "0.3", "--bc", "SS-M1",
                       "--q", "500", "1000", "--nx", "10", "--ny", "8", "--out", str(root / "r10")]) == 0
    assert kkvim_main(["run-vk-ilyushin-n1", "--a", "1.1", "--b", "0.7", "--t", "0.02", "--sigma-s", "42e6", "--e-s", "0.0002",
                       "--bc", "CC-IMM", "--q", "8400", "16800", "--nx", "10", "--ny", "8", "--out", str(root / "r12")]) == 0
    return root


def prepared(packages, tmp_path, family, legacy):
    dst = shutil.copytree(packages / family, tmp_path / "pkg")
    if legacy:
        (dst / "integrity.json").unlink()
        doc = json.loads((dst / "result.json").read_text(encoding="utf-8"))
        doc.pop("integrity")
        doc["schema"] = doc["schema"][:-1] + "1"
        (dst / "result.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return dst


@pytest.fixture
def window(qapp, monkeypatch):
    warnings, made = [], []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda parent, title, text, *a: warnings.append((title, text))))

    def make(folder):
        win = VKAnalysisWindow(Session(settings=None), vpk.load(folder))
        win.warnings = warnings
        made.append(win)
        return win

    yield make
    for win in made:
        win.close()
        win.deleteLater()
    qapp.processEvents()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def change_on_disk(folder, pkg):
    """The QA change (post_audit_hardening_qa_final, N-2): NaN into w of level 1 and a line appended to history_outer.csv."""
    name = pkg.level(1)["files"]["fields"]
    lines = (folder / name).read_text(encoding="utf-8").splitlines(keepends=True)
    head = next(k for k, line in enumerate(lines) if not line.startswith("#"))
    col = lines[head].rstrip("\n").split(",").index("w [m]")
    cells = lines[head + 5].rstrip("\n").split(",")
    cells[col] = "nan"
    lines[head + 5] = ",".join(cells) + "\n"
    (folder / name).write_text("".join(lines), encoding="utf-8", newline="")
    with open(folder / "history_outer.csv", "a", encoding="utf-8", newline="") as f:
        f.write("99,0,0\n")
    return name


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("family", ["r10", "r12"])
def test_report_and_save_after_a_change_on_disk_are_refused(packages, tmp_path, window, family, legacy):
    folder = prepared(packages, tmp_path, family, legacy)
    win = window(folder)
    shown = win.pkg.fields(1)["w"].copy()
    name = change_on_disk(folder, win.pkg)
    assert win.build_report(tmp_path / "report", "ru") is None
    assert not (tmp_path / "report").exists() or not any((tmp_path / "report").iterdir())  # nothing written
    title, text = win.warnings[-1]
    assert title == "Отчёт не создан" and name in text and "history_outer.csv" in text and "откройте пакет заново" in text
    assert win.save_package(tmp_path / "saved") is None
    assert not (tmp_path / "saved" / folder.name).exists()
    assert win.warnings[-1][0] == "Пакет не сохранён" and "history_outer.csv" in win.warnings[-1][1]
    assert (win.pkg.fields(1)["w"] == shown).all()  # the window keeps showing the validated values


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("family", ["r10", "r12"])
def test_unchanged_package_report_and_copy_are_its_validated_bytes(packages, tmp_path, window, family, legacy):
    folder = prepared(packages, tmp_path, family, legacy)
    win = window(folder)
    report = win.build_report(tmp_path / "report", "ru")
    assert report is not None and not win.warnings
    manifest = json.loads(report["manifest"].read_text(encoding="utf-8"))
    assert manifest["package_integrity"] == (vpk.INTEGRITY_LEGACY if legacy else vpk.INTEGRITY_VERIFIED)
    assert manifest["package_result_sha256"] == sha(folder / "result.json")
    tables = report["folder"] / "tables"
    for path in tables.iterdir():
        if path.name != "references.json":
            assert sha(path) == sha(folder / path.name), path.name  # byte for byte the package
    assert {p.name for p in tables.iterdir()} >= {"result.json", "history_outer.csv", win.pkg.level(1)["files"]["fields"]}
    saved = win.save_package(tmp_path / "saved")
    assert saved is not None
    assert {p.name: sha(p) for p in saved.iterdir()} == {p.name: sha(p) for p in folder.iterdir() if p.is_file()}
    assert vpk.load(saved).integrity == manifest["package_integrity"]  # never promoted


def test_references_are_not_run_or_accepted_on_a_changed_package(packages, tmp_path, window):
    folder = prepared(packages, tmp_path, "r10", False)
    win = window(folder)
    change_on_disk(folder, win.pkg)
    win.start_reference()
    assert win.reference_job is None and "Эталон не запущен" in win.reference_info.text()

    # a package changed while the reference process ran: its record is not shown or reported
    class Done:
        def poll(self):
            return {"state": "ok", "data": {"levels": [], "independence": "", "role": ""}}

        def terminate(self):
            pass

    win.reference_job = Done()
    win._poll_reference()
    assert win.reference is None and "Эталон не принят" in win.reference_info.text()
