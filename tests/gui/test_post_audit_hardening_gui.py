"""KK-VIM-POST-AUDIT-HARDENING-QA-FIX-01, finding F-4: a refused R10 / R12 field in the analysis window. Every field of the package is
checked when it is opened; a refused level is named to the user (a message and a line in the window), is never offered, shown under
another level's label or exported; the other levels are shown as before. A changed package of the current schema is refused whole.
"""

import json
import shutil

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
pytest.importorskip("pyqtgraph")

from PySide6.QtWidgets import QMessageBox  # noqa: E402

from kkvim.cli import main as kkvim_main  # noqa: E402
from kkvim_gui.analysis.vk_window import VKAnalysisWindow  # noqa: E402
from kkvim_gui.app import GuiApplication  # noqa: E402
from kkvim_gui.session import Session  # noqa: E402


@pytest.fixture(scope="module")
def r10(tmp_path_factory):
    """A real R10 package with two accepted levels (the QA case: a = 1.1, b = 0.7, 10 x 8)."""
    out = tmp_path_factory.mktemp("r10") / "pkg"
    assert kkvim_main(["run-vk-n1", "--a", "1.1", "--b", "0.7", "--t", "0.01", "--E", "2.1e11", "--nu", "0.3", "--bc", "SS-M1",
                       "--q", "500", "1000", "--nx", "10", "--ny", "8", "--out", str(out)]) == 0
    return out


def legacy_copy(src, dst, corrupt=()):
    """The package as a genuine legacy one (schema /1, no integrity record), with NaN written into w of the levels ``corrupt``."""
    shutil.copytree(src, dst)
    (dst / "integrity.json").unlink()
    doc = json.loads((dst / "result.json").read_text(encoding="utf-8"))
    doc.pop("integrity")
    doc["schema"] = doc["schema"][:-1] + "1"
    (dst / "result.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    for level in corrupt:
        nan_in_w(dst / f"fields_{level}.csv")
    return dst


def nan_in_w(path):
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    head = next(k for k, line in enumerate(lines) if not line.startswith("#"))
    col = lines[head].rstrip("\n").split(",").index("w [m]")
    cells = lines[head + 20].rstrip("\n").split(",")
    cells[col] = "nan"
    lines[head + 20] = ",".join(cells) + "\n"
    path.write_text("".join(lines), encoding="utf-8", newline="")


@pytest.fixture
def gui(qapp, tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda parent, title, text, *a: warnings.append((title, text))))
    g = GuiApplication(Session(settings=None), protocol_dir=tmp_path / "proto")
    g.warnings = warnings
    yield g
    for w in list(g.vk_windows.values()) if hasattr(g, "vk_windows") else []:
        w.close()
    g.main_window.runs.shutdown()
    g.main_window.close()
    g.main_window.deleteLater()
    qapp.processEvents()


def shown_level(win):
    return win.field.outcome.level["level"]


def titled(win, level):  # the field title names the level in the figure language of the session
    text = win.field.title.text()
    return f"уровень {level}," in text or f"level {level}," in text


def offered(win):
    return [win.level_choice.itemData(k) for k in range(win.level_choice.count())]


@pytest.mark.parametrize("bad, good", [(1, 2), (2, 1)])  # a refused non-start level, and a refused start level (QA F-4)
def test_a_refused_level_is_named_and_never_shown(gui, r10, tmp_path, bad, good):
    folder = legacy_copy(r10, tmp_path / "legacy", corrupt=(bad,))
    win = gui.open_vk_package(folder)
    assert isinstance(win, VKAnalysisWindow)
    assert win.pkg.field_errors.keys() == {bad} and win.field_levels == [good] and offered(win) == [good]
    assert shown_level(win) == good and titled(win, good)
    assert win.field_error_note is not None and not win.field_error_note.isHidden()
    assert f"поле уровня {bad} не прочитано" in win.field_error_note.text() and "не конечное" in win.field_error_note.text()
    assert any(f"поле уровня {bad}" in text for _, text in gui.warnings)  # the message at opening
    report = win.build_report(tmp_path / "report", "ru")
    manifest = json.loads((report["folder"] / "manifest.json").read_text(encoding="utf-8"))
    assert list(manifest["field_levels_not_read"]) == [str(bad)] and manifest["package_integrity"] == "LEGACY_NO_CHECKSUMS"
    tables = {p.name for p in (report["folder"] / "tables").iterdir()}
    assert f"fields_{bad}.csv" not in tables and f"fields_{good}.csv" in tables  # nothing of the refused level is exported
    assert all(f"level_{bad}" not in p.name for p in (report["folder"] / "figures").iterdir())
    win.close()


def test_no_valid_level_leaves_no_fields_tab(gui, r10, tmp_path):
    win = gui.open_vk_package(legacy_copy(r10, tmp_path / "legacy", corrupt=(1, 2)))
    tabs = [win.tabs.tabText(k) for k in range(win.tabs.count())]
    assert "Поля" not in tabs and "Значения" not in tabs and win.field_levels == []
    assert "поле уровня 1" in win.field_error_note.text() and "поле уровня 2" in win.field_error_note.text()
    assert "Полей для показа нет" in win.field_error_note.text()
    win.close()


def test_a_level_that_fails_after_opening_is_not_shown_under_its_label(gui, r10, tmp_path):
    win = gui.open_vk_package(legacy_copy(r10, tmp_path / "legacy"))
    assert offered(win) == [1, 2] and shown_level(win) == 2 and not gui.warnings
    win.pkg.field_errors[1] = "файл изменён"  # as if its file failed now
    win.level_choice.setCurrentIndex(win.level_choice.findData(1))
    assert win.current_level() == 2 and shown_level(win) == 2 and titled(win, 2)  # back to what is shown
    assert any("Уровень 1 не показан" in text for _, text in gui.warnings)
    win.close()


def test_a_changed_current_package_is_refused_whole(gui, r10, tmp_path):
    folder = tmp_path / "new"
    shutil.copytree(r10, folder)
    nan_in_w(folder / "fields_1.csv")
    assert gui.open_vk_package(folder) is None
    assert any("SHA-256" in text for _, text in gui.warnings)


def test_valid_packages_open_as_before(gui, r10, tmp_path):  # positive control: the current and a legacy package, both levels
    for folder in (r10, legacy_copy(r10, tmp_path / "legacy")):
        win = gui.open_vk_package(folder)
        assert offered(win) == [1, 2] and shown_level(win) == 2 and win.field_error_note is None and not gui.warnings
        win.level_choice.setCurrentIndex(win.level_choice.findData(1))
        assert shown_level(win) == 1 and titled(win, 1)
        win.close()
