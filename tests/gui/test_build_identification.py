"""Visible build identification of the installed application (KK-VIM-UNIFIED-CERTIFIED-APPLICATION-01, addition)."""

import json

from kkvim_gui import build_info, build_text


def test_without_a_stamp_the_program_says_so(tmp_path):
    assert build_info(tmp_path) is None and build_text(tmp_path).startswith("сборка: без штампа")


def test_the_stamp_of_build_gui_is_shown(tmp_path):
    (tmp_path / "kkvim-gui-build.json").write_text(json.dumps(
        {"fingerprint": "AB", "built": "2026-12-03T18:00:00", "git_commit": "0123456789abcdef", "git_dirty": False}), encoding="utf-8-sig")
    assert build_text(tmp_path) == "сборка 0123456789 · 2026-12-03 18:00"
    (tmp_path / "kkvim-gui-build.json").write_text(json.dumps({"built": "2026-12-03T18:00:00", "git_dirty": True}), encoding="utf-8")
    assert build_text(tmp_path) == "сборка коммит неизвестен + незафиксированные изменения · 2026-12-03 18:00"
