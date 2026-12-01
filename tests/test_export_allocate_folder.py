"""export.allocate_folder (R89-REP-1): a new report folder is created atomically; a taken name gets a suffix, nothing is reused.

Qt-free: runs in the CI matrix without the ``gui`` extra.
"""

import pytest

from kkvim_gui.backend import export


def test_free_name_then_suffixes(tmp_path):
    first = export.allocate_folder(tmp_path / "out", "R8_report_case_20261129_120000")
    second = export.allocate_folder(tmp_path / "out", "R8_report_case_20261129_120000")
    third = export.allocate_folder(tmp_path / "out", "R8_report_case_20261129_120000")
    assert [p.name for p in (first, second, third)] == ["R8_report_case_20261129_120000", "R8_report_case_20261129_120000_2",
                                                        "R8_report_case_20261129_120000_3"]
    assert all(p.is_dir() and not any(p.iterdir()) for p in (first, second, third))


def test_existing_folder_and_file_are_never_reused(tmp_path):
    taken = tmp_path / "base"
    taken.mkdir()
    (taken / "report.pdf").write_bytes(b"old")
    (tmp_path / "base_2").write_bytes(b"a file of the same name")
    got = export.allocate_folder(tmp_path, "base")
    assert got.name == "base_3" and (taken / "report.pdf").read_bytes() == b"old"
    assert (tmp_path / "base_2").read_bytes() == b"a file of the same name"


def test_no_free_name(tmp_path, monkeypatch):
    calls = []

    def always_taken(self, *a, exist_ok=False, **k):
        if exist_ok:  # the parent folder
            return
        calls.append(self.name)
        raise FileExistsError(str(self))

    monkeypatch.setattr(type(tmp_path), "mkdir", always_taken)
    with pytest.raises(FileExistsError):
        export.allocate_folder(tmp_path, "base")
    assert calls[0] == "base" and calls[1] == "base_2" and len(calls) == 9_999
