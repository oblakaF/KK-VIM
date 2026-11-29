"""R11 report folders and status presentation (KK-VIM-COMPLETE-STATIC-RESEARCH-RELEASE-01).

- The defect of R89-REP-1 in nonlinear_report.build: two reports of one package in the same second used one folder name and the
  second failed. Every report now gets its own folder (``export.allocate_folder``); no report and no package is overwritten.
- STOP_CRITERIA_MET with numerical-policy values typed by the user (USER_SUPPLIED) is shown as user criteria, not approved and not
  a qualification; the statuses themselves are unchanged.
"""

import hashlib
import time

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
pytest.importorskip("pyqtgraph")

from kkvim_gui.analysis import nonlinear_report  # noqa: E402
from kkvim_gui.analysis.nonlinear_window import STATUS_BANNER, NonlinearAnalysisWindow  # noqa: E402
from kkvim_gui.backend import nonlinear_job as nj  # noqa: E402
from kkvim_gui.backend import nonlinear_package as npk  # noqa: E402
from kkvim_gui.session import Session  # noqa: E402

E0T4 = 4.2e7 / 2e-4 * 0.02**4  # q_bar = 1 at a = 1 m
BASE = {"a": 1.0, "b": 1.0, "t": 0.02, "sigma_s": 4.2e7, "e_s": 2e-4, "n_x": 8, "n_y": 8}


def digests(folder):
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.rglob("*")) if p.is_file()}


def package(tmp_path, name, **change):
    job = nj.NonlinearJob({**BASE, "q_levels": [0.5 * E0T4, 1.0 * E0T4], **change}, tmp_path / name)
    t0 = time.monotonic()
    while job.poll() is None:
        assert time.monotonic() - t0 < 300
        time.sleep(0.05)
    assert job.record["state"] == nj.SAVED, job.record
    return npk.load(job.out)


def test_reports_in_the_same_second_get_their_own_folders(qtbot, tmp_path, monkeypatch):
    pkg = package(tmp_path, "r11_case")
    win = NonlinearAnalysisWindow(Session(settings=None), pkg, tmp_path / "work")
    qtbot.addWidget(win)
    before = digests(pkg.folder)
    monkeypatch.setattr(nonlinear_report.time, "strftime", lambda *a: "20261129_120000")
    first = win.build_report(tmp_path / "reports", "ru")
    first_files = digests(first["folder"])
    second = win.build_report(tmp_path / "reports", "en")
    third = win.build_report(tmp_path / "reports", "ru")
    names = [r["folder"].name for r in (first, second, third)]
    assert names[1] == names[0] + "_2" and names[2] == names[0] + "_3"
    assert all((r["folder"] / "report.pdf").is_file() for r in (first, second, third))
    assert digests(first["folder"]) == first_files and digests(pkg.folder) == before


def test_user_supplied_criteria_are_not_approved_ones(tmp_path):
    proposed = package(tmp_path, "proposed")
    assert npk.user_supplied(proposed.doc) == []
    assert "PROPOSED_6_2" in npk.policy_note(proposed.doc) and "USER_SUPPLIED" not in npk.policy_note(proposed.doc)
    user = package(tmp_path, "user", policy={"tau_out": 1e-7, "n_max": 500})
    assert user.doc["status"] == proposed.doc["status"]  # the status contract is unchanged
    assert sorted(npk.user_supplied(user.doc)) == ["n_max", "tau_out"]
    note = npk.policy_note(user.doc)
    assert "USER_SUPPLIED (tau_out, n_max)" in note and "не утверждены" in note and "не квалификация" in note
    assert "USER_SUPPLIED" in STATUS_BANNER and "не утверждены" in STATUS_BANNER
