"""Corrections of the R8/R9 GUI found by QA (R89 QA 01) and in integration (KK-VIM-COMPLETE-STATIC-RESEARCH-RELEASE-01).

- R89-REP-1: two reports of one package in the same second: the second one failed (WinError 183). Now every report gets its own
  folder (``export.allocate_folder``); no report and no calculation package is overwritten.
- PROT: ``start_reference`` called directly on a protective package (no numerical result) started the reference process and then
  raised AttributeError (no reference tab). Now nothing is started and nothing raised.
- Comparison of three theories: a diagnostic Kirchhoff field (field_diagnostic.csv) is never compared (the rule of
  benchmarks.compare); the fixed-budget research field of CCCC N = 1 (8 half-steps, D-061) stays permitted.
- Status presentation: MAX_HALFSTEPS is shown as a fixed budget, not convergence; CONVERGED as user-supplied criteria, not approved
  and not a qualification. The statuses themselves are unchanged.
"""

import hashlib
import shutil
import time
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
pytest.importorskip("pyqtgraph")

from kkvim_gui.analysis import shear_report  # noqa: E402
from kkvim_gui.analysis.shear_compare import ComparisonWindow  # noqa: E402
from kkvim_gui.analysis.shear_window import ShearAnalysisWindow  # noqa: E402
from kkvim_gui.app import GuiApplication  # noqa: E402
from kkvim_gui.backend import shear_job as sj  # noqa: E402
from kkvim_gui.backend import shear_package as spk  # noqa: E402
from kkvim_gui.session import Session  # noqa: E402

CASE = {"a": 1.0, "b": 1.0, "t": 0.1, "E": 2.1e11, "nu": 0.3, "q": 1.0e4, "n_x": 12, "n_y": 12}


def digests(folder):
    return {p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.rglob("*")) if p.is_file()}


def run(job, timeout=300):
    t0 = time.monotonic()
    while job.poll() is None:
        assert time.monotonic() - t0 < timeout
        time.sleep(0.05)
    return job.record


def shear(tmp_path, name, theory="fsdt", **change):
    record = run(sj.ShearJob(theory, {**CASE, "N": 1, "mode": "standard", "bc": "SSH", **change}, tmp_path / name))
    assert record["state"] == sj.SAVED, record
    return spk.load(record["folder"])


def kirchhoff(tmp_path, name, bc="SSH"):
    record = run(sj.KirchhoffJob({**CASE, "bc": bc}, tmp_path / name))
    assert record["state"] == sj.SAVED, record
    return Path(record["folder"])


@pytest.fixture(scope="module")
def ssh_packages(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("r89_corrections")
    return tmp, kirchhoff(tmp, "kirchhoff"), shear(tmp, "fsdt").folder, shear(tmp, "tsdt", "tsdt", kappa2=None).folder


def test_reports_in_the_same_second_get_their_own_folders(ssh_packages, qtbot, tmp_path, monkeypatch):
    _, _, fsdt, _ = ssh_packages
    win = ShearAnalysisWindow(Session(settings=None), spk.load(fsdt), tmp_path / "work")
    qtbot.addWidget(win)
    package_before = digests(fsdt)
    monkeypatch.setattr(shear_report.time, "strftime", lambda *a: "20261129_120000")  # one second for every report
    first = win.build_report(tmp_path / "reports", "ru")
    first_files = digests(first["folder"])
    second = win.build_report(tmp_path / "reports", "en")
    third = win.build_report(tmp_path / "reports", "ru")
    names = [r["folder"].name for r in (first, second, third)]
    assert names[1] == names[0] + "_2" and names[2] == names[0] + "_3"
    assert all((r["folder"] / "report.pdf").is_file() and r["manifest"].is_file() for r in (first, second, third))
    assert digests(first["folder"]) == first_files and digests(fsdt) == package_before


def test_direct_reference_on_a_protective_package(qtbot, tmp_path):
    pkg = shear(tmp_path, "protective", tau_solve=1e-30)
    assert not pkg.has_result and pkg.doc["status"] == "ERROR_SOLVE_ACCURACY"
    win = ShearAnalysisWindow(Session(settings=None), pkg, tmp_path / "work")
    qtbot.addWidget(win)
    assert win.start_reference() is None  # no AttributeError, no process
    assert win.reference_job is None and win.reference is None and not win.timer.isActive()
    assert not list((tmp_path / "work").glob("reference_shear_*.json"))


def test_three_theories_refuse_a_diagnostic_kirchhoff_field(ssh_packages, qtbot, tmp_path, monkeypatch):
    tmp, k_folder, fsdt, tsdt = ssh_packages
    window = ComparisonWindow(Session(settings=None), k_folder, fsdt, tsdt)  # an accepted Kirchhoff field: compared
    qtbot.addWidget(window)
    assert window.kirchhoff["role"] == "accepted" and len(window.rows) == 3
    diag = tmp_path / "kirchhoff_diagnostic"  # the file name a run that did not end as requested writes (export.field_file_name)
    shutil.copytree(k_folder, diag)
    (diag / "field.csv").rename(diag / "field_diagnostic.csv")
    with pytest.raises(spk.PackageError, match="диагностическое"):
        ComparisonWindow(Session(settings=None), diag, fsdt, tsdt)
    from PySide6.QtWidgets import QMessageBox

    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a, **k: warnings.append(a[2]))
    gui = GuiApplication(Session(settings=None), protocol_dir=str(tmp_path / "protocols"))
    qtbot.addWidget(gui.main_window)
    assert gui.open_shear_comparison(diag, fsdt, tsdt) is None and "диагностическое" in warnings[0]
    gui.main_window.close()


def test_fixed_budget_cccc_kirchhoff_research_field_stays_comparable(qtbot, tmp_path):
    k_folder = kirchhoff(tmp_path, "kirchhoff_cc", "CC")
    assert (k_folder / "field_research.csv").is_file()
    fsdt = shear(tmp_path, "fsdt_cc", bc="CC").folder
    tsdt = shear(tmp_path, "tsdt_cc", "tsdt", bc="CC", kappa2=None).folder
    window = ComparisonWindow(Session(settings=None), k_folder, fsdt, tsdt)
    qtbot.addWidget(window)
    assert window.kirchhoff["role"] == "research" and len(window.rows) == 3


def test_status_presentation(ssh_packages, qtbot, tmp_path):
    _, _, fsdt, _ = ssh_packages
    budget = spk.load(fsdt)
    assert budget.doc["status"] == "MAX_HALFSTEPS"
    assert "фиксированный бюджет" in spk.status_note(budget.doc) and "не сходимость" in spk.status_note(budget.doc)
    user = shear(tmp_path, "user_criteria", eps_E=1e-3, eps_w=1e-3, s_max=200)
    assert user.doc["status"] == "CONVERGED"  # the status contract is unchanged
    note = spk.status_note(user.doc, "ru")
    assert "USER_SUPPLIED" in note and "не утверждены" in note and "не квалификация" in note
    win = ShearAnalysisWindow(Session(settings=None), user, tmp_path / "work")
    qtbot.addWidget(win)
    assert note in spk.figure_marks(win.view, "ru") and "not approved" in " ".join(spk.figure_marks(win.view, "en"))
    report = win.build_report(tmp_path / "reports", "ru")
    assert (report["folder"] / "report.pdf").is_file()
    comparison_note = spk.status_note(budget.doc)
    assert comparison_note.startswith("MAX_HALFSTEPS")
