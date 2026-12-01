"""R11-N1: «Стоп» after the end of the command is not a cancellation.

QA (R11 GUI check 10, race) found that a Stop pressed after the process had already finished and saved its package (between two
200 ms polls) recorded "cancelled" and reported «результаты не сохранены» although the complete package existed. The stop now keeps
the actual completion state through the normal path (``NonlinearJob.poll`` and ``NonlinearRunWindow._finished``):

- a genuine stop during the calculation: "cancelled", no process, no folder, no partial folder;
- finished and saved before the stop (all levels accepted, exit 0; a protective stop, exit 6): "saved", the package opens;
- ended without a package before the stop (refused input): "refused", no folder;
- an invalid or incomplete package: reported as not read, the analysis is not offered;
- the package renamed into place when the stop kills the process: the package state, not a cancellation.

The window's timer is stopped to hold the poll, as in the QA scenario; nothing of the computation is changed.
"""

import json
import time

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
pytest.importorskip("pyqtgraph")

from kkvim_gui.backend import nonlinear_job as nj  # noqa: E402
from kkvim_gui.backend import nonlinear_package as npk  # noqa: E402
from kkvim_gui.main_window.nonlinear_view import NonlinearRunWindow  # noqa: E402
from kkvim_gui.session import Session  # noqa: E402

E0T4 = 4.2e7 / 2e-4 * 0.02**4  # q_bar = 1 at a = 1 m
BASE = {"a": 1.0, "b": 1.0, "t": 0.02, "sigma_s": 4.2e7, "e_s": 2e-4}
TINY = {**BASE, "q_levels": [0.5 * E0T4], "n_x": 8, "n_y": 8}
PROTECTIVE = {**BASE, "q_levels": [1.0 * E0T4, 2.0 * E0T4, 3.0 * E0T4], "n_x": 12, "n_y": 12, "policy": {"n_max": 5}}
REFUSED = {**BASE, "q_levels": [2.0 * E0T4, 1.0 * E0T4], "n_x": 8, "n_y": 8}
BIG = {**BASE, "q_levels": [1.0 * E0T4, 2.0 * E0T4, 3.0 * E0T4, 4.0 * E0T4], "n_x": 96, "n_y": 96}


def finished_before_stop(qtbot, tmp_path, case, damage=None):
    """Start, hold the poll, let the process end by itself, optionally damage the package, then the confirmed Stop."""
    w = NonlinearRunWindow(Session(settings=None), tmp_path / "runs")
    qtbot.addWidget(w)
    w.set_inputs(case)
    job = w.start()
    assert job is not None
    w.timer.stop()  # Stop comes between two timer ticks
    job._process.wait(300)
    if damage is not None:
        damage(job.out)
    record = w.cancel()
    assert w.job is None and record is w.record and job._process.poll() is not None
    assert not any((tmp_path / "runs").glob(".*kkvim-partial*"))
    assert w.run_button.isEnabled() and not w.stop_button.isEnabled() and not w.timer.isActive()
    return w, job, record


def test_stop_after_saved_completion_keeps_the_package(qtbot, tmp_path):
    w, job, record = finished_before_stop(qtbot, tmp_path, TINY)
    assert record["state"] == nj.SAVED and record["exit_code"] == 0 and record["stop_requested"] is True
    assert record["folder"] == str(job.out) and (job.out / "result.json").is_file()
    assert w.last_folder == job.out and w.analysis_button.isEnabled()
    text = w.state.text()
    assert text.startswith("Расчёт завершён") and "не сохранены" not in text and "остановлен" not in text and "пакет сохранён" in text
    assert npk.load(job.out).doc["levels_accepted"] == 1


def test_stop_after_protective_termination_keeps_the_package(qtbot, tmp_path):
    w, job, record = finished_before_stop(qtbot, tmp_path, PROTECTIVE)
    assert record["state"] == nj.SAVED and record["exit_code"] == 6 and record["stop_requested"] is True
    doc = npk.load(job.out).doc
    assert doc["status"] == "STOPPED_AT_LEVEL" and any(not lv["accepted"] for lv in doc["levels"])
    assert w.analysis_button.isEnabled() and "STOPPED_AT_LEVEL" in w.state.text() and "не сохранены" not in w.state.text()


def test_stop_after_refused_input_is_not_a_cancellation(qtbot, tmp_path):
    w, job, record = finished_before_stop(qtbot, tmp_path, REFUSED)
    assert record["state"] == nj.REFUSED and record["exit_code"] in (2, 3) and record["folder"] is None
    assert not job.out.exists() and not w.analysis_button.isEnabled() and "не выполнен" in w.state.text()


@pytest.mark.parametrize("damage", [
    lambda out: (out / "result.json").write_text("{", encoding="utf-8"),
    lambda out: (out / "load_deflection.csv").unlink(),
    lambda out: (out / "result.json").write_text(json.dumps({"schema": "other/1"}), encoding="utf-8"),
], ids=["unreadable", "incomplete", "not_r11"])
def test_stop_after_completion_with_an_invalid_package(qtbot, tmp_path, damage):
    w, job, record = finished_before_stop(qtbot, tmp_path, TINY, damage)
    assert record["state"] == nj.SAVED and record["stop_requested"] is True  # the process state; the package is checked on reading
    with pytest.raises(npk.PackageError):
        npk.load(job.out)
    assert w.last_folder is None and not w.analysis_button.isEnabled()
    assert w.state.text().startswith("Пакет результатов не прочитан") and "не сохранены" not in w.state.text()


def test_genuine_stop_during_the_calculation_is_a_cancellation(tmp_path):
    job = nj.NonlinearJob(BIG, tmp_path / "runs" / "r11_big")
    try:
        while len(job.events) < 2 and job._process.poll() is None:
            time.sleep(0.05)
        assert job._process.poll() is None
        assert job.terminate() is True
    finally:
        if job._process.poll() is None:
            job._process.kill()
    record = job.poll()
    assert record["state"] == nj.CANCELLED and record["folder"] is None and "stop_requested" not in record
    assert not job.out.exists() and not any((tmp_path / "runs").glob(".*kkvim-partial*"))


def test_package_in_place_when_the_stop_kills_the_process(tmp_path):
    """The command renames its complete package to --out as its last step; a kill after the rename keeps the package state."""
    job = nj.NonlinearJob(BIG, tmp_path / "runs" / "r11_big")
    try:
        while not job.events and job._process.poll() is None:
            time.sleep(0.05)
        assert job._process.poll() is None
        job.out.mkdir(parents=True)
        (job.out / "result.json").write_text("{}", encoding="utf-8")  # stands for the renamed package
        assert job.terminate() is True
    finally:
        if job._process.poll() is None:
            job._process.kill()
    record = job.poll()
    assert record["state"] == nj.SAVED and record["folder"] == str(job.out) and record["stop_requested"] is True
