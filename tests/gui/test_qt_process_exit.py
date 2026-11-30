"""Process-exit and re-polish crashes of the GUI (KK-VIM-STATIC-RELEASE-FINALIZATION-01).

Both crashes ended a process with an access violation (0xC0000005; exit code 139 under Git Bash) and are checked here
in a separate process, so a regression fails this test with the exit code instead of killing the test run.

- ``Session.apply_theme``: Qt re-polishes a snapshot of all widgets and calls Python event handlers meanwhile; a cyclic
  garbage collection started from such a handler destroyed an unreachable Python-owned widget that was still in the
  snapshot. Seen intermittently in ``test_editing`` (Python 3.13); made deterministic below by a handler that collects.
- Clipboard: a figure copied in a test left its QMimeData in the clipboard; under the offscreen platform of the tests
  the process then crashed after Python's finalization although every test passed (``test_p5_p8_workflow``). The GUI
  conftest empties the clipboard after every test.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

import kkvim_gui  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]

REPOLISH = r"""
import gc, os
os.environ["QT_QPA_PLATFORM"] = "offscreen"
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget
from kkvim_gui.session import Session

app = QApplication([])


class Collecting(QWidget):
    def event(self, e):
        if e.type() == QEvent.Type.StyleChange:  # sent while the style sheet re-polishes every widget
            gc.collect()  # what an automatic collection in any Python handler can do
        return super().event(e)


keep = [Collecting() for _ in range(3)]
gc.disable()
for _ in range(200):  # unreachable Python-owned windows, alive only through reference cycles
    w = QWidget()
    lay = QVBoxLayout(w)
    for _ in range(5):
        lay.addWidget(QLabel("x"))
    w.cycle = w
del w, lay
# The collector stays off: only the collection inside the handler can run, so the garbage is still there when Qt takes
# its snapshot of all widgets (with the collector on, its thresholds decide: the intermittent crash).
session = Session(settings=None)
session.apply_theme()
assert not gc.isenabled()  # the state of the collector is restored
gc.enable()
session.set_theme("dark", persist=False)
assert gc.isenabled()
print("SURVIVED", flush=True)
"""


def child_env():
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    source = str(Path(kkvim_gui.__file__).resolve().parents[1])  # the kkvim_gui under test, not another copy
    env["PYTHONPATH"] = os.pathsep.join(p for p in (source, env.get("PYTHONPATH")) if p)
    return env


def test_apply_theme_survives_a_collection_during_the_repolish(tmp_path):
    script = tmp_path / "repolish.py"
    script.write_text(REPOLISH, encoding="utf-8")
    done = subprocess.run([sys.executable, "-X", "faulthandler", str(script)], env=child_env(), cwd=tmp_path,
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and "SURVIVED" in done.stdout, (done.returncode, done.stdout, done.stderr[-2000:])


def test_copying_a_figure_leaves_a_clean_process_exit(tmp_path):
    test = "tests/gui/test_p5_p8_workflow.py::test_copy_figure_puts_raster_and_svg_in_the_clipboard"
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--basetemp",
                           str(tmp_path / "base"), test], env=child_env(), cwd=ROOT, capture_output=True, text=True,
                          timeout=600)
    assert done.returncode == 0 and "1 passed" in done.stdout, (done.returncode, done.stdout[-2000:],
                                                                 done.stderr[-2000:])
