"""Helper of test_smoke_driver.py (not a test module): runs ``kkvim_gui.app.main`` in its own process with one fault injected.

    python smoke_inject.py SCENARIO DIR [application arguments...]

Every error dialog of the interface (``QMessageBox.critical``) is replaced by one that writes DIR/dialog_shown.txt and returns:
a regression (a dialog in smoke mode) is then a file to check, not a process that waits for a click. Scenarios:
  callback     an exception in a GUI callback (a QTimer slot) after the start
  startup      an exception while the application object is created
  modal        the check opens a modal dialog and waits (ends only by the time limit)
  frozen       the interface thread stops responding (ends only by the watchdog thread)
  interactive  as ``callback``; the dialog replacement then quits the application (no --smoke-test given)
"""

import sys
import time
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from kkvim_gui import app as appmod


def main():
    scenario, folder = sys.argv[1], Path(sys.argv[2])
    folder.mkdir(parents=True, exist_ok=True)

    def critical(parent, title, text, *args, **kwargs):
        (folder / "dialog_shown.txt").write_text(f"{title}\n{text}", encoding="utf-8")
        if scenario == "interactive":
            QApplication.instance().exit(0)
        return QMessageBox.StandardButton.Ok

    QMessageBox.critical = staticmethod(critical)

    def boom():
        raise RuntimeError("injected interface exception (test)")

    if scenario in ("callback", "interactive"):
        original = appmod.GuiApplication.__init__

        def init(self, *args, **kwargs):
            original(self, *args, **kwargs)
            QTimer.singleShot(200, boom)

        appmod.GuiApplication.__init__ = init
    elif scenario == "startup":
        def init(self, *args, **kwargs):
            boom()

        appmod.GuiApplication.__init__ = init
    elif scenario == "modal":
        appmod.SmokeTest.start = lambda self: QMessageBox(QMessageBox.Icon.Warning, "test", "a modal dialog waits").exec()
    elif scenario == "frozen":
        appmod.SmokeGuard.GRACE = 1.0
        appmod.SmokeTest.start = lambda self: time.sleep(600)
    else:
        raise SystemExit(f"unknown scenario {scenario!r}")
    return appmod.main(sys.argv[3:])


if __name__ == "__main__":
    sys.exit(main())
