"""GUI tests run without a visible display (QT_QPA_PLATFORM=offscreen) unless set otherwise.

Qt window tests need the "gui" extra and the "gui-test" group:
    uv sync --extra gui --group gui-test
Without them those modules are skipped (pytest.importorskip).
"""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture(autouse=True)
def _clipboard_emptied_after_the_test():
    """The clipboard is global state: a test that copies a figure leaves its QMimeData there. Under the offscreen
    platform of these tests such an object is destroyed after Python's finalization and the process ends with an
    access violation (0xC0000005) although every test passed (PySide6 6.12; the native Windows platform of the program
    is not affected). Every test therefore ends with an empty clipboard."""
    yield
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        return
    app = QApplication.instance()
    if app is not None:
        app.clipboard().clear()
