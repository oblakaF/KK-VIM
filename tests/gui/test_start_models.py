"""«Модель расчёта» on the start page (KK-VIM-COMPLETE-STATIC-RESEARCH-RELEASE-01): one choice of the four calculation directions.

Kirchhoff–Love opens the linear setup (the same as «Новый расчёт»); Uflyand–Mindlin / Reddy open the plate-theories window (D-072),
where the theory is chosen; physical nonlinearity opens the R11 window (D-071). The linear navigation is unchanged.
"""

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
pytest.importorskip("pyqtgraph")

from kkvim_gui.app import GuiApplication  # noqa: E402
from kkvim_gui.main_window.nonlinear_view import NonlinearRunWindow  # noqa: E402
from kkvim_gui.main_window.shear_view import ShearRunWindow  # noqa: E402
from kkvim_gui.session import Session  # noqa: E402


def test_model_card_opens_every_model(qtbot):
    gui = GuiApplication(Session(settings=None))
    main = gui.main_window
    qtbot.addWidget(main)
    start = main.start_view
    assert [b.text() for b in (start.kirchhoff_button, start.shear_button, start.nonlinear_button)] == [
        "Кирхгоф–Лав (линейная)…", "Уфлянд–Миндлин (R8), Редди (R9)…", "Физическая нелинейность (R11)…"]
    start.shear_button.click()
    qtbot.addWidget(gui.shear_window)
    assert isinstance(gui.shear_window, ShearRunWindow) and gui.shear_window.isVisible()
    theories = [gui.shear_window.theory.itemData(i) for i in range(gui.shear_window.theory.count())]
    assert {"fsdt", "tsdt"} <= set(theories)
    start.nonlinear_button.click()
    qtbot.addWidget(gui.nonlinear_window)
    assert isinstance(gui.nonlinear_window, NonlinearRunWindow) and gui.nonlinear_window.isVisible()
    assert main.nav.buttons.keys() == {"start", "setup", "run"}  # the linear navigation is unchanged
    start.kirchhoff_button.click()
    assert main.state == "setup"
    gui.shear_window.close()
    gui.nonlinear_window.close()
    main.close()
