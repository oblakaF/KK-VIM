"""«Модель расчёта» in «Настройка расчёта» (KK-VIM-GUI-USER-WORKFLOW-01): the start page holds the project actions only; the six
calculation models are chosen in the setup, where the existing input-and-run panel of each model is shown on the same page.

Kirchhoff–Love keeps the linear setup; Uflyand–Mindlin / Reddy show the plate-theories panel (D-072) with the theory of the choice;
R11, R10, R12 their own panels (D-071, D-073, D-074). The linear navigation is unchanged; the project keeps the model and its input.
"""

import json

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
pytest.importorskip("pyqtgraph")

from kkvim_gui.app import GuiApplication  # noqa: E402
from kkvim_gui.main_window.nonlinear_view import NonlinearRunWindow  # noqa: E402
from kkvim_gui.main_window.shear_view import ShearRunWindow  # noqa: E402
from kkvim_gui.main_window.vk_view import VKRunWindow  # noqa: E402
from kkvim_gui.model import project_file  # noqa: E402
from kkvim_gui.model.setup_state import MODEL_KEYS, SetupState  # noqa: E402
from kkvim_gui.session import Session  # noqa: E402

PANELS = {"fsdt": ShearRunWindow, "tsdt": ShearRunWindow, "r11": NonlinearRunWindow, "r10": VKRunWindow, "r12": VKRunWindow}


def test_start_page_has_project_actions_only(qtbot):
    gui = GuiApplication(Session(settings=None))
    main = gui.main_window
    qtbot.addWidget(main)
    start = main.start_view
    for name in ("kirchhoff_button", "shear_button", "nonlinear_button", "geometric_button", "combined_button", "fem_button"):
        assert not hasattr(start, name)
    assert [b.text() for b in (start.new_button, start.open_button, start.saved_button)] == [
        "+  Новый расчёт", "Открыть проект…", "Открыть сохранённый расчёт…"]
    start.new_button.click()
    assert main.state == "setup" and main.setup_view.model_combo.currentData() == "kirchhoff"
    main.close()


def test_every_model_is_chosen_in_the_setup_and_shows_its_own_panel(qtbot):
    gui = GuiApplication(Session(settings=None))
    main = gui.main_window
    qtbot.addWidget(main)
    main.show()
    main.new_project()
    sv = main.setup_view
    assert [sv.model_combo.itemData(i) for i in range(sv.model_combo.count())] == list(MODEL_KEYS)
    for key, cls in PANELS.items():
        sv.model_combo.setCurrentIndex(sv.model_combo.findData(key))
        panel = sv.pages.currentWidget()
        assert isinstance(panel, cls) and panel.isVisible() and not panel.isWindow(), key
        assert not sv.run_button.isVisible()  # the panel runs its own model
        if key in ("fsdt", "tsdt"):
            assert panel.theory.currentData() == key and not panel.theory.isEnabled()
        if key in ("r10", "r12"):
            assert panel.model == key.upper()
    assert gui.model_panels["shear"] is sv.panels["shear"]  # one panel for R8 and R9
    sv.model_combo.setCurrentIndex(0)
    assert sv.pages.currentWidget() is sv.scroll and sv.run_button.isVisible()
    assert main.nav.buttons.keys() == {"start", "setup", "run"}  # the linear navigation is unchanged
    assert gui.shear_window is None and gui.nonlinear_window is None and not gui.vk_windows  # no separate window was opened
    main.close()


def test_the_project_keeps_the_model_and_its_input(qtbot, tmp_path):
    gui = GuiApplication(Session(settings=None))
    main = gui.main_window
    qtbot.addWidget(main)
    main.new_project()
    main.setup_model.set_choice(model="tsdt")
    panel = main.setup_view.current_panel()
    panel.set_inputs({"a": 2.0, "b": 1.5, "t": 0.02, "bc": "CC", "n_x": 24, "n_y": 20})
    path = tmp_path / "reddy.kkv"
    assert main._write_project(path, None)
    entry = json.loads(path.read_text(encoding="utf-8"))["setup"]["model"]
    assert entry["key"] == "tsdt" and entry["inputs"]["a"] == 2.0 and entry["inputs"]["t"] == 0.02 and entry["inputs"]["bc"] == "CC"
    assert entry["inputs"]["theory"] == "tsdt"
    plain = tmp_path / "plain.kkv"
    project_file.write(plain, SetupState())
    assert "model" not in json.loads(plain.read_text(encoding="utf-8"))["setup"]  # Kirchhoff–Love: the earlier format
    panel.set_inputs({"a": 1.0, "t": 0.1})  # typed after the save: discarded by opening the project again
    main.ask_unsaved = lambda: "discard"
    assert main.open_project(path)
    st = main.setup_model.state
    assert st.model == "tsdt" and main.setup_view.pages.currentWidget() is panel
    assert panel.inputs()["a"] == 2.0 and panel.inputs()["t"] == 0.02 and panel.bc.currentData() == "CC"
    assert panel.theory.currentData() == "tsdt"
    main.close()
