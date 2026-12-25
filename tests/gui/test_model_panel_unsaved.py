"""Unsaved changes of the embedded model panels (KK-VIM-GUI-USER-WORKFLOW-01, final correction).

Every persistent input of the panel of the chosen model (the widgets its ``inputs()`` / ``set_inputs()`` read and write) is part of
the project's modified state; save / discard / cancel keep their meaning for «Новый расчёт», «Открыть проект…» and closing the
window; restoring a saved project does not mark it modified. Nothing here starts a calculation.
"""

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
pytest.importorskip("pyqtgraph")

from PySide6.QtGui import QCloseEvent  # noqa: E402

from kkvim_gui.app import GuiApplication  # noqa: E402
from kkvim_gui.main_window.setup_view import panel_entries  # noqa: E402
from kkvim_gui.session import Session  # noqa: E402

# A valid input of each model (the values of the earlier demonstrations and tests of these panels).
INPUTS = {
    "fsdt": {"a": 1.0, "b": 1.0, "t": 0.05, "bc": "SSH", "n_x": 16, "n_y": 16, "q": 10000.0},
    "tsdt": {"a": 2.0, "b": 1.5, "t": 0.02, "bc": "CC", "n_x": 24, "n_y": 20},
    "r11": {"n_x": 16, "n_y": 16, "q_levels": [1.0e5, 2.0e5], "policy": {"s_max": 12}},
    "r10": {"n_x": 16, "n_y": 16, "q_bar_levels": [5.0, 10.0]},
    "r12": {"n_x": 16, "n_y": 16, "q_bar_levels": [5.0]},
}


def edits(panel):
    """One user edit of every kind of persistent widget the panel has: (apply, revert)."""
    out = []
    key, edit = sorted(panel.fields.items())[0]
    old = edit.text()
    out.append((lambda e=edit: e.setText("1.25"), lambda e=edit, o=old: e.setText(o)))
    policy = next(iter(panel.policy.values()))
    old_policy = policy.text()
    out.append((lambda e=policy: e.setText("7"), lambda e=policy, o=old_policy: e.setText(o)))
    old_n = panel.n_x.value()
    out.append((lambda: panel.n_x.setValue(old_n + 2), lambda: panel.n_x.setValue(old_n)))
    if hasattr(panel, "bc"):
        old_bc = panel.bc.currentIndex()
        out.append((lambda: panel.bc.setCurrentIndex((old_bc + 1) % panel.bc.count()), lambda: panel.bc.setCurrentIndex(old_bc)))
    if hasattr(panel, "loads"):
        old_loads = panel.loads.text()
        out.append((lambda: panel.loads.setText("3"), lambda: panel.loads.setText(old_loads)))
    if hasattr(panel, "elastic"):
        old_el = panel.elastic.isChecked()
        out.append((lambda: panel.elastic.setChecked(not old_el), lambda: panel.elastic.setChecked(old_el)))
    return out


def make(qtbot):
    gui = GuiApplication(Session(settings=None))
    main = gui.main_window
    qtbot.addWidget(main)
    main.new_project()
    return main


def mark(main):
    return main.windowTitle().endswith("●")


@pytest.mark.parametrize("model", list(INPUTS))
def test_every_persistent_panel_input_is_an_unsaved_change(qtbot, tmp_path, model):
    main = make(qtbot)
    main.setup_model.set_choice(model=model)
    panel = main.setup_view.current_panel()
    panel.set_inputs(INPUTS[model])
    assert main.modified  # another model than the initial form
    assert main._write_project(tmp_path / f"{model}.kkv", None)
    assert not main.modified and not mark(main)
    for apply, revert in edits(panel):
        apply()
        assert main.modified and mark(main)  # the header and the window title show it at once
        revert()
        assert not main.modified and not mark(main)  # back to the saved input: no change
    panel.fields[sorted(panel.fields)[0]].setText("abc")  # an invalid value is also a change (not ignored as unparsable)
    assert main.modified
    main.close()


def test_cancel_keeps_every_typed_value_for_new_open_and_close(qtbot, tmp_path):
    main = make(qtbot)
    main.setup_model.set_choice(model="r11")
    panel = main.setup_view.current_panel()
    panel.set_inputs(INPUTS["r11"])
    other = tmp_path / "other.kkv"
    assert main._write_project(other, None)
    path = tmp_path / "mine.kkv"
    assert main._write_project(path, None)
    panel.fields[sorted(panel.fields)[0]].setText("0.75")
    panel.loads.setText("1e5; 3e5")
    typed = panel_entries(panel)
    asked = []
    main.ask_unsaved = lambda: asked.append(1) or "cancel"
    assert not main.new_project()
    assert not main.open_project(other)
    main.confirm_close = True
    event = QCloseEvent()
    main.closeEvent(event)
    assert not event.isAccepted()
    assert len(asked) == 3  # asked every time
    assert panel_entries(panel) == typed and main.modified and main.project_path == path  # nothing replaced or lost
    main.confirm_close = False
    main.close()


def test_save_from_the_question_then_reopen_restores_the_input_unmodified(qtbot, tmp_path):
    main = make(qtbot)
    main.setup_model.set_choice(model="fsdt")
    panel = main.setup_view.current_panel()
    panel.set_inputs(INPUTS["fsdt"])
    path = tmp_path / "mindlin.kkv"
    assert main._write_project(path, None)
    panel.fields["t"].setText("0.04")
    panel.n_y.setValue(20)
    typed = panel.inputs()
    main.ask_unsaved = lambda: "save"
    assert main.new_project()  # «Сохранить» writes the open file, then the initial form is shown
    assert main.setup_model.state.model == "kirchhoff" and not main.modified and main.project_path is None
    main.close()

    again = make(qtbot)  # a new window: the input comes from the file alone
    assert again.open_project(path)
    restored = again.setup_view.current_panel()
    # the same values (the fields show them as the file stores them, e.g. 210000000000.0 for a typed 2.1e11)
    assert again.setup_model.state.model == "fsdt" and restored.inputs() == typed
    assert restored.inputs()["t"] == 0.04 and restored.inputs()["n_y"] == 20
    assert not again.modified and not mark(again)  # the programmatic restoration is not a change
    again.close()


def test_discard_replaces_the_input_and_restoration_clears_options_absent_from_the_file(qtbot, tmp_path):
    main = make(qtbot)
    main.setup_model.set_choice(model="r11")
    panel = main.setup_view.current_panel()
    panel.set_inputs({**INPUTS["r11"], "policy": {}})
    path = tmp_path / "r11.kkv"
    assert main._write_project(path, None)
    saved = panel_entries(panel)
    panel.policy["s_max"].setText("40")  # an option the saved project does not have
    panel.elastic.setChecked(True)
    main.ask_unsaved = lambda: "discard"
    assert main.open_project(path)
    assert panel_entries(panel) == saved and panel.policy["s_max"].text() == "" and not panel.elastic.isChecked()
    assert not main.modified
    main.close()


def test_switching_models_and_back_is_not_a_change_and_kirchhoff_ignores_panels(qtbot, tmp_path):
    main = make(qtbot)
    main.setup_model.set_choice(model="r10")
    main.setup_view.current_panel().set_inputs(INPUTS["r10"])
    assert main._write_project(tmp_path / "r10.kkv", None)
    main.setup_model.set_choice(model="r12")
    assert main.modified
    main.setup_model.set_choice(model="r10")
    assert not main.modified
    main.new_project()  # the initial form (nothing to ask: the project was saved)
    main.setup_model.set_choice(model="r12")
    main.setup_view.current_panel().n_x.setValue(30)  # a panel of a model that is not chosen afterwards
    main.setup_model.set_choice(model="kirchhoff")
    assert not main.modified  # Kirchhoff–Love: the setup form alone is the project
    main.close()


# --- M-1 (QA of KK-VIM-GUI-USER-WORKFLOW-01): the input of one project must not reach another ------------------------------------

def defaults_of(model, qtbot):
    """The entries of the panel of ``model`` in a fresh application (its own defaults)."""
    main = make(qtbot)
    main.setup_model.set_choice(model=model)
    entries = panel_entries(main.setup_view.current_panel())
    main.close()
    return entries


def typed(panel, model):
    panel.set_inputs(INPUTS[model])
    first = sorted(panel.fields)[0]
    panel.fields[first].setText("3.5")  # a value no default has
    panel.policy[sorted(panel.policy)[0]].setText("9")
    return panel_entries(panel)


@pytest.mark.parametrize("model", list(INPUTS))
def test_m1_a_new_project_starts_every_panel_from_its_defaults(qtbot, tmp_path, model):
    defaults = defaults_of(model, qtbot)
    main = make(qtbot)
    main.setup_model.set_choice(model=model)
    panel = main.setup_view.current_panel()
    typed(panel, model)
    path = tmp_path / "previous.kkv"
    assert main._write_project(path, None)  # the previous project, saved
    assert main.new_project()  # nothing unsaved: no question
    main.setup_model.set_choice(model=model)
    assert panel_entries(main.setup_view.current_panel()) == defaults and main.project_path is None
    main.close()


@pytest.mark.parametrize("model", list(INPUTS))
def test_m1_b_discarded_edits_do_not_stay_in_the_panel(qtbot, tmp_path, model):
    defaults = defaults_of(model, qtbot)
    main = make(qtbot)
    main.setup_model.set_choice(model=model)
    panel = main.setup_view.current_panel()
    panel.set_inputs(INPUTS[model])
    saved = tmp_path / "saved.kkv"
    assert main._write_project(saved, None)
    restored = panel.inputs()  # values (the fields show them as the file stores them after opening)
    typed(panel, model)
    main.ask_unsaved = lambda: "discard"
    assert main.new_project()
    main.setup_model.set_choice(model=model)
    assert panel_entries(panel) == defaults  # «Не сохранять» + new: the defaults, not the discarded edit
    typed(panel, model)
    assert main.modified  # the model and its typed input differ from the new (untitled) form
    assert main.open_project(saved)  # discard again, then open: exactly the saved input
    assert panel.inputs() == restored and not main.modified
    main.close()


@pytest.mark.parametrize("model", list(INPUTS))
def test_m1_c_a_file_without_optional_inputs_gets_the_defaults_not_the_previous_project(qtbot, tmp_path, model):
    import json

    defaults = defaults_of(model, qtbot)
    main = make(qtbot)
    main.setup_model.set_choice(model=model)
    panel = main.setup_view.current_panel()
    typed(panel, model)
    assert main._write_project(tmp_path / "previous.kkv", None)
    sparse = tmp_path / "sparse.kkv"  # a hand-made file: the model with no inputs at all
    doc = json.loads((tmp_path / "previous.kkv").read_text(encoding="utf-8"))
    doc["setup"]["model"]["inputs"] = {}
    sparse.write_text(json.dumps(doc), encoding="utf-8")
    assert main.open_project(sparse)
    assert main.setup_model.state.model == model
    assert panel_entries(panel) == defaults and not main.modified
    main.close()


def test_m1_cancel_and_model_switching_keep_the_current_inputs(qtbot, tmp_path):
    main = make(qtbot)
    entries = {}
    for model in ("fsdt", "r11", "r10", "r12"):  # one project: every panel keeps what was typed while switching
        main.setup_model.set_choice(model=model)
        entries[model] = typed(main.setup_view.current_panel(), model)
    main.setup_model.set_choice(model="tsdt")  # R9 shares the R8 panel: the same typed values, its own theory
    assert panel_entries(main.setup_view.current_panel()) == entries["fsdt"]
    for model in ("fsdt", "r11", "r10", "r12"):
        main.setup_model.set_choice(model=model)
        assert panel_entries(main.setup_view.current_panel()) == entries[model], model
    other = tmp_path / "other.kkv"
    assert main._write_project(other, None)
    main.setup_view.current_panel().n_x.setValue(30)
    now = {m: panel_entries(main.setup_view._panel(m)) for m in ("fsdt", "r11", "r10", "r12")}
    main.ask_unsaved = lambda: "cancel"
    assert not main.new_project() and not main.open_project(other)
    assert {m: panel_entries(main.setup_view._panel(m)) for m in now} == now and main.modified
    main.close()
