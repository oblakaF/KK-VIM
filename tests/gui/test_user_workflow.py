"""KK-VIM-GUI-USER-WORKFLOW-01: the unified calculation workflow (Builder tests).

- the live FEM for one load or a series is the comparison of the chosen VIM-N with FEM, with the single-run budgets;
- comparison plans state the effective budget (normative D-047: exactly s = 1, never a budget of 100);
- the inputs typed with other units reach the solver, the references, the series, the comparison and the project unchanged, and the
  result shows the immutable input the solver received; a mismatch with the archived references names both sides;
- display scale: an automatic 1-2-5 factor also below 1, the true scale kept; max|w|/h shown without any threshold;
- R4 (research) gives cycles from the recorded centre values.
"""

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")
pytest.importorskip("pyqtgraph")

import numpy as np  # noqa: E402
from PySide6.QtWidgets import QLabel  # noqa: E402

from kkvim_gui.backend import benchmarks, d2_job, fem_job  # noqa: E402
from kkvim_gui.model import approximations as ap  # noqa: E402
from kkvim_gui.model.setup_state import SetupState, display_options, to_request, to_series_requests  # noqa: E402

INPUT = (("a", "250", "cm"), ("b", "1200", "mm"), ("h", "0,012", "m"), ("E", "70", "GPa"), ("q", "3", "kPa"))


def typed(state=None, **choices):
    st = state or SetupState()
    for key, text, unit in INPUT:
        st = st.with_text(key, text).with_unit(key, unit)
    return st.with_text("n_x", "20").with_text("n_y", "16").with_choice(**choices) if choices else st.with_text("n_x", "20").with_text("n_y", "16")


@pytest.mark.parametrize("supports, N, choices, texts, key, value", [
    ("SSSS", 2, {"r4_mode": "research_fixed"}, {"half_steps": "6"}, "cmp_r4_half_steps", 6),
    ("SSSS", 4, {"ssss_research": True}, {"half_steps": "12", "n_x": "40", "n_y": "40"}, "cmp_r46_half_steps", 12),
    ("CCCC", 3, {}, {}, "cmp_cccc_s26", 4),
    ("CCCC", 1, {}, {}, "cmp_cccc_s1", 5),
])
def test_fem_for_a_single_run_is_a_comparison_of_the_chosen_vim_n(supports, N, choices, texts, key, value):
    st = SetupState().with_choice(supports=supports, N=N).with_choice(**choices)
    if supports == "CCCC":
        st = st.with_choice(cccc_half_steps=value)
    for k, v in texts.items():
        st = st.with_text(k, v)
    c = ap.as_comparison(st.with_choice(cmp_fem=True))
    assert c.compare and c.approximations == frozenset({N}) and c.cmp_fem and getattr(c, key) == value
    assert c.cmp_r4_mode == st.r4_mode and c.cmp_ssss_research == st.ssss_research
    item = ap.plan(c)[0]
    assert item.N == N and item.requested_s == value and item.runnable, item.problems


def test_the_normative_mode_is_planned_as_one_half_step():
    st = SetupState().with_choice(compare=True, approximations={2, 3})
    for item in ap.plan(st):
        assert item.budget.startswith("ровно s = 1") and item.requested_s == 1 and "100" not in item.budget


def test_the_main_window_runs_fem_with_a_single_vim_n_as_a_comparison(qtbot):
    from kkvim_gui.app import GuiApplication
    from kkvim_gui.session import Session

    gui = GuiApplication(Session(settings=None))
    main = gui.main_window
    qtbot.addWidget(main)
    main.new_project()
    main.setup_model.set_choice(N=3, cmp_fem=True)
    started = []
    main._start_comparison = lambda snapshot: started.append(snapshot) or "comparison"
    assert main._start_run() == "comparison"
    assert started[0].compare and started[0].approximations == frozenset({3}) and started[0].cmp_fem
    assert "VIM-3" in main.setup_view.approx_plan.text()
    main.close()


def test_the_typed_inputs_reach_every_calculation_unchanged(tmp_path):
    from kkvim_gui.model import project_file

    st = typed()
    r = to_request(st)
    assert (r.a, r.b, r.t, r.E, r.q) == (2.5, 1.2, 0.012, 7e10, 3000.0)
    for inputs in (d2_job.worker_input(r), fem_job.request_input(r, 8, 8)):
        assert (inputs["a"], inputs["b"], inputs["t"], inputs["E"], inputs["q"]) == (2.5, 1.2, 0.012, 7e10, 3000.0)
    series = to_series_requests(st.with_choice(load_mode="series").with_text("q_series", "1; 2"))
    assert [(x.a, x.b, x.t, x.q) for x in series] == [(2.5, 1.2, 0.012, 1000.0), (2.5, 1.2, 0.012, 2000.0)]
    for item in ap.plan(ap.as_comparison(st.with_choice(cmp_fem=True))):
        assert (item.request.a, item.request.b, item.request.t) == (2.5, 1.2, 0.012)
    path = tmp_path / "p.kkv"
    project_file.write(path, st)
    assert project_file.read(path).state == st


def test_the_result_shows_the_input_the_solver_received_and_names_archived_references(qtbot):
    from kkvim_gui.analysis.results import OverviewTab
    from kkvim_gui.backend import kkvim_adapter
    from kkvim_gui.model.setup_state import summary_rows
    from kkvim_gui.session import Session

    st = typed()
    o = kkvim_adapter.execute(to_request(st))
    tab = OverviewTab(Session(settings=None), o, None, summary_rows(st), "1 s")
    qtbot.addWidget(tab)
    texts = " ".join(lb.text() for lb in tab.findChildren(QLabel))
    assert "a = 2,5 m" in texts and "b = 1,2 m" in texts and "h = 12 mm" in texts and "a 250 cm" in texts
    wrong = benchmarks._input_mismatches(o.request, {"a": 1.0, "t": 0.01, "E": 2.1e11, "nu": 0.3, "q": 1000.0}, [1.0])
    assert "a, m: этот расчёт 2.5, архивный эталон 1.0" in wrong
    assert any("этот расчёт 0.012 m (12 mm), архивный эталон 0.01 m (10 mm)" in w for w in wrong)


def test_the_display_scale_reduces_a_large_deflection_and_keeps_the_true_scale(qtbot):
    from kkvim_gui.analysis import surface
    from kkvim_gui.analysis.results import FieldsTab
    from kkvim_gui.backend import kkvim_adapter
    from kkvim_gui.model.setup_state import summary_rows
    from kkvim_gui.session import Session

    x, y = np.linspace(0, 1, 5), np.linspace(0, 1, 5)
    assert surface.auto_factor(x, y, np.full((5, 5), 0.5)) == 0.2  # 0.1 m drawn for 0.5 m: reduced, 1-2-5
    assert surface.exaggeration_text(0.2).startswith("Прогиб уменьшен ×0,2")
    st = SetupState().with_text("n_x", "16").with_text("n_y", "8")
    o = kkvim_adapter.execute(to_request(st))
    tab = FieldsTab(Session(settings=None), o, summary_rows(st))
    qtbot.addWidget(tab)
    assert tab.side.factor == tab.side.auto > 1 and tab.side_factor.currentText().startswith("Авто")
    true_scale = next(i for i in range(tab.side_factor.count()) if tab.side_factor.itemData(i) == 1.0)
    tab.side_factor.setCurrentIndex(true_scale)
    assert tab.side.factor == 1.0
    assert np.array_equal(tab.side.section()[2], o.w[:, tab.side.j])  # the values are never scaled
    ratio = next(lb for lb in tab.findChildren(QLabel) if lb.text().startswith("max|w| / h"))
    assert "Порога программа не вводит" in ratio.toolTip()


def test_r4_research_offers_cycles_before_the_run():
    st = SetupState().with_choice(N=2, r4_mode="research_fixed").with_text("n_x", "16").with_text("n_y", "8").with_text("half_steps", "6")
    options = {o.key: o for o in display_options(st)}
    assert all(options[k].possible for k in (1, 2, 3))
    st4 = st.with_text("half_steps", "4")
    assert not {o.key: o for o in display_options(st4)}[3].possible
    normative = SetupState().with_choice(N=2).with_text("n_x", "16").with_text("n_y", "8")
    assert not any(o.possible for o in display_options(normative) if o.key in (1, 2, 3))


def test_the_iteration_tab_draws_the_recorded_centre_and_states_an_empty_graph(qtbot):
    from kkvim_gui.analysis.results import HistoryTab
    from kkvim_gui.backend import kkvim_adapter, vim_cycles
    from kkvim_gui.session import Session

    st = SetupState().with_choice(N=2, r4_mode="research_fixed").with_text("n_x", "16").with_text("n_y", "8").with_text("half_steps", "5")
    o = kkvim_adapter.execute(to_request(st))
    tab = HistoryTab(Session(settings=None), o)
    qtbot.addWidget(tab)
    assert [s for s, _ in tab.centre_points] == [1, 2, 3, 4, 5] and tab.centre_empty.isHidden()
    rows = {row["s"]: row for row in o.history}
    assert all(abs(w - rows[s]["w_centre"]) <= 4 * 2.0**-53 * abs(w) for s, w in tab.centre_points)
    assert tab.centre_points[-1][1] == vim_cycles.centre_series(o)[-1][1]
    normative = kkvim_adapter.execute(to_request(SetupState().with_choice(N=2).with_text("n_x", "16").with_text("n_y", "8")))
    tab = HistoryTab(Session(settings=None), normative)
    qtbot.addWidget(tab)
    assert not tab.empty.isHidden() and "один полушаг" in tab.empty.text() and tab.figure.isHidden()
    odd = kkvim_adapter.execute(to_request(SetupState().with_choice(N=2, r4_mode="research_fixed").with_text("n_x", "15")
                                          .with_text("n_y", "8").with_text("half_steps", "3")))
    tab = HistoryTab(Session(settings=None), odd)
    qtbot.addWidget(tab)
    assert not tab.centre_points and "не интерполируется" in tab.centre_empty.text()
