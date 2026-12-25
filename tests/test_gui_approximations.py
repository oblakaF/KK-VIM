"""VIM-N approximations and their comparison, without Qt (GUI-VIM-N16-COMPARISON-01).

- every selected VIM-N gets its own snapshot and request with ITS N and its route's explicit budget (never a cycle of N = 1);
- the budgets differ by route and are explicit choices (CCCC N = 1: 1…8, N = 2–6: 1 or 2; SSSS R4 and N = 4–6);
- SSSS N = 4–6 is not run without the explicit research choice; a request outside a route's domain is refused with the
  solver's reason;
- the project file keeps version 1 for setups without comparison choices and reads both versions;
- the cycle labels are «Цикл k» / "Cycle k" with the keys 1, 2, 3 unchanged.
"""

import pytest

from kkvim_gui.backend import vim_cycles
from kkvim_gui.backend.request import R4_NORMATIVE, R4_RESEARCH_STOP, ROUTE_CCCC_N1, ROUTE_CCCC_N23, ROUTE_CCCC_N46, ROUTE_R3, ROUTE_R4, ROUTE_SSSS_N46
from kkvim_gui.model import approximations as ap
from kkvim_gui.model import project_file as pf
from kkvim_gui.model.setup_state import DISPLAY_KEYS, DISPLAY_TITLES, SetupState, to_config, validate


def ssss(n="40", **choices):
    st = SetupState()
    for key, text in (("a", "1"), ("b", "1"), ("h", "10"), ("E", "210"), ("nu", "0,3"), ("q", "1"), ("n_x", n), ("n_y", n)):
        st = st.with_text(key, text)
    return st.with_choice(compare=True, **choices)


def cccc(n="32", **choices):
    return ssss(n).with_choice(supports="CCCC").with_choice(**choices)


def test_cycle_labels_and_keys():
    assert [vim_cycles.label(k) for k in (1, 2, 3)] == ["Цикл 1", "Цикл 2", "Цикл 3"]
    assert vim_cycles.label(2, "en") == "Cycle 2"
    assert vim_cycles.cycle_text(1) == "Цикл 1 (k = 1, s = 2: Y¹, X²)"
    assert DISPLAY_KEYS == ("kkvim", 1, 2, 3, "navier", "d2")  # the saved keys 1, 2, 3 are cycles k
    assert DISPLAY_TITLES[3] == "Цикл 3 — k=3, s=6" and "VIM" not in "".join(map(str, DISPLAY_TITLES.values()))
    assert "VIM-N" in vim_cycles.OWNER_NOTE and "не приближения VIM-2, VIM-3" in vim_cycles.OWNER_NOTE


def test_each_approximation_runs_with_its_own_N_and_route():
    st = ssss(approximations={1, 2, 3, 4, 5, 6}, cmp_r4_mode=R4_RESEARCH_STOP, cmp_ssss_research=True, cmp_r46_half_steps=12)
    plan = ap.plan(st)
    assert [(i.N, i.route) for i in plan] == [(1, ROUTE_R3), (2, ROUTE_R4), (3, ROUTE_R4), (4, ROUTE_SSSS_N46), (5, ROUTE_SSSS_N46),
                                              (6, ROUTE_SSSS_N46)]
    assert all(i.runnable for i in plan), [i.problems for i in plan]
    assert [i.request.N for i in plan] == [1, 2, 3, 4, 5, 6]
    assert plan[1].request.r4_mode == R4_RESEARCH_STOP and plan[1].request.half_steps == 100
    assert plan[3].request.ssss_research and plan[3].request.half_steps == 12
    assert plan[0].request.s_max == 100 and plan[0].request.half_steps is None  # R3: its own stopping parameters
    items = ap.comparison_requests(st)
    assert [r.N for _, r in items] == [1, 2, 3, 4, 5, 6] and all(s.N == r.N and not s.compare for s, r in items)


def test_cccc_budgets_are_separate_explicit_choices():
    st = cccc(approximations={1, 2, 3, 4, 5, 6}, cmp_cccc_s1=8, cmp_cccc_s26=2)
    plan = ap.plan(st)
    assert [(i.route, i.requested_s) for i in plan] == [(ROUTE_CCCC_N1, 8), (ROUTE_CCCC_N23, 2), (ROUTE_CCCC_N23, 2),
                                                        (ROUTE_CCCC_N46, 2), (ROUTE_CCCC_N46, 2), (ROUTE_CCCC_N46, 2)]
    assert all(i.runnable for i in plan)
    with pytest.raises(ValueError):
        st.with_choice(cmp_cccc_s26=33)  # K <= 32 for N >= 2 (D-075.5)
    certified = st.with_choice(cmp_cccc_s26=32)  # s = 3...32 through the solver's certificate of each run (D-075, D-077)
    assert certified.certified and all(i.runnable for i in ap.plan(certified))
    assert [i.request.half_steps for i in ap.plan(certified)] == [8, 32, 32, 32, 32, 32]
    assert "сертификату D-075" in ap.plan(certified)[1].budget and "сертификату" not in ap.plan(certified)[0].budget
    big = cccc("64", approximations={2}, cmp_cccc_s26=2)
    item = ap.plan(big)[0]  # s = 2 above 32 x 32: not refused before the run — the solver's own guard decides (protective stop)
    assert item.runnable and item.request.half_steps == 2


def test_ssss_research_is_explicit_and_domain_is_the_solvers():
    st = ssss(approximations={1, 4})
    assert "research" in validate(st) and ap.comparison_requests(st) is None
    st = st.with_choice(cmp_ssss_research=True)
    assert validate(st) == {}
    outside = ssss("48", approximations={4}, cmp_ssss_research=True)  # 48 x 48 is not a grid of the study (D-056.7)
    item = ap.plan(outside)[0]
    assert not item.runnable and any("NOT_EXECUTED_OUTSIDE_DOMAIN" in p for p in item.problems)
    assert ssss(approximations={2}).with_choice(supports="CCCC").cmp_r4_mode == R4_NORMATIVE  # no implicit research


def test_series_times_approximations_and_config():
    st = ssss(approximations={1, 2}).with_choice(load_mode="series").with_text("q_series", "1; 2")
    items = ap.comparison_requests(st)
    assert [(r.q, r.N) for _, r in items] == [(1000.0, 1), (1000.0, 2), (2000.0, 1), (2000.0, 2)]
    method = to_config(st)["method"]
    assert [a["N"] for a in method["approximations"]] == [1, 2] and "r3" in method and "r4" in method


def test_project_file_versions():
    plain = SetupState()
    text = pf.dumps(plain, "p")
    assert '"schema_version": 1' in text and "comparison" not in text and pf.loads(text).state == plain
    st = ssss(approximations={1, 3}, cmp_r4_mode=R4_RESEARCH_STOP, cmp_r4_half_steps=40)
    text = pf.dumps(st, "c")
    assert '"schema_version": 2' in text and pf.loads(text).state == st
    with pytest.raises(pf.ProjectError):
        pf.loads(text.replace('"cmp_r4_half_steps": 40', '"cmp_r4_half_steps": 500'))
