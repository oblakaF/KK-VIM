"""VIM-N approximations and their comparison (GUI-VIM-N16-COMPARISON-01). Qt-free.

Terminology (owner's decision for the GUI, 2026-12-02; P81, p. 366, (2), p. 367, Definitions 1, 2; MATH_SPEC 0.3, 3;
SOURCE_MAP 4-5, 12.2; D-003, D-030):

- **VIM-N** — the approximation with N separated terms w = sum_{i=1..N} X_i(x) Y_i(y) (N = the number of terms, D-003);
- **s** — completed coordinate half-steps; **k = floor(s / 2)** — completed full cycles (D-030);
- the states after the completed full cycles k = 1, 2, 3 of ONE run are «Цикл 1», «Цикл 2», «Цикл 3» (formerly labelled
  VIM-1…3 in the GUI); they are never approximations of another N.

A comparison runs every selected approximation as ITS OWN run with its actual N through the existing route of (supports,
N) — never a later cycle of an N = 1 run. Each run is an ordinary run of the dispatcher (``RunManager.start_comparison``):
its own request, check, process, outcome, statuses and references. The routes keep their own scope:

- SSSS N = 1: R3 (accepted scope, D-043) with the stopping parameters of the form (tol_∞, tol_E, s_min, s_max, strict);
- SSSS N = 2–3: R4 (D-047, D-048, D-056.8) with the mode chosen here (normative D-047 by default; a research
  continuation only when chosen explicitly) and the limit / number of half-steps chosen here;
- SSSS N = 4–6: research only (D-056.7) — computed only with the explicit research choice and the exact number of
  half-steps chosen here, inside the studied domain (the solver's own ``domain_refusal`` decides);
- CCCC N = 1: s = 1…8 (D-061); CCCC N = 2–6: K = 1…32 — s = 2 after RN-5 and RT-7 of the run (D-065, D-068), s = 3…K only
  through the solver's certificate of the exact sequence of the run (D-075; the certificate parameters of the form). A
  protective stop or an execution failure of the certificate leaves a diagnostic field: such a run is never a point of a curve.

Different admissible budgets are separate explicit choices (CCCC: one for N = 1, one for N = 2–6; SSSS: R4 and N = 4–6);
nothing is changed silently: a request outside its route's domain is refused with the solver's reason before any run.
"""

from dataclasses import dataclass, replace

from kkvim_gui.backend.kkvim_adapter import CAPABILITIES, DEFAULTS, ROUTES, check_request
from kkvim_gui.backend.request import (CCCC_HALF_STEPS, R4_NORMATIVE, R4_RESEARCH_FIXED, R4_RESEARCH_STOP, ROUTE_CCCC_N1,
                                      ROUTE_R3, ROUTE_R4, ROUTE_SSSS_N46, route_of)

N_VALUES = (1, 2, 3, 4, 5, 6)
COMPARISON_MAX = 60  # runs of one comparison (approximations x loads); every run is a full solver run [инж.]
R4_HALF_STEPS_MAX = DEFAULTS["half_steps"]  # s_max of R4 (D-048.3), from kkvim
R46_HALF_STEPS_MAX = CAPABILITIES["ssss_research_s_max"]  # the study of N = 4-6 computed s <= 40 (D-056.7), from kkvim
CCCC_S1 = CCCC_HALF_STEPS[ROUTE_CCCC_N1]  # 1…8
CCCC_S26 = CCCC_HALF_STEPS["cccc_n23"]  # 1…32 (D-075.5)
OWNER_NOTE = ("VIM-N — приближение с N членами разделённого представления (D-003; P81, с. 367, опр. 1–2); s — выполненные "
              "координатные полушаги, k = ⌊s/2⌋ — завершённые полные циклы (D-030). Каждое выбранное VIM-N — отдельный расчёт "
              "со своим N по своему маршруту; более поздний цикл расчёта N = 1 приближением VIM-2 или VIM-3 не является")


def label(N: int) -> str:
    return f"VIM-{N}"


def curve_key(N: int) -> str:
    """The display identifier of an approximation curve (distinct from the cycle keys 1, 2, 3)."""
    return f"vim_n{N}"


R4_MODE_SHORT = {R4_NORMATIVE: "нормативный D-047 (после s = 1 — NOT_QUALIFIED)",
                 R4_RESEARCH_STOP: "исследовательский D-048, остановка по стабилизации",
                 R4_RESEARCH_FIXED: "исследовательский, фиксированное число полушагов"}


@dataclass(frozen=True)
class PlanItem:
    N: int
    route: str | None
    solver: str
    decisions: tuple
    parameters: str  # the parameters of THIS approximation, as they will be passed
    budget: str  # requested half-steps: a limit (R3, R4 limit) or an exact number (R4 fixed, N = 4-6, CCCC)
    requested_s: int | None  # the exact number or the limit of half-steps requested
    budget_kind: str  # "limit" | "exact" | "rule"
    status: str  # the scientific scope of the route
    research: bool
    problems: tuple  # reasons why it is not run (formal or the solver's own check); () if it may be run
    snapshot: object = None  # SetupState of this approximation as a single run
    request: object = None  # RunRequest of the first load (the others differ only in q)

    @property
    def runnable(self) -> bool:
        return not self.problems


def as_comparison(state):
    """A single run or a load series with the live FEM (KK-VIM-GUI-USER-WORKFLOW-01, 3): the same calculation as a comparison of the
    one chosen VIM-N with FEM. The budgets of the comparison are exactly the single-run choices of the form (the R4 mode and
    half-steps, the research switch and half-steps of N = 4–6, the CCCC half-steps); nothing is changed silently — a value outside
    a route's domain is refused by the plan with the solver's reason, as for a single run."""
    from kkvim_gui.model.setup_state import validate_field

    half, error = validate_field("half_steps", state.texts.get("half_steps", ""))
    half = int(half) if error is None else state.cmp_r4_half_steps
    choices = dict(compare=True, approximations=frozenset({state.N}), cmp_r4_mode=state.r4_mode, cmp_ssss_research=state.ssss_research)
    route = route_of(state.supports, state.N)
    if route == ROUTE_R4:
        choices["cmp_r4_half_steps"] = half
    elif route == ROUTE_SSSS_N46:
        choices["cmp_r46_half_steps"] = half
    elif state.supports == "CCCC":
        choices["cmp_cccc_s1" if state.N == 1 else "cmp_cccc_s26"] = state.cccc_half_steps
    return replace(state, **choices)


def snapshot_of(state, N, q_text=None):
    """The SetupState of approximation N as a single run of the comparison: the form with N and the comparison choices of
    its route; only q differs between the loads. Never reached through ``with_choice`` (no reset of the choices)."""
    texts = dict(state.texts)
    if q_text is not None:
        texts["q"] = q_text
    route = route_of(state.supports, N)
    choices = dict(N=N, load_mode="single", compare=False, texts=texts, r4_mode=R4_NORMATIVE, ssss_research=False,
                   cccc_half_steps=1)
    if route == ROUTE_R4:
        choices.update(r4_mode=state.cmp_r4_mode)
        texts["half_steps"] = str(state.cmp_r4_half_steps)
    elif route == ROUTE_SSSS_N46:
        choices.update(ssss_research=state.cmp_ssss_research)
        texts["half_steps"] = str(state.cmp_r46_half_steps)
    elif state.supports == "CCCC":
        choices.update(cccc_half_steps=state.cmp_cccc_s1 if N == 1 else state.cmp_cccc_s26)
    return replace(state, **choices)


def _describe(state, N):
    route = route_of(state.supports, N)
    info = ROUTES.get(route, {})
    if route == ROUTE_R3:
        return (f"R3, критерий остановки tol_∞ = {state.texts['tol_inf']}, tol_E = {state.texts['tol_E']}, s_min = "
                f"{state.texts['s_min']}" + (", строгий режим" if state.strict else ""),
                f"не более s_max = {state.texts['s_max']}", None, "limit", "ACCEPTED-маршрут R3 (D-043); расчёт — не приёмка",
                False)
    if route == ROUTE_R4:
        exact = state.cmp_r4_mode == R4_RESEARCH_FIXED
        status = ("PROVISIONAL / NOT_QUALIFIED (D-047): продолжение после s = 1 не квалифицировано" if state.cmp_r4_mode == R4_NORMATIVE
                  else "исследование R4 (D-048, D-056.8): PROVISIONAL / NOT_QUALIFIED")
        if state.cmp_r4_mode == R4_NORMATIVE:  # the normative mode executes one half-step: never shown as a budget of 100
            return (f"R4, {R4_MODE_SHORT[state.cmp_r4_mode]}, {state.transform}", "ровно s = 1 (нормативный режим D-047)", 1,
                    "exact", status, False)
        return (f"R4, {R4_MODE_SHORT[state.cmp_r4_mode]}, {state.transform}", f"{'ровно' if exact else 'не более'} "
                f"s = {state.cmp_r4_half_steps}", state.cmp_r4_half_steps, "exact" if exact else "limit", status, True)
    if route == ROUTE_SSSS_N46:
        return ("исследование SSSS N = 4–6 (kkvim.research_ssss)" + ("" if state.cmp_ssss_research else " — НЕ выбрано"),
                f"ровно s = {state.cmp_r46_half_steps} (область D-056.7: s ≤ {R46_HALF_STEPS_MAX})", state.cmp_r46_half_steps,
                "exact", "RESEARCH_ONLY / PROVISIONAL / NOT_QUALIFIED (D-056.7, D-060)", True)
    s = state.cmp_cccc_s1 if N == 1 else state.cmp_cccc_s26
    guard = "" if N == 1 else (" (после RN-5 и RT-7 этого расчёта)" if s == 2 else
                               f" (s ≥ 3 — по сертификату D-075 этого расчёта, P = {state.cert_bits} бит)" if s >= 3 else "")
    return (f"CCCC, исследование, {info.get('solver', '')}", f"ровно s = {s}{guard}", s, "exact",
            "RESEARCH_ONLY / PROVISIONAL / NOT_QUALIFIED (" + ", ".join(info.get("decisions", ())) + ")", True)


def plan(state):
    """[PlanItem] of the selected approximations, in increasing N; the request of the first load is checked by kkvim."""
    from kkvim_gui.model.setup_state import series_texts, to_request, validate

    items = []
    form_errors = validate(state)
    loads = series_texts(state.texts["q_series"]) if state.series else [state.texts["q"]]
    for N in sorted(state.approximations):
        route = route_of(state.supports, N)
        info = ROUTES.get(route, {})
        parameters, budget, requested, kind, status, research = _describe(state, N)
        snap = snapshot_of(state, N, loads[0] if loads else None)
        problems, request = [], None
        if form_errors:
            problems.append("форма содержит ошибки: " + "; ".join(sorted(set(form_errors.values())))[:400])
        else:
            request = to_request(snap)
            if request is None:
                problems.append("запрос не построен (ошибка формы)")
            else:
                problems += check_request(request)
        items.append(PlanItem(N, route, info.get("solver", "—"), tuple(info.get("decisions", ())), parameters, budget, requested,
                              kind, status, research, tuple(problems), snap, request))
    return items


def comparison_requests(state):
    """[(snapshot, RunRequest)] of every (load, approximation): loads in the order entered, then N increasing; None if the
    form is invalid. A request rejected by kkvim is not dropped here: ``RunManager.start_comparison`` refuses the whole
    comparison with the reasons."""
    from kkvim_gui.model.setup_state import series_texts, to_request, validate

    if not state.compare or validate(state):
        return None
    loads = series_texts(state.texts["q_series"]) if state.series else [state.texts["q"]]
    out = []
    for q_text in loads:
        for N in sorted(state.approximations):
            snap = snapshot_of(state, N, q_text)
            out.append((snap, to_request(snap)))
    return out


def plan_text(item: PlanItem) -> str:
    head = f"{label(item.N)} · {item.solver} ({', '.join(item.decisions)}) · {item.parameters} · {item.budget} · {item.status}"
    return head + ("" if item.runnable else " · НЕ БУДЕТ ВЫПОЛНЕН: " + "; ".join(item.problems))


# --- data of a finished (or running) comparison for the analysis window -------------------------------------------------

STORED_KINDS = {"published": "опубликованное решение (Taylor, Govindjee 2002), сохранённые данные",
                "D2": "D2, сохранённое значение (та же дискретная задача)",
                "FEM": "МКЭ Морли, сохранённое значение (benchmarks_v1.json; не рассчитывался в этом сеансе)",
                "navier": "Навье, сохранённое значение (benchmarks_v1.json)"}


@dataclass(frozen=True)
class ApproxPoint:
    N: int
    q: float
    order: int  # 1-based position in the comparison
    run_id: int | None
    point: object  # model.series.SeriesPoint of the run (statuses, w at the centre, Navier, D2, cycles)
    route: str | None
    solver: str
    decisions: tuple
    budget: str
    requested_s: int | None
    budget_kind: str
    s: int | None  # completed half-steps
    k: int | None  # completed full cycles
    grid: tuple
    runtime_s: float | None  # the run's elapsed time (KK-VIM process; D2 included when it was computed for this run)
    kkvim_wall_s: float | None
    research: bool
    stored: tuple = ()  # (kind, title, w_m) of matching stored benchmark data (exact inputs only)
    d2_reused_from: int | None = None

    @property
    def on_curve(self) -> bool:
        return self.point is not None and self.point.included

    @property
    def w_m(self):
        return self.point.w_centre_m if self.on_curve else None


@dataclass(frozen=True)
class ApproxData:
    series_id: int
    status: str
    started: str
    supports: str
    plate: dict
    grid: tuple
    loads: tuple  # q in the order entered
    approximations: tuple  # N increasing
    points: tuple  # ApproxPoint in the order of the runs (load-major, then N)
    navier: dict | None
    d2: bool
    fem: dict = None  # q -> live FEM record (backend.fem_job), or {} when the live FEM was not chosen
    fem_mesh: tuple | None = None  # (m_x, m_y) of the live FEM

    def at(self, N, q):
        return next((p for p in self.points if p.N == N and p.q == q), None)

    def curve(self, N):
        """[(q, w_m)] of VIM-N: only points whose own run ended as requested with a result field and a centre node."""
        return [(p.q, p.w_m) for p in self.points if p.N == N and p.on_curve]

    def navier_at(self, q):
        p = next((p for p in self.points if p.q == q and p.point is not None and p.point.navier_w_m is not None), None)
        return None if p is None else p.point.navier_w_m

    def d2_at(self, q):
        p = next((p for p in self.points if p.q == q and p.point is not None and p.point.d2_w_m is not None), None)
        return None if p is None else p.point.d2_w_m

    @property
    def fd_name(self):
        """The short name of the computed two-dimensional FD of this comparison: D2 (CCCC) or the SSSS Pi_h scheme; never
        «D2» for SSSS (adede48)."""
        return "МКР SSSS (Π_h)" if self.supports == "SSSS" else "D2"

    @property
    def fd_name_en(self):
        return "FD SSSS (Pi_h)" if self.supports == "SSSS" else "D2"

    def fem_record(self, q):
        """The live FEM record of load q; a record computed for another supports, plate or load is replaced by one without
        values that states why (external audit HIGH-02; its own mesh is not required to match the grid)."""
        from kkvim_gui.backend import fem_job

        record = (self.fem or {}).get(q)
        problem = fem_job.compatibility_problem(record, self.supports, self.plate, q)
        return record if not problem else {"state": fem_job.INCOMPATIBLE, "reason": problem,
                                           "inputs": (record or {}).get("inputs")}

    def fem_at(self, q):
        """The centre deflection of the live FEM at q (only an answered FEM with a centre vertex), or None."""
        r = self.fem_record(q)
        return None if r is None or r.get("state") != "ok" else r.get("w_centre_m")

    def stored_at(self, q, kind):
        for p in self.points:
            if p.q == q:
                for k, _, w in p.stored:
                    if k == kind and w is not None:
                        return w
        return None

    @property
    def stored_kinds(self):
        return tuple(dict.fromkeys(k for p in self.points for k, _, _ in p.stored))

    @property
    def complete(self):
        return self.status != "running"


def _stored(run):
    """Stored benchmark data matching the run's inputs exactly (``benchmarks.compare``; never for a diagnostic field)."""
    from kkvim_gui.backend import benchmarks

    if run is None or run.outcome is None:
        return ()
    c = benchmarks.compare(run.outcome)  # without the live records: only the saved data rows
    if c.state != benchmarks.AVAILABLE:
        return ()
    return tuple((r.reference.kind, STORED_KINDS.get(r.reference.kind, r.reference.title), r.reference.w_centre_m)
                 for r in c.rows if r.reference.kind not in benchmarks.EXECUTED_KINDS and r.reference.w_centre_m is not None)


def approximation_data(series, manager) -> ApproxData:
    """The ApproxData of a comparison ``series`` (runs.SeriesRecord of kind "approximations") with the runs of ``manager``."""
    from kkvim_gui.model import series as sd

    first = series.requests[0]
    # The two-dimensional FD of the comparison: D2 for CCCC, the full discrete Pi_h for SSSS (KK-VIM-LIVE-LINEAR-COMPARISON-01),
    # the same rule as runs.start and series.series_data, so a computed SSSS Pi_h is never dropped from the comparison.
    snapshot = series.snapshot
    d2_requested = first.supports in ("CCCC", "SSSS") and bool(
        getattr(snapshot, "d2", first.supports == "CCCC" and getattr(snapshot, "with_d2", False)))
    points = []
    for k, request in enumerate(series.requests):
        run = manager.get(series.run_ids[k]) if k < len(series.run_ids) else None
        parameters, budget, requested, kind, status, research = _describe(series.snapshot, request.N)
        info = ROUTES.get(request.route, {})
        point = sd._point(k + 1, request, run, series.navier, d2_requested)
        o = None if run is None else run.outcome
        elapsed = None if run is None or run.active else manager.elapsed(run)
        d2 = None if run is None else run.d2
        points.append(ApproxPoint(
            N=request.N, q=request.q, order=k + 1, run_id=None if run is None else run.run_id, point=point, route=request.route,
            solver=info.get("solver", "—"), decisions=tuple(info.get("decisions", ())), budget=budget, requested_s=requested,
            budget_kind=kind, s=None if o is None else o.s, k=None if o is None else o.k, grid=(request.n_x, request.n_y),
            runtime_s=elapsed, kkvim_wall_s=(run.timing or {}).get("kkvim_wall_s") if run is not None else None,
            research=research, stored=_stored(run) if point.included else (),
            d2_reused_from=None if d2 is None else d2.get("reused_from_run")))
    return ApproxData(series_id=series.series_id, status=series.status, started=series.started.isoformat(timespec="seconds"),
                      supports=first.supports, plate={"a": first.a, "b": first.b, "t": first.t, "E": first.E, "nu": first.nu},
                      grid=(first.n_x, first.n_y), loads=series.loads, approximations=series.approximations,
                      points=tuple(points), navier=series.navier, d2=d2_requested, fem=dict(getattr(series, "fem", {}) or {}),
                      fem_mesh=(series.snapshot.cmp_fem_mesh,) * 2 if getattr(series.snapshot, "cmp_fem", False) else None)
