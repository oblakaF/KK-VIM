"""Adapter between the GUI and the scientific package kkvim (GUI_DESIGN.md, 3.4). Qt-free.

This is the only module of ``kkvim_gui`` that imports ``kkvim`` (tests/test_gui_independence.py).
It calls the existing solvers unchanged and copies their results; no formula, solver, numerical
policy, stopping rule, guard or certificate is implemented or changed here. Routes (``request.route_of``):

- SSSS, N = 1: ``kkvim.rectangle_run.run_rectangle_physical`` (R3, ACCEPTED, D-043) and its
  ``halfstep_report`` (NUMERICAL_SPEC.md 11.5);
- SSSS, N = 2-3: ``kkvim.rectangle.validated_rectangle_input`` (the accepted input checks and
  D = E t^3 / (12 (1 - nu^2)) of ``kkvim.physical``), then ``kkvim.coupled_run.run_coupled``
  (R4; D-047, D-048 and its addendum). Every R4 result carries PROVISIONAL / NOT_QUALIFIED;
- SSSS, N = 4-6: only with the explicit research choice and only inside the studied domain
  (``kkvim.research_ssss.domain_refusal``): ``kkvim.research_ssss.run_research`` on the cell of the study,
  the output in metres by the existing route of ``python -m kkvim run-ssss`` (``kkvim.cli_ssss._field_arrays``,
  w = g w_bar, g = q a^4 / D; D-056.7, D-060). RESEARCH_ONLY / PROVISIONAL / NOT_QUALIFIED;
- CCCC, N = 1: ``kkvim.cccc_n1.run_cccc_n1_physical``, fixed half-steps s = 1...8 (D-061);
- CCCC, N = 2-3: ``kkvim.cccc_n23.run_cccc_n23_physical``, s = 1 and s = 2 under RN-5 and RT-7 (D-063, D-065);
- CCCC, N = 4-6: ``kkvim.cccc_n46.run_cccc_n46_physical``, s = 1 and s = 2 under RN-5 and RT-7 (D-067, D-068).
  K = 3...32 (D-075, connected to the GUI by D-077): the same calls with ``certificate=`` the engineering parameters of
  D-075.2 (production defaults unless entered); the solver itself computes the certificate of the exact sequence of THIS run
  (binding, E-1, E-2 before each QR, E-3 after it, the terminal half-step certified) and stops on its own; the GUI only
  copies its record (``kkvim.cli_cccc_n23.certificate_document``, ``sequence_columns``, ``timing_document``). A grid above
  32 is passed to the solver, whose own guard stops before the QR that would open s = 2. A protective stop
  (STOPPED_RANK_GUARD_UNCERTIFIED) and an execution failure of the certificate (CERTIFICATE_EXECUTION_FAILURE) keep only a
  diagnostic field. Every CCCC result is RESEARCH_ONLY / PROVISIONAL / NOT_QUALIFIED.

``field_role`` (FIELD_ROLE_RULE) is the one mapping from the solver status to the role of the field: the requested
end of the route (REQUESTED_END) gives "accepted" for R3 CONVERGED and "research" otherwise; any other status with a
field gives "diagnostic"; no field gives None. Domain checks before a run are the solvers' own functions.

The input arrives in the base SI units m and Pa (``units``); D is in N·m and w in m.
w_bar = w D / (q a^4) with the reference side a (MATH_SPEC 2.5) is taken from
``RectangleResult.dimensionless_field`` for N = 1, formed by the same expression for SSSS N = 2-3,
taken from the scaled research route for SSSS N = 4-6 and from ``dimensionless_field`` of the CCCC results.
"""

import dataclasses
import math
from fractions import Fraction
from itertools import product
import platform
from importlib import metadata

import numpy as np

from kkvim import (
    cccc_n1,
    cccc_n23,
    cccc_n46,
    cli_cccc,
    cli_cccc_n23,
    cli_cccc_n46,
    cli_moments,
    cli_ssss,
    controller,
    coupled_run,
    research_ssss,
)
from kkvim.coefficients import ERROR_INPUT
from kkvim.grid import N_MIN
from kkvim.physical import PhysicalInputError
from kkvim.r3_input import R_MAX, validate_r3_sides
from kkvim.rectangle import validated_rectangle_input
from kkvim.rectangle_run import halfstep_report, run_rectangle_physical
from kkvim_gui.backend.outcome import (
    ORIGIN_SOLVER,
    ROLE_ACCEPTED,
    ROLE_DIAGNOSTIC,
    ROLE_RESEARCH,
    Column,
    RunOutcome,
    frozen_copy,
)
from kkvim_gui.backend.request import (
    CCCC_HALF_STEPS,
    CCCC_ROUTES,
    N_ALL,
    R4_MODES,
    R4_NORMATIVE,
    R4_RESEARCH_FIXED,
    ROUTE_CCCC_N1,
    ROUTE_CCCC_N23,
    ROUTE_CCCC_N46,
    ROUTE_R3,
    ROUTE_R4,
    ROUTE_SSSS_N46,
    SUPPORTS,
    RunRequest,
)

MARK = coupled_run.MARK  # "PROVISIONAL / NOT_QUALIFIED"
RESEARCH_MARK = cccc_n1.APPLICATION_STATUS  # "RESEARCH_ONLY / PROVISIONAL / NOT_QUALIFIED"
N_AVAILABLE = N_ALL  # every N = 1-6 has a route; what it computes is the route's own domain
DENSE_N_MAX = 40  # D-048.6: dense is admissible only up to max(n_x, n_y) = 40; fft is the main path
CCCC_MODULES = {ROUTE_CCCC_N1: cccc_n1, ROUTE_CCCC_N23: cccc_n23, ROUTE_CCCC_N46: cccc_n46}
CCCC_CLI = {ROUTE_CCCC_N1: cli_cccc, ROUTE_CCCC_N23: cli_cccc_n23, ROUTE_CCCC_N46: cli_cccc_n46}

# the existing entry, its stage name and the decisions of every route
ROUTES = {
    ROUTE_R3: {"solver": "R3", "call": "kkvim.rectangle_run.run_rectangle_physical", "decisions": ("D-043",),
               "title": "SSSS, N = 1 — R3, принятый решатель"},
    ROUTE_R4: {"solver": "R4", "call": "kkvim.coupled_run.run_coupled", "decisions": ("D-047", "D-048", "D-049.7"),
               "title": "SSSS, N = 2–3 — R4, PROVISIONAL / NOT_QUALIFIED"},
    ROUTE_SSSS_N46: {"solver": "SSSS-RESEARCH", "call": "kkvim.research_ssss.run_research", "decisions": ("D-056.7", "D-060"),
                     "title": "SSSS, N = 4–6 — только исследование (RESEARCH_ONLY)"},
    ROUTE_CCCC_N1: {"solver": "CCCC-N1", "call": "kkvim.cccc_n1.run_cccc_n1_physical", "decisions": ("D-061",),
                    "title": "CCCC, N = 1 — исследование, фиксированные полушаги s = 1…8"},
    ROUTE_CCCC_N23: {"solver": "CCCC-N23", "call": "kkvim.cccc_n23.run_cccc_n23_physical", "decisions": ("D-063", "D-065"),
                     "title": "CCCC, N = 2–3 — исследование, s = 1; s = 2 после RN-5 и RT-7; s = 3…32 по сертификату D-075"},
    ROUTE_CCCC_N46: {"solver": "CCCC-N46", "call": "kkvim.cccc_n46.run_cccc_n46_physical", "decisions": ("D-067", "D-068"),
                     "title": "CCCC, N = 4–6 — исследование, s = 1; s = 2 после RN-5 и RT-7; s = 3…32 по сертификату D-075"},
}
CERTIFIED_DECISIONS = ("D-075", "D-077")  # a certified run (K >= 3) of CCCC N = 2-6: the solver's decision and its GUI connection
# FIELD_ROLE_RULE: the statuses with which a route ended as requested; every other status keeps only a diagnostic field
REQUESTED_END = {
    ROUTE_R3: (controller.CONVERGED,),
    ROUTE_R4: (coupled_run.PROVISIONAL_FIELD_STABILIZED, coupled_run.RESEARCH_LIMIT_REACHED, coupled_run.NOT_QUALIFIED,
               coupled_run.HALF_STEP_LIMIT_REACHED),  # the last two: the end of the normative mode D-047
    ROUTE_SSSS_N46: tuple(cli_ssss.REQUESTED_END),
    **{route: (module.COMPLETED_FIXED_HALF_STEPS,) for route, module in CCCC_MODULES.items()},
}
FIELD_ROLE_RULE = ("accepted: R3 CONVERGED (field.csv); research: the requested end of another route (field_research.csv); "
                   "diagnostic: any other status with the field of the last completed half-step (field_diagnostic.csv); "
                   "no field: no field file")
R3_LIMITATIONS = (
    ("Модель: линейная теория пластин Кирхгофа–Лява; статика; постоянная толщина; однородный изотропный упругий "
     "материал; равномерная нагрузка q; SSSS."),
    "Метод: КК-ВИМ, N = 1 — принятый решатель R3 (D-043); область решателя 0,2 ≤ b/a ≤ 5.",
    ("Статус CONVERGED означает выполнение критерия остановки решателя (NUMERICAL_SPEC.md 11.2), а не оценку "
     "погрешности дискретизации или метода для данного расчёта."),
)
# The limits of R4 are those of ``kkvim.cli_ssss.LIMITS_N23``; the GUI words its two statements about convergence with
# the negation first (the rule of the GUI texts: every mention of convergence of R4 carries a preceding negation).
R4_LIMITATIONS = (
    ("Реализация D-048 — ACCEPTED_LIMITED_ENGINEERING (D-049.7) в области D-047, D-048; результат — не сходимость "
     "(D-048.4, D-056.8). Каждый результат — PROVISIONAL / NOT_QUALIFIED."),
    cli_ssss.LIMITS_N23[1],
    ("При s → ∞ — не доказанная сходимость; единственность предела и независимость от старта не утверждаются "
     "(D-056.8; Q-020, Q-022, Q-025)."),
)
# D-075 (CCCC N = 2-6, K >= 3): the statement of the certified continuation, in the words of kkvim.cli_cccc_n46.LIMITS[0] and of
# kkvim.cccc_sequence_certificate (the GUI adds no claim). kkvim.cli_cccc_n23.LIMITS[0] of d724680 still ends with «s ≥ 3 не
# исполняется»: the GUI replaces only that clause by the clause of D-075 (the same words as cli_cccc_n46), so that the route's limits
# shown with a certified run do not contradict it.
D075_CLAUSE = "s = 3…32 только по сертификату точной последовательности этого расчёта при n_x, n_y ≤ 32 (D-075)."
D075_LIMITATION = ("Сертификат D-075 (E-1, E-2) — достаточное условие rank w_h⁽ˢ⁾ = N точной дискретной последовательности O4-h этого расчёта "
                   "(вывод проекта, уровень Б); не ранг сохранённых binary64-множителей, не точность траектории, не сходимость. E-3 — только "
                   "евклидова трансверсальность; E-4 — наблюдение без порога. Отказ сертификата не доказывает потерю ранга (D-075.1, D-075.4).")


def _cccc_limits(route, module):
    limits = list(module.LIMITS)
    if route == ROUTE_CCCC_N23:
        limits[0] = limits[0].replace("s ≥ 3 не исполняется.", D075_CLAUSE)
    return tuple(limits) + ((D075_LIMITATION,) if route != ROUTE_CCCC_N1 else ())


LIMITATIONS = {
    ROUTE_R3: R3_LIMITATIONS,
    ROUTE_R4: (*R4_LIMITATIONS, *cli_ssss.COMMON_LIMITS),
    ROUTE_SSSS_N46: (*cli_ssss.LIMITS_N46, *cli_ssss.COMMON_LIMITS),
    **{route: _cccc_limits(route, module) for route, module in CCCC_CLI.items()},
}
CERTIFICATE_DEFAULTS = cccc_n23.CertificateSettings()  # the production defaults (D-075.2), single source
# kkvim.cccc_n46.RANK_GUARD_RULE (d724680) still ends with «s ≥ 3 — остановка до QR»; the parameter is shown as the solver writes it,
# with this note for a certified run of N = 4-6 (the solver executes s >= 3 through cccc_n23._continue, kkvim.cccc_n46.D075_NOTE).
N46_RULE_NOTE = ("Параметр rank_guard_rule решателя N = 4–6 записан решателем без изменений и не упоминает D-075: "
                 f"{cccc_n46.D075_NOTE}.")


def field_role(route: str, status: str, has_field: bool) -> str | None:
    """FIELD_ROLE_RULE: the role of the field of a run of ``route`` that ended with ``status``."""
    if not has_field:
        return None
    if status in REQUESTED_END[route]:
        return ROLE_ACCEPTED if route == ROUTE_R3 else ROLE_RESEARCH
    return ROLE_DIAGNOSTIC

# Defaults of the solvers, read from kkvim (single source)
DEFAULTS = {
    "tol_inf": controller.TOL_INF,
    "tol_E": controller.TOL_E,
    "s_min": controller.S_MIN,
    "s_max": controller.S_MAX,
    "half_steps": coupled_run.S_MAX,
    "transform": "fft",
    "r4_mode": R4_NORMATIVE,  # research_mode=False unless chosen explicitly (D-048.3, D-048.5)
}
R4_FIXED = {
    "tol_inf": coupled_run.TOL_INF, "tol_E": coupled_run.TOL_E, "s_min": coupled_run.S_MIN,
    "s_max": coupled_run.S_MAX, "eta_max": coupled_run.ETA_MAX, "K_research": coupled_run.K_RESEARCH,
}
CAPABILITIES = {
    "theory": "Кирхгоф–Ляв",
    "supports": SUPPORTS,  # SSSS: R3, R4, research N = 4-6; CCCC: research N = 1-6 (D-061, D-063, D-065, D-067, D-068)
    "load": "uniform",
    "N": N_AVAILABLE,
    "n_min": N_MIN,
    "r_range": (1 / R_MAX, R_MAX),  # 0.2 <= b/a <= 5, checked exactly by kkvim (D-038)
    "dense_n_max": DENSE_N_MAX,
    "cccc_half_steps": CCCC_HALF_STEPS,
    "cccc_s2_grid_max": cccc_n46.S2_GRID_MAX,  # informative: the solver's own guard decides (D-065.5, D-068)
    "cccc_certificate_defaults": CERTIFICATE_DEFAULTS,  # D-075.2: P, time and memory limits of the certificate of s >= 3
    "ssss_research_s_max": research_ssss.S_STUDY,
    # the studied domain of SSSS N = 4-6 (D-056.7), from kkvim.research_ssss itself: the ten control b/a, family I grids, family II
    "ssss_research_ratios": tuple(str(r) for r in coupled_run.CONTROL_R),
    "ssss_research_family_i": research_ssss.FAMILY_I,
}

R3_STOP = {
    controller.CONVERGED: ("met", "Критерий остановки выполнен: CONVERGED"),
    controller.STAGNATED: ("not_met", "Остановка по застою: STAGNATED — критерий остановки не выполнен"),
    controller.MAX_HALF_STEPS: ("not_met", "Достигнуто s_max: MAX_HALF_STEPS — критерий остановки не выполнен"),
}
R4_STOP = {
    coupled_run.PROVISIONAL_FIELD_STABILIZED: (
        "met", "Стабилизация поля конечной задачи: PROVISIONAL_FIELD_STABILIZED (не сходимость к точному решению)"),
    coupled_run.MAX_HALF_STEPS: ("not_met", "Достигнуто s_max = 100 без стабилизации: MAX_HALF_STEPS"),
    coupled_run.RESEARCH_LIMIT_REACHED: ("not_met", "Выполнено заданное число полушагов: RESEARCH_LIMIT_REACHED"),
    coupled_run.NOT_QUALIFIED: ("none", "Нормативный режим D-047: после s = 1 — NOT_QUALIFIED, продолжение не квалифицировано"),
    coupled_run.HALF_STEP_LIMIT_REACHED: ("none", "Нормативный режим D-047: выполнено заданное число полушагов"),
    coupled_run.PROVISIONAL_RANK_GUARD_STOP: ("not_met", "Остановка защитой ранга до QR: PROVISIONAL_RANK_GUARD_STOP"),
    coupled_run.PROVISIONAL_SET_GUARD_STOP: ("not_met", "Остановка защитой набора до QR: PROVISIONAL_SET_GUARD_STOP"),
    coupled_run.PROVISIONAL_ENERGY_E1_STOP: ("not_met", "Остановка по нарушению E1: PROVISIONAL_ENERGY_E1_STOP"),
    coupled_run.STOPPED_RANK_LOSS_PROVEN: ("not_met", "Доказанная потеря ранга (S-1): STOPPED_RANK_LOSS_PROVEN"),
}
R3_SCIENCE = ("Решатель R3 — ACCEPTED (D-043): SSSS, q = const, N = 1, 0,2 ≤ b/a ≤ 5. "
              "Отдельный расчёт научной приёмкой не является")
R4_SCIENCE = (f"{MARK}: исследовательский решатель R4, N = 2–3 (D-047, D-048). Не научная приёмка, "
              "не сходимость к точному решению, не сертификация ранга N")

R3_COLUMNS = (
    Column("s", "s"), Column("k", "k"), Column("direction", "Множитель", kind="text"),
    Column("eps_inf", "ε^∞"), Column("eps_E", "ε^E"), Column("eps_L2", "ε^L2"), Column("theta", "θ"),
    Column("satisfied", "ε ≤ tol", kind="flag"), Column("tail", "Оценка хвоста T_s"),
    Column("P", "Π_h", "N·m"), Column("energy_status", "Энергетический тест", kind="text"),
    Column("delta_P", "ΔP", "N·m"), Column("Q", "Q", "N·m"), Column("tau", "τ", "N·m"),
    Column("eta", "η (невязка)"), Column("refined", "Уточнение", kind="flag"), Column("w_bar_centre", "w̄ в центре"),
)
R4_COLUMNS = (
    Column("s", "s"), Column("k", "k"), Column("direction", "Множитель", kind="text"),
    Column("eps_inf", "ε^∞"), Column("eps_E", "ε^E"), Column("stabilization_ok", "ε ≤ tol", kind="flag"),
    Column("w_max", "max|w|", "m"), Column("w_centre", "w в центре", "m"), Column("w_bar_centre", "w̄ в центре"),
    Column("P", "Π_h", "N·m"), Column("energy_status", "Энергетический тест", kind="text"),
    Column("delta_P", "ΔP", "N·m"), Column("Q", "Q", "N·m"), Column("tau", "τ", "N·m"), Column("m_s", "m_s"),
    Column("eta", "η_N (невязка)"), Column("eta_initial", "η_N до уточнения"), Column("refined", "Уточнение", kind="flag"),
    Column("rho_N", "ρ_N"), Column("kappa_rep", "κ_rep"), Column("guards_passed", "Защиты D-048.5", kind="flag"),
    Column("qr_done", "QR", kind="flag"), Column("qr_field_error", "Ошибка поля QR"), Column("stop_reason", "Причина остановки", kind="text"),
    Column("mark", "Статус", kind="text"),
)


class AdapterInputError(ValueError):
    """Input rejected before the computation (by kkvim's own checks or a GUI scope rule)."""


def dense_problem(transform, n_x, n_y) -> str | None:
    """Message if ``transform`` leaves the scope of D-048.6, else None.

    dense is admissible only while both sizes are within the audited range: max(n_x, n_y) <= 40.
    The single rule of the GUI: the form, ``check_request``, the dispatcher and the computing process use it.
    """
    if transform != "dense" or max(n_x, n_y) <= DENSE_N_MAX:
        return None
    return (f"Преобразование dense допустимо только при max(n_x, n_y) ≤ {DENSE_N_MAX} (D-048.6); "
            f"задано n_x = {n_x}, n_y = {n_y}. Выберите fft — основной путь DST")


def check_request(request: RunRequest) -> list[str]:
    """Problems of the input found before a computation; [] if the request may be started.

    Physical input, sides and grid sizes are checked by ``validated_rectangle_input`` of kkvim (the
    same function the solvers call); the domains by the solvers' own ``domain_refusal``. The GUI adds only
    the scope rules it must not let pass: a known route, the explicit research choice of SSSS N = 4-6
    (D-056.7), dense only while max(n_x, n_y) <= 40 (D-048.6), the offered numbers of CCCC half-steps (N >= 2: 1...32, D-075.5) and
    formally valid certificate parameters (a whole P >= 1, positive finite limits; P below the arithmetic's own bound is the
    certificate's execution failure, decided by kkvim).
    """
    problems = []
    route = request.route
    if request.supports not in SUPPORTS:
        problems.append(f"Закрепление {request.supports}: неизвестно; доступны {', '.join(SUPPORTS)}")
    elif route is None:
        problems.append(f"N = {request.N}: нет решателя; доступны N = 1–6")
    plate = None
    try:
        plate, _ = validated_rectangle_input(request.a, request.b, request.t, request.E, request.nu, request.q,
                                             request.n_x, request.n_y)
    except PhysicalInputError as exc:
        problems.append(f"Ввод отклонён решателем (ERROR_INPUT): {exc}")
    if request.unavailable:  # a request read back from a historical saved result: its method is not fully known
        problems.append("Параметры метода сохранённого расчёта неизвестны (" + ", ".join(request.unavailable) + "): файл их не "
                        "записал, значения не подставляются, и такой запрос не исполняется")
    if route == ROUTE_R3:
        problems += r3_stopping_problems(request)
    elif route == ROUTE_R4:
        if request.r4_mode not in R4_MODES:
            problems.append(f"Неизвестный режим R4: {request.r4_mode!r}")
        if request.transform not in coupled_run.TRANSFORMS:  # the solver's own set (run_coupled refuses any other value)
            problems.append(f"R4: преобразование должно быть одним из {', '.join(coupled_run.TRANSFORMS)}; задано "
                            f"{request.transform!r}")
        if not _whole(request.half_steps):  # run_coupled: half_steps is a positive integer
            problems.append(f"R4: число полушагов должно быть целым не меньше 1, задано {request.half_steps!r}")
        dense = dense_problem(request.transform, request.n_x, request.n_y)
        if dense:
            problems.append(dense)
    elif route == ROUTE_SSSS_N46:
        if not request.ssss_research:
            problems.append(f"SSSS, N = {request.N}: только исследование (RESEARCH_ONLY, D-056.7); расчёт выполняется лишь при явном "
                            "выборе исследовательского режима N = 4–6")
        if not _whole(request.half_steps):
            problems.append("SSSS, N = 4–6: число полушагов должно быть целым не меньше 1")
        elif plate is not None:
            refusal = research_ssss.domain_refusal(plate.a, plate.b, plate.n_x, plate.n_y, request.N, request.half_steps)
            if refusal:
                problems.append(f"Вне исследованной области N = 4–6 (NOT_EXECUTED_OUTSIDE_DOMAIN): {refusal}")
    elif route in CCCC_ROUTES:
        allowed = CCCC_HALF_STEPS[route]
        if request.half_steps not in allowed:
            problems.append(f"CCCC, N = {request.N}: число полушагов {request.half_steps!r} недоступно; допустимо "
                            f"{allowed[0]}…{allowed[-1]}" + (" (D-075.5)" if route != ROUTE_CCCC_N1 else " (D-061)"))
        else:
            problems += certificate_problems(request)
            refusal = _cccc_domain_refusal(route, request)
            if refusal:
                problems.append(f"Вне области решателя CCCC (NOT_EXECUTED_OUTSIDE_DOMAIN): {refusal}")
    return problems


def _whole(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def r3_stopping_problems(request: RunRequest) -> list[str]:
    """The stopping configuration of R3 checked before the run by the rule of the controller itself (``controller._parameters``,
    NUMERICAL_SPEC 11.2, 11.4): every parameter given, tol finite and positive, 1 <= s_min <= s_max, tol_E >= 10 eps_floor —
    after the strict mode has replaced the tolerances. No limit of the GUI's own."""
    missing = [name for name in ("tol_inf", "tol_E", "s_min", "s_max") if getattr(request, name) is None]
    if missing:
        return ["R3: не заданы параметры остановки " + ", ".join(missing) + " (конфигурация метода неполна)"]
    if not isinstance(request.strict, bool):
        return [f"R3: строгий режим должен быть да/нет, задано {request.strict!r}"]
    try:
        tol_inf, tol_E = stopping_parameters(request)
        controller._parameters(request.n_x, request.n_y, tol_inf, tol_E, request.s_min, request.s_max)
    except (controller._ConfigurationError, TypeError) as exc:
        return [f"R3: параметры остановки отклонены контроллером: {exc}"]
    return []


class SavedConventionError(ValueError):
    """A saved field does not satisfy the conventions of the route that wrote it (``backend.saved_run``)."""


def saved_plate(a, b, t, E, nu, q, n_x, n_y):
    """(plate, D) of saved input by the function every solver calls (``validated_rectangle_input``); SavedConventionError if
    kkvim refuses the input. The saved D must be this value exactly: the same binary64 input and the same arithmetic."""
    try:
        return validated_rectangle_input(a, b, t, E, nu, q, n_x, n_y)
    except (PhysicalInputError, TypeError) as exc:
        raise SavedConventionError(f"вход сохранённого расчёта отклонён kkvim: {exc}") from None


def field_nodes(route: str, plate) -> tuple[np.ndarray, np.ndarray]:
    """The node coordinates (m) that ``route`` writes for its field, by the same expressions as the route:
    R3 and R4 — ``Grid1D(a, n).nodes`` (i a / n); CCCC — i h with h = a / n (``outcome_from_cccc``, the CCCC commands);
    SSSS N = 4-6 — the studied cell a = 1, b = r scaled by a (``cli_ssss._field_arrays``, cell units)."""
    from kkvim.grid import Grid1D

    if route in CCCC_ROUTES:
        h_x, h_y = plate.a / plate.n_x, plate.b / plate.n_y
        return np.array([i * h_x for i in range(plate.n_x + 1)]), np.array([j * h_y for j in range(plate.n_y + 1)])
    if route == ROUTE_SSSS_N46:
        control = research_ssss.control_ratio(plate.a, plate.b)
        r = float(control) if control is not None else plate.b / plate.a
        a_cell, b_cell = validate_r3_sides(1.0, r)
        return plate.a * Grid1D(a_cell, plate.n_x).nodes, plate.a * Grid1D(b_cell, plate.n_y).nodes
    return Grid1D(plate.a, plate.n_x).nodes, Grid1D(plate.b, plate.n_y).nodes


# ---- Binary64 quantities of a saved result (KK-VIM-SAVED-RESULT-PORTABILITY-FIX-01) -------------------------------------
# The solvers form D = E t**3 / (12 (1 - nu**2)) (kkvim.physical.bending_stiffness) and the normalization factor
# S = q a**4 (w_bar = (w D) / S: R3, R4, CCCC and their commands) or S = (q a**4) / D (the SSSS N = 4-6 cell: w = w_bar S;
# run-ssss N = 2-3: w_bar = w / S). Python evaluates t**3, nu**2 and a**4 with the C pow() of the platform, which no standard
# requires to be correctly rounded: another platform can give other last bits (QA D-1). Every other operation here is one
# IEEE 754 binary64 + - * / (correctly rounded everywhere, the same order as the solver). A package therefore records the
# three pow() values its writer used; the reader repeats only + - * / on them and never calls pow() for its checks.
CONVENTION_W_BAR = "w_bar = (w*D)/S, S = q*a4"
CONVENTION_CELL = "w = w_bar*S, S = (q*a4)/D"
CONVENTION_CELL_DIV = "w_bar = w/S, S = (q*a4)/D"
QUANTITY_KEYS = ("t_cubed", "nu_squared", "a_fourth", "D", "scale")
QUANTITIES_ROLE = ("binary64 values the writer used: t_cubed = t**3, nu_squared = nu**2, a_fourth = a**4 (pow() of the writing "
                   "platform), D = (E*t_cubed)/(12.0*(1.0 - nu_squared)), scale S as in 'convention'. A reader checks D, S and "
                   "the field from them by + - * / only (portable); it does not recompute pow().")
QUANTITIES_ROLE_ENVELOPE = ("binary64 values reconstructed on reopening a package or CLI folder that did not record them (Q-120): "
                            "t_cubed, nu_squared, a_fourth are each RD or RU of the exact power of the binary64 input, and this "
                            "one combination reproduces the saved D and the complete field exactly; D and scale as in "
                            "QUANTITIES_ROLE. Consistency within the rounding envelope, not an accuracy guarantee of any pow().")
ENVELOPE_POWERS = (("t_cubed", "t³", 3), ("nu_squared", "ν²", 2), ("a_fourth", "a⁴", 4))


def powers(t: float, nu: float, a: float) -> tuple[float, float, float]:
    """(t**3, nu**2, a**4) as the Python of this platform evaluates them (C pow()): the only pow() of the saved-result
    checks, with exactly the operands and exponents of the solvers (``bending_stiffness``, ``dimensionless_field``)."""
    return t**3, nu**2, a**4


def stiffness_from(E: float, t_cubed: float, nu_squared: float) -> float:
    """D of ``bending_stiffness`` with its pow() values given: E * t**3 / (12.0 * (1.0 - nu**2)), the same operation order."""
    return E * t_cubed / (12.0 * (1.0 - nu_squared))


def convention_of(route: str, cell_scaled_r4: bool = False) -> str:
    if route == ROUTE_SSSS_N46:
        return CONVENTION_CELL
    return CONVENTION_CELL_DIV if cell_scaled_r4 else CONVENTION_W_BAR


def scale_from(convention: str, q: float, a_fourth: float, D: float) -> float:
    """S of ``convention`` with a**4 given: q * a**4 or q * a**4 / D (the operation order of the solvers)."""
    return q * a_fourth if convention == CONVENTION_W_BAR else q * a_fourth / D


def pair_problem(convention: str, w: np.ndarray, w_bar: np.ndarray, D: float, S: float) -> str | None:
    """Why (w, w_bar) is not the pair the route writes with D and S, or None. Exact equality (no tolerance): the arrays are
    written with repr (round trip) and one is formed from the other elementwise by the binary64 operations repeated here."""
    if convention == CONVENTION_CELL:
        expected, actual, name = w_bar * S, w, "w = w̄ · q a⁴ / D"
    elif convention == CONVENTION_CELL_DIV:
        expected, actual, name = w / S, w_bar, "w̄ = w / (q a⁴ / D)"
    else:
        expected, actual, name = w * D / S, w_bar, "w̄ = w D / (q a⁴)"
    if not np.array_equal(expected, actual):
        k = int(np.argmax(expected != actual))
        i, j = divmod(k, w.shape[1])
        return (f"нормированное поле не соответствует правилу маршрута ({name}): в узле ({i}, {j}) записано "
                f"{float(actual[i, j])!r}, по правилу {float(expected[i, j])!r}")
    return None


def local_quantities(route: str, t: float, E: float, nu: float, a: float, q: float, cell_scaled_r4: bool = False) -> dict | None:
    """The binary64 quantities of ``route`` with the pow() of this platform (``powers``), or None if they overflow."""
    convention = convention_of(route, cell_scaled_r4)
    try:
        t3, nu2, a4 = powers(t, nu, a)
        D = stiffness_from(E, t3, nu2)
        S = scale_from(convention, q, a4, D)
    except (OverflowError, ZeroDivisionError):
        return None
    if not all(math.isfinite(v) for v in (t3, nu2, a4, D, S)):
        return None
    return {"t_cubed": t3, "nu_squared": nu2, "a_fourth": a4, "D": D, "scale": S, "convention": convention,
            "role": QUANTITIES_ROLE}


def quantities_problem(quantities: dict, E: float, q: float, w=None, w_bar=None, D_saved=None) -> str | None:
    """Why the recorded quantities do not reproduce D, S and the field by + - * / alone, or None (portable, exact)."""
    if not isinstance(quantities, dict) or quantities.get("convention") not in (CONVENTION_W_BAR, CONVENTION_CELL,
                                                                                CONVENTION_CELL_DIV):
        return "запись величин binary64 пакета повреждена"
    values = [quantities.get(k) for k in QUANTITY_KEYS]
    if not all(isinstance(v, float) and math.isfinite(v) for v in values):
        return "запись величин binary64 пакета повреждена (не все значения — конечные числа)"
    t3, nu2, a4, D, S = values
    if D_saved is not None and D_saved != D:
        return f"D = {D_saved!r} N·m результатов не равно D записанных величин {D!r} N·m"
    if stiffness_from(E, t3, nu2) != D:
        return f"D = {D!r} N·m не равно E·t³/(12(1 − ν²)) по записанным t³ = {t3!r}, ν² = {nu2!r}: {stiffness_from(E, t3, nu2)!r}"
    if scale_from(quantities["convention"], q, a4, D) != S:
        return f"масштаб нормировки {S!r} не равен значению по записанному a⁴ = {a4!r}"
    if w is not None and w_bar is not None:
        return pair_problem(quantities["convention"], w, w_bar, D, S)
    return None


# ---- Q-120 (owner decision, saved-result consistency only): the RD/RU envelope of the three integer powers --------------
def power_bounds(x: float, n: int) -> tuple[float, ...]:
    """(RD, RU): the adjacent binary64 values enclosing the exact rational x**n of the binary64 x (Fraction, no rounding);
    one value if x**n is representable; finite values only. Not "the correctly rounded value and its two neighbours": the
    nearest binary64 is one of RD, RU, the other is the next binary64 on the other side of the exact value."""
    exact = Fraction(x) ** n
    try:
        nearest = float(exact)  # int / int: correctly rounded
    except OverflowError:
        return ()
    if not math.isfinite(nearest):
        return ()
    if Fraction(nearest) == exact:
        return (nearest,)
    other = math.nextafter(nearest, math.inf) if Fraction(nearest) < exact else math.nextafter(nearest, -math.inf)
    bounds = tuple(sorted(v for v in (nearest, other) if math.isfinite(v)))
    return bounds


def envelope_problem(quantities: dict, t: float, nu: float, a: float) -> str | None:
    """Why a recorded t³, ν² or a⁴ is not RD or RU of the exact power of its binary64 input (Q-120), or None."""
    for (key, label, n), x in zip(ENVELOPE_POWERS, (t, nu, a)):
        bounds = power_bounds(x, n)
        if quantities.get(key) not in bounds:
            return (f"записанное {label} = {quantities.get(key)!r} не является ни RD, ни RU точного значения "
                    f"{x!r}^{n} (границы binary64: {', '.join(map(repr, bounds)) or 'нет конечных'}; критерий Q-120)")
    return None


def envelope_quantities(route: str, t: float, E: float, nu: float, a: float, q: float, cell_scaled_r4: bool = False) -> list[dict]:
    """Q-120: every combination (at most 2**3 = 8) of RD/RU of t**3, nu**2, a**4 with its D and S by the route arithmetic
    (``stiffness_from``, ``scale_from``: the operation order of the solvers); finite combinations only, in RD-first order."""
    convention = convention_of(route, cell_scaled_r4)
    found = []
    for t3, nu2, a4 in product(power_bounds(t, 3), power_bounds(nu, 2), power_bounds(a, 4)):
        try:
            D = stiffness_from(E, t3, nu2)
            S = scale_from(convention, q, a4, D)
        except (OverflowError, ZeroDivisionError):
            continue
        if math.isfinite(D) and math.isfinite(S):
            found.append({"t_cubed": t3, "nu_squared": nu2, "a_fourth": a4, "D": D, "scale": S, "convention": convention,
                          "role": QUANTITIES_ROLE_ENVELOPE})
    return found


def with_quantities(outcome: RunOutcome) -> RunOutcome:
    """A fresh outcome with the binary64 quantities of its own run (``powers`` in this process: the values of the solver,
    which evaluated the same pow() here); None where they do not reproduce its D and field exactly (then nothing is recorded)."""
    r = outcome.request
    if outcome.D is None or r is None:
        return outcome
    local = local_quantities(outcome.route or r.route, r.t, r.E, r.nu, r.a, r.q)
    if local is None or quantities_problem(local, r.E, r.q, outcome.w, outcome.w_bar, outcome.D) \
            or envelope_problem(local, r.t, r.nu, r.a):  # a pow() outside RD/RU is not recorded (Q-120 would refuse it)
        return outcome
    return dataclasses.replace(outcome, quantities=local)


def certificate_values(request: RunRequest) -> tuple:
    """(P, time limit s, memory limit MB) of the request as entered, the production defaults where not entered. Not validated: a
    reopened historical record is compared with what it recorded (QA F-5); the settings of a run are built only by
    ``certificate_settings``, whose validation (CertificateSettings) is unchanged, and check_request refuses invalid limits."""
    d = CERTIFICATE_DEFAULTS
    return (d.bits if request.cert_bits is None else request.cert_bits,
            d.time_limit_s if request.cert_time_limit_s is None else float(request.cert_time_limit_s),
            d.memory_limit_mb if request.cert_memory_limit_mb is None else float(request.cert_memory_limit_mb))


def certificate_settings(request: RunRequest):
    """``CertificateSettings`` of the request (D-075.2): the entered P and limits, the production defaults otherwise."""
    bits, time_limit_s, memory_limit_mb = certificate_values(request)
    return cccc_n23.CertificateSettings(bits=bits, time_limit_s=time_limit_s, memory_limit_mb=memory_limit_mb)


def certificate_problems(request: RunRequest) -> list[str]:
    """Formal problems of the certificate parameters of a certified request ([] otherwise); the arithmetic decides the rest."""
    if not request.certified:
        return []
    problems = []
    if request.cert_bits is not None and not _whole(request.cert_bits):
        problems.append(f"Сертификат D-075: P должно быть целым числом бит не меньше 1, задано {request.cert_bits!r}")
    for name, value, text in (("time", request.cert_time_limit_s, "предел времени, с"),
                              ("memory", request.cert_memory_limit_mb, "предел памяти, МБ")):
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                                  or value <= 0):
            problems.append(f"Сертификат D-075: {text} должен быть конечным числом больше нуля, задано {value!r}")
    return problems


def _cccc_domain_refusal(route, request):
    module = CCCC_MODULES[route]
    if route == ROUTE_CCCC_N1:
        return module.domain_refusal(request.a, request.b, request.n_x, request.n_y, request.half_steps)
    return module.domain_refusal(request.a, request.b, request.n_x, request.n_y, request.N, request.half_steps)


def stopping_parameters(request: RunRequest) -> tuple[float, float]:
    """(tol_inf, tol_E) passed to the R3 controller: as entered, or those of the strict mode (11.2, 11.4)."""
    if request.strict:
        return controller.strict_parameters(request.n_x, request.n_y, request.tol_inf, request.tol_E)
    return request.tol_inf, request.tol_E


def execute(request: RunRequest) -> RunOutcome:
    """Run the solver for the request and return a copy of its result (with the binary64 quantities of its run)."""
    return with_quantities(_execute(request))


def _execute(request: RunRequest) -> RunOutcome:
    problems = check_request(request)
    if problems:
        raise AdapterInputError("; ".join(problems))
    route = request.route
    if route == ROUTE_SSSS_N46:
        return execute_ssss_research(request)
    if route in CCCC_ROUTES:
        return execute_cccc(request)
    if route == ROUTE_R3:
        tol_inf, tol_E = stopping_parameters(request)
        result = run_rectangle_physical(request.a, request.b, request.t, request.E, request.nu, request.q,
                                        request.n_x, request.n_y, tol_inf=tol_inf, tol_E=tol_E,
                                        s_min=request.s_min, s_max=request.s_max)
        return outcome_from_r3(request, result)
    _, D = validated_rectangle_input(request.a, request.b, request.t, request.E, request.nu, request.q,
                                     request.n_x, request.n_y)
    run = run_coupled_for(request, D)
    return outcome_from_r4(request, D, run)


def run_coupled_for(request: RunRequest, D: float):
    """``run_coupled`` with the mode of the request; arguments only, nothing else.

    ``research_mode`` is True only for an explicitly chosen research mode (D-048.5); the normative mode passes
    the library default (False) and returns NOT_QUALIFIED after s = 1 (D-047, D-048.3).
    """
    return coupled_run.run_coupled(request.a, request.b, D, request.q, request.n_x, request.n_y, request.N,
                                   transform=request.transform, half_steps=request.half_steps,
                                   research_mode=request.research_mode,
                                   stop_on_stabilization=request.stop_on_stabilization)


# ---- R3 ------------------------------------------------------------------------------------------

def outcome_from_r3(request: RunRequest, result) -> RunOutcome:
    report = halfstep_report(result)
    run = result.run
    w = w_bar = x = y = None
    if run is not None and run.s:
        last = run.history.records[-1]
        x, y = last.grid_x.nodes, last.grid_y.nodes
        w, w_bar = run.last_field(), result.dimensionless_field()
    stop_kind, stop_text = _r3_stop(result.status)
    notes = []
    tol_inf, tol_E = stopping_parameters(request)
    if (tol_inf, tol_E, request.s_min, request.s_max) != (
            DEFAULTS["tol_inf"], DEFAULTS["tol_E"], DEFAULTS["s_min"], DEFAULTS["s_max"]):
        notes.append("Параметры остановки отличаются от принятых по умолчанию (NUMERICAL_SPEC.md 11.2); "
                     "приёмка D-043 выполнена с параметрами по умолчанию")
    parameters = ()
    if run is not None and run.parameters is not None:
        p = run.parameters
        parameters = (("tol_inf", p.tol_inf), ("tol_E", p.tol_E), ("s_min", p.s_min), ("s_max", p.s_max),
                      ("eps_floor", p.eps_floor), ("strict", request.strict))
    diagnostics = (("status", result.status), ("tail_estimate_note", run.tail_estimate_note if run else None))
    return RunOutcome(
        origin=ORIGIN_SOLVER, request=request, solver="R3", call="kkvim.rectangle_run.run_rectangle_physical",
        status=result.status, reason="", error=None if result.error is None else str(result.error),
        stop_kind=stop_kind, stop_text=stop_text, science_kind="success" if stop_kind == "met" else "neutral",
        science_text=R3_SCIENCE, mark=None, D=result.D, x=frozen_copy(x), y=frozen_copy(y), w=frozen_copy(w),
        w_bar=frozen_copy(w_bar), s=0 if run is None else run.s, columns=R3_COLUMNS,
        history=tuple(_r3_row(h) for h in report.halfsteps), parameters=parameters, diagnostics=diagnostics,
        notes=tuple(notes), versions=dict(report.versions), **_route_fields(request, result.status, w is not None),
    )


def _route_fields(request: RunRequest, status: str, has_field: bool, s_requested=None) -> dict:
    """route, field_role, requested_completed, s_requested, decisions and limitations of an outcome (FIELD_ROLE_RULE)."""
    route = request.route
    return {"route": route, "field_role": field_role(route, status, has_field),
            "requested_completed": status in REQUESTED_END[route], "s_requested": s_requested,
            "decisions": ROUTES[route]["decisions"], "limitations": LIMITATIONS[route]}


def _r3_stop(status):
    if status in R3_STOP:
        return R3_STOP[status]
    return "error", f"Ошибка решателя: {status}"


def _r3_row(h) -> dict:
    ch, en = h.changes, h.energy
    centre = h.control_values[0][1] if h.control_values else None
    return {
        "s": h.s, "k": h.k, "direction": h.direction,
        "eps_inf": None if ch is None else ch.eps_inf, "eps_E": None if ch is None else ch.eps_E,
        "eps_L2": None if ch is None else ch.eps_L2, "theta": None if ch is None else ch.theta,
        "satisfied": None if ch is None else ch.satisfied, "tail": None if ch is None else ch.tail_estimate,
        "P": h.P, "energy_status": None if en is None else en.status,
        "delta_P": None if en is None else en.delta_P, "Q": None if en is None else en.Q,
        "tau": None if en is None else en.tau, "eta": h.eta, "refined": h.refined,
        "w_bar_centre": centre if isinstance(centre, float) else None,
    }


# ---- R4 ------------------------------------------------------------------------------------------

def outcome_from_r4(request: RunRequest, D: float, run) -> RunOutcome:
    w = run.field()
    x = y = w_bar = None
    if run.grid_x is not None:
        x, y = run.grid_x.nodes, run.grid_y.nodes
    if w is not None:
        w_bar = w * D / (request.q * request.a**4)  # MATH_SPEC 2.5, reference side a (as for N = 1)
    stop_kind, stop_text = R4_STOP.get(run.status, ("error", f"Ошибка решателя: {run.status}"))
    p = run.parameters
    parameters = () if p is None else tuple(
        (name, getattr(p, name)) for name in (
            "N", "transform", "half_steps", "research_mode", "stop_on_stabilization", "K_research", "eps_floor",
            "tol_inf", "tol_E", "s_min", "s_max", "eta_max"))
    diagnostics = (
        ("status", run.status), ("reason", run.reason), ("mark", run.mark),
        ("energy_s2_checked", run.energy_s2_checked), ("energy_s2_mandatory", run.energy_s2_mandatory),
        ("energy_s2_status", run.energy_s2_status), ("energy_s2_m", run.energy_s2_m),
        ("energy_s2_mandatory_unresolved", run.energy_s2_mandatory_unresolved),
        ("energy_s2_reason", run.energy_s2_reason), ("first_stabilization_s", run.first_stabilization_s),
    )
    notes = [f"Все величины R4 — {MARK}"]
    if request.r4_mode == R4_NORMATIVE:
        notes.append("Нормативный режим D-047: продолжение после s = 1 через QR не квалифицировано")
    else:
        notes.append("Исследовательское продолжение через QR включено явно (D-048.5). PROVISIONAL_FIELD_STABILIZED — "
                     "стабилизация поля конечной задачи, а не доказанная сходимость (D-048.4)")
    if request.r4_mode == R4_RESEARCH_FIXED:
        notes.append("Фиксированное число полушагов (дополнение к D-048 от 2026-10-18): "
                     "стабилизация регистрируется, но не останавливает расчёт")
    if run.energy_s2_mandatory_unresolved:
        notes.append(f"Обязательный энергетический тест s = 2 — UNRESOLVED: {run.energy_s2_reason}")
    return RunOutcome(
        origin=ORIGIN_SOLVER, request=request, solver="R4", call="kkvim.coupled_run.run_coupled",
        status=run.status, reason=run.reason, error=None if run.error is None else str(run.error),
        stop_kind=stop_kind, stop_text=stop_text, science_kind="warning", science_text=R4_SCIENCE, mark=run.mark,
        D=D, x=frozen_copy(x), y=frozen_copy(y), w=frozen_copy(w), w_bar=frozen_copy(w_bar), s=run.s,
        columns=R4_COLUMNS, history=tuple(_r4_row(step, D / (request.q * request.a ** 4)) for step in run.steps),
        parameters=parameters,
        diagnostics=diagnostics, notes=tuple(notes), versions=versions(),
        **_route_fields(request, run.status, w is not None, request.half_steps),
    )


def _r4_row(step, bar_scale=None, cell=False) -> dict:
    """One history row of the coupled routes. ``w_centre`` (OBSERVATION) is the solver's value at the centre node of the formed
    field of this half-step (``StepLog.w_centre``, None for odd n_x or n_y): R4 in metres (``bar_scale`` = D / (q a⁴) gives w̄);
    the research cell of N = 4–6 (``cell``) already in w̄ = w D / (q a⁴)."""
    e, rank, g = step.energy, step.rank, step.guards
    centre = getattr(step, "w_centre", None)
    if centre is None:
        w_bar_centre = None
    elif cell:
        w_bar_centre = centre
    else:
        w_bar_centre = centre * bar_scale if bar_scale is not None else None
    return {
        "s": step.s, "k": step.k, "direction": step.direction, "eps_inf": step.eps_inf, "eps_E": step.eps_E,
        "stabilization_ok": step.stabilization_ok, "w_max": step.w_max, "w_centre": None if cell else centre,
        "w_bar_centre": w_bar_centre, "P": e.P if e is not None else None, "energy_status": e.status if e is not None else None,
        "delta_P": e.delta_P if e is not None else None, "Q": e.Q if e is not None else None, "tau": e.tau if e is not None else None,
        "m_s": step.m_s, "eta": step.eta_N,
        "eta_initial": step.eta_initial, "refined": step.refined, "rho_N": rank.rho_N, "kappa_rep": rank.kappa_rep,
        "guards_passed": None if g is None else g.passed, "qr_done": step.qr_done,
        "qr_field_error": step.qr_field_error, "stop_reason": step.stop_reason, "mark": step.mark,
    }


def versions() -> dict:
    """Python, kkvim, numpy and scipy versions (the same record as the R3 report of NUMERICAL_SPEC.md 11.5)."""
    record = {"python": platform.python_version()}
    for package in ("kkvim", "numpy", "scipy"):
        try:
            record[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            record[package] = "unknown"
    return record


__all__ = ["CAPABILITIES", "DEFAULTS", "ERROR_INPUT", "FIELD_ROLE_RULE", "MARK", "N_AVAILABLE", "R4_FIXED", "RESEARCH_MARK",
           "ROUTES", "AdapterInputError", "check_request", "execute", "field_role", "outcome_from_cccc", "outcome_from_r3",
           "outcome_from_r4", "outcome_from_ssss_research", "run_coupled_for", "stopping_parameters"]


# ---- SSSS, N = 4-6 (research only) ----------------------------------------------------------------

R46_COLUMNS = tuple(
    Column(c.key, c.title, "q²a⁶/D", c.kind) if c.unit == "N·m" else
    Column("w_max", "max|w̄| (ячейка)", "", "number") if c.key == "w_max" else c
    for c in R4_COLUMNS if c.key != "w_centre")
R46_STOP = {  # the fixed number of half-steps is the requested end of this route (stabilization is only recorded)
    coupled_run.RESEARCH_LIMIT_REACHED: ("none", ("Выполнено заданное число полушагов: RESEARCH_LIMIT_REACHED (стабилизация "
                                                  "только регистрируется; не сходимость)")),
}
SSSS_RESEARCH_SCIENCE = (f"{RESEARCH_MARK}: исследовательский путь SSSS, N = 4–6 (D-056.7, D-060). Не рабочий и не "
                         "квалифицированный решатель; не сходимость и не научная приёмка")


def execute_ssss_research(request: RunRequest) -> RunOutcome:
    """The route of ``run-ssss --research-only`` for N = 4-6: the studied cell, the output scaled by g = q a^4 / D."""
    plate, D = validated_rectangle_input(request.a, request.b, request.t, request.E, request.nu, request.q,
                                         request.n_x, request.n_y)
    try:
        w_scale = plate.q * plate.a**4 / D
    except OverflowError:
        w_scale = float("inf")
    if not math.isfinite(w_scale) or w_scale == 0.0:  # the check of run-ssss (kkvim.cli_ssss.execute_research)
        raise AdapterInputError(f"Ввод отклонён (ERROR_INPUT): масштаб q a⁴ / D = {w_scale!r} не конечен или равен нулю")
    control = research_ssss.control_ratio(plate.a, plate.b)
    r = float(control) if control is not None else plate.b / plate.a  # None only before the S-1 exit (as run-ssss)
    run = research_ssss.run_research(r, plate.n_x, plate.n_y, request.N, half_steps=request.half_steps)
    return outcome_from_ssss_research(request, D, w_scale, plate.a, run)


def outcome_from_ssss_research(request: RunRequest, D: float, w_scale: float, a: float, run) -> RunOutcome:
    x = y = w = w_bar = None
    if run.x is not None:
        x, y, w, w_bar = cli_ssss._field_arrays(cli_ssss._Run(run, D, w_scale, True), a)
    stop_kind, stop_text = R46_STOP.get(run.status) or R4_STOP.get(run.status, ("error", f"Ошибка решателя: {run.status}"))
    p = run.parameters
    parameters = () if p is None else tuple(
        (name, getattr(p, name)) for name in ("N", "transform", "half_steps", "research_mode", "stop_on_stabilization",
                                              "K_research", "eps_floor", "tol_inf", "tol_E", "s_min", "s_max", "eta_max"))
    parameters += (("cell", "a = 1, b = r, q = D = 1 (ячейка исследования); w = w̄ · qa⁴/D"), ("w_scale_q_a4_over_D", w_scale))
    diagnostics = (("status", run.status), ("reason", run.reason), ("mark", RESEARCH_MARK),
                   ("first_stabilization_s", run.first_stabilization_s), ("energy_unit", "q²a⁶/D (ячейка)"))
    notes = [f"SSSS, N = {request.N} — только исследование: {RESEARCH_MARK} (D-056.7)",
             "Энергии в истории — в единицах q²a⁶/D ячейки исследования; поле w — в метрах (w = w̄ · qa⁴/D)",
             cli_ssss.STATUS_NOTES.get(run.status, cli_ssss.ERROR_NOTE)]
    return RunOutcome(
        origin=ORIGIN_SOLVER, request=request, solver=ROUTES[ROUTE_SSSS_N46]["solver"], call=ROUTES[ROUTE_SSSS_N46]["call"],
        status=run.status, reason=run.reason, error=None if run.error is None else str(run.error),
        stop_kind=stop_kind, stop_text=stop_text, science_kind="warning", science_text=SSSS_RESEARCH_SCIENCE,
        mark=RESEARCH_MARK, D=D, x=frozen_copy(x), y=frozen_copy(y), w=frozen_copy(w), w_bar=frozen_copy(w_bar), s=run.s,
        columns=R46_COLUMNS, history=tuple(_r4_row(step, cell=True) for step in run.steps), parameters=parameters,
        diagnostics=diagnostics, notes=tuple(notes), versions=versions(),
        **_route_fields(request, run.status, w is not None, request.half_steps),
    )


# ---- CCCC, N = 1-6 (research only) ----------------------------------------------------------------

CCCC_PROTECTIVE = (cccc_n23.STOPPED_RANK_GUARD_UNCERTIFIED, cccc_n23.STOP_BEFORE_QR_S1, cccc_n1.UNRESOLVED_C3PLUS_PREMISE,
                   cccc_n1.PROTECTIVE_STOP_FACTORIZATION, cccc_n1.STOPPED_ETA_GUARD, cccc_n1.STOP_ZERO_FIELD)
CCCC_N1_COLUMNS = (
    Column("s", "s"), Column("k", "k"), Column("direction", "Множитель", kind="text"), Column("status", "Статус полушага", kind="text"),
    Column("premises_status", "Предпосылки C-3⁺", kind="text"), Column("eta", "η (невязка)"), Column("cond_S", "cond(S)"),
    Column("P_hat", "Π̂_h", "N·m"), Column("delta_P_hat", "ΔΠ̂", "N·m"), Column("field_change_inf", "max|Δw|/max|w|"),
    Column("alpha_centre", "α в центре"), Column("sigma", "Знак нормировки"), Column("reason", "Причина", kind="text"),
)
CCCC_N26_COLUMNS = (
    Column("s", "s"), Column("k", "k"), Column("direction", "Множитель", kind="text"), Column("status", "Статус полушага", kind="text"),
    Column("qr_executed", "QR", kind="flag"), Column("premises_status", "Предпосылки C-3⁺", kind="text"), Column("eta", "η (наблюдение)"),
    Column("cond_S", "cond(S)"), Column("V_exact_rank", "Точный ранг V"), Column("rho_N", "ρ_N"), Column("kappa_rep", "κ_rep"),
    Column("P_hat", "Π̂_h", "N·m"), Column("alpha_centre", "α в центре"),
    Column("rn5_verdict", "RN-5", kind="text"), Column("rn5_margin", "σ_low/ε (RN-5)"), Column("rt7_passed", "RT-7", kind="flag"),
    Column("rt7_t", "t (RT-7)"), Column("rt7_tau", "τ (RT-7)"), Column("rt7_sin_theta_upper", "sin θ ≤ (RT-7)"),
    Column("P_hat_previous_QR", "Π̂_h до QR (s = 1)", "N·m"), Column("field_preservation", "Сохранение поля QR"),
    Column("reason", "Причина", kind="text"),
)


def execute_cccc(request: RunRequest) -> RunOutcome:
    """The CCCC entry of the route with the physical input; nothing but its arguments."""
    route = request.route
    module = CCCC_MODULES[route]
    args = (request.a, request.b, request.t, request.E, request.nu, request.q, request.n_x, request.n_y)
    if route == ROUTE_CCCC_N1:
        result = module.run_cccc_n1_physical(*args, request.half_steps)
    elif route == ROUTE_CCCC_N23:
        result = module.run_cccc_n23_physical(*args, request.N, request.half_steps, certificate=certificate_settings(request))
    else:
        result = module.run_cccc_n46_physical(*args, request.N, request.half_steps, certificate=certificate_settings(request))
    return outcome_from_cccc(request, result)


def _cccc_stop(status):
    if status == cccc_n1.COMPLETED_FIXED_HALF_STEPS:
        return "none", ("Выполнено заданное число полушагов: COMPLETED_FIXED_HALF_STEPS (фиксированные полушаги, критерия "
                        "остановки нет; не сходимость)")
    if status in CCCC_PROTECTIVE:
        return "not_met", f"Защитная остановка решателя: {status}; запрошенный расчёт не выполнен"
    if status == cccc_n23.CERTIFICATE_EXECUTION_FAILURE:
        return "error", (f"Отказ исполнения сертификата D-075: {status}; запрошенный расчёт не выполнен, поле последнего завершённого "
                         "полушага — только диагностика (не CERTIFIED и не вывод о ранге)")
    return "error", f"Ошибка решателя: {status}"


def outcome_from_cccc(request: RunRequest, result) -> RunOutcome:
    route = request.route
    w = result.field()
    w_bar = result.dimensionless_field()
    x = y = None
    if w is not None:
        h_x, h_y = result.a / result.n_x, result.b / result.n_y
        x = [i * h_x for i in range(result.n_x + 1)]  # the node coordinates of the CCCC commands (i h_x, j h_y)
        y = [j * h_y for j in range(result.n_y + 1)]
    stop_kind, stop_text = _cccc_stop(result.status)
    route_decisions = ROUTES[route]["decisions"] + (CERTIFIED_DECISIONS if request.certified else ())
    decisions = ", ".join(route_decisions)
    science = (f"{RESEARCH_MARK}: CCCC, N = {request.N}, режим {result.mode} ({decisions}). Не сходимость, не точность поля, "
               "не полный ранг и не научная приёмка")
    n1_route = route == ROUTE_CCCC_N1
    certified = request.certified
    columns = CCCC_N1_COLUMNS if n1_route else CCCC_N26_COLUMNS + (CCCC_SEQUENCE_COLUMNS if certified else ())
    history = tuple(_cccc_row(step, columns, n1_route) for step in result.steps)
    parameters = (("mode", result.mode), ("half_steps_requested", result.half_steps_requested),
                  ("application_status", result.application_status))
    if not n1_route:
        parameters += (("rank_guard_rule", result.rank_guard_rule), ("s2_grid_max", CCCC_MODULES[route].S2_GRID_MAX))
    certificate = None
    if certified:  # D-075.2: the parameters fixed before the run are recorded whether or not the certificate was reached
        settings = certificate_settings(request)
        parameters += (("certificate_bits_P", settings.bits), ("certificate_time_limit_s", settings.time_limit_s),
                       ("certificate_memory_limit_mb", settings.memory_limit_mb),
                       ("certificate_max_refinement_iterations", settings.max_refinement_iterations),
                       ("certificate_parameters", "по умолчанию производственного решателя" if (
                           request.cert_bits, request.cert_time_limit_s, request.cert_memory_limit_mb) == (None, None, None)
                        else "заданы пользователем (инженерные параметры D-075.2)"))
        certificate = certificate_record(result, settings)
    last = result.steps[-1] if result.steps else None
    diagnostics = (("status", result.status), ("reason", result.reason), ("mark", RESEARCH_MARK),
                   ("half_steps_completed", result.half_steps_completed), ("P-4", cccc_n1.P4_ASSUMED),
                   ("last_premises_status", None if last is None else last.premises_status))
    if certificate is not None:
        diagnostics += tuple((f"certificate_{key}", certificate["summary"][key]) for key in CERTIFICATE_SUMMARY_KEYS)
    notes = [f"CCCC — только исследование: {RESEARCH_MARK} ({decisions})"]
    note = CCCC_CLI[route].STATUS_NOTES.get(result.status)
    if note:
        notes.append(note)
    if certificate is not None:
        notes.append(certificate["summary"]["text"])
        if route == ROUTE_CCCC_N46:  # the solver's own record is copied unchanged; only its stale clause is explained here
            notes.append(N46_RULE_NOTE)
    if not n1_route and request.half_steps >= 2 and max(request.n_x, request.n_y) > CCCC_MODULES[route].S2_GRID_MAX:
        notes.append(f"s ≥ 2 разрешён только при n_x, n_y ≤ {CCCC_MODULES[route].S2_GRID_MAX} (D-065.5, D-068, D-075.5): решатель "
                     "остановился до RN-5 и QR")
    return RunOutcome(
        origin=ORIGIN_SOLVER, request=request, solver=ROUTES[route]["solver"], call=ROUTES[route]["call"],
        status=result.status, reason=result.reason or "", error=None, stop_kind=stop_kind, stop_text=stop_text,
        science_kind="warning", science_text=science, mark=RESEARCH_MARK, D=result.D, x=frozen_copy(x), y=frozen_copy(y),
        w=frozen_copy(w), w_bar=frozen_copy(w_bar), s=result.half_steps_completed, columns=columns, history=history,
        parameters=parameters, diagnostics=diagnostics, notes=tuple(notes), versions=versions(), certificate=certificate,
        **{**_route_fields(request, result.status, w is not None, request.half_steps), "decisions": route_decisions},
    )


# D-075: the columns of the certified continuation, the keys and titles of kkvim.cli_cccc_n23.SEQUENCE_COLUMNS (values copied by its
# ``sequence_columns``; the decimal strings of the certificate are kept as text, rounded outward by kkvim)
_SEQUENCE_TITLES = {"seconds_binary64": ("t binary64", "s", "number"), "cert_verdict": ("Сертификат E-1/E-2", "", "text"),
                    "cert_P_bits": ("P, бит", "", "number"), "cert_margin_log10": ("lg(σ_N,low/Δ)", "", "text"),
                    "cert_seconds": ("t сертификата", "s", "number"), "e3_passed": ("E-3", "", "flag"),
                    "e3_sin_theta_upper": ("sin θ ≤ (E-3)", "", "text"), "e4_field_error_upper_rel": ("E-4, отн. (наблюдение)", "", "text")}
CCCC_SEQUENCE_COLUMNS = tuple(Column(key, *_SEQUENCE_TITLES[key]) for key, _, _ in cli_cccc_n23.SEQUENCE_COLUMNS
                              if key in _SEQUENCE_TITLES)
CERTIFICATE_SUMMARY_KEYS = ("outcome", "certified_rows", "rows", "failure_kind", "failure_reason", "bits_P", "certificate_s",
                            "binary64_s_total", "peak_memory_mb")


def certificate_record(result, settings) -> dict:
    """The record of the certificate of a certified run as kkvim writes it (``cli_cccc_n23.certificate_document`` and
    ``timing_document``), plus a short summary for the views. ``document`` is None when the run stopped before the
    certificate was constructed (e.g. at s = 2 on a grid above 32: s >= 3 was never opened)."""
    document = cli_cccc_n23.certificate_document(result)
    timing = cli_cccc_n23.timing_document(result)
    rows = (document or {}).get("rows") or []
    failure = (document or {}).get("failure") or {}
    outcome = (document or {}).get("outcome") or "NOT_REACHED"
    summary = {"outcome": outcome, "certified_rows": (document or {}).get("certified_rows", 0), "rows": len(rows),
               "failure_kind": failure.get("kind"), "failure_reason": failure.get("reason"), "bits_P": settings.bits,
               "certificate_s": timing.get("certificate_s"), "binary64_s_total": timing.get("binary64_s_total"),
               "peak_memory_mb": timing.get("certificate_peak_memory_mb"),
               "memory_measurement": timing.get("certificate_memory_measurement")}
    if document is None:
        text = (f"Сертификат D-075 не вычислялся: расчёт остановился до полушага s = 3 ({result.status}); s ≥ 3 не открывался. "
                f"Время binary64 {summary['binary64_s_total']} с")
    else:
        text = (f"Сертификат D-075: {outcome}; строк CERTIFIED {summary['certified_rows']} из {summary['rows']}; P = {settings.bits} бит; "
                f"время сертификата {summary['certificate_s']} с, binary64 {summary['binary64_s_total']} с (измерены раздельно)"
                + (f"; отказ исполнения {failure.get('kind')}: {failure.get('reason')}" if failure else "")
                + (f"; {document['memory_note']}" if document.get("memory_note") else ""))
    summary["text"] = text
    return {"document": document, "timing": timing, "summary": summary}


def _cccc_row(step, columns, n1_route) -> dict:
    row = {c.key: getattr(step, c.key, None) for c in columns}
    if not n1_route:
        row.update(cli_cccc_n23._certificate_columns(step))
        row.update(cli_cccc_n23.sequence_columns(step))
        row = {c.key: row.get(c.key) for c in columns}
    for key, value in row.items():
        if hasattr(value, "item") and not isinstance(value, (str, bytes)):
            row[key] = value.item()  # numpy scalars as Python values (read-only copies of the solver values)
    return row


# ---- R6: moments and stresses of a field (research postprocessing; kkvim.moments) ---------------------------------
# The GUI has no moment formula of its own: every moment, stress, principal value and summary is computed by
# kkvim.moments, and the machine-readable files by kkvim.cli_moments (the same text as the CLI). Status of every value:
# RESEARCH / NOT_QUALIFIED (owner's restricted R6 authorization; docs/R6_MOMENTS_IMPLEMENTATION.md).

class MomentsUnavailable(Exception):
    """The moments of an outcome are not computed (the message is the reason, for the user)."""


R6_REFUSED_D075 = cli_moments.R6_REFUSED_D075  # one text and one rule for the CLI and the GUI (kkvim.cli_moments.d075_refusal)


def r6_refusal(outcome) -> str | None:
    """The reason why the field of ``outcome`` never enters R6, or None. D-077.2 forbids connecting D-075 to R6: a run of the
    certified continuation (a fresh one or one read back from a saved result: the same request, decisions and certificate) is
    refused whatever its status or the half-step it stopped at; every other route keeps R6 as before. The rule is
    ``kkvim.cli_moments.d075_refusal``, the same as for ``python -m kkvim moments`` and ``--moments``."""
    recorded = getattr(outcome, "provenance_refusal", None)  # the rule applied to the saved document itself (saved_run)
    if recorded is not None:
        return recorded
    request = getattr(outcome, "request", None)
    if bool(getattr(request, "certified", False)):
        return R6_REFUSED_D075
    route = getattr(request, "route", None) in (ROUTE_CCCC_N23, ROUTE_CCCC_N46)
    if not route:
        return cli_moments.d075_refusal(certificate=getattr(outcome, "certificate", None),
                                        decisions=getattr(outcome, "decisions", None) or ())
    # Asked (request.half_steps; the results' requested count where recorded) and completed (outcome.s) half-steps are both
    # required: a run of this route whose counts are missing or inconsistent is refused (fail closed), never defaulted.
    s_requested = getattr(outcome, "s_requested", None)
    return cli_moments.d075_refusal(continuation_route=True, half_steps=getattr(request, "half_steps", None),
                                    also_asked=s_requested if s_requested is not None else getattr(request, "half_steps", None),
                                    completed_half_steps=getattr(outcome, "s", None), require_half_steps=True,
                                    certificate=getattr(outcome, "certificate", None),
                                    decisions=getattr(outcome, "decisions", None) or ())


def d075_refusal_of_document(doc) -> str | None:
    """The D-077.2 rule applied to a saved CLI ``result.json`` (kkvim.cli_moments.d075_refusal_of_document; the same check as
    ``python -m kkvim moments``)."""
    return cli_moments.d075_refusal_of_document(doc)


def outcome_moments(outcome: RunOutcome):
    """kkvim.moments.MomentsResult of the outcome's stored field (read-only arrays); MomentsUnavailable with the reason."""
    from kkvim import moments as km

    refusal = r6_refusal(outcome)
    if refusal is not None:
        raise MomentsUnavailable(refusal)
    request = outcome.request
    bc = km.BC_OF_SUPPORTS.get(request.supports)
    if outcome.w is None:
        raise MomentsUnavailable("поле прогиба не вычислено: моментов и напряжений нет")
    if bc is None:
        raise MomentsUnavailable(f"закрепление {request.supports} не поддерживается постобработкой R6 (только SSSS, CCCC)")
    if outcome.D is None:
        raise MomentsUnavailable("жёсткость D не известна: моменты не вычисляются")
    try:
        return km.plate_moments(outcome.w, request.a, request.b, outcome.D, request.nu, bc)
    except km.MomentsInputError as exc:
        raise MomentsUnavailable(f"поле не принято постобработкой: {exc.reason}") from exc


def moment_stresses(moments, t: float, z: float):
    """(sigma_x, sigma_y, tau_xy) in Pa at the thickness coordinate z (m, downward) by kkvim.moments.stresses_at."""
    from kkvim import moments as km

    return km.stresses_at(moments, t, z)


def moment_summary(values, x, y) -> dict:
    """Centre value (if a node) and sampled extrema of a field (kkvim.moments.field_summary)."""
    from kkvim import moments as km

    return km.field_summary(values, x, y)


def moment_texts() -> dict:
    """Status, conventions, operators and limitations of the R6 postprocessing (texts of kkvim)."""
    from kkvim import cli_moments, moments as km

    return {"status": km.STATUS, "conventions": km.CONVENTIONS, "operators": dict(km.OPERATORS),
            "cc_edge_rule": km.CC_EDGE_RULE, "limitations": cli_moments.LIMITATIONS, "columns": cli_moments.COLUMNS}


def moment_files(outcome: RunOutcome, z: float | None = None) -> dict:
    """{"csv_name", "csv", "json"} of the outcome: the text of kkvim.cli_moments (the CLI files) for this field."""
    from kkvim import cli_moments

    refusal = r6_refusal(outcome)
    if refusal is not None:
        raise MomentsUnavailable(refusal)
    r = outcome.request
    if outcome.w is None:
        raise MomentsUnavailable("поле прогиба не вычислено: моментов и напряжений нет")
    run = {"a": r.a, "b": r.b, "t": r.t, "E": r.E, "nu": r.nu, "q": r.q, "D": outcome.D, "n_x": r.n_x, "n_y": r.n_y,
           "supports": r.supports, "status": outcome.status, "field_file": f"{outcome.field_file}.csv",
           "field_role": outcome.field_role, "N": r.N, "schema": "kkvim-gui",
           "application_status": outcome.mark or outcome.science_text,
           "W": outcome.w, "x": outcome.x, "y": outcome.y}
    try:
        res = cli_moments.compute(run, z)
    except Exception as exc:  # noqa: BLE001 - kkvim.moments refuses the field: no file, the reason is shown
        raise MomentsUnavailable(f"поле не принято постобработкой: {exc}") from exc
    name = cli_moments.MOMENTS_DIAGNOSTIC if outcome.field_role == ROLE_DIAGNOSTIC else cli_moments.MOMENTS_RESEARCH
    return {"csv_name": name, "csv": cli_moments.moments_csv(run, res),
            "json": cli_moments.moments_document(run, res, name, argv=None)}
