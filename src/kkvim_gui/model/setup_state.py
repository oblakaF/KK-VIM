"""Setup state of the main window and its formal validation (GUI_DESIGN.md, 5.2, 11). Qt-free.

The GUI checks only the form: a value is present, is a number and is finite; a, b, h and E are
greater than zero; counts are whole numbers not less than 1; tolerances are greater than zero. The
scientific checks (ranges of ν and b/a, grid sizes, configuration rules) are those of kkvim itself:
``backend.kkvim_adapter.check_request`` calls the solver's input validation before a run.

Values keep the text and the SI unit exactly as entered (GUI_DESIGN.md, 11.1). ``to_request``
converts them to the base units m and Pa for the solver (``backend.units``; GUI_DESIGN.md, 3.3).

Method parameters (from kkvim, the single source of their defaults):
- N = 1 — R3 (``run_rectangle_physical``): tol_∞, tol_E, s_min, s_max and the strict mode of
  NUMERICAL_SPEC.md 11.2 and 11.4;
- N = 2–3 — R4 (``run_coupled``): the mode, the DST path (fft; dense only while max(n_x, n_y) <= 40,
  D-048.6) and the number of half-steps. The tolerances of R4 are fixed by D-048 and are not editable.
  The mode is normative D-047 (``research_mode=False``) unless the research continuation through a QR is
  chosen explicitly (D-048.5): with stopping on stabilization or with a fixed number of half-steps.
  A change of N resets the choice to normative, so that a research run is never started implicitly.
- SSSS, N = 4–6 — research only (``kkvim.research_ssss``, D-056.7): the run needs the explicit research
  choice ``ssss_research`` and the exact number of half-steps (the field "half_steps");
- CCCC, N = 1–6 — research only: the number of half-steps is a choice (N = 1: s = 1…8; N = 2–6: K = 1…32 (D-075.5);
  s = 2 runs under the solver's RN-5 and RT-7, s = 3…K only through the solver's certificate of the exact sequence of the run
  (D-075, connected to the GUI by D-077)). The certificate's engineering parameters (D-075.2: P bits, time and memory limits)
  are ``cert_bits``, ``cert_time_limit_s``, ``cert_memory_limit_mb`` — the production defaults unless changed; they are passed
  only to a certified request (K >= 3) and recorded with its result.
A change of N or of the supports resets every research choice (normative R4, no N = 4–6 research, s = 1 for CCCC).

Load: one uniform load q, or a load series (``load_mode == "series"``): the field "q_series" holds several values of q
in the unit chosen for q, separated by ";" or spaces ("," is the decimal comma). ``to_series_requests`` gives one
RunRequest per value: the request of the same form with only the text of q replaced, so geometry, material, supports,
N, grid and every method parameter are exactly those of a single run. ``generate_series`` (GUI-OWNER-UX-01) writes such
a list from a start, an end and an increment: the values start + i·step are computed in decimal arithmetic (no
accumulated binary rounding), the end must be reached exactly (it is never moved), and the number of values must be
within SERIES_MIN…SERIES_MAX; the result is the ordinary text of "q_series", checked again by the same path.

Independent method for comparison (GUI-MULTIMETHOD-CCCC-D2-01): ``with_d2`` — for CCCC, also compute «МКР — двумерный
(D2)» (the QA reference D2 of the same discrete problem, ``backend.d2_job``) for the same plate and grid, in its own
process after the KK-VIM run (for a series: at every q). On by default; it applies to CCCC only. For SSSS
(KK-VIM-LIVE-LINEAR-COMPARISON-01) the separate choice ``with_fd_ssss`` (off by default, the same place in the form) computes the
full discrete solution of the accepted SSSS functional Pi_h (``kkvim_ssss_fd_worker``) on the same grid, next to the Navier
reference (continuum); D2 (the clamped-plate scheme) is never used for SSSS, and the two schemes are never mixed. Neither enters
the RunRequest of the solver.

Results and comparison (GUI-OWNER-COMPARISON-SELECT-01): ``display`` — the curves shown after the run (KK-VIM last
half-step, «Цикл 1/2/3» = the completed full cycles k = 1, 2, 3, s = 2k of the same run (D-030; formerly labelled
"VIM-1/2/3" — the owner's decision of 2026-12-02 reserves VIM-N for the approximation with N terms), Navier, D2). It is a
DISPLAY choice only: it never enters the RunRequest or the configuration, never starts or stops a computation, never
changes a research choice and is not reset with N. ``display_options`` states before the run which curves the chosen
route can give and why the others cannot (from the route's recorded history; nothing is promised by a checkbox).

Comparison of approximations (GUI-VIM-N16-COMPARISON-01, ``model.approximations``): ``compare`` with the selected N in
``approximations`` runs every VIM-N as its own run through its own route (one load or every load of the series). The
budgets that differ between routes are separate explicit choices: ``cmp_r4_mode`` / ``cmp_r4_half_steps`` (SSSS N = 2–3),
``cmp_ssss_research`` / ``cmp_r46_half_steps`` (SSSS N = 4–6, D-056.7), ``cmp_cccc_s1`` (CCCC N = 1, s = 1…8) and
``cmp_cccc_s26`` (CCCC N = 2–6, K = 1…32, D-075). N = 1 of SSSS uses the R3 stopping fields of the form. The single-run fields
(N, r4_mode, ssss_research, cccc_half_steps, half_steps) are not used by a comparison and keep their meaning.
"""

from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation, localcontext

from kkvim_gui import placeholders
from kkvim_gui.backend import units
from kkvim_gui.backend.kkvim_adapter import CERTIFICATE_DEFAULTS, DEFAULTS, N_AVAILABLE, dense_problem
from kkvim_gui.backend.request import (CCCC_HALF_STEPS, CCCC_ROUTES, CERTIFIED_FROM, R4_MODES, R4_NORMATIVE, R4_RESEARCH_FIXED,
                                      R4_RESEARCH_MODES, R4_RESEARCH_STOP, ROUTE_CCCC_N1, ROUTE_R3, ROUTE_R4, ROUTE_SSSS_N46,
                                      SUPPORTS, TRANSFORMS, RunRequest,
                                      route_of)
from kkvim_gui.model.numbers import parse_number

POSITIVE = "Значение должно быть больше нуля."
COUNT = "Нужно целое число не меньше 1."
SERIES_MIN, SERIES_MAX = 2, 20
SERIES_SEPARATORS = (";", "\n", "\t", " ")
RESEARCH_REQUIRED = ("SSSS, N = 4–6 — только исследование (RESEARCH_ONLY, D-056.7): включите исследовательский режим "
                     "N = 4–6, иначе расчёт не выполняется.")


@dataclass(frozen=True)
class FieldSpec:
    key: str
    label: str
    rule: str  # "positive" | "number" | "count"
    units: tuple = ()
    scope: tuple = ("all",)  # "all" or the scopes of scope_of: "r3", "r4", "r46", "cccc"


FIELDS = {
    spec.key: spec
    for spec in (
        FieldSpec("a", "Длина a", "positive", ("m", "cm", "mm")),
        FieldSpec("b", "Ширина b", "positive", ("m", "cm", "mm")),
        FieldSpec("h", "Толщина h", "positive", ("m", "cm", "mm")),
        FieldSpec("E", "Модуль упругости E", "positive", ("GPa", "MPa", "Pa")),
        FieldSpec("nu", "Коэффициент Пуассона ν", "number"),
        FieldSpec("q", "Интенсивность q", "number", ("kPa", "Pa", "MPa")),
        FieldSpec("q_series", "Значения q серии", "series"),
        FieldSpec("n_x", "Разбиение по X (nₓ)", "count"),
        FieldSpec("n_y", "Разбиение по Y (nᵧ)", "count"),
        FieldSpec("tol_inf", "Допуск tol_∞", "positive", scope=("r3",)),
        FieldSpec("tol_E", "Допуск tol_E", "positive", scope=("r3",)),
        FieldSpec("s_min", "Мин. полушагов s_min", "count", scope=("r3",)),
        FieldSpec("s_max", "Макс. полушагов s_max", "count", scope=("r3",)),
        FieldSpec("half_steps", "Полушагов (предел)", "count", scope=("r4", "r46")),
    )
}
THEORY = "Кирхгоф–Ляв"
# The calculation model chosen in «Настройка расчёта» (KK-VIM-GUI-USER-WORKFLOW-01). "kirchhoff" is the linear Kirchhoff–Love setup of
# this form (SSSS/CCCC, N = 1–6, series, comparisons); the others are the existing input-and-run panels of their own decisions, shown on
# the same page (R8/R9 D-072, R11 D-071, R10 D-073, R12 D-074). No common formulation: each model keeps its own input, solver,
# domain and status; ``model_inputs`` holds the typed input of a panel as canonical JSON text (written into the project only).
MODEL_KIRCHHOFF = "kirchhoff"
MODELS = (
    ("kirchhoff", "Кирхгоф–Лав (линейная)", "Пластина Кирхгофа–Лява, SSSS и CCCC, N = 1–6, серии нагрузок, сравнения"),
    ("fsdt", "Уфлянд–Миндлин (R8)", "Сдвиговая теория первого порядка (FSDT), SSH и CC; RESEARCH_ONLY / NOT_QUALIFIED (D-072)"),
    ("tsdt", "Редди (R9)", "Сдвиговая теория третьего порядка (TSDT), SSH и CC; RESEARCH_ONLY / NOT_QUALIFIED (D-072)"),
    ("r11", "Физическая нелинейность (R11)", "CCCC, N = 1, модель ILY-INC-EXP, монотонное нагружение; RESEARCH / NOT_QUALIFIED (D-071)"),
    ("r10", "Геометрическая нелинейность (R10)", "Фон Карман, смешанная форма (w, F), N = 1; RESEARCH / NOT_QUALIFIED (D-073)"),
    ("r12", "Физическая и геометрическая нелинейность (R12)",
     "ILY-INC-EXP-VK в перемещениях (u, v, w), N = 1; RESEARCH / NOT_QUALIFIED (D-074)"),
)
MODEL_KEYS = tuple(key for key, _, _ in MODELS)
MODEL_TITLES = {key: title for key, title, _ in MODELS}
MODEL_TEXTS = {key: text for key, _, text in MODELS}
LOAD_MODES = ("single", "series")
N_VALUES = (1, 2, 3, 4, 5, 6)  # every N has a route (request.route_of); each route has its own domain and status
R4_MODE_TEXT = {
    R4_NORMATIVE: "Нормативный D-047: только s = 1, далее NOT_QUALIFIED",
    R4_RESEARCH_STOP: "Исследовательский D-048: остановка по стабилизации поля",
    R4_RESEARCH_FIXED: "Исследовательский: фиксированное число полушагов (дополнение к D-048)",
}
DISPLAY_KEYS = ("kkvim", 1, 2, 3, "navier", "d2")  # the series / cycles tab curve keys (k = cycle)
DISPLAY_ALL = frozenset(DISPLAY_KEYS)
DISPLAY_TITLES = {  # keys 1, 2, 3: the completed full cycles k of one run (never approximation ranks VIM-N)
    "kkvim": "КК-ВИМ: последний полушаг",
    1: "Цикл 1 — k=1, s=2",
    2: "Цикл 2 — k=2, s=4",
    3: "Цикл 3 — k=3, s=6",
    "navier": "Навье — эталон для SSSS",
    "d2": "МКР — двумерный: D2 для CCCC, полная дискретная задача Π_h для SSSS",
}
CMP_FEM_MESH_DEFAULT, CMP_FEM_MESH_RANGE = 32, (2, 256)  # the live FEM mesh of a comparison (fem_job.MESH_MIN/MAX)
CMP_R46_DEFAULT = 40  # = kkvim.research_ssss.S_STUDY, the largest s of the study of N = 4-6 (D-056.7); shown and editable
RESEARCH_RULE_TEXT = {  # stopping of the research continuation; shown only while it is chosen
    R4_RESEARCH_STOP: "Остановка по стабилизации поля (D-048.3)",
    R4_RESEARCH_FIXED: "Фиксированное число полушагов (дополнение к D-048)",
}


def _number_text(value):
    return repr(float(value)) if isinstance(value, float) and value < 1e-3 else str(value)


def _default_texts():
    s = placeholders.SETUP  # initial values of the form (an example plate, not a result)
    return {"a": s["a"][0], "b": s["b"][0], "h": s["h"][0], "E": s["E"][0], "nu": s["nu"], "q": s["q"][0],
            "q_series": "1; 2,5; 5; 7,5; 10", "n_x": "80", "n_y": "40",
            "tol_inf": _number_text(DEFAULTS["tol_inf"]), "tol_E": _number_text(DEFAULTS["tol_E"]),
            "s_min": str(DEFAULTS["s_min"]), "s_max": str(DEFAULTS["s_max"]),
            "half_steps": str(DEFAULTS["half_steps"])}


def _default_units():
    s = placeholders.SETUP
    return {"a": s["a"][1], "b": s["b"][1], "h": s["h"][1], "E": s["E"][1], "q": s["q"][1]}


SCOPE_OF_ROUTE = {ROUTE_R3: "r3", ROUTE_R4: "r4", ROUTE_SSSS_N46: "r46", **{route: "cccc" for route in CCCC_ROUTES}}


def scope_of(N, supports="SSSS"):
    """The parameter group of (supports, N): "r3", "r4", "r46" (SSSS research N = 4-6) or "cccc"."""
    return SCOPE_OF_ROUTE[route_of(supports, N)]


def cccc_half_steps_of(N):
    """The numbers of half-steps the form offers for CCCC with N."""
    return CCCC_HALF_STEPS[route_of("CCCC", N)]


def series_texts(text):
    """The value texts of a load-series field, in the order entered (separators: ";" and white space)."""
    for sep in SERIES_SEPARATORS[:-1]:
        text = text.replace(sep, " ")
    return [part for part in text.split(" ") if part]


def parse_series(text):
    """(values, error) of a load-series field: SERIES_MIN...SERIES_MAX distinct numbers."""
    parts = series_texts(text)
    values = []
    for part in parts:
        parsed = parse_number(part)
        if not parsed.ok:
            return None, f"«{part}»: {parsed.error}"
        values.append(parsed.value)
    if not SERIES_MIN <= len(values) <= SERIES_MAX:
        return None, (f"Нужно от {SERIES_MIN} до {SERIES_MAX} значений q через «;» или пробел (десятичный разделитель — "
                      "точка или запятая).")
    if len(set(values)) != len(values):
        return None, "Значения q серии не должны повторяться."
    return values, None


def _decimal(text):
    """(Decimal, error) of a number typed with "." or "," (the rules of parse_number; the value kept exactly)."""
    parsed = parse_number(text)
    if not parsed.ok:
        return None, parsed.error
    return Decimal(text.strip().replace("−", "-").replace(",", ".")), None


def _decimal_text(value, comma):
    """Plain decimal text without an exponent or trailing zeros: 2.50 -> "2,5" (comma) or "2.5"."""
    text = format(value.normalize(), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    text = "0" if text in ("-0", "") else text
    return text.replace(".", ",") if comma else text


def generate_series(start, end, step):
    """(texts, error): the loads start, start + step, …, end as texts of "q_series" (in the unit of q).

    Decimal arithmetic: start + i·step exactly as typed, without accumulated binary rounding. Refused with a reason: a
    zero increment, an increment pointing away from the end, an end that the increment does not reach exactly (the end
    is never moved), a number of values outside SERIES_MIN…SERIES_MAX and values that coincide after conversion to
    binary64. The texts use the decimal comma if any of the three entries did.
    """
    values = {}
    for name, text in (("Начало", start), ("Конец", end), ("Шаг", step)):
        value, error = _decimal(text)
        if error:
            return None, f"{name}: {error}"
        values[name] = value
    first, last, inc = values["Начало"], values["Конец"], values["Шаг"]
    if inc == 0:
        return None, "Шаг не может быть равен нулю."
    if first == last:
        return None, f"Начало и конец совпадают: в серии нужно от {SERIES_MIN} до {SERIES_MAX} разных значений q."
    if (last - first) * inc < 0:
        direction = "положительным" if last > first else "отрицательным"
        return None, f"Шаг направлен от конца: при начале {'меньше' if last > first else 'больше'} конца шаг должен быть {direction}."
    with localcontext() as ctx:
        ctx.prec = 60
        try:
            count_minus_one, remainder = divmod(last - first, inc)
        except InvalidOperation:
            return None, f"Слишком много значений: от {SERIES_MIN} до {SERIES_MAX}."
        count = int(count_minus_one) + 1
        if remainder != 0:
            below = first + count_minus_one * inc
            return None, (f"Конец не достигается шагом: после {_decimal_text(below, False)} следующее значение "
                          f"{_decimal_text(below + inc, False)}. Измените конец или шаг — конец не подгоняется.")
        if not SERIES_MIN <= count <= SERIES_MAX:
            return None, f"Получается {count} значений q; допускается от {SERIES_MIN} до {SERIES_MAX}. Измените шаг."
        series = [first + i * inc for i in range(count)]
    if len({float(v) for v in series}) != count:
        return None, "Значения q совпадают после перевода в двоичное число: увеличьте шаг."
    comma = any("," in text for text in (start, end, step))
    return [_decimal_text(v, comma) for v in series], None


def validate_field(key, text):
    """(value, error) for one field."""
    spec = FIELDS[key]
    if spec.rule == "series":
        return parse_series(text)
    parsed = parse_number(text)
    if not parsed.ok:
        return None, parsed.error
    value = parsed.value
    if spec.rule == "positive" and not value > 0:
        return None, POSITIVE
    if spec.rule == "count":
        if value < 1 or not float(value).is_integer():
            return None, COUNT
        return int(value), None
    return value, None


@dataclass(frozen=True)
class SetupState:
    texts: dict = field(default_factory=_default_texts)
    units: dict = field(default_factory=_default_units)
    supports: str = "SSSS"
    theory: str = THEORY
    N: int = 1
    r4_mode: str = DEFAULTS["r4_mode"]
    transform: str = DEFAULTS["transform"]
    strict: bool = False
    ssss_research: bool = False  # SSSS N = 4-6: the explicit research choice (D-056.7)
    cccc_half_steps: int = 1  # CCCC: the exact number of half-steps; s = 1 by default (no continuation)
    load_mode: str = "single"  # "single": one load q; "series": the loads of "q_series", one run each
    with_d2: bool = True  # CCCC: also «МКР — двумерный (D2)» for the same plate and grid
    with_fd_ssss: bool = False  # SSSS: also the full discrete solution of Pi_h for the same plate and grid (off by default)
    display: frozenset = DISPLAY_ALL  # curves shown after the run: a display choice only, never a computation
    # comparison of approximations VIM-N (model.approximations); off by default
    compare: bool = False
    approximations: frozenset = frozenset({1, 2, 3})
    cmp_r4_mode: str = DEFAULTS["r4_mode"]  # SSSS N = 2-3; normative D-047 unless chosen explicitly
    cmp_r4_half_steps: int = DEFAULTS["half_steps"]  # SSSS N = 2-3: limit (or exact number in the fixed mode)
    cmp_ssss_research: bool = False  # SSSS N = 4-6: the explicit research choice (D-056.7)
    cmp_r46_half_steps: int = CMP_R46_DEFAULT  # SSSS N = 4-6: the exact number of half-steps (<= 40, D-056.7)
    cmp_cccc_s1: int = 1  # CCCC N = 1: s = 1...8 (D-061)
    cmp_cccc_s26: int = 1  # CCCC N = 2-6: K = 1...32 (s = 2 guarded by RN-5/RT-7, s >= 3 certified; D-065, D-068, D-075)
    cmp_fem: bool = False  # also the live independent FEM (Morley, kkvim_fem_worker) at every load of the comparison
    cmp_fem_mesh: int = CMP_FEM_MESH_DEFAULT  # its own mesh m x m cells (two triangles each), independent of the grid
    # CCCC N = 2-6, K >= 3 (single run and comparison): engineering parameters of the certificate (D-075.2); production defaults
    cert_bits: int = CERTIFICATE_DEFAULTS.bits
    cert_time_limit_s: float = CERTIFICATE_DEFAULTS.time_limit_s
    cert_memory_limit_mb: float = CERTIFICATE_DEFAULTS.memory_limit_mb
    # the calculation model (MODEL_KEYS) and the typed input of its own panel (canonical JSON text; "" = the panel's defaults)
    model: str = MODEL_KIRCHHOFF
    model_inputs: str = ""

    def with_text(self, key, text):
        return replace(self, texts={**self.texts, key: text})

    def with_unit(self, key, unit):
        if unit not in FIELDS[key].units:
            raise ValueError(f"{unit!r} is not an allowed unit of {key}")
        return replace(self, units={**self.units, key: unit})

    def with_choice(self, **choices):
        if "model" in choices and choices["model"] not in MODEL_KEYS:
            raise ValueError(f"unknown model {choices['model']!r}")
        if "model_inputs" in choices and not isinstance(choices["model_inputs"], str):
            raise ValueError("model_inputs must be JSON text")
        if "supports" in choices and choices["supports"] not in SUPPORTS:
            raise ValueError(f"unknown supports {choices['supports']!r}")
        if "N" in choices and choices["N"] not in N_AVAILABLE:
            raise ValueError(f"N has no route: {choices['N']!r}")
        if "r4_mode" in choices and choices["r4_mode"] not in R4_MODES:
            raise ValueError(f"unknown R4 mode {choices['r4_mode']!r}")
        if "transform" in choices and choices["transform"] not in TRANSFORMS:
            raise ValueError(f"unknown transform {choices['transform']!r}")
        if "with_d2" in choices and not isinstance(choices["with_d2"], bool):
            raise ValueError(f"with_d2 must be True or False, got {choices['with_d2']!r}")
        if "with_fd_ssss" in choices and not isinstance(choices["with_fd_ssss"], bool):
            raise ValueError(f"with_fd_ssss must be True or False, got {choices['with_fd_ssss']!r}")
        if "load_mode" in choices and choices["load_mode"] not in LOAD_MODES:
            raise ValueError(f"unknown load mode {choices['load_mode']!r}")
        if "display" in choices:
            choices["display"] = frozenset(choices["display"])
            if not choices["display"] <= DISPLAY_ALL:
                raise ValueError(f"unknown curves {sorted(map(str, choices['display'] - DISPLAY_ALL))}")
        if "approximations" in choices:
            choices["approximations"] = frozenset(choices["approximations"])
            if not choices["approximations"] <= frozenset(N_VALUES):
                raise ValueError(f"unknown approximations {sorted(choices['approximations'])}")
        for key, allowed in (("cmp_r4_mode", R4_MODES), ("cmp_cccc_s1", CCCC_HALF_STEPS[ROUTE_CCCC_N1]),
                             ("cmp_cccc_s26", CCCC_HALF_STEPS["cccc_n23"])):
            if key in choices and choices[key] not in allowed:
                raise ValueError(f"{key}: {choices[key]!r} is not offered")
        for key, top in (("cmp_r4_half_steps", DEFAULTS["half_steps"]), ("cmp_r46_half_steps", CMP_R46_DEFAULT)):
            if key in choices and (isinstance(choices[key], bool) or not isinstance(choices[key], int) or not 1 <= choices[key] <= top):
                raise ValueError(f"{key}: {choices[key]!r} outside 1…{top}")
        if "cmp_fem_mesh" in choices:
            v = choices["cmp_fem_mesh"]
            if isinstance(v, bool) or not isinstance(v, int) or not CMP_FEM_MESH_RANGE[0] <= v <= CMP_FEM_MESH_RANGE[1]:
                raise ValueError(f"cmp_fem_mesh: {v!r} outside {CMP_FEM_MESH_RANGE[0]}…{CMP_FEM_MESH_RANGE[1]}")
        for key in ("compare", "cmp_ssss_research", "cmp_fem"):
            if key in choices and not isinstance(choices[key], bool):
                raise ValueError(f"{key} must be True or False")
        if "cert_bits" in choices and (isinstance(choices["cert_bits"], bool) or not isinstance(choices["cert_bits"], int)
                                       or choices["cert_bits"] < 1):
            raise ValueError(f"cert_bits: {choices['cert_bits']!r} is not a whole number >= 1")
        for key in ("cert_time_limit_s", "cert_memory_limit_mb"):
            if key in choices:
                v = choices[key]
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 < v < float("inf"):
                    raise ValueError(f"{key}: {v!r} is not a finite number > 0")
                choices[key] = float(v)
        changed = any(key in choices and choices[key] != getattr(self, key) for key in ("N", "supports"))
        if changed:  # no implicit research continuation after a change of N or of the supports (D-048.5, D-056.7)
            choices.setdefault("r4_mode", R4_NORMATIVE)
            choices.setdefault("ssss_research", False)
            choices.setdefault("cccc_half_steps", 1)
        if "supports" in choices and choices["supports"] != self.supports:  # no implicit research in a comparison either
            choices.setdefault("cmp_r4_mode", R4_NORMATIVE)
            choices.setdefault("cmp_ssss_research", False)
            choices.setdefault("cmp_cccc_s1", 1)
            choices.setdefault("cmp_cccc_s26", 1)
        state = replace(self, **choices)
        if state.supports == "CCCC" and state.cccc_half_steps not in cccc_half_steps_of(state.N):
            raise ValueError(f"CCCC, N = {state.N}: {state.cccc_half_steps!r} half-steps are not offered")
        return state

    @property
    def route(self):
        return route_of(self.supports, self.N)

    @property
    def scope(self):
        return scope_of(self.N, self.supports)

    @property
    def research(self):
        """True only if the research continuation through a QR is chosen explicitly (D-048.5)."""
        return self.r4_mode in R4_RESEARCH_MODES

    @property
    def series(self):
        return self.load_mode == "series"

    @property
    def certified(self):
        """True if a run of this form asks for the certified continuation of D-075 (CCCC, N = 2-6, K >= 3; in a comparison: some
        selected N >= 2 with cmp_cccc_s26 >= 3)."""
        if self.supports != "CCCC":
            return False
        if self.compare:
            return self.cmp_cccc_s26 >= CERTIFIED_FROM and any(n >= 2 for n in self.approximations)
        return self.N >= 2 and self.cccc_half_steps >= CERTIFIED_FROM

    @property
    def certificate_default(self):
        """True if the certificate parameters are the production defaults of kkvim."""
        d = CERTIFICATE_DEFAULTS
        return (self.cert_bits, self.cert_time_limit_s, self.cert_memory_limit_mb) == (d.bits, d.time_limit_s, d.memory_limit_mb)

    def certificate_choice(self):
        """{bits, time_limit_s, memory_limit_mb} of the certificate parameters (D-075.2) as chosen."""
        return {"bits": self.cert_bits, "time_limit_s": self.cert_time_limit_s, "memory_limit_mb": self.cert_memory_limit_mb}

    @property
    def d2(self):
        """True if the two-dimensional finite-difference solution is computed with the run (D2 for CCCC, the full discrete
        solution of Pi_h for SSSS) and the choice is on."""
        return (self.supports == "CCCC" and self.with_d2) or (self.supports == "SSSS" and self.with_fd_ssss)

    @property
    def scopes(self):
        """The parameter groups that take part: the scope of N, or of every selected approximation of a comparison."""
        if self.compare:
            return {scope_of(n, self.supports) for n in self.approximations}
        return {self.scope}

    def active_fields(self):
        """Fields that take part in a run of the current supports, N (or approximations) and load mode, in form order.

        A comparison takes the half-steps of R4 and of SSSS N = 4-6 from its own choices, never from "half_steps"."""
        scopes = self.scopes
        skip = {"q" if self.series else "q_series"} | ({"half_steps"} if self.compare else set())
        return [key for key, spec in FIELDS.items() if ("all" in spec.scope or scopes & set(spec.scope)) and key not in skip]


@dataclass(frozen=True)
class DisplayOption:
    key: object  # a DISPLAY_KEYS item
    title: str
    possible: bool  # the chosen route and parameters can give this curve (before the run: possible, not computed)
    text: str  # what decides it, or why it cannot be shown


def display_of(state):
    """The display choice stored with a run (``RunRecord.snapshot``); all curves for an older snapshot without it."""
    return frozenset(getattr(state, "display", DISPLAY_ALL))


def display_options(state):
    """[DisplayOption] of DISPLAY_KEYS for the current form, before any run (Qt-free).

    Cycles: Цикл k is the state s = 2k of THIS run, read after the run from its half-step history; every route records the
    centre value per half-step (R3: w̄; R4 and SSSS N = 4–6: w at the centre node, KK-VIM-GUI-USER-WORKFLOW-01; CCCC: α). The
    centre (a/2, b/2) must be a grid node. The run may still end before s = 2k: the analysis window then states why.
    """
    route, N = state.route, state.N
    nx, ny = validate_field("n_x", state.texts.get("n_x", "")), validate_field("n_y", state.texts.get("n_y", ""))
    odd = (nx[1] is None and ny[1] is None and float(nx[0]).is_integer() and float(ny[0]).is_integer()
           and (int(nx[0]) % 2 or int(ny[0]) % 2))
    out = [DisplayOption("kkvim", DISPLAY_TITLES["kkvim"], True,
                         "поле последнего выполненного полушага этого расчёта; статус — по решателю (CONVERGED — критерий "
                         "остановки выполнен; остановка по пределу полушагов — не сходимость)")]

    def cycle(k):
        s = 2 * k
        if odd:
            return False, "центр (a/2, b/2) не узел сетки (nₓ или nᵧ нечётно); значение не интерполируется"
        if route in (ROUTE_R4, ROUTE_SSSS_N46):  # the solver records w at the centre node of every completed half-step
            if route == ROUTE_R4 and not state.research:
                return False, "нормативный режим D-047 выполняет только s = 1: полных циклов нет"
            if route == ROUTE_SSSS_N46 and not state.ssss_research:
                return False, "исследовательский режим N = 4–6 не выбран: расчёт не выполняется"
            steps, error = validate_field("half_steps", state.texts.get("half_steps", ""))
            if error is None and steps < s:
                return False, f"выбрано полушагов {'не более ' if route == ROUTE_R4 else ''}{int(steps)} < {s}"
            stop = (" (остановка по стабилизации может прекратить расчёт раньше)"
                    if route == ROUTE_R4 and state.r4_mode == R4_RESEARCH_STOP else "")
            return True, f"w в центре на полушаге s = {s} из истории этого расчёта, если он выполнит s = {s}{stop}"
        if route == ROUTE_R3:
            s_max, error = validate_field("s_max", state.texts.get("s_max", ""))
            if error is None and s_max < s:
                return False, f"s_max = {int(s_max)} < {s}"
            return True, (f"w̄ в центре на полушаге s = {s} из истории R3, если расчёт выполнит s = {s} "
                          "(критерий остановки может остановить его раньше)")
        steps = state.cccc_half_steps
        if steps < s:
            return False, f"выбрано полушагов s = {steps} < {s}"
        guard = ""
        if route != ROUTE_CCCC_N1:
            guard = (" после проверок RN-5 и RT-7 этого расчёта" if s == 2 else
                     " по сертификату D-075 этого расчёта (защитная остановка или отказ сертификата оставляют только диагностику)")
        return True, f"α в центре на полушаге s = {s} из истории CCCC{guard}"

    for k in (1, 2, 3):
        out.append(DisplayOption(k, DISPLAY_TITLES[k], *cycle(k)))
    if state.supports == "SSSS":
        out.append(DisplayOption("navier", DISPLAY_TITLES["navier"], True,
                                 "рассчитывается автоматически в отдельном процессе для каждого q; флажок — только показ"))
        out.append(DisplayOption("d2", DISPLAY_TITLES["d2"], state.with_fd_ssss,
                                 "полная дискретная задача Π_h SSSS будет рассчитана в отдельном процессе (флажок «МКР — "
                                 "двумерный SSSS» в «Граничные условия»)" if state.with_fd_ssss else
                                 "не будет рассчитана: не выбран флажок «МКР — двумерный SSSS» в «Граничные условия»"))
    else:
        out.append(DisplayOption("navier", DISPLAY_TITLES["navier"], False,
                                 "решение Навье относится только к шарнирному опиранию SSSS"))
        out.append(DisplayOption("d2", DISPLAY_TITLES["d2"], state.with_d2,
                                 "будет рассчитан в отдельном процессе (флажок «МКР — двумерный (D2)» в «Граничные условия»)"
                                 if state.with_d2 else
                                 "не будет рассчитан: выключен флажок «МКР — двумерный (D2)» в «Граничные условия»"))
    return out


def validate(state):
    """{key: error} for every invalid active field (and the supports), in form order."""
    errors = {}
    for key in state.active_fields():
        _, error = validate_field(key, state.texts.get(key, ""))
        if error:
            errors[key] = error
    if state.supports not in SUPPORTS:
        errors["supports"] = f"Неизвестное закрепление {state.supports!r}"
    if state.compare:
        if not state.approximations:
            errors["approximations"] = "Выберите хотя бы одно приближение VIM-N."
        if "r46" in state.scopes and not state.cmp_ssss_research:
            errors["research"] = ("SSSS, N = 4–6 — только исследование (D-056.7): включите исследовательский путь N = 4–6 в блоке "
                                  "«Приближения VIM-N» или снимите выбор VIM-4…VIM-6.")
        if "r4" in state.scopes and "n_x" not in errors and "n_y" not in errors:
            dense = dense_problem(state.transform, _value(state, "n_x"), _value(state, "n_y"))
            if dense:
                errors["transform"] = dense
        return errors
    if state.scope == "r46" and not state.ssss_research:
        errors["research"] = RESEARCH_REQUIRED
    if state.scope == "r4" and "n_x" not in errors and "n_y" not in errors:
        dense = dense_problem(state.transform, _value(state, "n_x"), _value(state, "n_y"))
        if dense:
            errors["transform"] = dense
    return errors


def _value(state, key):
    value, _ = validate_field(key, state.texts[key])
    return value


def to_config(state):
    """Parsed configuration (plain numbers, SI units as entered), or None if invalid.

    The same values give the same configuration whichever decimal separator was typed.
    """
    if validate(state):
        return None

    def quantity(key):
        value = _value(state, key)
        return {"value": value, "unit": state.units[key]} if FIELDS[key].units else value

    method = {"N": state.N, "n_x": quantity("n_x"), "n_y": quantity("n_y"), "route": state.route}
    if state.compare:
        from kkvim_gui.model import approximations as ap

        method = {"n_x": quantity("n_x"), "n_y": quantity("n_y"), "approximations": [
            {"N": n, "route": route_of(state.supports, n)} for n in sorted(state.approximations)]}
        scopes = state.scopes
        if "r3" in scopes:
            method["r3"] = {**{k: quantity(k) for k in ("tol_inf", "tol_E", "s_min", "s_max")}, "strict": state.strict}
        if "r4" in scopes:
            method["r4"] = {"r4_mode": state.cmp_r4_mode, "transform": state.transform, "half_steps": state.cmp_r4_half_steps}
        if "r46" in scopes:
            method["r46"] = {"ssss_research": state.cmp_ssss_research, "half_steps": state.cmp_r46_half_steps}
        if state.supports == "CCCC":
            method["cccc"] = {"half_steps_N1": state.cmp_cccc_s1, "half_steps_N2_6": state.cmp_cccc_s26}
            if state.certified:  # D-075.2: recorded only for a certified budget (earlier configurations are unchanged)
                method["cccc"]["certificate"] = state.certificate_choice()
        method["independent_fem"] = {"enabled": state.cmp_fem, "mesh": [state.cmp_fem_mesh, state.cmp_fem_mesh],
                                     "method": "kkvim_fem_worker: scikit-fem 12.0.2, Morley triangle"}
        method["note"] = ap.OWNER_NOTE
    elif state.scope == "r3":
        method.update({k: quantity(k) for k in ("tol_inf", "tol_E", "s_min", "s_max")}, strict=state.strict)
    elif state.scope == "r4":
        method.update(r4_mode=state.r4_mode, transform=state.transform, half_steps=quantity("half_steps"))
    elif state.scope == "r46":
        method.update(ssss_research=state.ssss_research, half_steps=quantity("half_steps"))
    else:
        method.update(half_steps=state.cccc_half_steps)
        if state.certified:
            method["certificate"] = state.certificate_choice()
    # Two-dimensional FD for the same plate and grid: D2 (CCCC, always recorded as before) / Pi_h (SSSS, recorded only when
    # chosen), so the run_config of every earlier SSSS project (which has no such key) is still the one its setup gives.
    if state.supports == "CCCC" or state.d2:
        method["independent_d2"] = state.d2
    return {
        "geometry": {k: quantity(k) for k in ("a", "b", "h")},
        "material": {"E": quantity("E"), "nu": quantity("nu")},
        "load": ({"type": "uniform", "series": {"values": _value(state, "q_series"), "unit": state.units["q"]}}
                 if state.series else {"type": "uniform", "q": quantity("q")}),
        "supports": state.supports,
        "theory": state.theory,
        "method": method,
    }


def to_series_requests(state):
    """One RunRequest per load of the series (only the text of q differs), or None if the form is invalid."""
    if not state.series or validate(state):
        return None
    single = replace(state, load_mode="single")
    return [to_request(single.with_text("q", text)) for text in series_texts(state.texts["q_series"])]


def series_preview(state):
    """The loads of the series as entered, for the preview before the run: [(text, unit)], or None if invalid."""
    values, error = parse_series(state.texts.get("q_series", ""))
    if error:
        return None
    return [(text, state.units["q"]) for text in series_texts(state.texts["q_series"])]


def to_request(state):
    """RunRequest in the base SI units for the solver, or None if the form is invalid (a series: ``to_series_requests``)."""
    if validate(state) or state.series:
        return None
    si = {key: units.to_base(_value(state, key), state.units[key]) for key in ("a", "b", "h", "E", "q")}
    entered = tuple((key, state.texts[key], state.units.get(key, "")) for key in state.active_fields())
    common = dict(entered=entered, a=si["a"], b=si["b"], t=si["h"], E=si["E"], nu=_value(state, "nu"), q=si["q"],
                  n_x=_value(state, "n_x"), n_y=_value(state, "n_y"), N=state.N, supports=state.supports)
    if state.scope == "r3":
        return RunRequest(**common, tol_inf=_value(state, "tol_inf"), tol_E=_value(state, "tol_E"),
                          s_min=_value(state, "s_min"), s_max=_value(state, "s_max"), strict=state.strict)
    if state.scope == "r46":
        return RunRequest(**common, half_steps=_value(state, "half_steps"), ssss_research=state.ssss_research)
    if state.scope == "cccc":
        if not state.certified or state.certificate_default:
            return RunRequest(**common, half_steps=state.cccc_half_steps)
        return RunRequest(**common, half_steps=state.cccc_half_steps, cert_bits=state.cert_bits,
                          cert_time_limit_s=state.cert_time_limit_s, cert_memory_limit_mb=state.cert_memory_limit_mb)
    return RunRequest(**common, r4_mode=state.r4_mode, transform=state.transform,
                      half_steps=_value(state, "half_steps"))


def method_text(state):
    if state.compare:
        chosen = ", ".join(f"VIM-{n}" for n in sorted(state.approximations)) or "—"
        return f"КК-ВИМ, сравнение приближений: {chosen} (каждое — отдельный расчёт со своим N) · {state.supports} · {state.theory}"
    if state.scope == "cccc":
        d2 = " · + МКР — двумерный (D2) для сравнения" if state.d2 else ""
        cert = ""
        if state.certified:
            cert = (f" · сертификат D-075 (P = {state.cert_bits} бит" + (", по умолчанию)" if state.certificate_default else
                                                                         f", пределы {state.cert_time_limit_s:g} с, {state.cert_memory_limit_mb:g} МБ)"))
        return (f"КК-ВИМ, N = {state.N} · CCCC, исследование, s = {state.cccc_half_steps}{cert} · RESEARCH_ONLY / PROVISIONAL / "
                f"NOT_QUALIFIED · {state.theory}{d2}")
    fd = " · + МКР — двумерный SSSS (Π_h) для сравнения" if state.d2 else ""
    if state.scope == "r46":
        chosen = "выбрано" if state.ssss_research else "не выбрано"
        return f"КК-ВИМ, N = {state.N} · SSSS, исследование N = 4–6 ({chosen}) · RESEARCH_ONLY · {state.theory}{fd}"
    if state.N == 1:
        strict = " · строгий режим" if state.strict else ""
        return f"КК-ВИМ, N = 1 · R3 (принятый решатель){strict} · {state.theory}{fd}"
    mode = {R4_RESEARCH_STOP: "исследовательский D-048", R4_RESEARCH_FIXED: "фиксированное число полушагов",
            R4_NORMATIVE: "нормативный D-047"}[state.r4_mode]
    return f"КК-ВИМ, N = {state.N} · R4, {mode}, {state.transform} · {state.theory}{fd}"


def summary_rows(state):
    """Text summary: the entered text and unit, without parsing or conversion."""
    def show(key):
        text = state.texts[key].strip() or "—"
        unit = state.units.get(key, "")
        return f"{text} {unit}".strip()

    return [
        ("Геометрия", f"a {show('a')} · b {show('b')} · h {show('h')}"),
        ("Материал", f"E {show('E')} · ν {show('nu')}"),
        ("Нагрузка", (f"равномерная, серия q: {'; '.join(series_texts(state.texts['q_series'])) or '—'} {state.units['q']}"
                      if state.series else f"равномерная, q {show('q')}")),
        ("Закрепление", state.supports),
        ("Метод", method_text(state)),
        ("Сетка", f"n_x {show('n_x')} · n_y {show('n_y')}"),
    ]
