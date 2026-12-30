"""Project file .kkv: the setup of a calculation saved and opened again (GUI_DESIGN.md, 3.3; P2.3). Qt-free.

A project is a UTF-8 JSON document::

    {"format": "kkvim-project", "schema_version": 1,
     "project": {"name", "created", "modified", "program_version"},
     "setup": {the SetupState exactly as entered: texts and units of every field, supports, N, load mode,
               method and research choices, D2 choice, display choice},
     "run_config": to_config(setup) — the parsed RunConfig (numbers with their SI units as entered), or null while
                   the form has errors}

Schema version 2 (GUI-VIM-N16-COMPARISON-01) adds "setup.comparison" — the comparison of approximations VIM-N (on/off,
the selected N and the explicit route budgets of ``SetupState``). A setup whose comparison choices are all at their
defaults is written exactly as before (version 1, no "comparison"), so older files and older programs are unaffected;
both versions are read (version 1: the comparison choices take their defaults).

KK-VIM-UNIFIED-CERTIFIED-APPLICATION-01 (D-075, D-077): the CCCC half-steps offered for N = 2–6 are 1…32 (``cccc_half_steps`` and
``comparison.cmp_cccc_s26``), and the optional "setup.certificate" {"bits", "time_limit_s", "memory_limit_mb"} holds the
engineering parameters of the certificate of s >= 3 (D-075.2). It is written only when they differ from the production defaults
and read as those defaults when absent, so every earlier file stays valid and is written back unchanged.

KK-VIM-GUI-USER-WORKFLOW-01: the optional "setup.model" {"key", "inputs"} holds the calculation model chosen in «Настройка расчёта»
(R8 / R9 / R11 / R10 / R12; ``setup_state.MODELS``) and the typed input of its own panel (a JSON object, as the panel's ``inputs()``
returns it). It is written only for a model other than Kirchhoff–Love and read as Kirchhoff–Love when absent, so every earlier
file stays valid and is written back unchanged.

- The entered texts and units are kept unchanged (GUI_DESIGN.md, 11.1-11.2): opening a project gives exactly the
  SetupState that was saved, hence the same RunRequest (``to_request``) and series requests (``to_series_requests``).
- No results: a project never holds fields, histories or reference values (those are the run packages of
  ``backend.export``). The extension .kkv is required, so a project is never written over a result file.
- Reading checks the complete document before anything is returned: the JSON itself (no duplicate keys, no NaN or
  Infinity), the format and schema version, the exact set of keys at every level, the type and the allowed values of
  every entry, the rules of the form (a research choice exists only for its own route, the CCCC half-steps offered for
  N) and that "run_config" is the one the setup gives. Any defect raises ProjectError; the caller's state is untouched.
- Writing is atomic: the document is checked by reading it back, written to a temporary file in the same folder,
  flushed to disk and only then moved over the target (os.replace). A failed write leaves the previous file as it was
  and removes the temporary file.

No scientific default is set here: every value comes from the saved setup; a value that is not there is an error.
"""

import json
import os
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from kkvim_gui import program_version
from kkvim_gui.backend.kkvim_adapter import N_AVAILABLE
from kkvim_gui.backend.request import R4_MODES, R4_NORMATIVE, SUPPORTS, TRANSFORMS
from kkvim_gui.model.setup_state import (DISPLAY_KEYS, FIELDS, LOAD_MODES, MODEL_KEYS, MODEL_KIRCHHOFF, THEORY, SetupState,
                                         cccc_half_steps_of, to_config)

FORMAT = "kkvim-project"
SCHEMA_VERSION = 2
SCHEMA_VERSIONS = (1, 2)  # read; 1 is written while the comparison choices are at their defaults
SUFFIX = ".kkv"
MAX_BYTES = 1_000_000  # a project is a few kilobytes; a larger file is not a project
MAX_TEXT = 4000  # characters of one entered value
TOP_KEYS = ("format", "schema_version", "project", "setup", "run_config")
PROJECT_KEYS = ("name", "created", "modified", "program_version")
SETUP_KEYS = ("texts", "units", "supports", "theory", "N", "r4_mode", "transform", "strict", "ssss_research",
              "cccc_half_steps", "load_mode", "with_d2", "with_fd_ssss", "display")
# KK-VIM-LIVE-LINEAR-COMPARISON-01: written only when chosen, read as False when absent, so every earlier file stays valid;
# "certificate" (D-075.2): written only when it differs from the production defaults, read as those defaults when absent
OPTIONAL_SETUP_KEYS = ("with_fd_ssss", "certificate", "model")
MODEL_ENTRY_KEYS = ("key", "inputs")
CERTIFICATE_KEYS = ("bits", "time_limit_s", "memory_limit_mb")
COMPARISON_KEYS = ("compare", "approximations", "cmp_r4_mode", "cmp_r4_half_steps", "cmp_ssss_research", "cmp_r46_half_steps",
                   "cmp_cccc_s1", "cmp_cccc_s26", "cmp_fem", "cmp_fem_mesh")
UNIT_KEYS = tuple(key for key, spec in FIELDS.items() if spec.units)


class ProjectError(Exception):
    """The file is not a valid KK-VIM project (the message is for the user, in Russian)."""


@dataclass(frozen=True)
class Project:
    state: SetupState
    name: str
    created: str
    modified: str
    program_version: str


def setup_document(state):
    """The "setup" entry: every SetupState field as plain JSON values (display in the order of DISPLAY_KEYS)."""
    return {
        "texts": {key: state.texts[key] for key in FIELDS},
        "units": {key: state.units[key] for key in UNIT_KEYS},
        "supports": state.supports, "theory": state.theory, "N": state.N, "r4_mode": state.r4_mode,
        "transform": state.transform, "strict": state.strict, "ssss_research": state.ssss_research,
        "cccc_half_steps": state.cccc_half_steps, "load_mode": state.load_mode, "with_d2": state.with_d2,
        "display": [key for key in DISPLAY_KEYS if key in state.display],
        **({"with_fd_ssss": True} if state.with_fd_ssss else {}),
        **({"certificate": state.certificate_choice()} if not state.certificate_default else {}),
        **({"model": {"key": state.model, "inputs": json.loads(state.model_inputs) if state.model_inputs else {}}}
           if state.model != MODEL_KIRCHHOFF else {}),
        **({"comparison": comparison_document(state)} if comparison_used(state) else {}),
    }


def comparison_document(state):
    return {key: (sorted(getattr(state, key)) if key == "approximations" else getattr(state, key)) for key in COMPARISON_KEYS}


def comparison_used(state):
    """True if a comparison choice differs from its default (then the file is version 2)."""
    default = SetupState()
    return any(getattr(state, key) != getattr(default, key) for key in COMPARISON_KEYS)


def _plain(value):
    """The JSON form of a value (tuples as lists), as it is read back."""
    return json.loads(json.dumps(value, allow_nan=False))


def dumps(state, name, created=None, now=None):
    """The project document of ``state`` as JSON text."""
    stamp = (now or datetime.now(timezone.utc).astimezone()).isoformat(timespec="seconds")
    document = {
        "format": FORMAT,
        "schema_version": 2 if comparison_used(state) else 1,
        "project": {"name": name, "created": created or stamp, "modified": stamp,
                    "program_version": program_version()},
        "setup": setup_document(state),
        "run_config": to_config(state),
    }
    return json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


# --- reading ----------------------------------------------------------------------------------------------------------

def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ProjectError(f"Ключ повторяется: {', '.join(duplicates)}.")
    return dict(pairs)


def _no_constant(name):
    raise ProjectError(f"Недопустимое число {name} (в файле проекта допускаются только конечные числа).")


def _object(value, where, keys):
    if not isinstance(value, dict):
        raise ProjectError(f"«{where}»: ожидается объект JSON.")
    missing = [key for key in keys if key not in value]
    extra = sorted(key for key in value if key not in keys)
    if missing:
        raise ProjectError(f"«{where}»: нет обязательных ключей: {', '.join(missing)}.")
    if extra:
        raise ProjectError(f"«{where}»: неизвестные ключи: {', '.join(extra)}.")
    return value


def _string(value, where, limit=MAX_TEXT):
    if not isinstance(value, str):
        raise ProjectError(f"«{where}»: ожидается строка.")
    if len(value) > limit:
        raise ProjectError(f"«{where}»: строка длиннее {limit} символов.")
    return value


def _flag(value, where):
    if not isinstance(value, bool):
        raise ProjectError(f"«{where}»: ожидается true или false.")
    return value


def _integer(value, where):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ProjectError(f"«{where}»: ожидается целое число.")
    return value


def _one_of(value, where, allowed):
    if isinstance(value, bool) or value not in allowed:
        shown = ", ".join(map(str, allowed))
        raise ProjectError(f"«{where}»: недопустимое значение {value!r}; допускается: {shown}.")
    return value


def _stamp(value, where):
    _string(value, where, 64)
    try:
        datetime.fromisoformat(value)
    except ValueError:
        raise ProjectError(f"«{where}»: ожидается дата ISO 8601.") from None
    return value


def _display(value):
    if not isinstance(value, list):
        raise ProjectError("«setup.display»: ожидается список кривых.")
    keys = []
    for item in value:
        if isinstance(item, bool) or item not in DISPLAY_KEYS:  # True == 1 in Python: a flag is not the cycle k = 1
            raise ProjectError(f"«setup.display»: неизвестная кривая {item!r}; допускается: "
                               f"{', '.join(map(str, DISPLAY_KEYS))}.")
        if item in keys:
            raise ProjectError(f"«setup.display»: кривая {item!r} указана дважды.")
        keys.append(item)
    return frozenset(keys)


def _comparison(value):
    """The comparison choices of "setup.comparison" (schema version 2), every value checked."""
    from kkvim_gui.backend.request import CCCC_HALF_STEPS
    from kkvim_gui.model.setup_state import CMP_R46_DEFAULT

    c = _object(value, "setup.comparison", COMPARISON_KEYS)
    approx = c["approximations"]
    if not isinstance(approx, list) or len(set(map(repr, approx))) != len(approx):
        raise ProjectError("«setup.comparison.approximations»: ожидается список разных N.")
    for n in approx:
        _one_of(_integer(n, "setup.comparison.approximations"), "setup.comparison.approximations", tuple(N_AVAILABLE))
    out = {"compare": _flag(c["compare"], "setup.comparison.compare"), "approximations": frozenset(approx),
           "cmp_r4_mode": _one_of(c["cmp_r4_mode"], "setup.comparison.cmp_r4_mode", R4_MODES),
           "cmp_ssss_research": _flag(c["cmp_ssss_research"], "setup.comparison.cmp_ssss_research"),
           "cmp_cccc_s1": _one_of(_integer(c["cmp_cccc_s1"], "setup.comparison.cmp_cccc_s1"), "setup.comparison.cmp_cccc_s1",
                                  CCCC_HALF_STEPS["cccc_n1"]),
           "cmp_cccc_s26": _one_of(_integer(c["cmp_cccc_s26"], "setup.comparison.cmp_cccc_s26"), "setup.comparison.cmp_cccc_s26",
                                   CCCC_HALF_STEPS["cccc_n23"])}
    out["cmp_fem"] = _flag(c["cmp_fem"], "setup.comparison.cmp_fem")
    out["cmp_fem_mesh"] = _one_of(_integer(c["cmp_fem_mesh"], "setup.comparison.cmp_fem_mesh"), "setup.comparison.cmp_fem_mesh",
                                 tuple(range(2, 257)))
    for key, top in (("cmp_r4_half_steps", 100), ("cmp_r46_half_steps", CMP_R46_DEFAULT)):
        out[key] = _one_of(_integer(c[key], f"setup.comparison.{key}"), f"setup.comparison.{key}", tuple(range(1, top + 1)))
    return out


def _certificate(value):
    """The certificate parameters of "setup.certificate" (D-075.2): a whole P >= 1 and finite limits > 0."""
    c = _object(value, "setup.certificate", CERTIFICATE_KEYS)
    bits = _integer(c["bits"], "setup.certificate.bits")
    if bits < 1:
        raise ProjectError("«setup.certificate.bits»: нужно целое число бит не меньше 1.")
    out = {"cert_bits": bits}
    for key, name in (("time_limit_s", "cert_time_limit_s"), ("memory_limit_mb", "cert_memory_limit_mb")):
        v = c[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
            raise ProjectError(f"«setup.certificate.{key}»: нужно конечное число больше нуля.")
        out[name] = float(v)
    return out


def model_inputs_text(inputs):
    """The canonical JSON text of a panel input (``SetupState.model_inputs``): sorted keys, finite numbers only."""
    if not inputs:
        return ""
    try:
        return json.dumps(inputs, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except (TypeError, ValueError) as exc:
        raise ProjectError(f"Параметры модели не записываются в проект: {exc}") from None


def _model(value):
    """The model choice of "setup.model": a known model other than Kirchhoff–Love and a JSON object of its panel input."""
    m = _object(value, "setup.model", MODEL_ENTRY_KEYS)
    key = _one_of(m["key"], "setup.model.key", tuple(k for k in MODEL_KEYS if k != MODEL_KIRCHHOFF))
    if not isinstance(m["inputs"], dict):
        raise ProjectError("«setup.model.inputs»: ожидается объект JSON.")
    return {"model": key, "model_inputs": model_inputs_text(m["inputs"])}


def _state(setup, version=1):
    """SetupState of the "setup" entry, with every value and every rule of the form checked."""
    present = setup if isinstance(setup, dict) else {}
    _object(setup, "setup", tuple(k for k in SETUP_KEYS if k not in OPTIONAL_SETUP_KEYS or k in present)
            + (("comparison",) if version >= 2 else ()) + (("certificate",) if "certificate" in present else ())
            + (("model",) if "model" in present else ()))
    texts = _object(setup["texts"], "setup.texts", tuple(FIELDS))
    for key in FIELDS:
        _string(texts[key], f"setup.texts.{key}")
    units = _object(setup["units"], "setup.units", UNIT_KEYS)
    for key in UNIT_KEYS:
        _one_of(units[key], f"setup.units.{key}", FIELDS[key].units)
    state = SetupState(
        texts={key: texts[key] for key in FIELDS},
        units={key: units[key] for key in UNIT_KEYS},
        supports=_one_of(setup["supports"], "setup.supports", SUPPORTS),
        theory=_one_of(setup["theory"], "setup.theory", (THEORY,)),
        N=_one_of(_integer(setup["N"], "setup.N"), "setup.N", tuple(N_AVAILABLE)),
        r4_mode=_one_of(setup["r4_mode"], "setup.r4_mode", R4_MODES),
        transform=_one_of(setup["transform"], "setup.transform", TRANSFORMS),
        strict=_flag(setup["strict"], "setup.strict"),
        ssss_research=_flag(setup["ssss_research"], "setup.ssss_research"),
        cccc_half_steps=_integer(setup["cccc_half_steps"], "setup.cccc_half_steps"),
        load_mode=_one_of(setup["load_mode"], "setup.load_mode", LOAD_MODES),
        with_d2=_flag(setup["with_d2"], "setup.with_d2"),
        with_fd_ssss=_flag(setup.get("with_fd_ssss", False), "setup.with_fd_ssss"),
        display=_display(setup["display"]),
        **(_comparison(setup["comparison"]) if version >= 2 else {}),
        **(_certificate(setup["certificate"]) if "certificate" in present else {}),
        **(_model(setup["model"]) if "model" in present else {}),
    )
    # The rules of the form: a research choice belongs to its own route only and is reset with N and the supports
    # (D-048.5, D-056.7), so a file with a research choice for another route was not saved by the program.
    scope = state.scope
    if state.r4_mode != R4_NORMATIVE and scope != "r4":
        raise ProjectError(f"Несогласованный файл: исследовательский режим R4 ({state.r4_mode}) указан для "
                           f"{state.supports}, N = {state.N}; он допустим только для SSSS, N = 2–3.")
    if state.ssss_research and scope != "r46":
        raise ProjectError(f"Несогласованный файл: исследование SSSS N = 4–6 указано для {state.supports}, N = {state.N}.")
    if state.supports == "CCCC":
        offered = cccc_half_steps_of(state.N)
        if state.cccc_half_steps not in offered:
            raise ProjectError(f"Несогласованный файл: CCCC, N = {state.N} — число полушагов {state.cccc_half_steps} не "
                               f"предусмотрено (допускается: {', '.join(map(str, offered))}).")
    elif state.cccc_half_steps != 1:
        raise ProjectError(f"Несогласованный файл: число полушагов CCCC = {state.cccc_half_steps} указано для "
                           f"{state.supports}.")
    return state


def loads(text):
    """Project of a JSON text; ProjectError if anything in it is not valid."""
    try:
        document = json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_constant)
    except json.JSONDecodeError as exc:
        raise ProjectError(f"Файл не является JSON: {exc.msg} (строка {exc.lineno}, столбец {exc.colno}).") from None
    except RecursionError:
        raise ProjectError("Файл не является проектом КК-ВИМ: слишком глубокая вложенность.") from None
    if not isinstance(document, dict) or document.get("format") != FORMAT:
        raise ProjectError("Файл не является проектом КК-ВИМ (нет признака формата «kkvim-project»).")
    version = document.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise ProjectError("Нет номера версии схемы проекта (schema_version).")
    if version not in SCHEMA_VERSIONS:
        raise ProjectError(f"Версия схемы проекта {version} не поддерживается; эта программа читает версии "
                           f"{', '.join(map(str, SCHEMA_VERSIONS))}.")
    _object(document, "файл", TOP_KEYS)
    meta = _object(document["project"], "project", PROJECT_KEYS)
    state = _state(document["setup"], version)
    if _plain(to_config(state)) != document["run_config"]:
        raise ProjectError("Несогласованный файл: «run_config» не соответствует введённым значениям «setup».")
    return Project(state=state, name=_string(meta["name"], "project.name", 255),
                   created=_stamp(meta["created"], "project.created"),
                   modified=_stamp(meta["modified"], "project.modified"),
                   program_version=_string(meta["program_version"], "project.program_version", 64))


def _check_suffix(path):
    if path.suffix.lower() != SUFFIX:
        raise ProjectError(f"Файл проекта должен иметь расширение {SUFFIX}: {path.name}")


def read(path):
    """Project of a .kkv file; ProjectError for a missing, unreadable, too large or invalid file."""
    path = Path(path)
    _check_suffix(path)
    try:
        with open(path, "rb") as f:
            data = f.read(MAX_BYTES + 1)
    except OSError as exc:
        raise ProjectError(f"Файл не прочитан: {exc.strerror or exc}.") from None
    if len(data) > MAX_BYTES:
        raise ProjectError(f"Файл больше {MAX_BYTES // 1000} кБ: это не файл проекта.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ProjectError("Файл не в кодировке UTF-8.") from None
    return loads(text)


def write(path, state, name=None, created=None):
    """Write ``state`` to a .kkv file atomically; returns the Project as written.

    The text is read back and must give the same state before anything is written. The previous file (if any) is
    replaced only by a complete, flushed temporary file in the same folder; on any failure it is left as it was."""
    path = Path(path)
    _check_suffix(path)
    text = dumps(state, name or path.stem, created)
    project = loads(text)
    if project.state != state:  # never write a project that would not open as this setup
        raise ProjectError("Внутренняя ошибка: проект не воспроизводит текущие параметры; файл не записан.")
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(text.encode("utf-8"))
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    return project
