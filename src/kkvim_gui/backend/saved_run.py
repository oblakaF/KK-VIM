"""Reopening a saved calculation (R6 workflow): a RunOutcome read from a result folder, never recomputed. Qt-free.

Two folder kinds are read (the files are only read, never changed):

- a package of the GUI (``backend.export.write_result``: manifest.json of schema 1 or 2, history.csv and the field file
  of its role; the «Сохранить расчёт и отчёт…» package and the report's data/ folder are of this kind);
- a folder of the CLI (``python -m kkvim run``, ``run-ssss``, ``run-cccc-n1``, ``run-cccc-n23``, ``run-cccc-n46``:
  result.json and the field file it names).

The outcome keeps the saved statuses, field role and marks unchanged (a diagnostic field stays diagnostic, an accepted
R3 field stays accepted); the field and w_bar are the saved values (the CSV holds repr of the solver values). The half-
step history is read as saved (numbers; no recomputation). Moments are then derived by kkvim.moments like for a fresh
run (``backend.moments_view``). A folder without a field is refused: there is nothing to analyse.

Integrity (EXTERNAL-AUDIT-REMEDIATION-01). Before anything is shown the folder is checked, and any defect refuses it with a
``SavedRunError`` (a message for the user; nothing is shown, nothing is repaired or regenerated):

- structure: the manifest / result.json keys every reader needs; the field file has exactly the columns the program writes
  (i, j, x [m], y [m], w [m], w_bar [1]) — a missing normalized column is refused, never replaced by zeros;
- nodes: every node 0 <= i <= n_x, 0 <= j <= n_y exactly once (no duplicate, missing, negative or out-of-range index), every
  value finite, one coordinate per index;
- conventions of the route, by exact reproduction with binary64 arithmetic (``kkvim_adapter``: no tolerance, as the FEM
  package of ``fem_job.load_package``): D from the saved input, the node coordinates of the route, the pair (w, w_bar).
  Portability (SAVED-RESULT-PORTABILITY-FIX-01, QA D-1): D and the normalization factor contain t**3, nu**2 and a**4, which
  Python evaluates with the C pow() of the platform (not required to be correctly rounded). A package of this version
  records the values its writer used (``binary64_quantities``, covered by the digest ``integrity.manifest_quantities``): the
  reader checks D, the factor and every node from them by + - * / alone, the same on every platform, and only reports
  whether its own pow() agrees; each recorded power must be RD or RU of the exact power of the recorded input. A folder
  without that record (an earlier package, a CLI folder) is checked by the owner's criterion D-078 (Q-120): one combination
  of the RD/RU bounds of the exact t**3, nu**2, a**4 must reproduce the saved D and the complete field (no pow() of the
  reader is used, no per-node choice; consistency within the rounding envelope, not an accuracy claim for any pow());
- metadata against the data: route, field role against the solver status (FIELD_ROLE_RULE), field file name, completed s
  against the history, the saved extremum, the D-075 certificate settings against the request;
- digests: a package written by this version lists the SHA-256 of its files (``manifest.json/integrity``); every listed file
  must match. A package written before the digests and a CLI folder have none: they are opened after the content checks
  with that stated (``RunOutcome.source_integrity`` "legacy" / "cli"), never as "verified". The digests are ordinary hashes
  in the same folder, not a signature: they detect a damaged or changed file, not a deliberate change of files and manifest
  together, and say nothing about the scientific validity of the result.

The request (MEDIUM-01) is restored with every method parameter of its route that the folder records (``request.method_keys``:
R3 stopping, R4 mode / transform / half-steps, SSSS N = 4-6 research choice, CCCC half-steps, D-075 certificate settings). A
parameter the folder does not record is listed in ``RunRequest.unavailable`` and is not invented: such a request is never
executed (``kkvim_adapter.check_request``).
"""

import csv
import json
import math
from fractions import Fraction
import re
from datetime import datetime
from pathlib import Path

import numpy as np

from kkvim_gui.backend import export, kkvim_adapter
from kkvim_gui.backend.outcome import FIELD_FILE, FIELD_ROLES, ORIGIN_DEMO, ORIGIN_SOLVER, ROLE_ACCEPTED, Column, RunOutcome, frozen_copy
from kkvim_gui.backend.request import (
    CCCC_ROUTES,
    CERTIFIED_FROM,
    R4_MODES,
    R4_RESEARCH_FIXED,
    R4_RESEARCH_MODES,
    R4_RESEARCH_STOP,
    ROUTE_CCCC_N23,
    ROUTE_CCCC_N46,
    ROUTE_R3,
    ROUTE_R4,
    ROUTE_SSSS_N46,
    RunRequest,
    method_keys,
    route_of,
)

ROLE_OF_CLI = {"converged": "accepted", "accepted": "accepted", "research": "research", "diagnostic": "diagnostic"}
FIELD_HEADER = ("i", "j", "x [m]", "y [m]", "w [m]", "w_bar [1]")  # export.FIELD_COLUMNS and every kkvim CLI field file
SI_KEYS = ("a", "b", "t", "E", "nu", "q")
CLI_SCHEMAS = {"kkvim.cli.r3/": "SSSS", "kkvim.cli.ssss/": "SSSS", "kkvim.cli.cccc_n1/": "CCCC", "kkvim.cli.cccc_n23/": "CCCC",
               "kkvim.cli.cccc_n46/": "CCCC"}
INTEGRITY_VERIFIED, INTEGRITY_LEGACY, INTEGRITY_CLI = "verified", "legacy", "cli"
INTEGRITY_TEXT = {
    INTEGRITY_VERIFIED: "контрольные суммы SHA-256 всех файлов пакета совпали, содержимое согласовано (это не подпись и не "
                        "доказательство научной достоверности)",
    INTEGRITY_LEGACY: "пакет записан до контрольных сумм: изменение файлов не обнаруживается; проверены только структура и "
                      "согласованность значений",
    INTEGRITY_CLI: "папка CLI не содержит контрольных сумм: изменение файлов не обнаруживается; проверены только структура и "
                   "согласованность значений",
}
_INDEX = re.compile(r"[0-9]+")


class SavedRunError(ValueError):
    """The folder is not a readable saved calculation (the message is for the user)."""


def _value(entry):
    return entry["value"] if isinstance(entry, dict) else entry


def _rows(path: Path):
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]
    return list(csv.reader(lines))


def _number(text):
    if text in ("", None):
        return None
    if text in ("true", "false"):
        return text == "true"
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return text


def _index(text, n, name, where):
    if not _INDEX.fullmatch(text or ""):
        raise SavedRunError(f"{where}: индекс {name} = {text!r} не является целым числом от 0 до {n}")
    value = int(text)
    if value > n:
        raise SavedRunError(f"{where}: индекс {name} = {value} вне сетки (0…{n})")
    return value


def _finite(text, name, where):
    if text in ("", None):
        raise SavedRunError(f"{where}: значение {name} не записано")
    try:
        value = float(text)
    except ValueError:
        raise SavedRunError(f"{where}: значение {name} = {text!r} не является числом") from None
    if not math.isfinite(value):
        raise SavedRunError(f"{where}: значение {name} = {text!r} не конечно")
    return value


def read_field(path: Path, n_x: int, n_y: int):
    """(x, y, w, w_bar) of a field file: exactly the columns of FIELD_HEADER, every node of the grid once, finite values,
    one coordinate per index. SavedRunError otherwise (nothing is completed or replaced)."""
    if not path.is_file():
        raise SavedRunError(f"нет файла поля {path.name}")
    rows = _rows(path)
    if not rows:
        raise SavedRunError(f"файл поля {path.name} пуст")
    header = tuple(rows[0])
    if header != FIELD_HEADER:
        missing = [c for c in FIELD_HEADER if c not in header]
        raise SavedRunError(f"столбцы файла поля {path.name} не совпадают с записываемыми программой ({', '.join(FIELD_HEADER)})"
                            + (f": нет {', '.join(missing)}" if missing else f": записано {', '.join(header)}")
                            + "; нормированное поле не восстанавливается и нулями не заменяется")
    W, B = np.full((n_x + 1, n_y + 1), np.nan), np.full((n_x + 1, n_y + 1), np.nan)
    x, y = [None] * (n_x + 1), [None] * (n_y + 1)
    seen = set()
    for k, row in enumerate(rows[1:], start=1):
        where = f"{path.name}, запись {k}"
        if len(row) != len(FIELD_HEADER):
            raise SavedRunError(f"{where}: {len(row)} значений вместо {len(FIELD_HEADER)}")
        i, j = _index(row[0], n_x, "i", where), _index(row[1], n_y, "j", where)
        if (i, j) in seen:
            raise SavedRunError(f"{path.name}: узел ({i}, {j}) записан более одного раза")
        seen.add((i, j))
        xv, yv, wv, bv = (_finite(row[c], name, where) for c, name in ((2, "x"), (3, "y"), (4, "w"), (5, "w_bar")))
        for coords, index, value, name in ((x, i, xv, "x"), (y, j, yv, "y")):
            if coords[index] is None:
                coords[index] = value
            elif coords[index] != value:
                raise SavedRunError(f"{where}: координата {name} узла с индексом {index} отличается от записанной ранее")
        W[i, j], B[i, j] = wv, bv
    if len(seen) != (n_x + 1) * (n_y + 1):
        first = next((i, j) for i in range(n_x + 1) for j in range(n_y + 1) if (i, j) not in seen)
        raise SavedRunError(f"файл поля {path.name} не содержит всех узлов сетки {n_x} × {n_y} (нет, например, узла {first})")
    return np.array(x, dtype=float), np.array(y, dtype=float), W, B


def read_history(path: Path):
    """Columns and rows of a saved history.csv (numbers as saved)."""
    if path is None or not path.is_file():
        return (), ()
    rows = _rows(path)
    if not rows:
        return (), ()
    columns = []
    for name in rows[0]:
        key, unit = (name.split(" [", 1) + [""])[:2]
        unit = unit.rstrip("]")
        columns.append(Column(key, key, "" if unit == "1" else unit, "number"))
    if any(len(row) != len(columns) for row in rows[1:]):
        raise SavedRunError(f"{path.name}: число значений строки не совпадает с числом столбцов")
    history = tuple({c.key: _number(v) for c, v in zip(columns, row)} for row in rows[1:])
    for c_index, c in enumerate(columns):
        values = [h.get(c.key) for h in history]
        if values and not all(v is None or isinstance(v, (int, float)) for v in values):
            columns[c_index] = Column(c.key, c.key, "", "text")
    return tuple(columns), history


def _request(si, n_x, n_y, N, supports, entered=(), method=None, unavailable=()):
    return RunRequest(tuple(entered), float(si["a"]), float(si["b"]), float(si["t"]), float(si["E"]), float(si["nu"]),
                      float(si["q"]), int(n_x), int(n_y), int(N), supports=supports, **(method or {}),
                      unavailable=tuple(unavailable))


def load(folder) -> RunOutcome:
    """The RunOutcome of a saved calculation folder (GUI package or CLI folder); SavedRunError if not readable or not intact."""
    folder = Path(folder)
    try:
        manifests = sorted(folder.glob("manifest*.json"))
        if manifests:
            return _load_package(folder, manifests[0])
        if (folder / "result.json").is_file():
            return _load_cli(folder)
    except SavedRunError:
        raise
    except kkvim_adapter.SavedConventionError as exc:
        raise SavedRunError(str(exc)) from None
    except (KeyError, TypeError, IndexError, AttributeError, ValueError, csv.Error) as exc:  # malformed files: a message, never a crash
        raise SavedRunError(f"файлы расчёта повреждены или неполны: {type(exc).__name__}: {exc}") from None
    except OSError as exc:
        raise SavedRunError(f"файл расчёта не прочитан: {exc}") from None
    raise SavedRunError(f"в папке {folder} нет manifest.json (пакет расчёта) или result.json (папка CLI)")


def _json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise SavedRunError(f"{path.name} не прочитан (файл повреждён): {exc}") from None
    if not isinstance(data, dict):
        raise SavedRunError(f"{path.name} не содержит записи расчёта")
    return data


def _verify_digests(folder: Path, doc: dict, required) -> str:
    """INTEGRITY_VERIFIED if every file listed in ``integrity`` has its SHA-256 (the field and history among them);
    INTEGRITY_LEGACY for a package without the key (written before it). SavedRunError for any mismatch."""
    block = doc.get("integrity")
    if block is None:
        return INTEGRITY_LEGACY
    files = block.get("files") if isinstance(block, dict) else None
    if not isinstance(block, dict) or block.get("algorithm") != export.INTEGRITY_ALGORITHM or not isinstance(files, dict):
        raise SavedRunError("запись контрольных сумм manifest.json повреждена")
    absent = [name for name in required if name and name not in files]
    if absent:
        raise SavedRunError("в manifest.json нет контрольных сумм файлов " + ", ".join(absent))
    for name, digest in files.items():
        path = folder / name
        if Path(name).name != name or not path.is_file():
            raise SavedRunError(f"нет файла {name}, указанного в контрольных суммах пакета")
        if export.sha256_file(path) != digest:
            raise SavedRunError(f"файл {name} изменён или повреждён после сохранения (SHA-256 не совпадает)")
    return INTEGRITY_VERIFIED


def _checked(kind: str, folder: Path) -> dict:
    return {"state": kind, "text": INTEGRITY_TEXT[kind], "folder": str(folder)}


ARITHMETIC_SAME = "pow() этой платформы даёт те же t³, ν², a⁴, что и при записи"
ARITHMETIC_WRITER = ("pow() этой платформы даёт для {names} другие последние биты, чем при записи; использованы значения "
                     "записавшей платформы из пакета (защищены SHA-256), D, нормировка и все узлы проверены по ним точно "
                     "операциями + − × ÷; поле не пересчитывается")
ARITHMETIC_ENVELOPE = ("величины t³, ν², a⁴ в папке не записаны: проверено по критерию Q-120 — комбинация границ RD/RU точных "
                       "степеней входа ({combo}) воспроизводит записанное D и всё поле точно операциями + − × ÷ "
                       "(согласованных комбинаций: {matched} из {total}); {local}. Это согласованность в пределах округления, "
                       "не гарантия точности pow()")
ENVELOPE_LOCAL_SAME = "комбинация pow() этой платформы — одна из согласованных"
ENVELOPE_LOCAL_OTHER = "pow() этой платформы даёт другую комбинацию ({names}), не согласованную с файлом"


def _saved_D(value) -> float:
    if not isinstance(value, float) or not math.isfinite(value) or value <= 0.0:
        raise SavedRunError(f"жёсткость D = {value!r} записана в недопустимом виде")
    return value


POWER_LABELS = {"t_cubed": "t³", "nu_squared": "ν²", "a_fourth": "a⁴"}


def _combo_text(quantities, bounds):
    return ", ".join(f"{label} = {'точное' if len(bounds[k]) == 1 else ('RD' if quantities[k] == bounds[k][0] else 'RU')}"
                     for k, label in POWER_LABELS.items())


def _envelope(route, plate, D, W, B, cell_scaled_r4):
    """Q-120 for a package or folder without recorded quantities: the one RD/RU combination of t**3, nu**2, a**4 that
    reproduces the saved D and the complete field (all nodes with the same combination), or SavedRunError."""
    candidates = kkvim_adapter.envelope_quantities(route, plate.t, plate.E, plate.nu, plate.a, plate.q, cell_scaled_r4)
    if not candidates:
        raise SavedRunError("величины D и q a⁴ входных данных не конечны")
    local = kkvim_adapter.local_quantities(route, plate.t, plate.E, plate.nu, plate.a, plate.q, cell_scaled_r4)
    matched = [c for c in candidates if kkvim_adapter.quantities_problem(c, plate.E, plate.q, W, B, D_saved=D) is None]
    if not matched:
        with_D = [c for c in candidates if c["D"] == D]
        if not with_D:
            raise SavedRunError(f"D = {D!r} N·m не воспроизводится ни одной из {len(candidates)} комбинаций границ RD/RU "
                                f"t³, ν² входных данных (критерий Q-120): D записано не по этим входным данным")
        raise SavedRunError(kkvim_adapter.quantities_problem(with_D[0], plate.E, plate.q, W, B, D_saved=D)
                            + f" (ни одна из {len(candidates)} комбинаций RD/RU, критерий Q-120)")
    inputs = (plate.t, plate.nu, plate.a)
    nearest = {k: float(Fraction(x) ** n) for (k, _, n), x in zip(kkvim_adapter.ENVELOPE_POWERS, inputs)}
    # Several combinations can reproduce the same file: the one chosen does not depend on the reader's pow() (the correctly
    # rounded powers, exact rational arithmetic, if they are consistent; else the first in RD-first order).
    chosen = next((c for c in matched if all(c[k] == nearest[k] for k in POWER_LABELS)), matched[0])
    bounds = {k: kkvim_adapter.power_bounds(x, n) for (k, _, n), x in zip(kkvim_adapter.ENVELOPE_POWERS, inputs)}
    if local is not None and any(all(c[k] == local[k] for k in POWER_LABELS) for c in matched):
        local_text = ENVELOPE_LOCAL_SAME
    else:
        differ = [POWER_LABELS[k] for k in POWER_LABELS if local is None or local[k] != chosen[k]]
        local_text = ENVELOPE_LOCAL_OTHER.format(names=", ".join(differ) or "вне границ")
    return dict(chosen), ARITHMETIC_ENVELOPE.format(combo=_combo_text(chosen, bounds), matched=len(matched),
                                                    total=len(candidates), local=local_text)


def _arithmetic(route, plate, D, quantities, W, B, cell_scaled_r4=False):
    """(quantities used, text): the binary64 quantities that reproduce the saved D, normalization factor and field.

    Recorded quantities (a package of this version) must lie in the Q-120 envelope of their input and are checked by
    + - * / only, kept as the writer's values; without them the Q-120 RD/RU combinations are tried (``_envelope``).
    SavedRunError on any mismatch."""
    if quantities is None:
        return _envelope(route, plate, D, W, B, cell_scaled_r4)
    convention = kkvim_adapter.convention_of(route, cell_scaled_r4)
    local = kkvim_adapter.local_quantities(route, plate.t, plate.E, plate.nu, plate.a, plate.q, cell_scaled_r4)
    allowed = {convention} | ({kkvim_adapter.CONVENTION_CELL_DIV} if route == ROUTE_R4 else set())  # a re-saved run-ssss N = 2-3
    if not isinstance(quantities, dict) or quantities.get("convention") not in allowed:
        raise SavedRunError(f"соглашение нормировки пакета {(quantities or {}).get('convention')!r} не соответствует маршруту "
                            f"{route} ({convention})")
    problem = kkvim_adapter.quantities_problem(quantities, plate.E, plate.q, W, B, D_saved=D) \
        or kkvim_adapter.envelope_problem(quantities, plate.t, plate.nu, plate.a)
    if problem:
        raise SavedRunError(problem)
    labels = POWER_LABELS
    differ = [labels[k] for k in labels if local is None or local[k] != quantities[k]]
    return dict(quantities), ARITHMETIC_WRITER.format(names=", ".join(differ)) if differ else ARITHMETIC_SAME


def _check_nodes(route, plate, x, y):
    """The node coordinates of the field: those the route writes (+ - * / of the route)."""
    x_expected, y_expected = kkvim_adapter.field_nodes(route, plate)
    for name, saved, expected in (("x", x, x_expected), ("y", y, y_expected)):
        if not np.array_equal(saved, expected):
            k = int(np.argmax(saved != expected))
            raise SavedRunError(f"координата {name} узла {k} = {float(saved[k])!r} m не совпадает с узлом сетки маршрута "
                                f"{float(expected[k])!r} m (сетка и размеры пластины записаны в файле расчёта)")


def _check_history(history, s):
    values = [row.get("s") for row in history if isinstance(row.get("s"), int) and not isinstance(row.get("s"), bool)]
    # The field belongs to the half-step s of the history; later rows may exist (a certificate that failed at s + 1 keeps the
    # field of s, D-075), a field of a half-step that the history never reached is inconsistent.
    if values and s and s not in values:
        raise SavedRunError(f"полушаг поля s = {s} отсутствует в истории полушагов (записаны s = {min(values)}…{max(values)})")


def _check_role(route, status, role, schema_role_rule=True):
    expected = kkvim_adapter.field_role(route, status, True)
    if role == ROLE_ACCEPTED and expected != ROLE_ACCEPTED:
        raise SavedRunError(f"роль поля «accepted» не соответствует маршруту {route} и статусу {status}: поле принятым не показывается")
    if schema_role_rule and role != expected:
        raise SavedRunError(f"роль поля {role!r} не соответствует статусу решателя {status} (по правилу маршрута — {expected!r})")


def _check_extremum(ext, x, y, W, B):
    if ext is None:
        return
    i, j = ext["i"], ext["j"]
    k = np.unravel_index(int(np.argmax(np.abs(W))), W.shape)
    ok = (isinstance(i, int) and isinstance(j, int) and (i, j) == (int(k[0]), int(k[1])) and _value(ext["w"]) == W[i, j]
          and _value(ext["w_bar"]) == B[i, j] and _value(ext["x"]) == x[i] and _value(ext["y"]) == y[j])
    if not ok:
        raise SavedRunError("экстремум прогиба, записанный в manifest.json, не совпадает с полем файла")


def _check_certificate(request, certificate):
    """The D-075 settings recorded by the solver in the certificate document are the settings of the request."""
    document = (certificate or {}).get("document") if isinstance(certificate, dict) else None
    settings = (document or {}).get("settings") if isinstance(document, dict) else None
    if not request.certified or not isinstance(settings, dict) or request.unavailable:
        return
    # compared as recorded, without building CertificateSettings: a historical record with a limit that the current check refuses
    # is a valid record of that run (QA F-5), not a damaged file; it is only read (see _historical_limits)
    if (settings.get("bits"), settings.get("time_limit_s"), settings.get("memory_limit_mb")) != kkvim_adapter.certificate_values(request):
        raise SavedRunError("параметры сертификата D-075 в записи сертификата не совпадают с параметрами расчёта")


def _historical_limits(request) -> tuple:
    """The note of a reopened certified run whose recorded certificate parameters the current check refuses (QA F-5): the record is
    shown as saved; a run with these parameters is not started (check_request -> certificate_problems)."""
    problems = kkvim_adapter.certificate_problems(request)
    if not problems:
        return ()
    return ("Исторические параметры сертификата D-075, недопустимые по текущей проверке: " + "; ".join(problems) + ". Запись этого "
            "расчёта показана как сохранена (файлы не повреждены); повторный расчёт с этими параметрами не запускается.",)


_TYPES = {"tol_inf": (int, float, type(None)), "tol_E": (int, float, type(None)), "s_min": (int, type(None)),
          "s_max": (int, type(None)), "strict": (bool,), "transform": (str, type(None)), "half_steps": (int, type(None)),
          "ssss_research": (bool,), "r4_mode": (str,), "cert_bits": (int, type(None)),
          "cert_time_limit_s": (int, float, type(None)), "cert_memory_limit_mb": (int, float, type(None))}


def _method_value(key, value):
    if isinstance(value, bool) and bool not in _TYPES[key] or not isinstance(value, _TYPES[key]):
        raise SavedRunError(f"параметр метода {key} = {value!r} записан в недопустимом виде")
    if key == "r4_mode" and value not in R4_MODES:
        raise SavedRunError(f"режим R4 {value!r} неизвестен")
    return value


def _restore(route, recorded: dict, s_requested=None):
    """(method values, unavailable names) of ``route`` from the recorded values; the requested half-steps of the results stand
    for ``half_steps`` where the route records it there (R4, SSSS N = 4-6, CCCC: s_requested = half_steps)."""
    recorded = dict(recorded)
    if "half_steps" not in recorded and route != ROUTE_R3 and isinstance(s_requested, int) and not isinstance(s_requested, bool):
        recorded["half_steps"] = s_requested
    elif route != ROUTE_R3 and recorded.get("half_steps") is not None and s_requested is not None \
            and recorded["half_steps"] != s_requested:
        raise SavedRunError(f"число полушагов метода {recorded['half_steps']!r} не совпадает с запрошенным в результатах "
                            f"{s_requested!r}")
    half_steps = recorded.get("half_steps")
    certified = route in (ROUTE_CCCC_N23, ROUTE_CCCC_N46) and isinstance(half_steps, int) and half_steps >= CERTIFIED_FROM
    values, unavailable = {}, []
    for key in method_keys(route, certified):
        if key in recorded:
            values[key] = _method_value(key, recorded[key])
        else:
            unavailable.append(key)
    return values, unavailable


def _gui_method(route, inp: dict, s_requested):
    method = inp.get("method")
    if method is None:  # a package written before the method record (only what the results record is known)
        return _restore(route, {}, s_requested)
    if not isinstance(method, dict):
        raise SavedRunError("запись параметров метода manifest.json повреждена")
    gone = method.get("unavailable") or []
    recorded = {k: v for k, v in method.items() if k not in ("unavailable", "research_mode", "stop_on_stabilization") and k not in gone}
    values, unavailable = _restore(route, recorded, s_requested)
    if route == ROUTE_R4 and "r4_mode" in values:  # the two flags derived from the mode must be those of the mode
        for flag, expected in (("research_mode", values["r4_mode"] in R4_RESEARCH_MODES),
                               ("stop_on_stabilization", values["r4_mode"] != R4_RESEARCH_FIXED)):
            if flag in method and method[flag] != expected:
                raise SavedRunError(f"параметр R4 {flag} = {method[flag]!r} не соответствует режиму {values['r4_mode']}")
    return values, unavailable


def _load_package(folder: Path, path: Path) -> RunOutcome:
    try:
        info = export.read_manifest(path)
    except ValueError as exc:
        raise SavedRunError(str(exc)) from exc
    doc = _json(path)
    if not info["field_file"]:
        raise SavedRunError("в пакете нет файла поля: анализировать нечего")
    files = doc.get("files") or {}
    history_name = files.get("history")
    integrity = _verify_digests(folder, doc, (info["field_file"], history_name))
    quantities = doc.get("binary64_quantities")
    block = doc.get("integrity") or {}
    if (quantities is not None or "manifest_quantities" in block) and integrity != INTEGRITY_VERIFIED:
        raise SavedRunError("пакет записан с контрольными суммами (в нём есть величины binary64), но запись сумм удалена из "
                            "manifest.json: целостность не подтверждается, пакет не открывается")
    # The digest covers the input, D and binary64_quantities (null when the writer recorded none): whenever it is present it is
    # checked, so a removed binary64_quantities block is a change, not a package without quantities (QA portability N-1)
    if integrity == INTEGRITY_VERIFIED and (quantities is not None or "manifest_quantities" in block) and \
            block.get("manifest_quantities") != export.canonical_sha256(export.quantity_subject(doc)):
        raise SavedRunError("входные данные, D или величины binary64 в manifest.json изменены после сохранения "
                            "(SHA-256 не совпадает)")
    inp, st, res, solver = doc["input"], doc["statuses"], doc["results"], doc["solver"]
    model = doc.get("model") or {}  # packages of 2026-11 did not write it: the route follows from supports and N
    si = {k: _value(inp["si"][k]) for k in SI_KEYS}
    n_x, n_y, N, supports = inp["grid"]["n_x"], inp["grid"]["n_y"], inp["N"], inp["supports"]
    route = route_of(supports, N)
    if route is None:
        raise SavedRunError(f"закрепление {supports!r} и N = {N!r}: такого маршрута нет")
    for key, value in (("route", route), ("supports", supports), ("N", N)):
        if model.get(key) not in (None, "", value):
            raise SavedRunError(f"{key} в manifest.json/model ({model.get(key)!r}) не совпадает с входом ({value!r})")
    plate, _ = kkvim_adapter.saved_plate(*(si[k] for k in SI_KEYS), n_x, n_y)  # the input checks of kkvim; D is the saved one
    D = _saved_D(_value(res["D"]))
    role = info["field_role"]
    if role not in FIELD_ROLES:
        raise SavedRunError(f"роль поля {role!r} не распознана")
    status = st["solver_status"]
    _check_role(route, status, role, schema_role_rule=not info["legacy"])
    demo = doc.get("data_origin") == ORIGIN_DEMO
    expected_name = f"{FIELD_FILE[role]}{'_TEST-DATA' if demo else ''}.csv"
    if not info["legacy"] and (info["field_file"] != expected_name or st.get("field_file") not in (None, expected_name)
                               or res.get("field_file") not in (None, expected_name)):
        raise SavedRunError(f"файл поля {info['field_file']!r} не соответствует роли поля {role!r} ({expected_name})")
    requested_completed = bool(res.get("requested_run_completed"))  # schema 1 did not record it: False, as before
    if not info["legacy"] and requested_completed != (role != "diagnostic"):
        raise SavedRunError("признак «расчёт завершён как запрошено» не соответствует роли поля")
    s_requested = res.get("half_steps", {}).get("requested")
    method, unavailable = _gui_method(route, inp, s_requested)
    entered = tuple((e["key"], e["text"], e["unit"]) for e in inp.get("entered", []))
    request = _request(si, n_x, n_y, N, supports, entered, method, unavailable)
    x, y, W, B = read_field(folder / info["field_file"], plate.n_x, plate.n_y)
    _check_nodes(route, plate, x, y)
    used, arithmetic = _arithmetic(route, plate, D, quantities, W, B)  # D, S and every node of (w, w_bar)
    _check_extremum(res.get("extremum_by_nodes"), x, y, W, B)
    columns, history = read_history(folder / history_name if history_name else None)
    s = res["s"]
    if not isinstance(s, int) or isinstance(s, bool) or s < 0:
        raise SavedRunError(f"число выполненных полушагов {s!r} недопустимо")
    _check_history(history, s)
    certificate = doc.get("sequence_certificate")
    _check_certificate(request, certificate)
    checked = {**_checked(integrity, folder), "arithmetic": arithmetic}
    notes = tuple(doc.get("notes", ())) + (f"Открыт сохранённый расчёт: {folder} (значения прочитаны, не пересчитаны); "
                                           f"целостность: {checked['text']}; арифметика: {arithmetic}",)
    notes += _historical_limits(request)
    if unavailable:
        notes += ("Параметры метода, не записанные в этом пакете: " + ", ".join(unavailable) + " (не подставляются; расчёт по "
                  "этому запросу не исполняется)",)
    return RunOutcome(
        origin=doc.get("data_origin") or ORIGIN_SOLVER, request=request, solver=solver["stage"],
        call=solver["call"], status=status, reason=st.get("solver_reason") or "", error=st.get("error"),
        stop_kind=st["stop"]["kind"], stop_text=st["stop"]["text"], science_kind=st["scientific"]["kind"],
        science_text=st["scientific"]["text"], mark=st.get("mark"), D=D, x=frozen_copy(x), y=frozen_copy(y),
        w=frozen_copy(W), w_bar=frozen_copy(B), s=s, columns=columns,
        history=history, parameters=tuple(solver.get("parameters", {}).items()),
        diagnostics=tuple(doc.get("diagnostics", {}).items()), notes=notes,
        versions=doc["program"].get("versions", {}), route=route,
        field_role=role, requested_completed=requested_completed,
        s_requested=s_requested, decisions=tuple(model.get("decisions", ())),
        limitations=tuple(doc.get("limitations", ())), certificate=certificate, source_integrity=checked, quantities=used)


def _cli_family(doc: dict) -> tuple[str, str]:
    schema = doc.get("schema")
    for prefix, supports in CLI_SCHEMAS.items():
        if isinstance(schema, str) and schema.startswith(prefix):
            return prefix, supports
    raise SavedRunError(f"папка CLI схемы {schema!r} не является линейным расчётом Кирхгофа–Лява этой программы")


def _cli_method(prefix, route, doc, inp, certificate):
    """The method of a CLI folder as its command records it (each command fixes the rest of its method itself)."""
    if prefix == "kkvim.cli.r3/":
        p = doc.get("stopping_parameters")
        if not isinstance(p, dict):
            return _restore(route, {})
        return _restore(route, {**{k: p[k] for k in ("tol_inf", "tol_E", "s_min", "s_max") if k in p}, "strict": False})
    if prefix == "kkvim.cli.ssss/":
        recorded = {}
        if isinstance(inp.get("half_steps_requested"), int):
            recorded["half_steps"] = inp["half_steps_requested"]
        if route == ROUTE_SSSS_N46:
            recorded["ssss_research"] = True  # run-ssss computes N = 4-6 only as the explicit research route
        elif isinstance(inp.get("fixed_half_steps"), bool):  # run-ssss N = 2-3: research_mode=True; stop unless fixed
            recorded["r4_mode"] = R4_RESEARCH_FIXED if inp["fixed_half_steps"] else R4_RESEARCH_STOP
            transform = (doc.get("numerical_parameters") or {}).get("transform")
            if isinstance(transform, str):
                recorded["transform"] = transform
        return _restore(route, recorded)
    recorded = {"half_steps": inp["half_steps"]} if "half_steps" in inp else {}
    document = (certificate or {}).get("document")
    settings = document.get("settings") if isinstance(document, dict) else None
    if isinstance(settings, dict):
        recorded.update(cert_bits=settings.get("bits"), cert_time_limit_s=settings.get("time_limit_s"),
                        cert_memory_limit_mb=settings.get("memory_limit_mb"))
    return _restore(route, recorded)


def _load_cli(folder: Path) -> RunOutcome:
    doc = _json(folder / "result.json")
    prefix, family_supports = _cli_family(doc)
    field = doc.get("field") or {}
    if not isinstance(field, dict) or not field.get("file"):
        raise SavedRunError(f"у расчёта нет поля прогиба (статус {doc.get('status')}): анализировать нечего")
    model = doc.get("model") or {}
    supports = model.get("supports") or model.get("boundary") or doc.get("boundary_conditions")
    if supports not in ("SSSS", "CCCC") or supports != family_supports:
        raise SavedRunError(f"закрепление {supports!r} не поддерживается или не соответствует схеме {doc.get('schema')}")
    inp = doc["input"]
    si = {k: _value(inp[k]) for k in SI_KEYS}
    N = doc.get("N") or model.get("N") or inp.get("N") or 1
    route = route_of(supports, N)
    if route is None:
        raise SavedRunError(f"N = {N!r}: такого маршрута нет")
    plate, _ = kkvim_adapter.saved_plate(*(si[k] for k in SI_KEYS), _value(inp["n_x"]), _value(inp["n_y"]))
    D = _saved_D(_value(doc.get("D")))
    cell_scaled = prefix == "kkvim.cli.ssss/" and route == ROUTE_R4
    if field.get("shape") not in (None, [plate.n_x + 1, plate.n_y + 1]):
        raise SavedRunError(f"размер поля {field.get('shape')} не соответствует сетке {plate.n_x} × {plate.n_y}")
    role = ROLE_OF_CLI.get(field.get("role"))
    if role is None:
        raise SavedRunError(f"роль поля {field.get('role')!r} не распознана")
    status = doc.get("status", "")
    _check_role(route, status, role)
    name = Path(str(field["file"]))
    if name.name != str(field["file"]):
        raise SavedRunError(f"имя файла поля {field['file']!r} недопустимо")
    x, y, W, B = read_field(folder / name.name, plate.n_x, plate.n_y)
    _check_nodes(route, plate, x, y)
    used, arithmetic = _arithmetic(route, plate, D, None, W, B, cell_scaled)  # D, S and every node of (w, w_bar)
    w_max = field.get("w_max")
    if isinstance(w_max, dict):
        i, j = w_max.get("i"), w_max.get("j")
        if not (isinstance(i, int) and isinstance(j, int) and 0 <= i <= plate.n_x and 0 <= j <= plate.n_y
                and w_max.get("value") == float(abs(W[i, j])) == float(np.abs(W).max()) and w_max.get("x") == x[i]
                and w_max.get("y") == y[j]):
            raise SavedRunError("max |w|, записанный в result.json, не совпадает с полем файла")
    columns, history = read_history(folder / "history.csv")
    mark = doc.get("application_status") or (None if role == "accepted" else "RESEARCH_ONLY / PROVISIONAL / NOT_QUALIFIED")
    s = doc.get("half_steps") or doc.get("half_steps_completed") or field.get("half_step") or 0
    if isinstance(s, dict):
        s = s.get("completed", 0)
    if not isinstance(s, int) or isinstance(s, bool) or s < 0 or field.get("half_step") not in (None, s):
        raise SavedRunError(f"число выполненных полушагов {s!r} не согласовано с полем ({field.get('half_step')!r})")
    _check_history(history, s)
    provenance = kkvim_adapter.d075_refusal_of_document(doc)  # D-077.2: the same rule as ``python -m kkvim moments`` on this folder
    if provenance is not None:
        notes_r6 = (f"R6 (моменты и напряжения) для этой папки не выполняется: {provenance}",)
    else:
        notes_r6 = ()
    certificate = _cli_certificate(doc)
    method, unavailable = _cli_method(prefix, route, doc, inp, certificate)
    request = _request(si, plate.n_x, plate.n_y, N, supports, method=method, unavailable=unavailable)
    _check_certificate(request, certificate)
    checked = {**_checked(INTEGRITY_CLI, folder), "arithmetic": arithmetic}
    notes = (f"Открыта папка CLI: {folder} (значения прочитаны, не пересчитаны); целостность: {checked['text']}; "
             f"арифметика: {arithmetic}",)
    notes += _historical_limits(request)
    if unavailable:
        notes += ("Параметры метода, не записанные в этой папке: " + ", ".join(unavailable) + " (не подставляются; расчёт по "
                  "этому запросу не исполняется)",)
    if certificate is not None:
        notes += (certificate["summary"]["text"],)
    notes += notes_r6
    return RunOutcome(
        origin=ORIGIN_SOLVER, request=request, solver=str(doc.get("schema", "kkvim CLI")), call="kkvim CLI (saved)",
        status=status, reason=doc.get("reason") or "", error=doc.get("error"),
        stop_kind=("error" if status.startswith("ERROR") or status == "CERTIFICATE_EXECUTION_FAILURE"
                   else ("met" if status == "CONVERGED" else "none")),
        stop_text=doc.get("status_note") or status, science_kind="success" if role == "accepted" else "warning",
        science_text=(model.get("acceptance") or mark or ""), mark=None if role == "accepted" else mark,
        D=D, x=frozen_copy(x), y=frozen_copy(y), w=frozen_copy(W),
        w_bar=frozen_copy(B), s=int(s), columns=columns, history=history,
        notes=notes, route=route, field_role=role, requested_completed=role != "diagnostic", certificate=certificate,
        source_integrity=checked, quantities=used, provenance_refusal=provenance)


def _cli_certificate(doc: dict) -> dict | None:
    """The D-075 certificate record of a CLI folder (``run-cccc-n23`` / ``run-cccc-n46``, schema /3, K >= 3) as saved, or None."""
    document, timing = doc.get("sequence_certificate"), doc.get("timing")
    if not isinstance(document, dict):
        return None
    timing = timing if isinstance(timing, dict) else {}
    failure = document.get("failure") or {}
    settings = document.get("settings") or {}
    summary = {"outcome": document.get("outcome"), "certified_rows": document.get("certified_rows", 0),
               "rows": len(document.get("rows") or []), "failure_kind": failure.get("kind"), "failure_reason": failure.get("reason"),
               "bits_P": settings.get("bits"), "certificate_s": timing.get("certificate_s"),
               "binary64_s_total": timing.get("binary64_s_total"), "peak_memory_mb": timing.get("certificate_peak_memory_mb")}
    summary["text"] = (f"Сертификат D-075 (сохранён): {summary['outcome']}; строк CERTIFIED {summary['certified_rows']} из {summary['rows']}; "
                       f"P = {summary['bits_P']} бит; время сертификата {summary['certificate_s']} с, binary64 {summary['binary64_s_total']} с"
                       + (f"; отказ исполнения {failure.get('kind')}: {failure.get('reason')}" if failure else ""))
    return {"document": document, "timing": timing, "summary": summary}


def saved_record(outcome: RunOutcome, folder, run_id: int = 0):
    """A finished RunRecord around a loaded outcome (for the analysis window; nothing runs)."""
    from kkvim_gui.model.runs import RunRecord

    folder = Path(folder)
    try:
        started = datetime.fromtimestamp(folder.stat().st_mtime)
    except OSError:
        started = datetime.now()
    return RunRecord(run_id=run_id, started=started, method="saved", snapshot=None, project=folder.name,
                     status="finished", stop_criterion=outcome.stop_kind, s=outcome.s, data_origin=outcome.origin,
                     request=outcome.request, outcome=outcome, _elapsed_final=0.0)


def summary_rows(outcome: RunOutcome):
    """Input rows of the analysis window for a saved run (SI values as saved)."""
    r = outcome.request
    rows = [("Геометрия", f"a {r.a!r} m · b {r.b!r} m · h {r.t!r} m"), ("Материал", f"E {r.E!r} Pa · ν {r.nu!r}"),
            ("Нагрузка", f"равномерная, q {r.q!r} Pa"), ("Закрепление", r.supports),
            ("Метод", f"КК-ВИМ, N = {r.N} (сохранённый расчёт)"), ("Сетка", f"n_x {r.n_x} · n_y {r.n_y}")]
    if outcome.source_integrity is not None:
        rows.append(("Целостность файлов", outcome.source_integrity["text"]))
    if r.unavailable:
        rows.append(("Параметры метода", "не записаны в файлах: " + ", ".join(r.unavailable)))
    return rows
