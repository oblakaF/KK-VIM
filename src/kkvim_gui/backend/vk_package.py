"""Reading a saved R10 or R12 package (large-deflection family; D-073, D-074). Qt-free; no value is recomputed.

Schemas: ``kkvim.cli.r10_vk/2`` (R10, von Karman mixed w-F) and ``kkvim.cli.r12_combined/2`` (R12, ILY-INC-EXP-VK in displacements),
written with the integrity record ``kkvim.package-integrity/1`` (integrity.json, see below); ``/1`` of both - the legacy packages
written before it, read as before and marked unverified.
Both packages have result.json, load_deflection.csv, history_outer.csv, history_inner.csv, attempts.csv and, for every level with a
field, fields_<l>.csv (accepted) or fields_diagnostic_<l>.csv (not accepted). The quantities of the field files are read from their
headers: the analysis window shows exactly what the package holds. A level that is not accepted is diagnostic everywhere.

Integrity (post-audit QA F-2) and its trust boundary. A package of schema /2 must carry ``result.json["integrity"]`` and the
manifest integrity.json with the SHA-256 of the bytes of result.json and of every file of ``result.json["files"]``; a missing,
null, malformed or incomplete record, or any changed byte, refuses the package (no downgrade to legacy within /2). A package of
schema /1 with any trace of a record (the key ``integrity`` or ``file_sha256``, or an integrity.json in the folder) is not a genuine
legacy package and is refused as well. The checksums detect a change of the files after saving; they are not an authentication: a
consistent rewrite of the whole package (data, result.json and integrity.json), or its rewrite as a schema /1 package without any
record, is not detected, and a genuine legacy package has no verifiable integrity at all.

Fields (QA F-3, F-4). Every field file of the package is read and validated when the package is loaded, before anything is shown:
header and units, finite values, integer, unique and complete (i, j), and the coordinates equal to the node coordinates of the
writer, recomputed here with the same binary64 operations (exact comparison; the files hold their repr, which reads back exactly).
A level whose field fails is not shown, selected or exported (``Package.field_errors`` gives the reason); the other levels are.
"""

import csv
import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCHEMAS = {"kkvim.cli.r10_vk/1": "R10", "kkvim.cli.r12_combined/1": "R12", "kkvim.cli.r10_vk/2": "R10", "kkvim.cli.r12_combined/2": "R12"}
LEGACY_SCHEMAS = ("kkvim.cli.r10_vk/1", "kkvim.cli.r12_combined/1")  # before the integrity record: read, marked unverified
# the contract of kkvim.package_integrity (the GUI does not import kkvim; tests/test_post_audit_hardening.py compares the values)
INTEGRITY_CONTRACT = "kkvim.package-integrity/1"
INTEGRITY_MANIFEST = "integrity.json"
INTEGRITY_ALGORITHM = "sha256"
RESULT = "result.json"
MARK = {"R10": "RESEARCH / NOT_QUALIFIED (R10, D-073)", "R12": "RESEARCH / NOT_QUALIFIED (R12, D-074)"}
FIGURE_MARK = {"R10": "R10 · RESEARCH / NOT_QUALIFIED", "R12": "R12 · RESEARCH / NOT_QUALIFIED"}
DIAGNOSTIC_MARK = {"ru": "ДИАГНОСТИКА: уровень не принят", "en": "DIAGNOSTIC: level not accepted"}
SOLVER = {"R10": "КК-ВИМ R10: НК → КК-МВИ N = 1 (w, F)", "R12": "КК-ВИМ R12: МППУ → КК-МВИ N = 1 (u, v, w)"}
TITLE = {"R10": "Геометрическая нелинейность (R10, фон Карман)", "R12": "Физическая и геометрическая нелинейность (R12)"}

# key -> (name RU, name EN, display unit, factor from the stored SI unit)
LABELS = {
    "w": ("Прогиб w", "Deflection w", "mm", 1e3),
    "u": ("Перемещение u", "Displacement u", "mm", 1e3),
    "v": ("Перемещение v", "Displacement v", "mm", 1e3),
    "F": ("Функция усилий F", "Stress-resultant function F", "N·m", 1.0),
    "Nx": ("Усилие Nx", "Membrane force Nx", "kN/m", 1e-3),
    "Ny": ("Усилие Ny", "Membrane force Ny", "kN/m", 1e-3),
    "Nxy": ("Усилие Nxy", "Membrane force Nxy", "kN/m", 1e-3),
    "Mx": ("Момент Mx", "Moment Mx", "N·m/m", 1.0),
    "My": ("Момент My", "Moment My", "N·m/m", 1.0),
    "Mxy": ("Момент Mxy", "Moment Mxy", "N·m/m", 1.0),
    "kx": ("Кривизна w_xx", "Curvature w_xx", "1/m", 1.0),
    "ky": ("Кривизна w_yy", "Curvature w_yy", "1/m", 1.0),
    "kxy": ("Кручение w_xy", "Twist w_xy", "1/m", 1.0),
    "eps_x0": ("Деформация ε⁰x", "Membrane strain ε0x", "1", 1.0),
    "eps_y0": ("Деформация ε⁰y", "Membrane strain ε0y", "1", 1.0),
    "gamma_xy0": ("Сдвиг γ⁰xy", "Membrane shear γ0xy", "1", 1.0),
    "e_i_bottom": ("Интенсивность деформаций eᵢ, низ", "Strain intensity e_i, bottom", "1", 1.0),
    "e_i_top": ("Интенсивность деформаций eᵢ, верх", "Strain intensity e_i, top", "1", 1.0),
    "e_i_max": ("max по толщине eᵢ", "max e_i through the thickness", "1", 1.0),
    "Es_over_E0_min": ("min по толщине E_s/E₀", "min E_s/E0 through the thickness", "1", 1.0),
    "sigma_i_bottom": ("Интенсивность напряжений σᵢ, низ", "Stress intensity σi, bottom", "MPa", 1e-6),
    "sigma_i_top": ("Интенсивность напряжений σᵢ, верх", "Stress intensity σi, top", "MPa", 1e-6),
    "sigma_x_membrane": ("Мембранное σx = Nx/t", "Membrane σx = Nx/t", "MPa", 1e-6),
    "sigma_y_membrane": ("Мембранное σy = Ny/t", "Membrane σy = Ny/t", "MPa", 1e-6),
    "tau_xy_membrane": ("Мембранное τxy = Nxy/t", "Membrane τxy = Nxy/t", "MPa", 1e-6),
    "sigma_x_bottom": ("Напряжение σx, низ", "Stress σx, bottom", "MPa", 1e-6),
    "sigma_y_bottom": ("Напряжение σy, низ", "Stress σy, bottom", "MPa", 1e-6),
    "tau_xy_bottom": ("Напряжение τxy, низ", "Stress τxy, bottom", "MPa", 1e-6),
    "sigma_x_top": ("Напряжение σx, верх", "Stress σx, top", "MPa", 1e-6),
    "sigma_y_top": ("Напряжение σy, верх", "Stress σy, top", "MPa", 1e-6),
    "tau_xy_top": ("Напряжение τxy, верх", "Stress τxy, top", "MPa", 1e-6),
    "sigma_vm_bottom": ("Интенсивность по Мизесу, низ", "von Mises, bottom", "MPa", 1e-6),
    "sigma_vm_top": ("Интенсивность по Мизесу, верх", "von Mises, top", "MPa", 1e-6),
}


class PackageError(ValueError):
    pass


# The stored SI unit of every node quantity of the field files, as kkvim.geometric.results.FIELD_COLUMNS (R10) and
# kkvim.combined.results.FIELD_COLUMNS (R12) write them (unchanged since schema /1; the GUI does not import kkvim): a field file
# whose header names another quantity or another unit is refused, never displayed with a wrong unit.
FIELD_UNITS = {
    "R10": {"w": "m", "F": "N·m", "Nx": "N/m", "Ny": "N/m", "Nxy": "N/m", "Mx": "N", "My": "N", "Mxy": "N", "kx": "1/m", "ky": "1/m",
            "kxy": "1/m", "sigma_x_membrane": "Pa", "sigma_y_membrane": "Pa", "tau_xy_membrane": "Pa", "sigma_x_bottom": "Pa",
            "sigma_y_bottom": "Pa", "tau_xy_bottom": "Pa", "sigma_x_top": "Pa", "sigma_y_top": "Pa", "tau_xy_top": "Pa",
            "sigma_vm_bottom": "Pa", "sigma_vm_top": "Pa"},
    "R12": {"w": "m", "u": "m", "v": "m", "eps_x0": "1", "eps_y0": "1", "gamma_xy0": "1", "kx": "1/m", "ky": "1/m", "kxy": "1/m",
            "Nx": "N/m", "Ny": "N/m", "Nxy": "N/m", "Mx": "N", "My": "N", "Mxy": "N", "e_i_bottom": "1", "e_i_top": "1", "e_i_max": "1",
            "Es_over_E0_min": "1", "sigma_i_bottom": "Pa", "sigma_i_top": "Pa", "sigma_x_membrane": "Pa", "sigma_y_membrane": "Pa",
            "tau_xy_membrane": "Pa", "sigma_x_bottom": "Pa", "sigma_y_bottom": "Pa", "tau_xy_bottom": "Pa", "sigma_x_top": "Pa",
            "sigma_y_top": "Pa", "tau_xy_top": "Pa"},
}
FIELD_REQUIRED = {"R10": ("w", "F"), "R12": ("w", "u", "v")}  # the unknowns of the model: a field file without one is refused
NODE_COLUMNS = ("i", "j", "x [m]", "y [m]")

# integrity of the files of a package (``Package.integrity``); a legacy package (schema /1) is still read, as before, and marked as
# such: its trust is not raised to the level of a verified one
INTEGRITY_VERIFIED = "SHA256_VERIFIED"
INTEGRITY_LEGACY = "LEGACY_NO_CHECKSUMS"
INTEGRITY_TEXT = {INTEGRITY_VERIFIED: "result.json и файлы пакета совпадают с SHA-256 из integrity.json (kkvim.package-integrity/1; "
                                      "обнаруживает изменение после сохранения, не является аутентификацией)",
                  INTEGRITY_LEGACY: "пакет схемы /1 без записи целостности (записан до её введения): целостность файлов не проверена"}
_HEX = frozenset("0123456789abcdef")
# QA N-2: everything shown, reported or saved comes from the bytes read and validated when the package was opened (Package.snapshot);
# before a report, a saved copy or a reference run the files on disk are compared with them, and a change refuses the operation.
PACKAGE_CHANGED = ("файлы пакета изменены на диске после его открытия: {names}. Окно показывает значения, проверенные при открытии; "
                   "{operation} не выполняется, чтобы не смешать их с другими байтами. Закройте окно и откройте пакет заново "
                   "(повторная проверка)")


def _grid_size(value, name):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise PackageError(f"result.json: {name} = {value!r} — ожидалось целое число ≥ 1")
    return value


def _field_header(header, family, file):
    """[(key, column index)] of the node quantities; refuses a header that is not the one of the model (names, units, order of i, j, x, y)."""
    if tuple(header[:4]) != NODE_COLUMNS:
        raise PackageError(f"{file}: заголовок должен начинаться с {', '.join(NODE_COLUMNS)}, получено {', '.join(header[:4])}")
    units = FIELD_UNITS[family]
    out, seen = [], set()
    for k, column in enumerate(header[4:], start=4):
        name, sep, unit = column.partition(" [")
        if not sep or not unit.endswith("]") or name not in units:
            raise PackageError(f"{file}: неизвестный столбец {column!r} поля {family}")
        if unit[:-1] != units[name]:
            raise PackageError(f"{file}: столбец {name} в единицах [{unit[:-1]}], ожидалось [{units[name]}]")
        if name in seen:
            raise PackageError(f"{file}: столбец {name} повторяется")
        seen.add(name)
        out.append((name, k))
    missing = [name for name in FIELD_REQUIRED[family] if name not in seen]
    if missing:
        raise PackageError(f"{file}: нет обязательных величин {', '.join(missing)}")
    return out


def node_coordinates(family, a, b, nx, ny):
    """(x, y) in m of the nodes i = 0..n_x, j = 0..n_y as the writers compute them, with the same binary64 operations in the same
    order (QA F-3): R10 - kkvim.cli_geometric._level_texts: x = a * (arange(n_x + 1) * (1.0 / n_x)), y = a * (arange(n_y + 1) *
    ((b / a) / n_y)) (geometric.operators.axis(n, length).nodes(), Plate(n_x, n_y, b / a)); R12 - kkvim.cli_combined: x = (a *
    arange(n_x + 1)) * (1.0 / n_x), y = (a * arange(n_y + 1)) * ((b / a) / n_y) (combined.discrete.Discrete: h_x = 1 / n_x, h_y =
    lam / n_y, lam = b / a). Every operation is one correctly rounded IEEE 754 operation, so the values do not depend on the platform."""
    a, b = float(a), float(b)
    lam = b / a
    if family == "R10":
        return a * (np.arange(nx + 1) * (1.0 / nx)), a * (np.arange(ny + 1) * (lam / ny))
    return (a * np.arange(nx + 1)) * (1.0 / nx), (a * np.arange(ny + 1)) * (lam / ny)


def _axis(values, expected, name, file):
    """The coordinates of one axis (one per index): exactly the node coordinates of the writer (no tolerance: see node_coordinates)."""
    if values.shape != expected.shape or not np.array_equal(values, expected):
        k = int(np.flatnonzero(values != expected)[0]) if values.shape == expected.shape else 0
        raise PackageError(f"{file}: координаты {name} не совпадают с узлами сетки пакета (индекс {k}: {float(values[k])!r} м, узел "
                           f"{float(expected[k])!r} м)")
    return values


def _number(text):
    if text is None or text == "":
        return math.nan
    if text in ("true", "false", "True", "False"):
        return text in ("true", "True")
    try:
        return float(text)
    except ValueError:
        return text


def read_csv(path: Path):
    with open(path, encoding="utf-8") as f:
        return _parse_csv(f.read())


def _parse_csv(text: str):
    lines = [line for line in text.splitlines(keepends=True) if not line.startswith("#")]
    reader = csv.reader(lines)
    header = next(reader)
    return header, [[_number(v) for v in row] for row in reader]


def family_of(folder):
    try:
        return SCHEMAS.get(json.loads((Path(folder) / "result.json").read_text(encoding="utf-8")).get("schema"))
    except (OSError, ValueError, AttributeError):
        return None


def is_package(folder) -> bool:
    return family_of(folder) is not None


def label_of(key):
    return LABELS.get(key, (key, key, "", 1.0))


@dataclass
class Package:
    folder: Path
    doc: dict
    family: str
    load_deflection: tuple = ()
    outer: tuple = ()
    inner: tuple = ()
    attempts: tuple = ()
    _fields: dict = field(default_factory=dict)
    integrity: str = INTEGRITY_LEGACY
    sums: dict | None = None  # {name: SHA-256} of a verified package; every later read of a file is checked against it
    field_errors: dict = field(default_factory=dict)  # {level: reason} of the levels whose field file was refused (QA F-4)
    # {name: bytes} of result.json, integrity.json (schema /2) and every file of "files", read once when the package was opened; the
    # integrity check (verified or legacy) and every value shown were made on these bytes, and only these bytes are exported (QA N-2)
    snapshot: dict = field(default_factory=dict)

    @property
    def levels(self):
        return self.doc["levels"]

    def level(self, index):
        return next(lv for lv in self.levels if lv["level"] == index)

    @property
    def field_levels(self):
        """The levels with a field that passed the checks: the only ones shown, selected or exported (QA F-4)."""
        return [lv for lv in self.levels if lv.get("files") and lv["level"] not in self.field_errors]

    def field_error_text(self) -> str:
        """The user's text of the levels whose field is not shown, or ""."""
        return "; ".join(f"поле уровня {index} не прочитано и не показывается: {reason}" for index, reason in sorted(self.field_errors.items()))

    def read_text(self, name) -> str:
        """The text of a file of the package as validated when it was opened (the snapshot); the file on disk must still hold
        those bytes (for a verified package they also have the recorded SHA-256)."""
        if name not in self.snapshot:
            raise PackageError(f"{name} не является файлом пакета")
        if self.changed_on_disk((name,)):
            raise PackageError(f"файл пакета {name} изменён после проверки (байты на диске не совпадают с проверенными при открытии)")
        return self.snapshot[name].decode("utf-8")

    def changed_on_disk(self, names=None) -> list:
        """The files of the package (all, or ``names``) whose bytes on disk are no longer those validated at opening (changed,
        removed or unreadable), in order; [] if none."""
        changed = []
        for name in (self.snapshot if names is None else names):
            try:
                same = (self.folder / name).read_bytes() == self.snapshot[name]
            except OSError:
                same = False
            if not same:
                changed.append(name)
        return changed

    def require_unchanged(self, operation: str):
        """PackageError with the user's explanation if any file of the package changed on disk since it was opened."""
        changed = self.changed_on_disk()
        if changed:
            raise PackageError(PACKAGE_CHANGED.format(names=", ".join(changed), operation=operation))

    def write_file(self, name, target: Path):
        """Write the validated bytes of one file of the package to ``target`` and check the written copy."""
        data = self.snapshot[name]
        Path(target).write_bytes(data)
        if Path(target).read_bytes() != data:
            raise PackageError(f"копия файла {name} записана с ошибкой ({target})")

    def write_copy(self, target: Path):
        """A copy of the package in the new folder ``target`` from the validated bytes (QA N-2): refused if the package changed on
        disk since it was opened; every written file is read back and compared."""
        self.require_unchanged("сохранение пакета")
        target = Path(target)
        target.mkdir(parents=True)
        for name in self.snapshot:
            self.write_file(name, target / name)
        return target

    @property
    def accepted(self):
        return [lv for lv in self.levels if lv["accepted"]]

    def value(self, key):
        v = self.doc["input"][key]
        return v["value"] if isinstance(v, dict) else v

    @property
    def t(self):
        return self.value("t")

    @property
    def boundary(self):
        return self.doc["model"]["boundary"]

    def fields(self, index) -> dict:
        """{name: (n_x + 1, n_y + 1) array (stored SI values)} of the level, plus x, y."""
        if index in self.field_errors:
            raise PackageError(f"уровень {index}: {self.field_errors[index]}")
        if index not in self._fields:
            lv = self.level(index)
            if not lv.get("files"):
                raise PackageError(f"у уровня {index} нет поля")
            self._fields[index] = self._read_field(lv["files"]["fields"])
        return self._fields[index]

    def check_fields(self):
        """Read and validate the field of every level now (QA F-4): a refused field is recorded in ``field_errors`` and its level
        is never shown; nothing of it is kept."""
        for lv in self.levels:
            if lv.get("files") and lv["level"] not in self._fields:
                try:
                    self.fields(lv["level"])
                except (PackageError, OSError, UnicodeDecodeError, KeyError, TypeError, ValueError, csv.Error) as exc:
                    self.field_errors[lv["level"]] = f"{exc}"

    def _read_field(self, file) -> dict:
        """The field file assembled by its (i, j) and validated before any display (post-audit hardening): header and units of
        the model, every value a finite number, (i, j) integer, in range, unique and complete, coordinates of the grid of the
        package. A file that fails is refused with the reason; nothing is reordered silently or shown in part."""
        header, rows = _parse_csv(self.read_text(file))
        nx, ny = _grid_size(self.value("n_x"), "n_x"), _grid_size(self.value("n_y"), "n_y")
        columns = _field_header(header, self.family, file)
        expected = (nx + 1) * (ny + 1)
        if len(rows) != expected:
            raise PackageError(f"{file}: ожидалось {expected} строк, получено {len(rows)}")
        for r, row in enumerate(rows, start=1):
            if len(row) != len(header) or any(isinstance(v, (bool, str)) for v in row):
                raise PackageError(f"{file}: строка {r} — не {len(header)} чисел")
        data = np.array(rows, dtype=float)
        bad = ~np.isfinite(data)
        if bad.any():
            r, k = (int(v) for v in np.argwhere(bad)[0])
            raise PackageError(f"{file}: строка {r + 1}, столбец {header[k]} — не конечное число (обязательное значение)")
        i, j = data[:, 0], data[:, 1]
        if np.any(i != np.round(i)) or np.any(j != np.round(j)):
            raise PackageError(f"{file}: индексы i, j должны быть целыми")
        i, j = i.astype(int), j.astype(int)
        if i.min() < 0 or i.max() > nx or j.min() < 0 or j.max() > ny:
            raise PackageError(f"{file}: индексы вне сетки 0…{nx} × 0…{ny}")
        seen = np.zeros((nx + 1, ny + 1), dtype=int)
        np.add.at(seen, (i, j), 1)
        if np.any(seen != 1):
            raise PackageError(f"{file}: узлы (i, j) повторяются или пропущены ({int(np.sum(seen > 1))} повторов, "
                               f"{int(np.sum(seen == 0))} пропусков)")

        def grid(k):
            out = np.empty((nx + 1, ny + 1))
            out[i, j] = data[:, k]
            return out

        X, Y = grid(2), grid(3)
        if np.any(X != X[:, :1]) or np.any(Y != Y[:1, :]):
            raise PackageError(f"{file}: координата x зависит не только от i или y не только от j")
        out = {"i": grid(0), "j": grid(1)}
        for name, k in columns:
            out[name] = grid(k)
        gx, gy = node_coordinates(self.family, self.value("a"), self.value("b"), nx, ny)
        out["x"] = _axis(X[:, 0].copy(), gx, "x", file)
        out["y"] = _axis(Y[0, :].copy(), gy, "y", file)
        return out

    def quantities(self):
        """Field quantities of the package (from the header of the first field file)."""
        if not self.field_levels:
            return []
        f = self.fields(self.field_levels[-1]["level"])
        return [k for k in f if k not in ("i", "j", "x", "y")]

    def history(self, which, index=None):
        header, rows = which
        out = [dict(zip(header, r)) for r in rows]
        return [r for r in out if index is None or r["level"] == index]


def load(folder) -> Package:
    folder = Path(folder)
    try:
        raw = (folder / RESULT).read_bytes()
        doc = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise PackageError(f"result.json не прочитан: {exc}") from exc
    if not isinstance(doc, dict):
        raise PackageError("result.json не является объектом JSON")
    family = SCHEMAS.get(doc.get("schema"))
    if family is None:
        raise PackageError(f"это не пакет R10 / R12 (схема {doc.get('schema')!r})")
    names = doc.get("files", [])
    if not isinstance(names, list) or not all(isinstance(n, str) and n and Path(n).name == n for n in names) \
            or len(set(names)) != len(names) or RESULT in names or INTEGRITY_MANIFEST in names:
        raise PackageError("result.json: список файлов пакета files записан в недопустимом виде")
    missing = [name for name in names if not (folder / name).is_file()]
    if missing:
        raise PackageError(f"в папке нет файлов пакета: {', '.join(missing)}")
    snapshot = {RESULT: raw}
    try:
        snapshot.update((name, (folder / name).read_bytes()) for name in names)
        if doc["schema"] not in LEGACY_SCHEMAS and (folder / INTEGRITY_MANIFEST).is_file():
            snapshot[INTEGRITY_MANIFEST] = (folder / INTEGRITY_MANIFEST).read_bytes()
    except OSError as exc:
        raise PackageError(f"файл пакета не прочитан: {exc}") from exc
    integrity, sums = _check_integrity(folder, doc, snapshot, names)
    pkg = Package(folder, doc, family, integrity=integrity, sums=sums, snapshot=snapshot)
    if doc.get("levels"):
        pkg.load_deflection = _parse_csv(pkg.read_text("load_deflection.csv"))
        pkg.outer = _parse_csv(pkg.read_text("history_outer.csv"))
        pkg.inner = _parse_csv(pkg.read_text("history_inner.csv"))
        pkg.attempts = _parse_csv(pkg.read_text("attempts.csv"))
        pkg.check_fields()
    return pkg


def _check_integrity(folder: Path, doc: dict, snapshot: dict, names: list):
    """(INTEGRITY_VERIFIED, {name: SHA-256}) for a package of schema /2 whose record matches every byte; (INTEGRITY_LEGACY, None) for
    a genuine legacy package of schema /1; PackageError otherwise (see the module text: no downgrade, the trust boundary)."""
    manifest = folder / INTEGRITY_MANIFEST
    if doc["schema"] in LEGACY_SCHEMAS:
        traces = [k for k in ("integrity", "file_sha256") if k in doc] + ([INTEGRITY_MANIFEST] if manifest.exists() else [])
        if traces:
            raise PackageError(f"пакет схемы {doc['schema']} содержит признаки записи целостности ({', '.join(traces)}): это не "
                               "подлинный пакет без записи целостности, понижение проверки не допускается")
        return INTEGRITY_LEGACY, None
    expected = {"contract": INTEGRITY_CONTRACT, "manifest": INTEGRITY_MANIFEST, "algorithm": INTEGRITY_ALGORITHM}
    if doc.get("integrity") != expected:
        raise PackageError(f"result.json: запись целостности integrity отсутствует или неверна (ожидалось {expected}); пакет схемы "
                           f"{doc['schema']} без неё не открывается")
    if INTEGRITY_MANIFEST not in snapshot:
        raise PackageError(f"нет файла {INTEGRITY_MANIFEST}: пакет схемы {doc['schema']} без записи целостности не открывается")
    try:
        record = json.loads(snapshot[INTEGRITY_MANIFEST].decode("utf-8"))
    except ValueError as exc:
        raise PackageError(f"{INTEGRITY_MANIFEST} не прочитан: {exc}") from exc
    if not isinstance(record, dict) or record.get("contract") != INTEGRITY_CONTRACT or record.get("algorithm") != INTEGRITY_ALGORITHM \
            or record.get("package_schema") != doc["schema"]:
        raise PackageError(f"{INTEGRITY_MANIFEST}: контракт, алгоритм или схема пакета не совпадают с {INTEGRITY_CONTRACT}, "
                           f"{INTEGRITY_ALGORITHM}, {doc['schema']}")
    sums = record.get("files")
    want = sorted([RESULT, *names])
    if not isinstance(sums, dict) or sorted(sums) != want:
        raise PackageError(f"{INTEGRITY_MANIFEST}: список контрольных сумм не совпадает с result.json и файлами пакета")
    if not all(isinstance(v, str) and len(v) == 64 and set(v) <= _HEX for v in sums.values()):
        raise PackageError(f"{INTEGRITY_MANIFEST}: контрольная сумма записана не как SHA-256 (64 шестнадцатеричных символа)")
    changed = [name for name in [RESULT, *names] if hashlib.sha256(snapshot[name]).hexdigest() != sums[name]]
    if changed:
        raise PackageError(f"файлы пакета изменены или повреждены после сохранения (SHA-256 не совпадает): {', '.join(changed)}")
    return INTEGRITY_VERIFIED, dict(sums)


def display_values(pkg: Package, index, key):
    return pkg.fields(index)[key] * label_of(key)[3]


def figure_marks(view, lang):
    fam = view.pkg.family
    return (FIGURE_MARK[fam],) + ((DIAGNOSTIC_MARK.get(lang, DIAGNOSTIC_MARK["en"]),) if getattr(view, "diagnostic_only", False) else ())


def user_supplied(doc) -> list:
    return [k for k, v in (doc.get("numerical_policy") or {}).items() if isinstance(v, dict) and str(v.get("status", "")).startswith("USER_SUPPLIED")]


def policy_note(doc):
    users = user_supplied(doc)
    return ("критерии остановки: PROPOSED_RESEARCH" + (f" и USER_SUPPLIED ({', '.join(users)})" if users else "")
            + "; не квалификация")


class LevelView:
    """One level with the attributes read by the field and section figures."""

    def __init__(self, pkg: Package, index):
        lv = pkg.level(index)
        f = pkg.fields(index)
        self.pkg, self.level = pkg, lv
        self.x, self.y = f["x"], f["y"]
        self.w = f["w"]
        self.w_bar = f["w"]
        self.is_error = False
        self.is_demo = False
        self.diagnostic_only = not lv["accepted"]
        self.mark = None
        self.solver = SOLVER[pkg.family]
        self.origin = "kkvim"
        self.status = lv["status"]
        self.field_role = lv.get("role_of_field")
        self.s = lv["half_steps"]
        self.has_field = True
        self.request = SimpleNamespace(supports=pkg.boundary["label"], N=1, n_x=pkg.value("n_x"), n_y=pkg.value("n_y"), q=lv["q"], t=pkg.t)

    def extremum(self):
        i, j = np.unravel_index(int(np.argmax(np.abs(self.w))), self.w.shape)
        return {"i": int(i), "j": int(j)}


def identity(pkg: Package, index=None) -> str:
    inp = pkg.doc["input"]
    mat = (f"E = {pkg.value('E')!r} Pa, ν = {pkg.value('nu')!r}" if pkg.family == "R10" else
           f"σ_s = {pkg.value('sigma_s')!r} Pa, e_s = {pkg.value('e_s')!r}")
    base = (f"{pkg.family} {pkg.boundary['label']}, VIM-1 (N = 1); a = {pkg.value('a')!r} m, b = {pkg.value('b')!r} m, t = {pkg.t!r} m, {mat}; "
            f"сетка {inp['n_x']} × {inp['n_y']}")
    base += f"; {INTEGRITY_TEXT[pkg.integrity]}"
    if index is None:
        return base + f"; статус {pkg.doc['status']}"
    lv = pkg.level(index)
    return base + f"; уровень {index}, q̄ = {lv['q_bar']:.6g}, статус {lv['status']}"
