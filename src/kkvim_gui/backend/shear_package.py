"""Reading a saved R8/R9 package (``kkvim.cli.shear/1``; D-072) and the Kirchhoff package of a comparison. Qt-free; nothing is
recomputed: the fields are the arrays of ``fields.npz``, the history the rows of ``history.csv``.

``FieldView`` gives the result the attributes that the existing field, section and publication tools read from a linear outcome
(x, y, w, marks, identity), so they draw it without a second copy of their code. A package with a protective status ERROR_*
has no numerical result: it opens with its status and history only.
"""

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCHEMA = "kkvim.cli.shear/1"
NAMES = {"fsdt": ("R8 Уфлянд–Миндлин (FSDT)", "R8 Uflyand–Mindlin (FSDT)"), "tsdt": ("R9 Редди (TSDT)", "R9 Reddy (TSDT)")}
SHORT = {"fsdt": "R8", "tsdt": "R9"}
MARK = "RESEARCH_ONLY / NOT_QUALIFIED (D-072)"
MAX_HALFSTEPS_MARK = {"ru": "MAX_HALFSTEPS: критерии остановки не заданы", "en": "MAX_HALFSTEPS: stopping criteria not set"}
# The statuses are not changed (kkvim.shear.run.RESULT_STATUSES); their meaning is shown with them: MAX_HALFSTEPS is a fixed budget of
# s_max half-steps, not convergence; CONVERGED is reached only with stopping criteria typed by the user (USER_SUPPLIED; OD-C10 values
# are not approved), not an approved scientific qualification.
STATUS_NOTES = {
    "MAX_HALFSTEPS": {"ru": "MAX_HALFSTEPS — фиксированный бюджет s_max полушагов, не сходимость",
                      "en": "MAX_HALFSTEPS — fixed budget of s_max half-steps, not convergence"},
    "CONVERGED": {"ru": "CONVERGED — критерии остановки пользователя (USER_SUPPLIED), не утверждены; не квалификация",
                  "en": "CONVERGED — user-supplied stopping criteria (USER_SUPPLIED), not approved; not a qualification"},
}


def status_note(doc, lang="ru"):
    """The meaning of the result status of a package (None for a status without a note)."""
    note = STATUS_NOTES.get(doc.get("status"))
    return None if note is None or doc.get("result") is None else note.get(lang, note["en"])


DISCRETIZATION_MARK = {"ru": "оценка ошибки дискретизации (n, 2n)", "en": "discretization error estimate (n, 2n)"}


class PackageError(ValueError):
    pass


def figure_marks(view, lang):
    doc = view.pkg.doc
    marks = [f"{SHORT[doc['theory']]} · RESEARCH_ONLY / NOT_QUALIFIED"]
    if doc.get("result") is None:
        marks.append({"ru": f"ДИАГНОСТИКА: {doc['status']}, нет числового результата"}.get(lang, f"DIAGNOSTIC: {doc['status']}, no result"))
    if doc["status"] == "MAX_HALFSTEPS":
        marks.append(MAX_HALFSTEPS_MARK.get(lang, MAX_HALFSTEPS_MARK["en"]))
    if doc["status"] == "CONVERGED" and doc.get("result") is not None:
        marks.append(status_note(doc, lang))
    if "DISCRETIZATION_ERROR_ESTIMATE" in doc.get("warnings", []):
        marks.append(DISCRETIZATION_MARK.get(lang, DISCRETIZATION_MARK["en"]))
    if "OUT_OF_THEORY_RANGE" in doc.get("warnings", []):
        marks.append("OUT_OF_THEORY_RANGE")
    return tuple(marks)


def _number(text):
    if text is None or text == "":
        return math.nan
    if text in ("True", "False", "true", "false"):
        return text in ("True", "true")
    try:
        return float(text)
    except ValueError:
        return text


def read_csv(path: Path):
    with open(path, encoding="utf-8") as f:
        lines = [line for line in f if not line.startswith("#")]
    reader = csv.reader(lines)
    header = next(reader)
    return header, [[_number(v) for v in row] for row in reader]


def is_package(folder) -> bool:
    try:
        return json.loads((Path(folder) / "result.json").read_text(encoding="utf-8")).get("schema") == SCHEMA
    except (OSError, ValueError, AttributeError):
        return False


@dataclass
class Package:
    folder: Path
    doc: dict
    history_rows: list = field(default_factory=list)
    _fields: dict | None = None

    @property
    def theory(self):
        return self.doc["theory"]

    @property
    def has_result(self):
        return self.doc.get("result") is not None

    def value(self, key):
        v = self.doc["input"][key]
        return v["value"] if isinstance(v, dict) else v

    @property
    def t(self):
        return self.value("t")

    def fields(self) -> dict:
        if not self.has_result:
            raise PackageError(f"нет числового результата (статус {self.doc['status']})")
        if self._fields is None:
            with np.load(self.folder / "fields.npz") as z:
                self._fields = {k: np.array(z[k]) for k in z.files}
            nx, ny = self.value("nx"), self.value("ny")
            if self._fields["w"].shape != (nx + 1, ny + 1):
                raise PackageError(f"fields.npz: поле {self._fields['w'].shape}, ожидалось {(nx + 1, ny + 1)}")
        return self._fields

    def quantities(self):
        f = self.fields()
        return {k: q for k, q in QUANTITIES.items() if k in f or (k.endswith("_mid") and "profile_" + k[:-4] in f)}

    def values(self, key):
        f = self.fields()
        if key.endswith("_mid"):
            prof = f["profile_" + key[:-4]]
            return prof[..., prof.shape[-1] // 2]
        return f[key]


def load(folder) -> Package:
    folder = Path(folder)
    try:
        doc = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PackageError(f"result.json не прочитан: {exc}") from exc
    if doc.get("schema") != SCHEMA:
        raise PackageError(f"это не пакет R8/R9 (схема {doc.get('schema')!r}, ожидалась {SCHEMA})")
    missing = [name for name in doc.get("files", []) if not (folder / name).is_file()]
    if missing:
        raise PackageError(f"в папке нет файлов пакета: {', '.join(missing)}")
    if doc.get("result") is not None and not (folder / "fields.npz").is_file():
        raise PackageError("нет fields.npz при числовом результате")
    header, rows = read_csv(folder / "history.csv")
    return Package(folder, doc, [dict(zip(header, r)) for r in rows])


# key -> (name RU, name EN, stored unit, display unit, display factor)
QUANTITIES = {
    "w": ("Прогиб w", "Deflection w", "m", "mm", 1e3),
    "psi_x": ("Поворот ψx", "Rotation psi_x", "1", "мрад", 1e3),
    "psi_y": ("Поворот ψy", "Rotation psi_y", "1", "мрад", 1e3),
    "Mx": ("Момент Mx", "Moment Mx", "N·m/m", "Н·м/м", 1.0),
    "My": ("Момент My", "Moment My", "N·m/m", "Н·м/м", 1.0),
    "Mxy": ("Момент Mxy", "Moment Mxy", "N·m/m", "Н·м/м", 1.0),
    "Qx": ("Поперечная сила Qx", "Shear force Qx", "N/m", "Н/м", 1.0),
    "Qy": ("Поперечная сила Qy", "Shear force Qy", "N/m", "Н/м", 1.0),
    "Px": ("Момент высшего порядка Px", "Higher-order moment Px", "N·m", "Н·м", 1.0),
    "Py": ("Момент высшего порядка Py", "Higher-order moment Py", "N·m", "Н·м", 1.0),
    "Rx": ("Сила высшего порядка Rx", "Higher-order force Rx", "N·m", "Н·м", 1.0),
    "Ry": ("Сила высшего порядка Ry", "Higher-order force Ry", "N·m", "Н·м", 1.0),
    "sigma_x_bottom": ("Напряжение σx, низ z = +t/2", "Stress sigma_x, bottom", "Pa", "МПа", 1e-6),
    "sigma_y_bottom": ("Напряжение σy, низ z = +t/2", "Stress sigma_y, bottom", "Pa", "МПа", 1e-6),
    "tau_xy_bottom": ("Напряжение τxy, низ z = +t/2", "Stress tau_xy, bottom", "Pa", "МПа", 1e-6),
    "sigma_x_top": ("Напряжение σx, верх z = −t/2", "Stress sigma_x, top", "Pa", "МПа", 1e-6),
    "sigma_y_top": ("Напряжение σy, верх z = −t/2", "Stress sigma_y, top", "Pa", "МПа", 1e-6),
    "tau_xz_kinematic_mid": ("τxz при z = 0 (кинематика)", "tau_xz at z = 0 (kinematic)", "Pa", "МПа", 1e-6),
    "tau_xz_equilibrium_mid": ("τxz при z = 0 (равновесие 3D)", "tau_xz at z = 0 (3D equilibrium)", "Pa", "МПа", 1e-6),
    "tau_yz_kinematic_mid": ("τyz при z = 0 (кинематика)", "tau_yz at z = 0 (kinematic)", "Pa", "МПа", 1e-6),
    "tau_yz_equilibrium_mid": ("τyz при z = 0 (равновесие 3D)", "tau_yz at z = 0 (3D equilibrium)", "Pa", "МПа", 1e-6),
}
PROFILES = {  # through-thickness curves: key -> (name RU, name EN)
    "sigma_x": ("σx(z)", "sigma_x(z)"), "sigma_y": ("σy(z)", "sigma_y(z)"), "tau_xy": ("τxy(z)", "tau_xy(z)"),
    "tau_xz_kinematic": ("τxz(z), кинематика", "tau_xz(z), kinematic"), "tau_xz_equilibrium": ("τxz(z), равновесие 3D", "tau_xz(z), 3D equilibrium"),
    "tau_yz_kinematic": ("τyz(z), кинематика", "tau_yz(z), kinematic"), "tau_yz_equilibrium": ("τyz(z), равновесие 3D", "tau_yz(z), 3D equilibrium"),
}


def display_values(pkg: Package, key):
    return pkg.values(key) * QUANTITIES[key][4]


class FieldView:
    """The result with the attributes the linear figures read (see the module text)."""

    def __init__(self, pkg: Package):
        f = pkg.fields()
        doc = pkg.doc
        self.pkg = pkg
        self.x, self.y = f["x"], f["y"]
        self.w = f["w"]
        self.w_bar = f["w"]
        self.is_error = False
        self.is_demo = False
        self.diagnostic_only = False
        self.mark = None  # the linear catalog marks do not apply; R8/R9 figures carry ``figure_marks``
        self.solver = f"КК-ВИМ {SHORT[doc['theory']]}: N = {doc['input']['N']}"
        self.origin = "kkvim"
        self.status = doc["status"]
        self.field_role = "research"
        self.s = doc["s"]
        self.has_field = True
        self.request = SimpleNamespace(supports=doc["input"]["bc"], N=doc["input"]["N"], n_x=pkg.value("nx"), n_y=pkg.value("ny"),
                                       q=pkg.value("q"), t=pkg.t)

    def extremum(self):
        i, j = np.unravel_index(int(np.argmax(np.abs(self.w))), self.w.shape)
        return {"i": int(i), "j": int(j)}


def identity(pkg: Package) -> str:
    doc = pkg.doc
    k2 = f", κ² = {pkg.value('kappa2'):.6g}" if doc["theory"] == "fsdt" else ""
    return (f"{NAMES[doc['theory']][0]}, {doc['input']['bc']}, N = {doc['input']['N']}{k2}; a = {pkg.value('a')!r} m, "
            f"b = {pkg.value('b')!r} m, t = {pkg.t!r} m, E = {pkg.value('E')!r} Pa, ν = {pkg.value('nu')!r}, q = {pkg.value('q')!r} Pa; "
            f"сетка {pkg.value('nx')} × {pkg.value('ny')}; статус {doc['status']}, s = {doc['s']}")


def kirchhoff_field(folder):
    """(x, y, w, status, role) of an existing Kirchhoff package (``run`` SSSS or ``run-cccc-n1``): field.csv / field_research.csv /
    field_diagnostic.csv as written by those commands; ``role`` "accepted", "research" or "diagnostic" by the file name."""
    folder = Path(folder)
    doc = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    name = next((n for n in ("field.csv", "field_research.csv", "field_diagnostic.csv") if (folder / n).is_file()), None)
    if name is None:
        raise PackageError(f"в пакете Кирхгофа нет поля (статус {doc.get('status')})")
    header, rows = read_csv(folder / name)
    data = np.array(rows, dtype=float)
    nx, ny = int(data[:, 0].max()), int(data[:, 1].max())
    col = {h.split(" [")[0]: k for k, h in enumerate(header)}
    grid = np.zeros((nx + 1, ny + 1))
    grid[data[:, 0].astype(int), data[:, 1].astype(int)] = data[:, col["w"]]
    x = np.unique(data[:, col["x"]])
    y = np.unique(data[:, col["y"]])
    role = {"field.csv": "accepted", "field_research.csv": "research", "field_diagnostic.csv": "diagnostic"}[name]
    return {"x": x, "y": y, "w": grid, "status": doc.get("status"), "file": name, "schema": doc.get("schema"), "role": role}
