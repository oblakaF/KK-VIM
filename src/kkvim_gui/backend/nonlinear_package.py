"""Reading a saved R11 package (``kkvim.cli.r11_nonlinear/1``; D-071). Qt-free; no value is recomputed.

``load(folder)`` checks the schema and returns a ``Package``: the result document, the load–deflection rows, the outer and inner
histories, and the level fields read on demand (``Package.fields(level)``). ``LevelView`` gives one level the attributes that the
figures of the analysis window read from a linear outcome (x, y, w, marks, identity), so the existing field, section and
publication tools draw it without a second copy of their code. A level that is not accepted is diagnostic: its view says so.
"""

import csv
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCHEMA = "kkvim.cli.r11_nonlinear/1"
MARK = "RESEARCH / NOT_QUALIFIED (R11, D-071)"
FIGURE_MARK = "R11 · RESEARCH / NOT_QUALIFIED"
DIAGNOSTIC_MARK = {"ru": "ДИАГНОСТИКА: уровень не принят", "en": "DIAGNOSTIC: level not accepted"}


def figure_marks(view, lang):
    """The marks of an R11 figure: the research status always, DIAGNOSTIC for a level that is not accepted."""
    return (FIGURE_MARK,) + ((DIAGNOSTIC_MARK.get(lang, DIAGNOSTIC_MARK["en"]),) if getattr(view, "diagnostic_only", False) else ())
SOLVER = "КК-ВИМ R11: МППУ → N = 1"


def user_supplied(doc) -> list:
    """Names of the numerical-policy values typed by the user (status USER_SUPPLIED): user stopping criteria, not approved ones."""
    return [k for k, v in (doc.get("numerical_policy") or {}).items() if isinstance(v, dict) and str(v.get("status", "")).startswith("USER_SUPPLIED")]


def policy_note(doc, lang="ru"):
    """The meaning of STOP_CRITERIA_MET for this package: proposed (PROPOSED_6_2) and/or user (USER_SUPPLIED) criteria, never approved."""
    users = user_supplied(doc)
    if lang == "ru":
        return ("критерии остановки: предложенные PROPOSED_6_2" + (f" и заданные пользователем USER_SUPPLIED ({', '.join(users)})" if users else "")
                + "; не утверждены, не квалификация")
    return ("stopping criteria: proposed PROPOSED_6_2" + (f" and user-supplied USER_SUPPLIED ({', '.join(users)})" if users else "")
            + "; not approved, not a qualification")


class PackageError(ValueError):
    pass


def _number(text):
    if text is None or text == "":
        return math.nan
    if text in ("true", "false"):
        return text == "true"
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
    path = Path(folder) / "result.json"
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("schema") == SCHEMA
    except (OSError, ValueError, AttributeError):
        return False


@dataclass
class Package:
    folder: Path
    doc: dict
    load_deflection: tuple = ()
    outer: tuple = ()
    inner: tuple = ()
    _fields: dict = field(default_factory=dict)

    @property
    def levels(self):
        return self.doc["levels"]

    def level(self, index):
        return next(lv for lv in self.levels if lv["level"] == index)

    @property
    def field_levels(self):
        return [lv for lv in self.levels if lv.get("files")]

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
    def J0(self):
        return self.doc["derived"]["J0"]["value"]

    def fields(self, index) -> dict:
        """{name: (n_x+1, n_y+1) array} of the level (w, J, P, kx, ky, kxy, Mx, My, Mxy, e_i, stresses), plus x, y."""
        if index not in self._fields:
            lv = self.level(index)
            if not lv.get("files"):
                raise PackageError(f"у уровня {index} нет поля")
            header, rows = read_csv(self.folder / lv["files"]["nonlinear_fields"])
            data = np.array(rows, dtype=float)
            nx, ny = self.value("n_x"), self.value("n_y")
            if data.shape[0] != (nx + 1) * (ny + 1):
                raise PackageError(f"{lv['files']['nonlinear_fields']}: ожидалось {(nx + 1) * (ny + 1)} строк, получено {data.shape[0]}")
            out = {}
            for k, name in enumerate(header):
                key = name.split(" [")[0]
                out[key] = data[:, k].reshape(nx + 1, ny + 1)
            out["x"], out["y"] = out["x"][:, 0].copy(), out["y"][0, :].copy()
            self._fields[index] = out
        return self._fields[index]

    def history(self, which, index=None):
        """Rows (dicts) of history_outer or history_inner, of one level or all."""
        header, rows = which
        out = [dict(zip(header, r)) for r in rows]
        return [r for r in out if index is None or r["level"] == index]


def load(folder) -> Package:
    folder = Path(folder)
    try:
        doc = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise PackageError(f"result.json не прочитан: {exc}") from exc
    if doc.get("schema") != SCHEMA:
        raise PackageError(f"это не пакет R11 (схема {doc.get('schema')!r}, ожидалась {SCHEMA})")
    missing = [name for name in doc.get("files", []) if not (folder / name).is_file()]
    if missing:
        raise PackageError(f"в папке нет файлов пакета: {', '.join(missing)}")
    pkg = Package(folder, doc)
    if doc.get("levels"):
        pkg.load_deflection = read_csv(folder / "load_deflection.csv")
        pkg.outer = read_csv(folder / "history_outer.csv")
        pkg.inner = read_csv(folder / "history_inner.csv")
    return pkg


QUANTITIES = {  # key -> (name RU, name EN, unit stored, display unit, display factor)
    "w": ("Прогиб w", "Deflection w", "m", "mm", 1e3),
    "J": ("Жёсткость J", "Stiffness J", "N·m", "N·m", 1.0),
    "J_ratio": ("Отношение J/J₀", "Ratio J/J0", "1", "1", 1.0),
    "P": ("Инвариант кривизн P", "Curvature invariant P", "1/m^2", "1/m²", 1.0),
    "kx": ("Кривизна κx", "Curvature kx", "1/m", "1/m", 1.0),
    "ky": ("Кривизна κy", "Curvature ky", "1/m", "1/m", 1.0),
    "kxy": ("Кручение κxy", "Twist kxy", "1/m", "1/m", 1.0),
    "Mx": ("Момент Mx", "Moment Mx", "N", "N·m/m", 1.0),
    "My": ("Момент My", "Moment My", "N", "N·m/m", 1.0),
    "Mxy": ("Момент Mxy", "Moment Mxy", "N", "N·m/m", 1.0),
    "e_i": ("Интенсивность деформаций eᵢ (z = ±t/2)", "Strain intensity e_i (z = ±t/2)", "1", "1", 1.0),
    "sigma_i_bottom": ("Интенсивность напряжений σᵢ, низ", "Stress intensity σi, bottom", "Pa", "MPa", 1e-6),
    "sigma_x_bottom": ("Напряжение σx, низ", "Stress σx, bottom", "Pa", "MPa", 1e-6),
    "sigma_y_bottom": ("Напряжение σy, низ", "Stress σy, bottom", "Pa", "MPa", 1e-6),
    "tau_xy_bottom": ("Напряжение τxy, низ", "Stress τxy, bottom", "Pa", "MPa", 1e-6),
    "sigma_i_top": ("Интенсивность напряжений σᵢ, верх", "Stress intensity σi, top", "Pa", "MPa", 1e-6),
    "sigma_x_top": ("Напряжение σx, верх", "Stress σx, top", "Pa", "MPa", 1e-6),
    "sigma_y_top": ("Напряжение σy, верх", "Stress σy, top", "Pa", "MPa", 1e-6),
    "tau_xy_top": ("Напряжение τxy, верх", "Stress τxy, top", "Pa", "MPa", 1e-6),
}


def display_values(pkg: Package, index, key):
    """The stored values of ``key`` in its display unit (only a unit factor; J/J0 divides by the stored J_0)."""
    f = pkg.fields(index)
    if key == "J_ratio":
        return f["J"] / pkg.J0
    return f[key] * QUANTITIES[key][4]


class LevelView:
    """One level with the attributes the linear figures read (see the module text)."""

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
        self.mark = None  # the linear catalog marks do not apply; R11 figures carry ``figure_marks``
        self.solver = SOLVER
        self.origin = "kkvim"
        self.status = lv["status"]
        self.field_role = lv["role"]
        self.s = lv["half_steps"]
        self.has_field = True
        self.request = SimpleNamespace(supports="CCCC", N=1, n_x=pkg.value("n_x"), n_y=pkg.value("n_y"), q=lv["q"], t=pkg.t)

    def extremum(self):
        i, j = np.unravel_index(int(np.argmax(np.abs(self.w))), self.w.shape)
        return {"i": int(i), "j": int(j)}


def identity(pkg: Package, index=None) -> str:
    base = (f"R11 CCCC, N = 1, ILY-INC-EXP; a = {pkg.value('a')!r} m, b = {pkg.value('b')!r} m, t = {pkg.t!r} m, "
            f"σ_s = {pkg.value('sigma_s')!r} Pa, e_s = {pkg.value('e_s')!r}; сетка {pkg.value('n_x')} × {pkg.value('n_y')}")
    if index is None:
        return base + f"; статус {pkg.doc['status']}"
    lv = pkg.level(index)
    return base + f"; уровень {index}, q = {lv['q']!r} Pa, статус {lv['status']}"
