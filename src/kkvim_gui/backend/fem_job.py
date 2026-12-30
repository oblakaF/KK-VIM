"""The live independent FEM (Morley triangle, scikit-fem) of a plate, computed in its own process. Qt-free.

The GUI does not import scikit-fem, ``kkvim_reference`` or the FEM worker: ``FEMJob`` starts ``python -I -m kkvim_fem_worker``
(a separate package importing only NumPy, SciPy and scikit-fem), sends it the physical input of the plate, the supports and
the FEM mesh (its OWN resolution m_x × m_y cells, independent of the finite-difference grid) as JSON and reads one JSON
answer (contract ``kkvim-fem-worker/1``). The worker never receives a KK-VIM or D2 field, matrix or result.

The FEM is a DIFFERENT discretization of the same Kirchhoff-Love plate model (D-015): a difference between KK-VIM and the
FEM mixes the low-rank approximation, the finite-difference grid error and the FEM mesh error; no agreement threshold is
approved and no difference is a verdict. A live FEM row is a calculation executed for these inputs; the stored Morley FEM
values of benchmarks_v1.json stay stored data with their own titles.

Record (``fem_record``; plain dict, JSON-ready except the arrays kept apart): ``state`` "pending" | "ok" | "out_of_scope" |
"rejected" | "error" | "failed" | "cancelled" | "not_run", ``reason``, and for "ok": ``inputs`` (echo), ``method``,
``source``, ``D``, ``mesh`` (counts, h; without the coordinates), ``boundary``, ``w_centre_m``, ``beta_a``, ``centre_reason``,
``w_max_abs_vertex``, ``element_extrema``, ``conventions``, ``units``, ``checks``, ``timing``, ``runtime``, ``versions``.
The arrays (``arrays``: vertex field, mesh p/t, element curvatures, moments, stresses, recovered vertex moments) are
read-only NumPy arrays, written to their own files, never into a manifest.

Timing: the worker's timers (``import_s``, ``mesh_s``, ``assemble_s``, ``solve_s``, ``post_s``, ``worker_s``) and two of
this process: ``wall_s`` — from the start request of the worker process (``Popen``) to the moment its complete answer was
read; ``parse_s`` — reading the JSON answer. One execution each: an observation, not a ranking.
"""

import csv
import hashlib
import io
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

WORKER_MODULE = "kkvim_fem_worker"
CONTRACT = "kkvim-fem-worker/1"
INPUT_KEYS = ("a", "b", "t", "E", "nu", "q")
MESH_KEYS = ("m_x", "m_y")
SUPPORTS = ("SSSS", "CCCC")
MESH_DEFAULT = 32
MESH_MIN, MESH_MAX = 2, 256
TIMEOUT = 900.0
PENDING, OK, FAILED, CANCELLED, NOT_RUN = "pending", "ok", "failed", "cancelled", "not_run"
STATE_TEXT = {
    PENDING: "МКЭ вычисляется в отдельном процессе",
    OK: "МКЭ рассчитан",
    "out_of_scope": "МКЭ не выполнялся: вне инженерного предела сетки",
    "rejected": "ввод не принят МКЭ",
    "error": "ошибка расчёта МКЭ",
    FAILED: "процесс МКЭ не дал ответа",
    CANCELLED: "МКЭ остановлен пользователем",
    NOT_RUN: "МКЭ не выполнялся",
    "incompatible": "МКЭ рассчитан для другой задачи: с этим расчётом не сравнивается",
}
INCOMPATIBLE = "incompatible"
TITLE = "МКЭ — элемент Морли (scikit-fem), рассчитан"
SHORT = "МКЭ Морли (рассчитан)"
STORED_TITLE = "МКЭ Морли — сохранённые данные (не рассчитывались)"
ROLE = ("Независимый МКЭ (D-015): другая дискретизация той же модели Кирхгофа — Лява (несогласованный треугольник Морли, "
        "scikit-fem 12.0.2, пример ex02); своя сетка m_x × m_y ячеек по два треугольника; граничные условия наложены на "
        "степени свободы Морли (w в вершинах, dw/dn в серединах рёбер), а не поточечно. Разность с КК-ВИМ — наблюдение, "
        "порога согласия нет.")
ELEMENT_NOTE = ("Моменты и напряжения МКЭ — постоянные в каждом треугольнике (кривизна квадратичного w Морли); значения в "
                "вершинах — восстановленные (среднее по площади соседних треугольников), это постобработка, не неизвестные МКЭ.")
TIMER_TEXT = {
    "fem_import_s": "МКЭ, импорт NumPy, SciPy и scikit-fem в процессе МКЭ",
    "fem_mesh_s": "МКЭ, построение сетки и базиса Морли",
    "fem_assemble_s": "МКЭ, сборка матрицы жёсткости и вектора нагрузки",
    "fem_solve_s": "МКЭ, граничные степени свободы, конденсация и прямое разреженное решение (spsolve)",
    "fem_post_s": "МКЭ, невязка, поле в вершинах, кривизны, моменты, напряжения, проверки и преобразование в списки",
    "fem_worker_s": "МКЭ, от входа в main процесса МКЭ до конца вычислений (без запуска интерпретатора и передачи)",
    "fem_wall_s": "МКЭ, полное время процесса: от запуска процесса до чтения полного ответа; включает запуск "
                  "интерпретатора, импорт, расчёт, сериализацию JSON и передачу",
    "fem_parse_s": "МКЭ, чтение ответа JSON в интерфейсе",
}
ELEMENT_KEYS = ("kxx", "kyy", "kxy", "Mx", "My", "Mxy", "sigma_x_bottom", "sigma_y_bottom", "tau_xy_bottom", "area_m2", "cx", "cy")
RECOVERED_KEYS = ("Mx", "My", "Mxy")
PACKAGE_FORMAT = "kkvim-fem-package/1"


def worker_input(supports, plate: dict, q: float, m_x: int, m_y: int) -> dict:
    """The worker request (SI): plate = {"a", "b", "t", "E", "nu"}."""
    return {"contract": CONTRACT, "supports": supports, **{k: float(plate[k]) for k in INPUT_KEYS if k != "q"},
            "q": float(q), "m_x": int(m_x), "m_y": int(m_y)}


def request_input(request, m_x: int, m_y: int) -> dict:
    """The worker request for the plate and load of a solver request (RunRequest) with the FEM mesh m_x × m_y."""
    return worker_input(request.supports, {k: getattr(request, k) for k in INPUT_KEYS if k != "q"}, request.q, m_x, m_y)


def worker_command() -> list:
    return [sys.executable, "-I", "-m", WORKER_MODULE]


def parse_output(text: str, sent: dict) -> dict:
    """The job record of the worker answer ``text`` for the request ``sent``; any defect gives state "failed"."""
    try:
        data = json.loads(text)
    except ValueError as exc:
        return {"state": FAILED, "reason": f"ответ процесса МКЭ не прочитан: {exc}", "inputs": sent}
    if not isinstance(data, dict) or data.get("contract") != CONTRACT:
        return {"state": FAILED, "reason": "ответ процесса МКЭ не соответствует контракту", "inputs": sent}
    if data.get("inputs") != sent:
        return {"state": FAILED, "reason": "процесс МКЭ ответил для других входных данных", "inputs": sent}
    if data.get("state") == OK:
        field = (data.get("result") or {}).get("field_m")
        shape = (sent["m_x"] + 1, sent["m_y"] + 1)
        if not isinstance(field, list) or np.shape(field) != shape:
            return {"state": FAILED, "reason": f"в ответе МКЭ нет поля размера {shape[0]} × {shape[1]}", "inputs": sent}
    return data


class FEMJob:
    """One FEM computation in its own process; ``poll`` never blocks, ``terminate`` leaves no process behind."""

    def __init__(self, inputs: dict, command=None, clock=time.perf_counter, timeout=TIMEOUT):
        self.inputs = inputs
        self.clock, self.timeout = clock, timeout
        self.record = None
        self._answer = None
        self._t_answer = None
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.t0 = clock()
        self._process = subprocess.Popen(command or worker_command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE, creationflags=flags)
        payload = json.dumps(inputs).encode("utf-8")
        self._reader = threading.Thread(target=self._communicate, args=(payload,), daemon=True)
        self._reader.start()

    def _communicate(self, payload):
        try:
            self._answer = self._process.communicate(payload)
        except (OSError, ValueError) as exc:
            self._answer = (b"", str(exc).encode("utf-8", "replace"))
        self._t_answer = self.clock()

    @property
    def pid(self):
        return self._process.pid

    def poll(self):
        """The job record, or None while the worker is still computing."""
        if self.record is not None:
            return self.record
        if self._reader.is_alive():
            if self.clock() - self.t0 > self.timeout:
                self.terminate()
                self.record = {"state": FAILED, "reason": f"процесс МКЭ не ответил за {self.timeout:g} с и остановлен",
                               "inputs": self.inputs}
            return self.record
        out, err = self._answer or (b"", b"")
        if self._process.returncode != 0 or not out:
            tail = err.decode("utf-8", "replace").strip().splitlines()[-1:] or [f"код {self._process.returncode}"]
            self.record = {"state": FAILED, "reason": f"процесс МКЭ завершился без ответа: {tail[0]}", "inputs": self.inputs}
            return self.record
        t_parse = self.clock()
        record = parse_output(out.decode("utf-8"), self.inputs)
        t_parsed = self.clock()
        if record.get("state") == OK:
            record["timing"] = {**record.get("timing", {}), "wall_s": self._t_answer - self.t0, "parse_s": t_parsed - t_parse}
        self.record = record
        return self.record

    def terminate(self, timeout=5.0):
        if self._process.poll() is None:
            self._process.kill()
            try:
                self._process.wait(timeout)
            except subprocess.TimeoutExpired:
                return False
        return True


def pending_record(inputs=None) -> dict:
    return {"state": PENDING, "reason": STATE_TEXT[PENDING], "inputs": inputs}


def not_run_record(reason: str) -> dict:
    return {"state": NOT_RUN, "reason": f"{STATE_TEXT[NOT_RUN]}: {reason}"}


def cancelled_record(inputs=None) -> dict:
    return {"state": CANCELLED, "reason": STATE_TEXT[CANCELLED] + "; значение не получено", "inputs": inputs}


def _ro(values):
    a = np.array(values, dtype=float)
    a.setflags(write=False)
    return a


def fem_record(job_record: dict) -> dict:
    """The FEM record from a job record; the arrays are kept apart (``arrays``)."""
    state = job_record.get("state")
    if state != OK:
        reason = job_record.get("reason") or ""
        return {"state": state if state in STATE_TEXT else FAILED, "inputs": job_record.get("inputs"),
                "reason": f"{STATE_TEXT.get(state, STATE_TEXT[FAILED])}: {reason}".rstrip(": ")}
    res, mesh = job_record["result"], job_record["mesh"]
    arrays = {"field": _ro(res["field_m"]), "p": _ro(mesh["p"]), "t": np.array(mesh["t"], dtype=np.int64)}
    arrays["t"].setflags(write=False)
    for key in ELEMENT_KEYS:
        arrays["element_" + key] = _ro(res["element"][key])
    for key in RECOVERED_KEYS:
        arrays["recovered_" + key] = _ro(res["recovered"][key])
    return {"state": OK, "reason": "", "inputs": job_record["inputs"], "method": job_record.get("method", ""),
            "source": job_record.get("source", ""), "D": job_record["D"],
            "mesh": {k: v for k, v in mesh.items() if k not in ("p", "t")}, "boundary": job_record.get("boundary"),
            "w_centre_m": res.get("w_centre_m"), "beta_a": res.get("beta_a"), "beta_reason": res.get("beta_reason", ""),
            "centre_reason": res.get("centre_reason", ""),
            "w_max_abs_vertex": res.get("w_max_abs_vertex"), "element_extrema": res.get("element_extrema"),
            "element_role": res["element"]["role"], "recovered_role": res["recovered"]["role"],
            "conventions": res.get("conventions"), "units": res.get("units"), "checks": job_record.get("checks"),
            "timing": job_record.get("timing", {}), "runtime": job_record.get("runtime", {}),
            "versions": job_record.get("versions", {}), "arrays": arrays}


def compatibility_problem(record: dict | None, supports: str, plate: dict, q: float) -> str:
    """Why the live FEM ``record`` is not the reference of a run with ``supports``, ``plate`` (a, b, t, E, nu) and load ``q``
    ("" if it is; external audit HIGH-02). Exact comparison of the inputs the worker received; the Morley mesh m_x x m_y is
    its own discretisation and is not required to match the grid of the run. A record without inputs states nothing."""
    inputs = (record or {}).get("inputs")
    if record is None or not isinstance(inputs, dict):
        return "" if record is None or record.get("state") != OK else "в записи МКЭ нет входных данных"
    if record.get("state") == OK and inputs.get("contract") != CONTRACT:
        return f"контракт МКЭ {inputs.get('contract')!r}, ожидался {CONTRACT}"
    if inputs.get("supports") != supports:
        return f"{STATE_TEXT['incompatible']} — МКЭ для закрепления {inputs.get('supports')}, а расчёт — {supports}"
    wrong = [key for key in INPUT_KEYS if inputs.get(key) != (q if key == "q" else plate.get(key))]
    if wrong:
        return f"{STATE_TEXT['incompatible']} — другие входные данные: " + ", ".join(
            f"{key}: МКЭ {inputs.get(key)!r}, расчёт {q if key == 'q' else plate.get(key)!r}" for key in wrong)
    return ""


def plain(record: dict | None) -> dict | None:
    """The record without the arrays (JSON-ready)."""
    if record is None:
        return None
    return {k: v for k, v in record.items() if k != "arrays"}


def timers(record: dict) -> dict:
    """{"fem_<timer>_s": seconds} of an OK record."""
    return {f"fem_{k}": v for k, v in (record.get("timing") or {}).items()}


def sections(record: dict) -> dict:
    """w along y = b/2 and x = a/2 from the VERTEX DOFs (exact mesh lines for even m_x, m_y), or None for an odd count."""
    field, inputs = record["arrays"]["field"], record["inputs"]
    m_x, m_y = inputs["m_x"], inputs["m_y"]
    out = {}
    if m_y % 2 == 0:
        out["y=b/2"] = (np.linspace(0.0, inputs["a"], m_x + 1), field[:, m_y // 2])
    if m_x % 2 == 0:
        out["x=a/2"] = (np.linspace(0.0, inputs["b"], m_y + 1), field[m_x // 2, :])
    return out


# ------------------------------------------------------------------------------------------------ package (save / reopen)
def _csv(rows, header):
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    return buf.getvalue()


def save_package(record: dict, folder) -> Path:
    """Write an OK record as a folder: manifest.json (no arrays), arrays.npz and readable CSV files; returns the folder."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    arrays = record["arrays"]
    np.savez(folder / "arrays.npz", **arrays)
    inputs = record["inputs"]
    xs = np.linspace(0.0, inputs["a"], inputs["m_x"] + 1)
    ys = np.linspace(0.0, inputs["b"], inputs["m_y"] + 1)
    field = arrays["field"]
    (folder / "w_vertex.csv").write_text(_csv([(repr(float(xs[i])), repr(float(ys[j])), repr(float(field[i, j])))
                                               for i in range(len(xs)) for j in range(len(ys))], ("x_m", "y_m", "w_m")),
                                         encoding="utf-8")
    keys = ("cx", "cy", "area_m2", "Mx", "My", "Mxy", "sigma_x_bottom", "sigma_y_bottom", "tau_xy_bottom")
    cols = [arrays["element_" + k] for k in keys]
    (folder / "element_values.csv").write_text(
        "# " + record["element_role"] + "\n" + _csv([[repr(float(c[e])) for c in cols] for e in range(len(cols[0]))],
                                                    ("cx_m", "cy_m", "area_m2", "Mx_Nm_per_m", "My_Nm_per_m", "Mxy_Nm_per_m",
                                                     "sigma_x_bottom_Pa", "sigma_y_bottom_Pa", "tau_xy_bottom_Pa")),
        encoding="utf-8")
    files = {}
    for name in ("arrays.npz", "w_vertex.csv", "element_values.csv"):
        files[name] = hashlib.sha256((folder / name).read_bytes()).hexdigest()
    manifest = {"format": PACKAGE_FORMAT, "record": plain(record), "files_sha256": files,
                "role": ROLE, "element_note": ELEMENT_NOTE, "data_origin": "kkvim_fem_worker (executed)",
                "saved": time.strftime("%Y-%m-%d %H:%M:%S")}
    (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    return folder


def is_package(folder) -> bool:
    path = Path(folder) / "manifest.json"
    if not path.is_file():
        return False
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("format") == PACKAGE_FORMAT
    except (OSError, ValueError, AttributeError):
        return False


class PackageError(ValueError):
    pass


PACKAGE_FILES = ("arrays.npz", "w_vertex.csv", "element_values.csv")  # every package of kkvim-fem-package/1 lists all three
ARRAY_KEYS = ("field", "p", "t") + tuple("element_" + k for k in ELEMENT_KEYS) + tuple("recovered_" + k for k in RECOVERED_KEYS)


def _rigidity(E, t, nu):
    """D = E t^3 / (12 (1 - nu^2)), the same expression as the worker (the GUI never imports the worker)."""
    return E * t ** 3 / (12.0 * (1.0 - nu ** 2))


def _check_consistency(record, arrays):
    """The values saved in manifest.json against arrays.npz and the inputs: the copies must be identical (the same
    float64 values, the same arithmetic as the worker), so a changed value is refused. No tolerance is involved."""
    inputs = record.get("inputs") or {}
    try:
        a, t, E, nu, q = (float(inputs[k]) for k in ("a", "t", "E", "nu", "q"))
        m_x, m_y = int(inputs["m_x"]), int(inputs["m_y"])
    except (KeyError, TypeError, ValueError):
        raise PackageError("входные данные пакета неполны") from None
    field = arrays["field"]
    if field.shape != (m_x + 1, m_y + 1):
        raise PackageError(f"поле {field.shape} не соответствует сетке {m_x} × {m_y}")
    if arrays["p"].ndim != 2 or arrays["p"].shape[0] != 2 or arrays["t"].ndim != 2 or arrays["t"].shape[0] != 3:
        raise PackageError("сетка пакета повреждена")
    ne = arrays["t"].shape[1]
    if any(arrays["element_" + k].shape != (ne,) for k in ELEMENT_KEYS):
        raise PackageError("число элементных значений не равно числу треугольников")
    if record.get("D") != _rigidity(E, t, nu):
        raise PackageError("D в manifest.json не соответствует E, t, ν пакета")
    w_c = record.get("w_centre_m")
    expected = float(field[m_x // 2, m_y // 2]) if m_x % 2 == 0 and m_y % 2 == 0 else None
    if w_c != expected or (w_c is not None and not np.isfinite(w_c)):
        raise PackageError("w в центре (manifest.json) не совпадает с полем arrays.npz")
    beta = record.get("beta_a")
    beta_expected = None if w_c is None or q == 0 else w_c * record["D"] / (q * a ** 4)
    if beta != beta_expected:
        raise PackageError("β в manifest.json не соответствует w в центре и входным данным")
    finite = field[np.isfinite(field)]
    wmax = record.get("w_max_abs_vertex") or {}
    if finite.size == 0 or wmax.get("w_m") is None or abs(wmax["w_m"]) != float(np.abs(finite).max()):
        raise PackageError("max |w| (manifest.json) не совпадает с полем arrays.npz")
    for name, ext in (record.get("element_extrema") or {}).items():
        values = arrays.get("element_" + name)
        k = ext.get("index") if isinstance(ext, dict) else None
        if (values is None or not isinstance(k, int) or not 0 <= k < values.size or ext.get("value") != float(values[k])
                or abs(ext["value"]) != float(np.abs(values).max())):
            raise PackageError(f"экстремум {name} (manifest.json) не совпадает с элементными значениями arrays.npz")


def load_package(folder) -> dict:
    """The record of a saved FEM package (values read from the files, never recomputed), checked before it is returned.

    - the manifest must list the SHA-256 of every file of the package (``PACKAGE_FILES``); a missing or partial list is
      refused (never skipped), and every listed file must have its digest;
    - arrays.npz must hold exactly the arrays of a record; the values kept in manifest.json (D, w in the centre, β, max |w|,
      element extrema) must be the same as the arrays and the inputs give (``_check_consistency``).
    Only one package format exists (kkvim-fem-package/1, always saved with the three digests), so every saved package
    still opens. The digests detect an accidental change and a damaged file. They are ordinary hashes kept in the same
    folder, not a signature: a deliberate change of the files together with the manifest is not detected, and no
    authenticity is claimed."""
    folder = Path(folder)
    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except ValueError:
        raise PackageError("manifest.json не прочитан (файл повреждён)") from None
    if not isinstance(manifest, dict) or manifest.get("format") != PACKAGE_FORMAT:
        raise PackageError("папка не является пакетом МКЭ")
    digests = manifest.get("files_sha256")
    if not isinstance(digests, dict) or sorted(digests) != sorted(PACKAGE_FILES):
        raise PackageError("в manifest.json нет контрольных сумм всех файлов пакета (" + ", ".join(PACKAGE_FILES) + ")")
    for name in PACKAGE_FILES:
        path = folder / name
        if not path.is_file():
            raise PackageError(f"нет файла {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digests[name]:
            raise PackageError(f"файл {name} изменён после сохранения")
    if not isinstance(manifest.get("record"), dict):
        raise PackageError("в manifest.json нет записи расчёта")
    record = dict(manifest["record"])
    if record.get("state") != OK:
        raise PackageError("пакет не содержит выполненного расчёта МКЭ")
    with np.load(folder / "arrays.npz", allow_pickle=False) as data:
        if sorted(data.files) != sorted(ARRAY_KEYS):
            raise PackageError("состав arrays.npz не соответствует пакету МКЭ")
        arrays = {k: np.array(data[k]) for k in data.files}
    _check_consistency(record, arrays)
    for a in arrays.values():
        a.setflags(write=False)
    record["arrays"] = arrays
    record["saved_from"] = str(folder)
    return record


# ------------------------------------------------------------------------------------------------ stored data (benchmarks_v1.json)
def stored_references(inputs: dict) -> list:
    """Stored benchmark values for EXACTLY these inputs (benchmarks_v1.json match rule: equal SI values; the stored FEM and D2
    also need the stored grid n = m_x = m_y): [(kind, title, w_centre_m, beta)]. Stored data, never computed here."""
    from kkvim_gui.backend import benchmarks

    try:
        payload = benchmarks.load()
    except benchmarks.BenchmarkDataError:
        return []
    ref = payload["inputs"]
    if any(inputs[k] != ref[k] for k in ("a", "t", "E", "nu", "q")):
        return []
    scale = ref["q"] * ref["a"] ** 4 / ref["D"]  # w = beta q a^4 / D with the stored D
    out = []
    if inputs["supports"] == "CCCC":
        for case in payload["cccc"]:
            if case["b"] != inputs["b"]:
                continue
            out.append(("published", "Taylor, Govindjee 2002 (опубликовано; сохранённые данные)", case["published"]["beta"] * scale,
                        case["published"]["beta"]))
            for g in case["grids"]:
                if g["n_x"] == inputs["m_x"] and g["n_y"] == inputs["m_y"]:
                    out.append(("FEM_stored", STORED_TITLE + f", {g['n_x']}×{g['n_y']}", g["FEM"]["w_centre_m"], g["FEM"]["beta"]))
    else:
        for case in payload["ssss"]:
            if case["b"] == inputs["b"]:
                out.append(("navier_stored", "Навье (сохранённое значение)", case["navier"]["w_centre_m"], case["navier"]["beta"]))
    return out
