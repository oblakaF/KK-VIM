"""The independent two-dimensional finite-difference solution D2 of a CCCC run, computed in its own process. Qt-free.

The GUI does not import ``kkvim_reference``: ``D2Job`` starts ``python -I -m kkvim_d2_worker`` (a separate package that
imports only ``kkvim_reference.r5_cccc_d2`` and ``kkvim_reference.navier.flexural_rigidity``), sends it the physical
input of the plate and the grid as JSON and reads one JSON answer (contract ``kkvim-d2-worker/1``). The worker never
receives a KK-VIM field or result, and the KK-VIM result is never changed by it: the D2 record is kept next to the run
(``RunRecord.d2``).

D2 is an independent implementation of the SAME discrete problem as KK-VIM CCCC (D-049.1, D-049.8): a difference between
KK-VIM and D2 is the difference of the low-rank KK-VIM approximation from the full discrete solution on the same grid, not
an error of the continuous plate model, and agreement does not check the grid error.

SSSS (task KK-VIM-LIVE-LINEAR-COMPARISON-01): the same job machinery starts ``python -I -m kkvim_ssss_fd_worker`` (contract
``kkvim-ssss-fd-worker/1``), the full discrete solution omega_h of the accepted SSSS functional Pi_h (``kkvim_reference.
r4_spectral_control``) on the grid of the run. It is a DIFFERENT discretisation from D2 (D-049.1): the record carries its
``scheme`` ("SSSS_FULL_DISCRETE" or "CCCC_D2") and every title and detail is taken from the scheme, never mixed. SSSS keeps the
Navier reference (continuum) as well: KK-VIM - omega_h is the finite-N error, omega_h - Navier the discretisation error.

Record of this module (``d2_record``; plain dict, JSON-ready): ``state`` "pending" | "ok" | "out_of_scope" | "rejected" |
"error" | "failed" | "cancelled" | "not_run", ``reason``, and for "ok": the echoed ``inputs``, ``method``, ``source``,
``problem``, ``D`` (N·m), ``w_centre_m``, ``centre`` (i, j, x, y), ``beta_a`` (= w_c D/(q a^4)), ``alpha_short_side``
(= w_c D/(q l^4), l = min(a, b)), ``short_side_m``, ``w_max_abs_node``, ``e_D2_m``, ``refinement_steps``,
``corrections_m``, ``residual_max``, ``factor_nnz``, ``timing``, ``runtime``, ``versions``. The field is kept apart
(``field``: a read-only array, axis 0 = x, metres) and is written to its own CSV, never into the manifest.

Timing (``timing``): the worker's own timers (``import_s``, ``solve_s``, ``post_s``, ``worker_s``; see the worker package)
and two of this process: ``wall_s`` — from the start request of the worker process (``Popen``) to the moment its complete
answer was read (the reader thread records it), i.e. interpreter start, imports, computation, serialization and pipe
transfer; ``parse_s`` — reading the JSON answer in the GUI. Every value is one execution: an observation, not a ranking.
"""

import json
import math
import subprocess
import sys
import threading
import time

import numpy as np

WORKER_MODULE = "kkvim_d2_worker"
CONTRACT = "kkvim-d2-worker/1"
WORKERS = {"CCCC": (WORKER_MODULE, CONTRACT), "SSSS": ("kkvim_ssss_fd_worker", "kkvim-ssss-fd-worker/1")}
SCHEMES = {"CCCC": "CCCC_D2", "SSSS": "SSSS_FULL_DISCRETE"}
INPUT_KEYS = ("a", "b", "t", "E", "nu", "q")
GRID_KEYS = ("n_x", "n_y")
TIMEOUT = 900.0  # s; the largest allowed grid takes seconds; a hung worker is terminated and reported, never waited for
PENDING, OK, FAILED, CANCELLED, NOT_RUN = "pending", "ok", "failed", "cancelled", "not_run"
STATE_TEXT = {
    PENDING: "МКР D2 вычисляется в отдельном процессе",
    OK: "МКР D2 рассчитан",
    "out_of_scope": "МКР D2 не выполнялся: вне инженерного предела сетки",
    "rejected": "ввод не принят МКР D2",
    "error": "ошибка расчёта МКР D2",
    FAILED: "процесс МКР D2 не дал ответа",
    CANCELLED: "МКР D2 остановлен пользователем",
    NOT_RUN: "МКР D2 не выполнялся",
    "incompatible": "МКР D2 рассчитан для другой задачи: с этим расчётом не сравнивается",
}
INCOMPATIBLE = "incompatible"
TITLE = "МКР — двумерный (D2)"
TITLE_SSSS = "МКР — двумерный SSSS (полная дискретная задача Π_h)"
SHORT = {"CCCC": "МКР D2", "SSSS": "МКР SSSS"}
TIMER_TEXT = {  # the definitions shown next to every timing (the same in the GUI, report.html and the manifest)
    "kkvim_solver_s": "КК-ВИМ, вызов решателя: проверка ввода kkvim, вызов маршрута kkvim и копирование результата в "
                      "RunOutcome, внутри вычислительного процесса (time.perf_counter); без запуска процесса и импорта",
    "kkvim_import_s": "КК-ВИМ, импорт адаптера (kkvim, NumPy, SciPy) в вычислительном процессе",
    "kkvim_wall_s": "КК-ВИМ, полное время процесса: от запуска процесса до получения результата интерфейсом (опрос "
                    "каждые 0,2 с); включает запуск интерпретатора, импорт, расчёт и передачу",
    "d2_solve_s": "D2, вызов r5_cccc_d2.solve: поузловая сборка, LU-разложение SuperLU, первое решение и итерационное "
                  "уточнение (эталон не разделяет эти фазы), внутри процесса D2 (time.perf_counter)",
    "d2_import_s": "D2, импорт NumPy, SciPy и модулей эталона в процессе D2",
    "d2_post_s": "D2, поле, центр и α из решения и их преобразование в списки",
    "d2_worker_s": "D2, от входа в main процесса D2 до конца вычислений (без запуска интерпретатора, сериализации и передачи)",
    "d2_wall_s": "D2, полное время процесса: от запуска процесса до чтения полного ответа (поток чтения); включает запуск "
                 "интерпретатора, импорт, расчёт, сериализацию JSON и передачу",
    "d2_parse_s": "D2, чтение ответа JSON в интерфейсе",
}
TIMING_ROLE = ("Одно исполнение каждого метода: наблюдение, а не сравнение быстродействия алгоритмов. Границы таймеров "
               "КК-ВИМ и D2 разные (см. определения); D2 запускается после окончания процесса КК-ВИМ, поэтому их "
               "вычисления не шли одновременно.")


def supports_of(item) -> str:
    """"CCCC" or "SSSS" of a supports string, a request dict or a record (records of earlier versions are CCCC D2)."""
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        return item.get("supports") or (item.get("inputs") or {}).get("supports") or "CCCC"
    return getattr(item, "supports", "CCCC")


def title_of(item) -> str:
    """The title of the two-dimensional finite-difference reference of this supports / record."""
    return TITLE_SSSS if supports_of(item) == "SSSS" else TITLE


def state_text(state, item="CCCC") -> str:
    """STATE_TEXT with the short name of the scheme of ``item`` (``МКР D2`` for CCCC, ``МКР SSSS`` for SSSS)."""
    text = STATE_TEXT.get(state, STATE_TEXT[FAILED])
    return text.replace("МКР D2", SHORT.get(supports_of(item), "МКР D2"))


def worker_input(request) -> dict:
    """The worker request for the plate and grid of ``request`` (RunRequest, SI); the contract follows the supports."""
    _module, contract = WORKERS.get(request.supports, WORKERS["CCCC"])
    return {"contract": contract, "supports": request.supports, **{key: getattr(request, key) for key in INPUT_KEYS},
            **{key: getattr(request, key) for key in GRID_KEYS}}


def worker_command(supports: str = "CCCC") -> list:
    """The interpreter of this program with the worker module of ``supports``; -I: no current directory or user site."""
    return [sys.executable, "-I", "-m", WORKERS.get(supports, WORKERS["CCCC"])[0]]


def parse_output(text: str, sent: dict) -> dict:
    """The job record of the worker answer ``text`` for the request ``sent``; any defect gives state "failed"."""
    try:
        data = json.loads(text)
    except ValueError as exc:
        return {"state": FAILED, "reason": f"ответ процесса D2 не прочитан: {exc}", "inputs": sent}
    if not isinstance(data, dict) or data.get("contract") != sent.get("contract", CONTRACT):
        return {"state": FAILED, "reason": "ответ процесса D2 не соответствует контракту", "inputs": sent}
    if data.get("inputs") != sent:  # the answer must be for exactly these inputs (exact equality of the binary64 values)
        return {"state": FAILED, "reason": "процесс D2 ответил для других входных данных", "inputs": sent}
    if data.get("state") == OK:
        result = data.get("result") or {}
        field = result.get("field_m")
        shape = (sent["n_x"] + 1, sent["n_y"] + 1)
        if not isinstance(field, list) or np.shape(field) != shape:
            return {"state": FAILED, "reason": f"в ответе D2 нет поля размера {shape[0]} × {shape[1]}", "inputs": sent}
    return data


class D2Job:
    """One D2 computation in its own process; ``poll`` never blocks, ``terminate`` leaves no process behind."""

    def __init__(self, inputs: dict, command=None, clock=time.perf_counter, timeout=TIMEOUT):
        self.inputs = inputs
        self.clock, self.timeout = clock, timeout
        self.record = None
        self._answer = None
        self._t_answer = None
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.t0 = clock()
        self._process = subprocess.Popen(command or worker_command(supports_of(inputs)), stdin=subprocess.PIPE,
                                         stdout=subprocess.PIPE,
                                         stderr=subprocess.PIPE, creationflags=flags)
        payload = json.dumps(inputs).encode("utf-8")
        # communicate() in a thread: the answer (the field) exceeds the pipe buffer, so it is read while the worker writes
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
                self.record = {"state": FAILED, "reason": f"процесс D2 не ответил за {self.timeout:g} с и остановлен",
                               "inputs": self.inputs}
            return self.record
        out, err = self._answer or (b"", b"")
        if self._process.returncode != 0 or not out:
            tail = err.decode("utf-8", "replace").strip().splitlines()[-1:] or [f"код {self._process.returncode}"]
            self.record = {"state": FAILED, "reason": f"процесс D2 завершился без ответа: {tail[0]}", "inputs": self.inputs}
            return self.record
        t_parse = self.clock()
        record = parse_output(out.decode("utf-8"), self.inputs)
        t_parsed = self.clock()
        if record.get("state") == OK:
            record["timing"] = {**record.get("timing", {}), "wall_s": self._t_answer - self.t0, "parse_s": t_parsed - t_parse}
        self.record = record
        return self.record

    def terminate(self, timeout=5.0):
        """Stop the worker; True if no process is left."""
        if self._process.poll() is None:
            self._process.kill()
            try:
                self._process.wait(timeout)
            except subprocess.TimeoutExpired:
                return False
        return True


def pending_record(supports: str = "CCCC") -> dict:
    return {"state": PENDING, "reason": state_text(PENDING, supports), "supports": supports}


def not_run_record(reason: str, supports: str = "CCCC") -> dict:
    return {"state": NOT_RUN, "reason": f"{state_text(NOT_RUN, supports)}: {reason}", "supports": supports}


def cancelled_record(supports: str = "CCCC") -> dict:
    return {"state": CANCELLED, "reason": state_text(CANCELLED, supports) + "; значение не получено", "supports": supports}


def d2_record(job_record: dict, request) -> dict:
    """The D2 record of one run (``request``) from a job record; the field is a separate read-only array."""
    state = job_record.get("state")
    supports = request.supports
    if state != OK:
        reason = job_record.get("reason") or ""
        return {"state": state if state in STATE_TEXT else FAILED, "supports": supports,
                "reason": f"{state_text(state, supports)}: {reason}".rstrip(": ")}
    sent = job_record["inputs"]
    if any(sent[key] != getattr(request, key) for key in (*INPUT_KEYS, *GRID_KEYS)) or sent["supports"] != request.supports:
        return {"state": FAILED, "supports": supports,
                "reason": f"{SHORT.get(supports, 'МКР D2')} рассчитан для других входных данных"}
    res = job_record["result"]
    field = np.array(res["field_m"], dtype=float)
    field.setflags(write=False)
    h_x, h_y = request.a / request.n_x, request.b / request.n_y
    centre = res.get("centre")
    if centre is not None:  # the coordinates of the node, as the CCCC routes give them (i h_x, j h_y)
        centre = {**centre, "x": centre["i"] * h_x, "y": centre["j"] * h_y}
    record = {"state": OK, "reason": "", "inputs": sent, "method": job_record.get("method", ""),
              "source": job_record.get("source", ""), "problem": job_record.get("problem"), "D": job_record["D"],
              "w_centre_m": res.get("w_centre_m"), "centre": centre, "centre_reason": res.get("centre_reason", ""),
              "beta_a": res.get("beta_a"), "alpha_short_side": res.get("alpha_short_side"),
              "short_side_m": res.get("short_side_m"), "w_max_abs_node": res.get("w_max_abs_node"),
              "e_D2_m": res.get("e_D2_m"), "refinement_steps": res.get("refinement_steps"),
              "corrections_m": res.get("corrections_m"), "residual_max": res.get("residual_max"),
              "factor_nnz": res.get("factor_nnz"), "timing": job_record.get("timing", {}),
              "runtime": job_record.get("runtime", {}), "versions": job_record.get("versions", {}),
              "supports": supports, "scheme": job_record.get("scheme", SCHEMES.get(supports, "CCCC_D2")),
              "energy_J": res.get("energy_J"), "energy_nodal_J": res.get("energy_nodal_J"),
              "energy_relative_difference": res.get("energy_relative_difference"),
              "residual_max_rel": res.get("residual_max_rel"), "residual_max_abs_Pa": res.get("residual_max_abs_Pa")}
    record["field"] = field
    return record


def plain(record: dict | None) -> dict | None:
    """The record without the field array (JSON-ready: the manifest, smoke.json)."""
    if record is None:
        return None
    return {k: v for k, v in record.items() if k != "field"}


def compatibility_problem(record: dict | None, request) -> str:
    """Why ``record`` is not the two-dimensional FD reference of the run ``request`` ("" if it is; external audit HIGH-02).

    The record must be the scheme of the run's own supports (D2 for CCCC, the SSSS full-discrete Pi_h for SSSS; never one for
    the other), from the worker contract of that scheme, computed for exactly the same a, b, h, E, nu, q and the same grid
    (both are discretisations of the run's grid, D-049.1), and its own data must agree with its declared quantities: the
    field on that grid, the centre node (n_x/2, n_y/2) with w_centre_m the field value there (metres) and beta_a = w_c D/(q a^4)
    of the worker formula. Exact comparisons (no tolerance): every value is the one the worker returned for this input.
    A record that did not produce values (pending, failed, ...) is checked for its supports only."""
    if record is None:
        return ""
    supports = request.supports
    if supports not in SCHEMES:
        return f"для закрепления {supports} двумерного МКР нет"
    own = record.get("supports") or (record.get("inputs") or {}).get("supports")
    if own is not None and own != supports:
        return f"эталон рассчитан для закрепления {own}, а расчёт — {supports}"
    if record.get("state") != OK:
        return ""
    sent = record.get("inputs")
    if not isinstance(sent, dict):
        return "в записи эталона нет входных данных"
    if sent.get("supports") != supports or record.get("supports") != supports:
        return f"закрепление эталона {sent.get('supports')!r}, а расчёта {supports}"
    if sent.get("contract") != WORKERS[supports][1]:
        return f"контракт эталона {sent.get('contract')!r}, ожидался {WORKERS[supports][1]}"
    if record.get("scheme") != SCHEMES[supports]:
        return f"схема эталона {record.get('scheme')!r}, для {supports} — {SCHEMES[supports]}"
    wrong = [key for key in (*INPUT_KEYS, *GRID_KEYS) if sent.get(key) != getattr(request, key)]
    if wrong:
        return "эталон рассчитан для других входных данных или сетки (" + ", ".join(
            f"{key}: эталон {sent.get(key)!r}, расчёт {getattr(request, key)!r}" for key in wrong) + ")"
    field = record.get("field")
    shape = (request.n_x + 1, request.n_y + 1)
    if field is not None and np.shape(field) != shape:
        return f"поле эталона {np.shape(field)}, сетка расчёта {shape} узлов"
    w_c, centre = record.get("w_centre_m"), record.get("centre")
    if w_c is not None:
        if not isinstance(centre, dict) or (centre.get("i"), centre.get("j")) != (request.n_x // 2, request.n_y // 2):
            return f"узел центра эталона {centre!r} не совпадает с узлом (n_x/2, n_y/2) сетки расчёта"
        if field is not None and float(field[centre["i"], centre["j"]]) != w_c:
            return "w в центре эталона не равен значению его поля в узле центра"
        D = record.get("D")
        if record.get("beta_a") != w_c * D / (request.q * request.a ** 4):
            return "β_a эталона не равен w_c·D/(q·a⁴) по его же w_c и D"
    return ""


def checked(record: dict | None, request) -> dict | None:
    """``record`` if it is the FD reference of ``request`` (``compatibility_problem``), otherwise a record without values
    (state "incompatible") that states the reason: an incompatible reference is never compared."""
    problem = compatibility_problem(record, request)
    if not problem:
        return record
    return {"state": INCOMPATIBLE, "supports": request.supports,
            "reason": f"{state_text(INCOMPATIBLE, request.supports)} — {problem}"}


def field_difference(record: dict, outcome) -> dict | None:
    """max |w_KK-VIM − w_D2| over the nodes of the common grid (signed value at that node), or None.

    Only for an outcome whose field is a result (never a diagnostic field) on exactly the grid of the D2 record."""
    if record is None or record.get("state") != OK or outcome is None or not outcome.has_field or outcome.diagnostic_only:
        return None
    if compatibility_problem(record, outcome.request):
        return None
    w = np.asarray(outcome.w)
    if w.shape != record["field"].shape:
        return None
    diff = w - record["field"]
    k = int(np.argmax(np.abs(diff)))
    i, j = divmod(k, w.shape[1])
    scale = float(np.max(np.abs(record["field"])))
    value = float(diff[i, j])
    return {"i": i, "j": j, "x": float(outcome.x[i]), "y": float(outcome.y[j]), "delta_w_m": value,
            "relative_to_max_abs_d2": value / scale if scale and math.isfinite(scale) else None}


def detail_rows(record: dict) -> list:
    """(label, value) rows of the scheme of ``record`` that are not common to both schemes (tab, report, log)."""
    p = record.get("problem") or {}
    if supports_of(record) == "SSSS":
        return [("Схема", "полная дискретная задача Π_h SSSS (R4_NUMERICAL_SPEC 2.1) в базисе дискретного синус-"
                          f"преобразования; сетка {p.get('nx')}×{p.get('ny')}, {p.get('unknowns')} неизвестных"),
                ("Энергия Π_h(ω_h)", f"{record.get('energy_J')!r} J (спектральная формула); узловая сборка "
                                     f"{record.get('energy_nodal_J')!r} J, относительная разность "
                                     f"{record.get('energy_relative_difference')!r}"),
                ("Невязка D·Δ_h²w − q", f"max {record.get('residual_max_abs_Pa')!r} Pa; относительно масштаба округления "
                                        f"{record.get('residual_max_rel')!r} (проверка решения дискретных уравнений, "
                                        "не сеточной ошибки)")]
    return [("Схема", f"13-точечная схема CCCC с чётными фиктивными узлами; сетка {p.get('nx')}×{p.get('ny')}, "
                      f"{p.get('unknowns')} неизвестных; упорядочение {p.get('ordering')}; ненулевых в LU {record.get('factor_nnz')}"),
            ("Собственная оценка ошибки e_D2", f"{record.get('e_D2_m')!r} m (последняя поправка уточнения)"),
            ("Уточнение", f"{record.get('refinement_steps')} шагов; поправки, m: "
                          f"{', '.join(repr(v) for v in record.get('corrections_m') or [])}")]
