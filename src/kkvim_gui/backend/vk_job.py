"""R10 and R12 calculations in their own process (D-073, D-074). Qt-free; the GUI does not import kkvim here.

``VKJob`` starts the command of the model — ``python -I -m kkvim run-vk-n1`` (R10) or ``run-vk-ilyushin-n1`` (R12) with
``--out <folder> --progress`` — the same command as the command line, so a GUI and a CLI calculation are one computation and one
package. Progress lines ``KKVIM-PROGRESS {json}`` are read by reader threads. «Стоп» terminates the process and removes its hidden
partial folder (the behaviour and the post-completion rule of ``nonlinear_job.NonlinearJob``, reused here). ``ReferenceJob`` runs
the full 2D reference of a saved package (``kkvim_reference.vk_full2d`` / ``kkvim_reference.r12_full2d``) in its own process.
"""

import json
import math
import subprocess
import sys
import threading
import time
from pathlib import Path

from kkvim_gui.backend.nonlinear_job import (  # noqa: F401
    CANCELLED,
    FAILED,
    PROGRESS_PREFIX,
    REFUSED,
    SAVED,
    JobInputError,
    NonlinearJob,
)

COMMANDS = {"R10": "run-vk-n1", "R12": "run-vk-ilyushin-n1"}
REQUIRED = {"R10": ("a", "b", "t", "E", "nu"), "R12": ("a", "b", "t", "sigma_s", "e_s")}
FLAGS = {"a": "--a", "b": "--b", "t": "--t", "E": "--E", "nu": "--nu", "sigma_s": "--sigma-s", "e_s": "--e-s"}
OPTIONS = {"R10": ("tau_out", "tau_res", "tau_in", "n_max", "s_max", "m_diverging", "max_halvings"),
           "R12": ("tau_out", "tau_res", "tau_E", "j_floor", "eps_lim", "n_max", "s_max", "newton_max", "tau_in", "m_diverging",
                   "max_halvings", "n_z", "c_round", "tau_unl")}
INTEGER_OPTIONS = ("n_max", "s_max", "m_diverging", "max_halvings", "newton_max", "n_z")
REFERENCE = {"R10": ("kkvim_reference.vk_full2d", "kkvim-r10-full2d/1"), "R12": ("kkvim_reference.r12_full2d", "kkvim-r12-full2d/1")}


def check_inputs(inputs: dict) -> list:
    model = inputs.get("model")
    if model not in COMMANDS:
        return [f"модель {model!r}: нужна R10 или R12"]
    problems = []
    for key in REQUIRED[model]:
        v = inputs.get(key)
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
            problems.append(f"{key}: нужно конечное число")
    loads = inputs.get("q_bar_levels") if inputs.get("load_unit") == "q_bar" else inputs.get("q_levels")
    if not isinstance(loads, (list, tuple)) or not loads or not all(isinstance(q, (int, float)) and math.isfinite(q) for q in loads):
        problems.append("уровни нагрузки: нужен список конечных чисел")
    for key in ("n_x", "n_y"):
        if not isinstance(inputs.get(key), int) or isinstance(inputs.get(key), bool):
            problems.append(f"{key}: нужно целое число")
    if not inputs.get("bc"):
        problems.append("граничные условия не выбраны")
    for key, value in (inputs.get("policy") or {}).items():
        if key not in OPTIONS[model]:
            problems.append(f"{key}: не параметр модели {model}")
        elif not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            problems.append(f"{key}: нужно конечное число или пусто")
    return problems


def command(inputs: dict, out: Path, python=None) -> list:
    problems = check_inputs(inputs)
    if problems:
        raise JobInputError("; ".join(problems))
    model = inputs["model"]
    argv = [python or sys.executable, "-I", "-m", "kkvim", COMMANDS[model]]
    for key in REQUIRED[model]:
        argv += [FLAGS[key], repr(float(inputs[key]))]
    argv += ["--bc", inputs["bc"]]
    if inputs.get("load_unit") == "q_bar":
        argv += ["--q-bar", *[repr(float(q)) for q in inputs["q_bar_levels"]]]
    else:
        argv += ["--q", *[repr(float(q)) for q in inputs["q_levels"]]]
    argv += ["--nx", str(inputs["n_x"]), "--ny", str(inputs["n_y"]), "--out", str(out), "--progress"]
    for key in OPTIONS[model]:
        value = (inputs.get("policy") or {}).get(key)
        if value is not None:
            argv += [f"--{key.replace('_', '-')}", str(int(value)) if key in INTEGER_OPTIONS else repr(float(value))]
    if model == "R10" and inputs.get("linearisation") == "MMNK_LEVEL_START":
        argv += ["--linearisation", "MMNK_LEVEL_START"]
    return argv


class VKJob(NonlinearJob):
    """One R10 / R12 calculation in its own process (the polling and termination of ``NonlinearJob``)."""

    def __init__(self, inputs: dict, out, python=None, clock=time.perf_counter):  # noqa: D107 - the process start of NonlinearJob
        self.inputs = dict(inputs)
        self.model = inputs.get("model")
        self.out = Path(out)
        self.argv = command(self.inputs, self.out, python)
        self.clock = clock
        self.t0 = clock()
        self.events = []
        self._lines, self._errors = [], []
        self._lock = threading.Lock()
        self.record = None
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._process = subprocess.Popen(self.argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                         creationflags=flags, encoding="utf-8", errors="replace")
        self._readers = [threading.Thread(target=self._read, args=(self._process.stdout, True), daemon=True),
                         threading.Thread(target=self._read, args=(self._process.stderr, False), daemon=True)]
        for reader in self._readers:
            reader.start()


class ReferenceJob:
    """The full 2D reference of a saved R10 / R12 package in its own process; reads only the saved files, writes a JSON file."""

    def __init__(self, family, package_folder, out_file, python=None, clock=time.perf_counter):
        self.module, self.contract = REFERENCE[family]
        self.out_file = Path(out_file)
        self.t0, self.clock = clock(), clock
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.argv = [python or sys.executable, "-I", "-m", self.module, "--package", str(package_folder), "--out", str(self.out_file)]
        self._process = subprocess.Popen(self.argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                         creationflags=flags, encoding="utf-8", errors="replace")
        self.record = None

    @property
    def pid(self):
        return self._process.pid

    def poll(self):
        if self.record is not None:
            return self.record
        if self._process.poll() is None:
            return None
        _, stderr = self._process.communicate()
        try:
            data = json.loads(self.out_file.read_text(encoding="utf-8"))
            ok = self._process.returncode == 0 and data.get("contract") == self.contract
        except (OSError, ValueError):
            data, ok = None, False
        self.record = {"state": "ok" if ok else FAILED, "data": data if ok else None, "stderr": stderr, "wall_s": self.clock() - self.t0,
                       "file": str(self.out_file), "exit_code": self._process.returncode}
        return self.record

    def terminate(self, timeout=5.0):
        if self._process.poll() is None:
            self._process.kill()
            self._process.wait(timeout)
        if self.record is None:
            self.record = {"state": CANCELLED, "data": None, "stderr": "", "wall_s": self.clock() - self.t0, "file": str(self.out_file)}
        return self._process.poll() is not None
