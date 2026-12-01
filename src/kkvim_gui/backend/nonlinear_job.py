"""The R11 nonlinear calculation (D-071) in its own process. Qt-free; the GUI does not import kkvim here.

``NonlinearJob`` starts ``python -I -m kkvim run-nonlinear-cccc-n1 ... --out <folder> --progress`` — the same command as the
command line, so a GUI calculation and a CLI calculation are one computation and one saved package. The process prints one line
``KKVIM-PROGRESS {json}`` after every outer MPPU step and every load level; they are read by a reader thread and shown as the
progress of the run. Nothing is computed in the GUI process: the results are read from the saved package (``nonlinear_package``).

«Стоп» terminates the process (the solver has no cooperative cancellation point); the hidden partial folder of the command
(``.<name>.kkvim-partial-*``) is removed, and no result folder exists after a stop during the calculation; a stop after the end of
the command keeps its actual completion state (R11-N1, see ``terminate``). The record of a finished job:
``state`` "saved" (the folder holds a package; ``exit_code`` 0 all levels STOP_CRITERIA_MET, 6 a protective stop, 3 a non-finite
value at a level), "refused" (the command refused the input: no folder), "failed" (the process ended without a package),
"cancelled"; ``stderr`` and ``stdout`` texts; ``events`` — every progress event.
"""

import json
import math
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

COMMAND = "run-nonlinear-cccc-n1"
PROGRESS_PREFIX = "KKVIM-PROGRESS "
SAVED, REFUSED, FAILED, CANCELLED, RUNNING = "saved", "refused", "failed", "cancelled", "running"
OPTIONS = ("tau_out", "rho_max", "n_max", "s_max", "tau_res", "tau_J", "m_diverging", "j_floor", "eps_lim", "tau_P", "unloading_noise", "c_R")
INTEGER_OPTIONS = ("n_max", "s_max", "m_diverging")
REQUIRED = ("a", "b", "t", "sigma_s", "e_s")


class JobInputError(ValueError):
    """The GUI input cannot be passed to the command (not numbers); the command checks everything else itself."""


def check_inputs(inputs: dict) -> list:
    """Problems of the form that are not the business of the solver: missing or non-numeric fields. kkvim checks the rest."""
    problems = []
    for key in REQUIRED:
        value = inputs.get(key)
        if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
            problems.append(f"{key}: нужно конечное число")
    loads = inputs.get("q_levels")
    if not isinstance(loads, (list, tuple)) or not loads or not all(isinstance(q, (int, float)) and math.isfinite(q) for q in loads):
        problems.append("уровни нагрузки: нужен список конечных чисел")
    for key in ("n_x", "n_y"):
        if not isinstance(inputs.get(key), int) or isinstance(inputs.get(key), bool):
            problems.append(f"{key}: нужно целое число")
    for key in OPTIONS:
        value = (inputs.get("policy") or {}).get(key)
        if value is not None and (not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value)):
            problems.append(f"{key}: нужно конечное число или пусто")
    return problems


def command(inputs: dict, out: Path, python=None) -> list:
    problems = check_inputs(inputs)
    if problems:
        raise JobInputError("; ".join(problems))
    argv = [python or sys.executable, "-I", "-m", "kkvim", COMMAND]
    for key, flag in (("a", "--a"), ("b", "--b"), ("t", "--t"), ("sigma_s", "--sigma-s"), ("e_s", "--e-s")):
        argv += [flag, repr(float(inputs[key]))]
    argv += ["--q", *[repr(float(q)) for q in inputs["q_levels"]]]
    argv += ["--nx", str(inputs["n_x"]), "--ny", str(inputs["n_y"]), "--out", str(out), "--progress"]
    policy = inputs.get("policy") or {}
    for key in OPTIONS:
        value = policy.get(key)
        if value is not None:
            argv += [f"--{key.replace('_', '-')}", str(int(value)) if key in INTEGER_OPTIONS else repr(float(value))]
    if inputs.get("elastic_restart"):
        argv.append("--elastic-restart")
    if inputs.get("relaxation"):
        argv.append("--relaxation")
    return argv


class NonlinearJob:
    """One R11 calculation in its own process; ``poll`` never blocks, ``terminate`` leaves no process and no partial folder."""

    def __init__(self, inputs: dict, out, python=None, clock=time.perf_counter):
        self.inputs = dict(inputs)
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

    @property
    def pid(self):
        return self._process.pid

    def _read(self, stream, is_stdout):
        for line in stream:
            line = line.rstrip("\n")
            with self._lock:
                if is_stdout and line.startswith(PROGRESS_PREFIX):
                    try:
                        self.events.append(json.loads(line[len(PROGRESS_PREFIX):]))
                    except ValueError:
                        self._lines.append(line)
                elif is_stdout:
                    self._lines.append(line)
                else:
                    self._errors.append(line)

    def last_event(self):
        with self._lock:
            return self.events[-1] if self.events else None

    def elapsed(self):
        return self.clock() - self.t0

    def poll(self):
        """None while the process runs, then the record (see the module text)."""
        if self.record is not None:
            return self.record
        code = self._process.poll()
        if code is None:
            return None
        for reader in self._readers:
            reader.join(timeout=5)
        with self._lock:
            stdout, stderr = "\n".join(self._lines), "\n".join(self._errors)
            events = list(self.events)
        saved = (self.out / "result.json").is_file()
        state = SAVED if saved else (REFUSED if code in (2, 3) else FAILED)
        self.record = {"state": state, "exit_code": code, "folder": str(self.out) if saved else None, "stdout": stdout, "stderr": stderr,
                       "events": events, "wall_s": self.elapsed(), "argv": self.argv[1:]}
        return self.record

    def terminate(self, timeout=5.0) -> bool:
        """Stop the calculation; True if the process is gone. The partial folder of the command is removed.

        A stop that comes after the end of the command is not a cancellation (R11-N1): when the process had already ended by
        itself, or the command had already renamed its complete package to ``--out`` (the rename is its last step), the record is
        the actual completion state from the normal path ``poll`` — "saved", "refused" or "failed" — with ``stop_requested``."""
        running = self._process.poll() is None
        if running:
            self._process.terminate()
            try:
                self._process.wait(timeout)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout)
        for partial in self.out.parent.glob(f".{self.out.name}.kkvim-partial-*"):
            shutil.rmtree(partial, ignore_errors=True)
        gone = self._process.poll() is not None
        if self.record is None and (not running or (self.out / "result.json").is_file()) and self.poll() is not None:
            self.record["stop_requested"] = True
        if self.record is None:
            with self._lock:
                self.record = {"state": CANCELLED, "exit_code": self._process.poll(), "folder": None, "stdout": "\n".join(self._lines),
                               "stderr": "\n".join(self._errors), "events": list(self.events), "wall_s": self.elapsed(), "argv": self.argv[1:]}
        return gone


class ReferenceJob:
    """The full 2D MPPU reference of a saved package (``kkvim_reference.r11_nl_full2d``) in its own process: it reads only the saved
    files and writes a JSON comparison; the package is not changed."""

    MODULE = "kkvim_reference.r11_nl_full2d"

    def __init__(self, package_folder, out_file, python=None, clock=time.perf_counter):
        self.out_file = Path(out_file)
        self.t0, self.clock = clock(), clock
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.argv = [python or sys.executable, "-I", "-m", self.MODULE, "--package", str(package_folder), "--out", str(self.out_file)]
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
            ok = self._process.returncode == 0 and data.get("contract") == "kkvim-r11-full2d/1"
        except (OSError, ValueError):
            data, ok = None, False
        self.record = {"state": "ok" if ok else FAILED, "data": data if ok else None, "stderr": stderr, "wall_s": self.clock() - self.t0,
                       "file": str(self.out_file)}
        return self.record

    def terminate(self, timeout=5.0):
        if self._process.poll() is None:
            self._process.kill()
            self._process.wait(timeout)
        if self.record is None:
            self.record = {"state": CANCELLED, "data": None, "stderr": "", "wall_s": self.clock() - self.t0, "file": str(self.out_file)}
        return self._process.poll() is not None
