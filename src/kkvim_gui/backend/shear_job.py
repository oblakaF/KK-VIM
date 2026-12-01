"""R8/R9 calculations (D-072) and their references in their own processes. Qt-free; the GUI does not import kkvim here.

``ShearJob`` starts ``python -I -m kkvim run-fsdt|run-tsdt ... --out <folder> --progress`` — the command of the command line, so
a GUI calculation and a CLI calculation are one computation and one saved package. The command prints ``KKVIM-PROGRESS {json}``
after every half-step (``phase`` main or second_grid); a reader thread collects them. ``KirchhoffJob`` runs the existing Kirchhoff
command of the equivalent case (SSH -> ``run`` SSSS, CC -> ``run-cccc-n1`` with 8 half-steps, the limit of D-061) for the
comparison of the three theories; its package is the existing linear package. ``ReferenceJob`` runs
``kkvim_reference.shear_full2d`` on a saved package. «Стоп» terminates the process; the hidden partial folder is removed.

Record of a finished job: ``state`` "saved" (result.json written: exit 0 CONVERGED, 1 MAX_HALFSTEPS, 6 a protective ERROR_*
without numbers), "refused" (exit 2 or 3: no folder), "failed", "cancelled".
"""

import json
import math
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

PROGRESS_PREFIX = "KKVIM-PROGRESS "
SAVED, REFUSED, FAILED, CANCELLED = "saved", "refused", "failed", "cancelled"
COMMANDS = {"fsdt": "run-fsdt", "tsdt": "run-tsdt"}
FLOAT_OPTIONS = ("eps_E", "eps_w", "m_eval", "rank_rtol", "tau_solve", "kappa2")
REQUIRED = ("a", "b", "t", "E", "nu", "q")
REFERENCE_SCHEMA = "kkvim.reference.shear/1"


class JobInputError(ValueError):
    pass


def _finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def check_inputs(inputs: dict) -> list:
    """Form problems only (missing or non-numeric values); kkvim checks the physics and the domain itself."""
    problems = [f"{k}: нужно конечное число" for k in REQUIRED if not _finite(inputs.get(k))]
    for k in ("n_x", "n_y", "N"):
        if not isinstance(inputs.get(k), int) or isinstance(inputs.get(k), bool):
            problems.append(f"{k}: нужно целое число")
    for k in FLOAT_OPTIONS:
        v = inputs.get(k)
        if v is not None and not _finite(v):
            problems.append(f"{k}: нужно конечное число или пусто")
    if inputs.get("s_max") is not None and not isinstance(inputs.get("s_max"), int):
        problems.append("s_max: нужно целое число или пусто")
    if inputs.get("bc") not in ("SSH", "CC"):
        problems.append("bc: SSH или CC")
    return problems


def _common(inputs):
    argv = []
    for k in REQUIRED:
        argv += [f"--{k}", repr(float(inputs[k]))]
    return argv + ["--nx", str(inputs["n_x"]), "--ny", str(inputs["n_y"])]


def command(theory: str, inputs: dict, out: Path, python=None) -> list:
    problems = check_inputs(inputs)
    if problems:
        raise JobInputError("; ".join(problems))
    argv = [python or sys.executable, "-I", "-m", "kkvim", COMMANDS[theory]] + _common(inputs)
    argv += ["--bc", inputs["bc"], "--N", str(inputs["N"]), "--out", str(out), "--progress"]
    if inputs.get("s_max") is not None:
        argv += ["--s-max", str(int(inputs["s_max"]))]
    for k in FLOAT_OPTIONS:
        if k == "kappa2" and theory != "fsdt":
            continue
        if inputs.get(k) is not None:
            argv += [f"--{k.replace('_', '-')}", repr(float(inputs[k]))]
    if inputs.get("mode") == "research":
        argv += ["--mode", "research"]
    if inputs.get("second_grid") and not (theory == "tsdt" and inputs["bc"] == "CC"):
        argv.append("--second-grid")
    return argv


def kirchhoff_command(inputs: dict, out: Path, python=None) -> list:
    problems = [p for p in check_inputs({**inputs, "N": 1}) if not p.startswith("bc")]
    if problems:
        raise JobInputError("; ".join(problems))
    base = [python or sys.executable, "-I", "-m", "kkvim"]
    if inputs["bc"] == "SSH":
        return base + ["run"] + _common(inputs) + ["--out", str(out)]
    return base + ["run-cccc-n1"] + _common(inputs) + ["--half-steps", "8", "--out", str(out)]


class ProcessJob:
    """One command in its own process; ``poll`` never blocks; ``terminate`` leaves no process and no partial folder."""

    def __init__(self, argv, out, clock=time.perf_counter):
        self.argv, self.out = list(argv), Path(out)
        self.clock, self.t0 = clock, clock()
        self.events, self._lines, self._errors = [], [], []
        self._lock = threading.Lock()
        self.record = None
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self._process = subprocess.Popen(self.argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                         creationflags=flags, encoding="utf-8", errors="replace")
        self._readers = [threading.Thread(target=self._read, args=(self._process.stdout, True), daemon=True),
                         threading.Thread(target=self._read, args=(self._process.stderr, False), daemon=True)]
        for r in self._readers:
            r.start()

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
                        continue
                    except ValueError:
                        pass
                (self._lines if is_stdout else self._errors).append(line)

    def last_event(self):
        with self._lock:
            return self.events[-1] if self.events else None

    def elapsed(self):
        return self.clock() - self.t0

    def poll(self):
        if self.record is not None:
            return self.record
        code = self._process.poll()
        if code is None:
            return None
        for r in self._readers:
            r.join(timeout=5)
        with self._lock:
            stdout, stderr, events = "\n".join(self._lines), "\n".join(self._errors), list(self.events)
        saved = (self.out / "result.json").is_file()
        state = SAVED if saved else (REFUSED if code in (2, 3) else FAILED)
        self.record = {"state": state, "exit_code": code, "folder": str(self.out) if saved else None, "stdout": stdout,
                       "stderr": stderr, "events": events, "wall_s": self.elapsed(), "argv": self.argv[1:]}
        return self.record

    def terminate(self, timeout=5.0) -> bool:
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
                               "stderr": "\n".join(self._errors), "events": list(self.events), "wall_s": self.elapsed(),
                               "argv": self.argv[1:]}
        return gone


class ShearJob(ProcessJob):
    def __init__(self, theory, inputs, out, python=None, clock=time.perf_counter):
        self.theory, self.inputs = theory, dict(inputs)
        super().__init__(command(theory, self.inputs, Path(out), python), out, clock)


class KirchhoffJob(ProcessJob):
    def __init__(self, inputs, out, python=None, clock=time.perf_counter):
        self.theory, self.inputs = "kirchhoff", dict(inputs)
        super().__init__(kirchhoff_command(self.inputs, Path(out), python), out, clock)


class ReferenceJob:
    """``kkvim_reference.shear_full2d`` of a saved package in its own process; the package is not changed."""

    MODULE = "kkvim_reference.shear_full2d"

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
            ok = self._process.returncode == 0 and data.get("schema") == REFERENCE_SCHEMA
        except (OSError, ValueError):
            data, ok = None, False
        self.record = {"state": "ok" if ok else FAILED, "data": data if ok else None, "stderr": stderr, "exit_code": self._process.returncode,
                       "wall_s": self.clock() - self.t0, "file": str(self.out_file)}
        return self.record

    def terminate(self, timeout=5.0):
        if self._process.poll() is None:
            self._process.kill()
            self._process.wait(timeout)
        if self.record is None:
            self.record = {"state": CANCELLED, "data": None, "stderr": "", "exit_code": self._process.poll(),
                           "wall_s": self.clock() - self.t0, "file": str(self.out_file)}
        return self._process.poll() is not None
