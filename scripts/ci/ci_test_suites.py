"""Test ownership and GUI sharding of the CI (KK-VIM-CI-DEDUP-OPTIMIZATION-01). Standard library and pytest only.

Every collected test belongs to exactly one suite:

* ``gui``  - its module calls ``pytest.importorskip`` of a GUI dependency (PySide6, pytest-qt, pyqtgraph, scikit-fem) at
  module level, or the test carries a ``skipif`` mark whose reason is the missing ``gui`` extra / ``gui-test`` group
  (e.g. ``needs_qt`` of tests/gui/test_backend_acceptance_independent.py);
* ``core`` - every other test, including the Qt-free GUI backend tests, which are written to run without the gui extra.

The rule reads the test files (ast) and the marks only, so it gives the same answer in every environment. The core CI runs
the core suite in the environment without the gui extra; the GUI CI runs the gui suite in the environment with it. A test
of either suite that is skipped there for a missing GUI dependency fails the job (scripts/ci/skip_report.py), so a test can
not silently fall between the two.

As a pytest plugin (``PYTHONPATH=scripts/ci``, ``-p ci_test_suites``; give every option as ``--option=value``: a separate
value is taken for a test path by pytest's early argument scan, which then ignores ``testpaths``):
    --kkvim-suite core|gui      keep only the tests of this suite (core: GUI modules are not even collected)
    --kkvim-shard K/N           with --kkvim-suite gui: keep only the modules of shard K of N
    --kkvim-weights FILE        estimated seconds per module (JSON) for the shard plan; unknown modules weigh DEFAULT_WEIGHT
    --kkvim-ids-out FILE        write the node ids kept (one per line; without --kkvim-suite: every collected test)
    --kkvim-plan-out FILE       write the shard plan (every gui module, its shard, weight and number of tests)

As a script:
    python scripts/ci/ci_test_suites.py run-shard K N OUT [--weights FILE]   plan, then one pytest process per module of shard K
    python scripts/ci/ci_test_suites.py run-modules OUT FILE...              one pytest process per given module (gui suite;
                                                                          a module without gui tests is reported, not failed)
    python scripts/ci/ci_test_suites.py has-gui FILE...                      exit 0 if any file holds gui tests
    python scripts/ci/ci_test_suites.py verify N DIR                         every gui test in exactly one shard, every shard
                                                                          module reported in its JUnit with all its tests

One pytest process per module: the tests of a module keep their fixtures and order, and no module inherits the Qt
objects accumulated by the modules before it. On the same Windows machine the old GUI CI set (1544 tests, Qt-free ones
included) ran 8850 s in one process; its 574 gui tests ran 500 s module by module, the same tests and assertions
(scripts/ci/gui_weights.json holds those module times; in one process tests/gui/test_windows.py alone took 4409 s).
"""

import ast
import json
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

GUI_DEPS = frozenset({"PySide6", "pytestqt", "pyqtgraph", "skfem"})
GUI_REASON = re.compile(r"--extra gui|gui-test", re.IGNORECASE)
DEFAULT_WEIGHT = 30.0


# --- ownership --------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def gui_module(path: str) -> bool:
    """True if the module calls pytest.importorskip of a GUI dependency in a top-level statement."""
    p = Path(path)
    if p.suffix != ".py" or not p.is_file():
        return False
    try:
        tree = ast.parse(p.read_bytes(), filename=str(p))
    except SyntaxError:
        return False  # pytest reports the error itself
    for stmt in tree.body:
        if not isinstance(stmt, (ast.Expr, ast.Assign, ast.AnnAssign)):
            continue
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant):
                f = node.func
                name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
                if name == "importorskip" and node.args[0].value in GUI_DEPS:
                    return True
    return False


def gui_marked(item) -> bool:
    return any(GUI_REASON.search(str(m.kwargs.get("reason", ""))) for m in item.iter_markers("skipif"))


def owner(item) -> str:
    return "gui" if gui_module(str(item.path)) or gui_marked(item) else "core"


def module_of(nodeid: str) -> str:
    return nodeid.split("::", 1)[0]


def shard_plan(modules: dict, n: int, weights: dict) -> dict:
    """Deterministic longest-processing-time plan: module -> shard (1..n). modules: module -> number of tests."""
    load = [0.0] * n
    plan = {}
    for m in sorted(modules, key=lambda m: (-weights.get(m, DEFAULT_WEIGHT), m)):
        k = min(range(n), key=lambda i: (load[i], i))
        plan[m] = k + 1
        load[k] += weights.get(m, DEFAULT_WEIGHT)
    return plan


# --- pytest plugin ----------------------------------------------------------------------------------------------------

def pytest_addoption(parser):
    g = parser.getgroup("kkvim-ci")
    g.addoption("--kkvim-suite", choices=("core", "gui"), default=None)
    g.addoption("--kkvim-shard", default=None, help="K/N")
    g.addoption("--kkvim-weights", default=None)
    g.addoption("--kkvim-ids-out", default=None)
    g.addoption("--kkvim-plan-out", default=None)


def pytest_ignore_collect(collection_path, config):
    if config.getoption("--kkvim-suite") == "core" and gui_module(str(collection_path)):
        return True
    return None


def pytest_collection_modifyitems(session, config, items):
    suite = config.getoption("--kkvim-suite")
    if suite is None:  # no filter: only the inventory, if asked
        if config.getoption("--kkvim-ids-out"):
            Path(config.getoption("--kkvim-ids-out")).write_text("".join(i.nodeid + "\n" for i in items), encoding="utf-8")
        return
    keep = [i for i in items if owner(i) == suite]
    shard = config.getoption("--kkvim-shard")
    if shard:
        if suite != "gui":
            raise _usage_error("--kkvim-shard needs --kkvim-suite gui")
        k, n = (int(x) for x in shard.split("/"))
        if not 1 <= k <= n:
            raise _usage_error(f"shard {shard} out of range")
        wfile = config.getoption("--kkvim-weights")
        weights = json.loads(Path(wfile).read_text(encoding="utf-8")) if wfile else {}
        counts = {}
        for i in keep:
            counts[module_of(i.nodeid)] = counts.get(module_of(i.nodeid), 0) + 1
        plan = shard_plan(counts, n, weights)
        out = config.getoption("--kkvim-plan-out")
        if out:
            Path(out).write_text(json.dumps({"n": n, "modules": {m: {"shard": plan[m], "tests": counts[m],
                                                                       "weight": weights.get(m, DEFAULT_WEIGHT)}
                                                                   for m in sorted(plan)}}, indent=1) + "\n", encoding="utf-8")
        keep = [i for i in keep if plan[module_of(i.nodeid)] == k]
    kept = set(keep)
    drop = [i for i in items if i not in kept]
    if drop:
        config.hook.pytest_deselected(items=drop)
    items[:] = keep
    out = config.getoption("--kkvim-ids-out")
    if out:
        Path(out).write_text("".join(i.nodeid + "\n" for i in keep), encoding="utf-8")


def _usage_error(msg):
    import pytest
    return pytest.UsageError(msg)


# --- command line -----------------------------------------------------------------------------------------------------

def _pytest(args, **kw):
    env = dict(os.environ)
    here = str(Path(__file__).resolve().parent)
    env["PYTHONPATH"] = here + os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else here
    return subprocess.run([sys.executable, "-m", "pytest", "-p", "ci_test_suites", *args], env=env, **kw)


def _safe(module: str) -> str:
    return module.replace("/", "__").removesuffix(".py")


def run_modules(out: Path, modules, allow_empty=False) -> int:
    (out / "junit").mkdir(parents=True, exist_ok=True)
    failed, report = [], []
    gha = os.environ.get("GITHUB_ACTIONS") == "true"
    for m in modules:
        print(f"::group::{m}" if gha else f"== {m}", flush=True)
        t0 = time.monotonic()
        # option=value in one token: a separate value would be taken for a test path before the plugin is loaded
        r = _pytest(["-v", "-rs", "--kkvim-suite=gui", f"--junitxml={out / 'junit' / (_safe(m) + '.xml')}", m])
        dt = time.monotonic() - t0
        ok = r.returncode == 0 or (allow_empty and r.returncode == 5)
        report.append({"module": m, "returncode": r.returncode, "seconds": round(dt, 1)})
        if gha:
            print("::endgroup::", flush=True)
        print(f"{'ok    ' if ok else 'FAILED'} {m}: exit {r.returncode}, {dt:.1f} s", flush=True)
        if not ok:
            failed.append(m)
    (out / "modules.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    total = sum(x["seconds"] for x in report)
    print(f"modules: {len(report)}, failed: {len(failed)}, seconds: {total:.0f}")
    for m in failed:
        print(f"FAILED module: {m}")
    return 1 if failed else 0


def run_shard(k: int, n: int, out: Path, weights: str | None) -> int:
    out.mkdir(parents=True, exist_ok=True)
    ids, plan = out / f"shard-{k}-of-{n}.ids", out / "plan.json"
    args = ["--collect-only", "-q", "--kkvim-suite=gui", f"--kkvim-shard={k}/{n}", f"--kkvim-ids-out={ids}",
            f"--kkvim-plan-out={plan}"]
    if weights:
        args.append(f"--kkvim-weights={weights}")
    r = _pytest(args, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-4000:], r.stderr[-4000:])
        return 1
    modules = sorted({module_of(l) for l in ids.read_text(encoding="utf-8").splitlines() if l})
    p = json.loads(plan.read_text(encoding="utf-8"))["modules"]
    est = sum(p[m]["weight"] for m in modules)
    print(f"shard {k}/{n}: {len(modules)} modules, {sum(p[m]['tests'] for m in modules)} tests, estimated {est:.0f} s")
    return run_modules(out, modules)


def verify(n: int, root: Path) -> int:
    """Every gui test is in exactly one shard and every module of a shard reported all its tests in its JUnit."""
    problems = []
    plans = {p.read_text(encoding="utf-8") for p in root.rglob("plan.json")}
    if len(plans) != 1:
        problems.append(f"{len(plans)} different shard plans (expected one identical plan in every shard)")
    plan = json.loads(next(iter(plans)))["modules"] if plans else {}
    shards = {}
    for f in root.rglob("shard-*-of-*.ids"):
        k = int(f.name.split("-")[1])
        if k in shards:
            problems.append(f"shard {k} reported twice")
        shards[k] = [l for l in f.read_text(encoding="utf-8").splitlines() if l]
    if sorted(shards) != list(range(1, n + 1)):
        problems.append(f"shards found {sorted(shards)}, expected 1..{n}")
    seen = {}
    for k, ids in shards.items():
        for i in ids:
            if i in seen:
                problems.append(f"{i} in shards {seen[i]} and {k}")
            seen[i] = k
    expected = sum(v["tests"] for v in plan.values())
    if len(seen) != expected:
        problems.append(f"{len(seen)} tests in the shards, {expected} in the plan")
    for i, k in seen.items():
        if plan.get(module_of(i), {}).get("shard") != k:
            problems.append(f"{i} ran in shard {k}, planned {plan.get(module_of(i))}")
    per_module = {}
    for i in seen:
        per_module[module_of(i)] = per_module.get(module_of(i), 0) + 1
    measured = {}
    for f in root.rglob("shard-*-of-*.ids"):  # each shard directory: its own module results and JUnit reports
        k, shard_dir = int(f.name.split("-")[1]), f.parent
        mods = sorted({module_of(i) for i in shards.get(k, [])})
        results = shard_dir / "modules.json"
        if not results.is_file():
            problems.append(f"shard {k}: no modules.json (the shard did not finish)")
            continue
        done = {x["module"]: x for x in json.loads(results.read_text(encoding="utf-8"))}
        measured[k] = round(sum(x["seconds"] for x in done.values()))
        for m in mods:
            if m not in done:
                problems.append(f"shard {k}: {m} not run")
            elif done[m]["returncode"] != 0:
                problems.append(f"shard {k}: {m} exited with {done[m]['returncode']}")
            j = shard_dir / "junit" / f"{_safe(m)}.xml"
            if not j.is_file():
                problems.append(f"shard {k}: {m}: no JUnit report")
                continue
            cases = list(ET.parse(j).getroot().iter("testcase"))
            if len(cases) != per_module[m]:
                problems.append(f"shard {k}: {m}: {len(cases)} results in the JUnit report, {per_module[m]} tests collected")
    loads = {k: round(sum(plan[m]["weight"] for m in plan if plan[m]["shard"] == k)) for k in range(1, n + 1)}
    print(f"gui tests: {len(seen)} in {len(per_module)} modules over {len(shards)} shards")
    print(f"seconds per shard: estimated {loads}, measured {dict(sorted(measured.items()))}")
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::notice title=GUI shards::{len(seen)} tests, {len(per_module)} modules, {len(shards)}/{n} shards; seconds "
              f"estimated {loads}, measured {dict(sorted(measured.items()))}; problems: {len(problems)}")
    for p in problems:
        print("FAIL:", p)
    if not problems:
        print("OK: every gui test planned in exactly one shard and reported in its JUnit")
    return 1 if problems else 0


def has_gui(files) -> int:
    for f in files:
        if gui_module(f) or (Path(f).is_file() and GUI_REASON.search(Path(f).read_text(encoding="utf-8", errors="replace"))):
            return 0
    return 1


def main(argv):
    cmd, rest = argv[0], argv[1:]
    if cmd == "run-shard":
        weights = rest[rest.index("--weights") + 1] if "--weights" in rest else None
        return run_shard(int(rest[0]), int(rest[1]), Path(rest[2]), weights)
    if cmd == "run-modules":
        return run_modules(Path(rest[0]), rest[1:], allow_empty=True)
    if cmd == "has-gui":
        return has_gui(rest)
    if cmd == "verify":
        return verify(int(rest[0]), Path(rest[1]))
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
