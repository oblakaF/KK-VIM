"""CI helper (external audit MEDIUM-04; KK-VIM-CI-DEDUP-OPTIMIZATION-01): report every skipped test of pytest JUnit XML
reports by reason and fail if a test was skipped because a GUI dependency is missing, or if a test failed.

    python scripts/ci/skip_report.py [--title TITLE] JUNIT.xml|DIR ...

A directory stands for every *.xml below it (one report per GUI module and shard). Skips for missing optional historical
fixtures (control data of PR #24, local scratch evidence, data of another environment) are listed as such and do not fail
the job; a skip whose reason names a GUI or FEM dependency (PySide6, pytest-qt, pyqtgraph, scikit-fem) or the
"uv sync --extra gui" hint does: in the GUI CI it means the GUI tests did not actually run, in the core CI that a test which
needs the gui extra was given to the core suite (scripts/ci/ci_test_suites.py). Exit 1 also when no test ran at all."""

import os
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

MISSING_GUI = ("pyside6", "pytestqt", "pytest-qt", "pyqtgraph", "skfem", "scikit-fem", "--extra gui", "qt checks need",
               "no qt", "qt binding")


def reports(args):
    for a in args:
        p = Path(a)
        yield from sorted(p.rglob("*.xml")) if p.is_dir() else [p]


def main(argv):
    title = "Tests"
    if argv[:1] == ["--title"]:
        title, argv = argv[1], argv[2:]
    files = list(reports(argv))
    cases = [c for f in files for c in ET.parse(f).getroot().iter("testcase")]
    skipped = [(c, c.find("skipped")) for c in cases if c.find("skipped") is not None]
    failed = sum(1 for c in cases if c.find("failure") is not None or c.find("error") is not None)
    # a module skipped at collection (e.g. importorskip at module level) has message="collection skipped": the reason is the text
    reasons = Counter(((s.text or "") if s.get("message") in (None, "", "collection skipped") else s.get("message")).strip()
                      for _, s in skipped)
    gui = {r: n for r, n in reasons.items() if any(k in r.lower() for k in MISSING_GUI)}
    counts = (f"reports: {len(files)}, tests: {len(cases)}, executed: {len(cases) - len(skipped)}, skipped: {len(skipped)}, "
              f"failed/errors: {failed}")
    print(counts)
    if os.environ.get("GITHUB_ACTIONS") == "true":  # readable on the check run without opening the log
        print(f"::notice title={title}::{counts}; skipped for a missing GUI dependency: {sum(gui.values())}; "
              f"skip reasons: {len(reasons)}")
    print("skip reasons (count, reason):")
    for reason, n in reasons.most_common():
        kind = "MISSING GUI DEPENDENCY" if reason in gui else "optional fixture / environment"
        print(f"  {n:5d}  [{kind}] {reason}")
    for c in cases:
        if c.find("failure") is not None or c.find("error") is not None:
            print(f"FAILED: {c.get('classname')}::{c.get('name')}")
    status = 0
    if gui:
        print(f"FAIL: {sum(gui.values())} tests skipped for a missing GUI dependency")
        status = 1
    if failed:
        print(f"FAIL: {failed} tests failed or had errors")
        status = 1
    if not cases or len(cases) == len(skipped):
        print("FAIL: no test executed")
        status = 1
    if not status:
        print("OK: no test failed and none was skipped for a missing GUI dependency")
    return status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
