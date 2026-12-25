"""CI helper of the GUI workflow (external audit MEDIUM-04): report every skipped test of a pytest JUnit XML by reason and fail
if a test was skipped because a GUI dependency is missing.

    python scripts/ci_skip_report.py JUNIT.xml

Skips for missing optional historical fixtures (control data of PR #24, local scratch evidence, data of another
environment) are listed as such and do not fail the job; a skip whose reason names a GUI or FEM dependency (PySide6,
pytest-qt, pyqtgraph, scikit-fem) or the "uv sync --extra gui" hint does: with the gui extra installed it means the GUI tests
did not actually run. Exit 1 also when no test ran at all."""

import os
import sys
import xml.etree.ElementTree as ET
from collections import Counter

MISSING_GUI = ("pyside6", "pytestqt", "pytest-qt", "pyqtgraph", "skfem", "scikit-fem", "--extra gui", "qt checks need",
               "no qt", "qt binding")


def main(path):
    root = ET.parse(path).getroot()
    cases = list(root.iter("testcase"))
    skipped = [(c, c.find("skipped")) for c in cases if c.find("skipped") is not None]
    failed = sum(1 for c in cases if c.find("failure") is not None or c.find("error") is not None)
    # a module skipped at collection (e.g. importorskip at module level) has message="collection skipped": the reason is the text
    reasons = Counter(((s.text or "") if s.get("message") in (None, "", "collection skipped") else s.get("message")).strip()
                      for _, s in skipped)
    gui = {r: n for r, n in reasons.items() if any(k in r.lower() for k in MISSING_GUI)}
    counts = f"tests: {len(cases)}, executed: {len(cases) - len(skipped)}, skipped: {len(skipped)}, failed/errors: {failed}"
    print(counts)
    if os.environ.get("GITHUB_ACTIONS") == "true":  # readable on the check run without opening the log
        gui_n = sum(gui.values())
        print(f"::notice title=GUI tests::{counts}; skipped for a missing GUI dependency: {gui_n}; "
              f"skip reasons: {len(reasons)}")
    print("skip reasons (count, reason):")
    for reason, n in reasons.most_common():
        kind = "MISSING GUI DEPENDENCY" if reason in gui else "optional fixture / environment"
        print(f"  {n:5d}  [{kind}] {reason}")
    if gui:
        print(f"FAIL: {sum(gui.values())} tests skipped for a missing GUI dependency")
        return 1
    if len(cases) == len(skipped):
        print("FAIL: no test executed")
        return 1
    print("OK: no test skipped for a missing GUI dependency")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
