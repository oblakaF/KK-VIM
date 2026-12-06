"""Infrastructure check: the GUI stays outside the scientific packages (docs/gui/GUI_DESIGN.md, 3.1).

- kkvim and kkvim_reference never import kkvim_gui;
- kkvim_gui never imports kkvim_reference;
- the Navier worker (kkvim_navier_worker, started by the GUI as a separate process) imports kkvim_reference only: never
  kkvim or kkvim_gui; kkvim_gui never imports the worker, and the scientific packages never import it;
- the D2 worker (kkvim_d2_worker, GUI-MULTIMETHOD-CCCC-D2-01) likewise: kkvim_reference only, never kkvim (the solver
  whose result D2 is compared with) or kkvim_gui; neither the GUI nor the scientific packages nor the Navier worker import it;
- the FEM worker (kkvim_fem_worker, GUI-VIM-N16-COMPARISON-01): NumPy, SciPy and scikit-fem only — never kkvim, kkvim_reference,
  kkvim_gui or the other workers; no other package imports it, and the GUI never imports scikit-fem itself.

Static analysis with ast, like tests/test_package_independence.py; no Qt needed.
"""

import ast
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"

FORBIDDEN = (
    ("kkvim", "kkvim_gui"),
    ("kkvim_reference", "kkvim_gui"),
    ("kkvim_gui", "kkvim_reference"),
    ("kkvim_gui", "kkvim_navier_worker"),
    ("kkvim_navier_worker", "kkvim"),
    ("kkvim_navier_worker", "kkvim_gui"),
    ("kkvim", "kkvim_navier_worker"),
    ("kkvim_reference", "kkvim_navier_worker"),
    ("kkvim_gui", "kkvim_d2_worker"),
    ("kkvim_d2_worker", "kkvim"),
    ("kkvim_d2_worker", "kkvim_gui"),
    ("kkvim_d2_worker", "kkvim_navier_worker"),
    ("kkvim", "kkvim_d2_worker"),
    ("kkvim_reference", "kkvim_d2_worker"),
    ("kkvim_navier_worker", "kkvim_d2_worker"),
    *((("kkvim_fem_worker", other) for other in ("kkvim", "kkvim_reference", "kkvim_gui", "kkvim_navier_worker", "kkvim_d2_worker"))),
    *(((other, "kkvim_fem_worker") for other in ("kkvim", "kkvim_reference", "kkvim_gui", "kkvim_navier_worker", "kkvim_d2_worker"))),
    ("kkvim_gui", "skfem"),
    ("kkvim", "skfem"),
    ("kkvim_reference", "skfem"),
    # the SSSS full-discrete worker (KK-VIM-LIVE-LINEAR-COMPARISON-01): kkvim_reference only, like D2
    ("kkvim_gui", "kkvim_ssss_fd_worker"),
    ("kkvim_ssss_fd_worker", "kkvim"),
    ("kkvim_ssss_fd_worker", "kkvim_gui"),
    ("kkvim_ssss_fd_worker", "kkvim_d2_worker"),
    ("kkvim_ssss_fd_worker", "kkvim_navier_worker"),
    ("kkvim", "kkvim_ssss_fd_worker"),
    ("kkvim_reference", "kkvim_ssss_fd_worker"),
    ("kkvim_d2_worker", "kkvim_ssss_fd_worker"),
    ("kkvim_navier_worker", "kkvim_ssss_fd_worker"),
    # the two independent reference workers never import each other (KK-VIM-GUI-UNIFIED-COMPARISON-INTEGRATION-01)
    ("kkvim_fem_worker", "kkvim_ssss_fd_worker"),
    ("kkvim_ssss_fd_worker", "kkvim_fem_worker"),
    ("kkvim_ssss_fd_worker", "skfem"),
)


def imported_top_level(path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.lineno, node.module.split(".")[0]
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name in ("import_module", "__import__") and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    yield node.lineno, arg.value.split(".")[0]


@pytest.mark.parametrize(("package", "forbidden"), FORBIDDEN)
def test_gui_and_scientific_packages_are_separated(package, forbidden):
    package_dir = SRC_DIR / package
    if not package_dir.is_dir():
        pytest.skip(f"src/{package}/ does not exist yet")
    violations = [
        f"{path}:{line}: {module}"
        for path in sorted(package_dir.rglob("*.py"))
        for line, module in imported_top_level(path)
        if module == forbidden
    ]
    assert violations == []


def test_only_the_adapter_imports_kkvim():
    """GUI_DESIGN.md, 3.1: kkvim_gui imports kkvim only in the backend adapter module."""
    package_dir = SRC_DIR / "kkvim_gui"
    importers = sorted(
        path.relative_to(package_dir).as_posix()
        for path in package_dir.rglob("*.py")
        if any(module == "kkvim" for _, module in imported_top_level(path))
    )
    assert importers == ["backend/kkvim_adapter.py"]


def test_the_backend_is_qt_free():
    """The computing process imports only the Qt-free backend (GUI_DESIGN.md, 3.6)."""
    for path in sorted((SRC_DIR / "kkvim_gui" / "backend").rglob("*.py")):
        assert not any(module in ("PySide6", "pyqtgraph") for _, module in imported_top_level(path)), path
