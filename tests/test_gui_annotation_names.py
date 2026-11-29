"""Python 3.13 compatibility: an annotation in a class body never names a field bound in that body.

Without ``from __future__ import annotations``, Python 3.13 evaluates a class-body annotation eagerly after the value is
bound, so ``pub: pub.CurveStyle = field(...)`` looked up ``CurveStyle`` on the dataclass ``Field`` just bound to ``pub``
(AttributeError at import). Python 3.14 defers annotations (PEP 649) and hid the defect; the CI matrix runs 3.13 without
the ``gui`` extra, so this check is static (ast), like tests/test_gui_independence.py, and needs no Qt.
"""

import ast
from pathlib import Path

import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
GUI_FILES = sorted((SRC_DIR / "kkvim_gui").rglob("*.py"))


def _root(node):
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _postponed(tree):
    return any(isinstance(s, ast.ImportFrom) and s.module == "__future__"
               and any(a.name == "annotations" for a in s.names) for s in tree.body)


def _names(node):
    out = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            out.add(sub.id)
    return out


def collisions(source, name="<src>"):
    """(class, line, name) of every eagerly evaluated class-body annotation using a name bound earlier in the body."""
    tree = ast.parse(source, name)
    if _postponed(tree):
        return []
    found = []
    for cls in ast.walk(tree):
        if not isinstance(cls, ast.ClassDef):
            continue
        bound = set()
        for stmt in cls.body:
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                if stmt.value is not None:
                    bound.add(stmt.target.id)  # bound before the annotation is evaluated
                hit = _names(stmt.annotation) & bound
                found += [(cls.name, stmt.lineno, n) for n in sorted(hit)]
                bound.add(stmt.target.id)
            elif isinstance(stmt, ast.Assign):
                for t in stmt.targets:
                    bound |= {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                bound.add(stmt.name)
    return found


def test_detector_finds_the_defect():
    bad = ("from dataclasses import dataclass, field\n"
           "import m as pub\n"
           "@dataclass\n"
           "class C:\n"
           "    pub: pub.S = field(default_factory=pub.S)\n")
    assert collisions(bad) == [("C", 5, "pub")]
    good = bad.replace("pub: pub.S", 'pub: "pub.S"')
    assert collisions(good) == []
    assert collisions("from __future__ import annotations\n" + bad) == []


@pytest.mark.parametrize("path", GUI_FILES, ids=lambda p: str(p.relative_to(SRC_DIR)))
def test_no_annotation_name_collision(path):
    assert collisions(path.read_text(encoding="utf-8"), str(path)) == []
