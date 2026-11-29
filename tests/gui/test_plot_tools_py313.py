"""Python 3.13 compatibility of plot_tools.Curve (field ``pub`` with a quoted annotation).

On Python 3.13 the unquoted annotation ``pub.CurveStyle`` raised AttributeError at import; the quoted annotation keeps
the default style a publication.CurveStyle on every supported Python.
"""

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

from kkvim_gui.analysis import plot_tools  # noqa: E402
from kkvim_gui.figures import publication as pub  # noqa: E402


def test_curve_default_publication_style():
    c = plot_tools.Curve(key="k", item=None, name="w", legend=lambda lang: "w")
    assert isinstance(c.pub, pub.CurveStyle)
    assert c.pub == pub.CurveStyle()
    assert c.listed is True


def test_curve_explicit_publication_style():
    style = pub.CurveStyle(pub.BLACK, 0.9, "dash", None)
    c = plot_tools.Curve(key="k", item=None, name="w", legend=lambda lang: "w", pub=style)
    assert c.pub is style
