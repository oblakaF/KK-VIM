"""KK-VIM graphical interface (docs/gui/GUI_DESIGN.md).

Interface only: no mathematical model, formulas or solver code live here. The
scientific packages kkvim and kkvim_reference never import this package.

Importing kkvim_gui itself does not import Qt, so Qt-free parts (for example the
figure text catalog) can be used and tested without the optional "gui" extra.
"""

from importlib.metadata import PackageNotFoundError, version


def program_version():
    """Installed version of the kkvim distribution, or "dev" when not installed."""
    try:
        return version("kkvim")
    except PackageNotFoundError:
        return "dev"


BUILD_STAMP = "kkvim-gui-build.json"  # written by scripts/windows/build_gui.ps1 into the installation folder (sys.prefix)


def build_info(prefix=None):
    """The build stamp of the installed application (fingerprint, built, source, git_commit, ...), or None when the program
    runs from sources or from an environment without a stamp."""
    import json
    import sys
    from pathlib import Path

    path = Path(prefix if prefix is not None else sys.prefix) / BUILD_STAMP
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def build_text(prefix=None):
    """Short build identification for the status bar: «сборка <commit> · <date>», or that no build stamp exists."""
    info = build_info(prefix)
    if info is None:
        return "сборка: без штампа (исходники или среда разработки)"
    commit = str(info.get("git_commit") or "unknown")
    short = commit[:10] if commit != "unknown" else "коммит неизвестен"
    dirty = " + незафиксированные изменения" if info.get("git_dirty") else ""
    built = str(info.get("built") or "")[:16].replace("T", " ")
    return f"сборка {short}{dirty} · {built}".strip(" ·")
