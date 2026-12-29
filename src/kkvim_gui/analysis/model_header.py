"""Top of the analysis window of a model package (R8/R9, R10, R11, R12) and of the theory comparison (GUI-UX-RECOVERY-01).

The same visual language as the linear analysis window (GUI-D10, GUI-D12): the dark-blue application header with the gear menu
(«Настройки», «Справка») and the scientific status in its badge, then one strip with three separate statuses:

1. «Реализация модели» — the model is implemented in the program, and how (a research implementation, its decision);
2. «Выполнение» — how this calculation ended (the status written in the package); a finished calculation is not a qualification;
3. «Научный статус» — the application status written in the package (RESEARCH_ONLY / RESEARCH / NOT_QUALIFIED; never changed here).

The full status text of the model (the former banner over the window) is kept word for word under «Статус и ограничения модели»:
collapsed for a package with a result, open for a protective stop (a package without a numerical result). Nothing is hidden: the
badge, the strip and the tooltips carry the status, the section carries every limitation.
"""

from PySide6.QtWidgets import QFrame, QHBoxLayout, QVBoxLayout, QWidget

from kkvim_gui.analysis.results import expander
from kkvim_gui.widgets.common import Note, StatusLabel
from kkvim_gui.widgets.header import AppHeader

DETAILS_TITLE = "Статус и ограничения модели"
IMPLEMENTATION = "Реализация модели"
EXECUTION = "Выполнение"
SCIENTIFIC = "Научный статус"
NOT_QUALIFICATION = "завершённый расчёт не означает научной квалификации"


def short_status(status):
    """The scientific status for the narrow badge: the first word of each status (RESEARCH_ONLY / NOT_QUALIFIED →
    RESEARCH_ONLY), without the label of the models before «:» (R8/R9: RESEARCH_ONLY → RESEARCH_ONLY, not R8); several
    different statuses are all shown (U-4)."""
    text = str(status)
    body = text.split(":", 1)[1] if ":" in text else text
    words = []
    for part in body.split(","):
        word = part.strip().split(" ")[0].split("/")[0].strip()
        if word and word not in words:
            words.append(word)
    return " · ".join(words) or text


class ModelHeader(QWidget):
    """AppHeader + the three statuses + the collapsible full status text of the model."""

    def __init__(self, window, session, title, project, implementation, execution, scientific, note, protective=False,
                 parent=None):
        """execution: (kind, text) of the StatusLabel («success», «warning», «error», «neutral»); scientific: the application
        status of the package as written there; note: the full status text of the model (kept word for word)."""
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.header = AppHeader(session, title, show_badge=False)
        self.header.set_project(project)
        self.header.set_badge(scientific, short_status(scientific), f"{SCIENTIFIC}: {scientific}. {NOT_QUALIFICATION}.")
        if hasattr(window, "settingsRequested"):
            self.header.settingsClicked.connect(window.settingsRequested)
        if hasattr(window, "helpRequested"):
            self.header.helpClicked.connect(window.helpRequested)
        lay.addWidget(self.header)

        strip = QFrame()
        strip.setObjectName("StatusStrip")
        row = QHBoxLayout(strip)
        row.setContentsMargins(16, 6, 16, 6)
        row.setSpacing(24)
        kind, text = execution
        self.implementation = StatusLabel("neutral", f"{IMPLEMENTATION}: {implementation}")
        self.execution = StatusLabel(kind, f"{EXECUTION}: {text}")
        self.execution.setToolTip(f"Как закончился этот расчёт; {NOT_QUALIFICATION}")
        self.scientific = StatusLabel("warning", f"{SCIENTIFIC}: {scientific}")
        self.scientific.setToolTip(note)
        for w in (self.implementation, self.execution, self.scientific):
            w.setWordWrap(True)
            row.addWidget(w, 1)
        lay.addWidget(strip)

        self.banner = Note(note, "warning" if protective else "info")
        self.details_button, box = expander(DETAILS_TITLE, self.banner, expanded=protective)
        self.details_button.setToolTip("Полный текст статуса, допущений и ограничений модели")
        holder = QFrame()
        holder.setObjectName("TabToolbar")
        hl = QVBoxLayout(holder)
        hl.setContentsMargins(16, 4, 16, 6)
        hl.addWidget(box)
        lay.addWidget(holder)
