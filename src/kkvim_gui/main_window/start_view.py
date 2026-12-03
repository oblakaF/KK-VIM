"""Start state (GUI_DESIGN.md, 5.1; GUI-PLATE-WORKFLOW-UX-01).

«Новый расчёт» (Ctrl+N), «Открыть проект…» (Ctrl+O: a saved project, P2.3; it opens the setup and never starts a
calculation), «Модель расчёта» (Kirchhoff–Love, R8/R9, R11: each opens its own window), a short truthful readiness line and what the program does, step by step. The demonstration list of recent projects is shown only in the demonstration
mode (``--demo``, TEST DATA). The scientific status of a calculation is shown where the calculation is configured and
displayed, not here.
"""

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from kkvim_gui import placeholders
from kkvim_gui.widgets.common import Card, StatusLabel, label

READY = "Готово к расчёту"
READY_TEXT = ("Прямоугольная пластина Кирхгофа–Лява под равномерной нагрузкой: шарнирное опирание (SSSS) или жёсткая "
              "заделка (CCCC), N = 1–6 членов. Статус выбранного варианта расчёта показывается при настройке и в результатах.")
MODELS_TEXT = ("Миндлин, Редди, физическая, геометрическая и совместная нелинейность — исследовательские расчёты; их научный статус показывается в окне модели "
               "и в результатах. Сохранённый расчёт любой модели открывается кнопкой «Открыть сохранённый расчёт…».")
DEMO_TEXT = "Демонстрационный режим: решатель не вызывается, все данные помечены TEST DATA."
STEPS = (
    ("1. Настройка", "Размеры, материал, нагрузка (одна или серия), закрепление краёв, число членов N и сетка."),
    ("2. Расчёт", "Решатель КК-ВИМ считает в отдельном процессе; окно остаётся доступным, расчёт можно остановить."),
    ("3. Результат", "Прогиб в центре и максимальный, поле и 3D-вид, сечения, итерации; для SSSS — сравнение с "
                     "независимым решением Навье; для серии — график «Нагрузка — прогиб»."),
    ("4. Сохранение", "Папка расчёта: отчёт report.html, CSV с полной точностью и manifest.json; для серии — "
                      "load_series.csv."),
)


class StartView(QWidget):
    newRequested = Signal()
    openRequested = Signal()
    savedRequested = Signal()  # «Открыть сохранённый расчёт…» (R6 workflow; an R8/R9 or R11 package opens its own window)
    shearRequested = Signal()  # «Модель расчёта» → R8/R9: the separate window of D-072
    nonlinearRequested = Signal()  # «Модель расчёта» → R11: the separate window of D-071
    vkRequested = Signal(str)  # «Модель расчёта» → R10 / R12: the separate windows of D-073 / D-074
    femRequested = Signal()  # the independent FEM (Morley) of the linear Kirchhoff-Love plate (GUI-VIM-N16-COMPARISON-01)

    def _models(self):
        """«Модель расчёта»: one choice of the six calculation models (Kirchhoff; Mindlin and Reddy in one window; R11; R10; R12); each opens its own input-and-run window."""
        card = Card("Модель расчёта")
        self.kirchhoff_button = QPushButton("Кирхгоф–Лав (линейная)…")
        self.kirchhoff_button.setMinimumHeight(36)
        self.kirchhoff_button.setToolTip("Существующие линейные решатели КК-ВИМ: SSSS и CCCC, N = 1–6, серии нагрузок, моменты R6; "
                                         "статус варианта показывается при настройке (то же, что «Новый расчёт»)")
        self.kirchhoff_button.clicked.connect(self.newRequested)
        card.body.addWidget(self.kirchhoff_button)
        self.shear_button = QPushButton("Уфлянд–Миндлин (R8), Редди (R9)…")
        self.shear_button.setMinimumHeight(36)
        self.shear_button.setToolTip("Отдельное окно теорий пластин со сдвигом (D-072): выбор теории — Кирхгоф–Лав (существующий "
                                     "решатель), Уфлянд–Миндлин (R8, FSDT), Редди (R9, TSDT); SSH и CC; сравнение трёх теорий; "
                                     "RESEARCH_ONLY / NOT_QUALIFIED")
        self.shear_button.clicked.connect(self.shearRequested)
        card.body.addWidget(self.shear_button)
        self.nonlinear_button = QPushButton("Физическая нелинейность (R11)…")
        self.nonlinear_button.setMinimumHeight(36)
        self.nonlinear_button.setToolTip("Отдельное окно исследовательского режима R11 (D-071): CCCC, N = 1, модель ILY-INC-EXP, МППУ → КК-МВИ, "
                                         "монотонное нагружение; RESEARCH / NOT_QUALIFIED. Линейный расчёт не меняется")
        self.nonlinear_button.clicked.connect(self.nonlinearRequested)
        card.body.addWidget(self.nonlinear_button)
        self.geometric_button = QPushButton("Геометрическая нелинейность (R10, фон Карман)…")
        self.geometric_button.setMinimumHeight(36)
        self.geometric_button.setToolTip("Отдельное окно исследовательского режима R10 (D-073): пластина Кирхгофа–Лява с деформациями фон Кармана, "
                                         "смешанная форма (w, F), SS-M1 / CC-M2, N = 1, НК → КК-МВИ; RESEARCH / NOT_QUALIFIED")
        self.geometric_button.clicked.connect(lambda: self.vkRequested.emit("R10"))
        card.body.addWidget(self.geometric_button)
        self.combined_button = QPushButton("Физическая и геометрическая нелинейность (R12)…")
        self.combined_button.setMinimumHeight(36)
        self.combined_button.setToolTip("Отдельное окно исследовательского режима R12 (D-074): модель ILY-INC-EXP-VK в перемещениях (u, v, w), "
                                        "CC-IMM / SS-M1, N = 1, МППУ → КК-МВИ → Ньютон полушага; RESEARCH / NOT_QUALIFIED")
        self.combined_button.clicked.connect(lambda: self.vkRequested.emit("R12"))
        card.body.addWidget(self.combined_button)
        self.fem_button = QPushButton("Независимый МКЭ (Морли)…")  # the window title of GUI_DESIGN 23; the full text is the tooltip
        self.fem_button.setMinimumHeight(36)
        self.fem_button.setToolTip("Линейная пластина Кирхгофа — Лява. Отдельное окно независимого эталона МКЭ (D-015, D-076): scikit-fem, треугольник Морли, SSSS и CCCC, своя "
                                   "сетка, нагрузки и сетки списком, сходимость по сетке, поля, моменты и напряжения; не решатель КК-ВИМ")
        self.fem_button.clicked.connect(self.femRequested)
        card.body.addWidget(self.fem_button)
        card.body.addWidget(label(MODELS_TEXT, "secondary", wrap=True))
        return card

    def __init__(self, demo=False, parent=None):
        super().__init__(parent)
        self.setObjectName("Page")
        # no help context: F1 on the start page opens the help search (GUI_DESIGN.md, 17.3)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(12)

        left = QVBoxLayout()
        left.setSpacing(12)
        actions = Card("Начало работы")
        self.new_button = QPushButton("+  Новый расчёт")
        self.new_button.setProperty("variant", "primary")
        self.new_button.setMinimumHeight(44)
        self.new_button.setToolTip("Новый расчёт (Ctrl+N)")
        self.new_button.clicked.connect(self.newRequested)
        actions.body.addWidget(self.new_button)
        self.open_button = QPushButton("Открыть проект…")
        self.open_button.setMinimumHeight(36)
        self.open_button.setToolTip("Открыть сохранённый проект: параметры расчёта без результатов (Ctrl+O)")
        self.open_button.clicked.connect(self.openRequested)
        actions.body.addWidget(self.open_button)
        self.saved_button = QPushButton("Открыть сохранённый расчёт…")
        self.saved_button.setMinimumHeight(36)
        self.saved_button.setToolTip("Открыть папку сохранённого расчёта любой модели (пакет программы или папка CLI) в окне анализа "
                                     "этой модели: значения читаются из файлов, ничего не пересчитывается; моменты — постобработка R6")
        self.saved_button.clicked.connect(self.savedRequested)
        actions.body.addWidget(self.saved_button)
        self.ready = StatusLabel("neutral" if demo else "success", "Демонстрационный режим" if demo else READY)
        actions.body.addWidget(self.ready)
        self.ready_text = label(DEMO_TEXT if demo else READY_TEXT, "secondary", wrap=True)
        actions.body.addWidget(self.ready_text)
        actions.body.addWidget(label("Справка: F1 или меню ⚙ → «Справка» в верхней панели.", "secondary", wrap=True))
        left.addWidget(actions)
        left.addWidget(self._models())
        left.addStretch(1)
        left_box = QWidget()
        left_box.setLayout(left)
        # 420: the six model buttons keep their whole text at the default font (340 cut the R10, R12 and FEM labels; seen on the
        # installed build, KK-VIM-UNIFIED-CERTIFIED-APPLICATION-01)
        left_box.setFixedWidth(420)
        lay.addWidget(left_box)

        right = QVBoxLayout()
        right.setSpacing(12)
        steps = Card("Как проходит расчёт")
        for title, text in STEPS:
            steps.body.addWidget(label(title, "cardTitle"))
            steps.body.addWidget(label(text, wrap=True))
        right.addWidget(steps)
        self.table = None
        if demo:
            projects = placeholders.RECENT_PROJECTS
            recent = Card("Недавние проекты", right=label("демонстрационные записи", "tag"))
            self.table = QTableWidget(len(projects), 6)
            self.table.setHorizontalHeaderLabels(["Имя", "Пластина", "Закрепление", "N", "Изменён", "Результат"])
            for r, row in enumerate(projects):
                for c, value in enumerate(row):
                    item = QTableWidgetItem(value)
                    if c == 3:
                        item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                    self.table.setItem(r, c, item)
            self.table.verticalHeader().setVisible(False)
            self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
            self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
            self.table.setShowGrid(False)
            self.table.setAlternatingRowColors(True)
            self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            self.table.horizontalHeader().setDefaultAlignment(Qt.AlignmentFlag.AlignLeft)
            self.table.setToolTip("Двойной щелчок открывает настройку расчёта")
            self.table.cellDoubleClicked.connect(lambda *_: self.newRequested.emit())
            recent.body.addWidget(self.table)
            right.addWidget(recent, 1)
        else:
            right.addStretch(1)
        lay.addLayout(right, 1)
