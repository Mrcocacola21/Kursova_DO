"""
control_panel.py

Панель керування для GUI:
    - вибір функції;
    - вибір методу;
    - вибір методу лінійного пошуку;
    - початкова точка x0 = (x1, x2);
    - eps (точність);
    - max_iter;
    - опція "Запустити всі методи";
    - кнопки: Запустити, Очистити, Вихід.

Видає назовні:
    - сигнал runRequested(OptimizationConfig)
    - сигнал clearRequested()
    - сигнал exitRequested()
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QFormLayout,
    QGroupBox,
    QComboBox,
    QLabel,
    QPushButton,
    QSpinBox,
    QDoubleSpinBox,
    QCheckBox,
)

from .styles import (
    MARGIN,
    SPACING,
    apply_groupbox_flat_style,
    apply_button_secondary,
)


# ---------------------------------------------------------------------------
# Конфігурація запуску оптимізації
# ---------------------------------------------------------------------------

@dataclass
class OptimizationConfig:
    function_key: str
    method_key: str
    x0: np.ndarray
    eps: float
    max_iter: int
    run_all_methods: bool = False
    # ключ методу лінійного пошуку:
    #   "default", "dichotomy", "interval_halving",
    #   "golden_section", "cubic4"
    line_search_key: str = "default"


# ---------------------------------------------------------------------------
# Віджет панелі керування
# ---------------------------------------------------------------------------

class ControlPanelWidget(QWidget):
    """
    Ліва панель керування оптимізацією.

    Сигнали:
        runRequested(OptimizationConfig)  – натиснуто "Запустити"
        clearRequested()                  – натиснуто "Очистити"
        exitRequested()                   – натиснуто "Вихід"
    """

    runRequested = pyqtSignal(OptimizationConfig)
    clearRequested = pyqtSignal()
    exitRequested = pyqtSignal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        self._build_ui()
        self._connect_signals()

    # ------------------------------------------------------------------
    # Побудова UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        self.setObjectName("controlPanel")

        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(MARGIN, MARGIN, MARGIN, MARGIN)
        main_layout.setSpacing(SPACING)

        # --- Підгрупа: постановка задачі ---
        self.problem_group = QGroupBox("Постановка задачі", self)
        apply_groupbox_flat_style(self.problem_group)

        problem_layout = QFormLayout(self.problem_group)
        problem_layout.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        self.combo_function = QComboBox(self.problem_group)
        self.combo_function.addItems(
            [
                "f1: (12 + x1^2 + (1 + x2^2)/x1^2 + ((x1*x2)^2 + 100)/(x1*x2)^4)/10",
                "f2: (x1 - x2)^2 + (x1 + x2 - 10)^2 / 9",
                "f3: 5*(x2 - 4*x1^3 + 3*x1)^2 + (x1 + 1)^2",
                "f4: 5*(x2 - 4*x1^3 + 3*x1)^2 + (x1 - 1)^2",
                "f5: 100*(x2 - x1^3 + x1)^2 + (x1 - 1)^2",
                "f6: (0.01*(x1 - 3))^2 - (x2 - x1) + exp(20*(x2 - x1))",
                "f7: 100*(x2 - x1^2)^2 + (1 - x1)^2 (Розенброк)",
                "f8: (x1 - 4)^2 + (x2 - 4)^2",
            ]
        )

        self.input_x1 = QDoubleSpinBox(self.problem_group)
        self.input_x1.setRange(-1e6, 1e6)
        self.input_x1.setDecimals(6)
        self.input_x1.setValue(0.0)

        self.input_x2 = QDoubleSpinBox(self.problem_group)
        self.input_x2.setRange(-1e6, 1e6)
        self.input_x2.setDecimals(6)
        self.input_x2.setValue(0.0)

        x_layout = QHBoxLayout()
        x_layout.setSpacing(SPACING)
        x_layout.addWidget(QLabel("x1:", self.problem_group))
        x_layout.addWidget(self.input_x1)
        x_layout.addWidget(QLabel("x2:", self.problem_group))
        x_layout.addWidget(self.input_x2)

        x_widget = QWidget(self.problem_group)
        x_widget.setLayout(x_layout)

        problem_layout.addRow("Функція:", self.combo_function)
        problem_layout.addRow("Початкова точка x₀:", x_widget)

        # --- Підгрупа: метод + line search + eps + max_iter ---
        self.method_group = QGroupBox("Метод та параметри", self)
        apply_groupbox_flat_style(self.method_group)

        method_layout = QFormLayout(self.method_group)
        method_layout.setLabelAlignment(Qt.AlignmentFlag.AlignRight)

        # Вибір методу оптимізації
        self.combo_method = QComboBox(self.method_group)
        self.combo_method.addItems(
            [
                "Метод Коші (градієнтний спуск)",
                "Метод Флетчера–Рівза",
                "Метод Полака–Ріб’єра",
                "Метод Ньютона",
                "Метод Нелдера–Міда",
                "Метод Хука–Дживса",
            ]
        )

        # Вибір методу лінійного пошуку (для градієнтних + Ньютона)
        self.combo_line_search = QComboBox(self.method_group)
        self.combo_line_search.addItems(
            [
                "За замовчуванням (Armijo / адаптація кроку)",
                "Дихотомія",
                "Розподіл інтервалу навпіл",
                "Золотий переріз",
                "Кубічна інтерполяція (4 точки)",
            ]
        )

        self.input_eps = QDoubleSpinBox(self.method_group)
        self.input_eps.setRange(1e-15, 1e3)
        self.input_eps.setDecimals(10)
        self.input_eps.setValue(1e-6)

        self.input_max_iter = QSpinBox(self.method_group)
        self.input_max_iter.setRange(1, 10000)
        self.input_max_iter.setValue(300)

        self.check_run_all = QCheckBox(
            "Запустити всі методи для обраної функції",
            self.method_group,
        )

        method_layout.addRow("Метод:", self.combo_method)
        method_layout.addRow("Метод лінійного пошуку:", self.combo_line_search)
        method_layout.addRow("eps:", self.input_eps)
        method_layout.addRow("max_iter:", self.input_max_iter)
        method_layout.addRow("", self.check_run_all)

        # --- Кнопки ---
        self.buttons_group = QGroupBox("Керування", self)
        apply_groupbox_flat_style(self.buttons_group)

        buttons_layout = QHBoxLayout(self.buttons_group)
        buttons_layout.setContentsMargins(MARGIN, MARGIN, MARGIN, MARGIN)
        buttons_layout.setSpacing(SPACING)

        self.button_run = QPushButton("Запустити", self.buttons_group)
        self.button_clear = QPushButton("Очистити", self.buttons_group)
        self.button_exit = QPushButton("Вихід", self.buttons_group)

        # Приміняємо secondary-стиль до другорядних кнопок
        apply_button_secondary(self.button_clear)
        apply_button_secondary(self.button_exit)

        buttons_layout.addWidget(self.button_run)
        buttons_layout.addWidget(self.button_clear)
        buttons_layout.addStretch(1)
        buttons_layout.addWidget(self.button_exit)

        # Збираємо все в основний layout
        main_layout.addWidget(self.problem_group)
        main_layout.addWidget(self.method_group)
        main_layout.addWidget(self.buttons_group)
        main_layout.addStretch(1)

    # ------------------------------------------------------------------
    # Сигнали
    # ------------------------------------------------------------------

    def _connect_signals(self) -> None:
        self.button_run.clicked.connect(self._on_run_clicked)
        self.button_clear.clicked.connect(self._on_clear_clicked)
        self.button_exit.clicked.connect(self._on_exit_clicked)

    # ------------------------------------------------------------------
    # Внутрішні хелпери
    # ------------------------------------------------------------------

    def _get_selected_function_key(self) -> str:
        """
        Повертає ключ функції (f1..f8) за індексом combobox.
        """
        index = self.combo_function.currentIndex()
        return f"f{index + 1}"

    def _get_selected_method_key(self) -> str:
        """
        Повертає ключ методу:
            "cauchy", "fletcher_reeves", "polak_ribiere",
            "newton", "nelder_mead", "hook_jeeves"
        """
        index = self.combo_method.currentIndex()
        keys = [
            "cauchy",
            "fletcher_reeves",
            "polak_ribiere",
            "newton",
            "nelder_mead",
            "hook_jeeves",
        ]
        return keys[index]

    def _get_selected_line_search_key(self) -> str:
        """
        Повертає ключ методу лінійного пошуку для core:
            "default", "dichotomy", "interval_halving",
            "golden_section", "cubic4"
        """
        index = self.combo_line_search.currentIndex()
        keys = [
            "default",
            "dichotomy",
            "interval_halving",
            "golden_section",
            "cubic4",
        ]
        return keys[index]

    def build_config(self) -> OptimizationConfig:
        """
        Зібрати OptimizationConfig з поточного стану контролів.
        """
        function_key = self._get_selected_function_key()
        method_key = self._get_selected_method_key()
        line_search_key = self._get_selected_line_search_key()

        x0 = np.array(
            [self.input_x1.value(), self.input_x2.value()],
            dtype=float,
        )

        cfg = OptimizationConfig(
            function_key=function_key,
            method_key=method_key,
            x0=x0,
            eps=float(self.input_eps.value()),
            max_iter=int(self.input_max_iter.value()),
            run_all_methods=self.check_run_all.isChecked(),
            line_search_key=line_search_key,
        )
        return cfg

    # ------------------------------------------------------------------
    # Обробники кнопок
    # ------------------------------------------------------------------

    def _on_run_clicked(self) -> None:
        cfg = self.build_config()
        self.runRequested.emit(cfg)

    def _on_clear_clicked(self) -> None:
        self.clearRequested.emit()

    def _on_exit_clicked(self) -> None:
        self.exitRequested.emit()
