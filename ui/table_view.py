"""
table_view.py

Таблиця ітерацій табличного процесу мінімізації.

Функціонал:
    - відображає послідовність IterationResult;
    - колонки:
        k, α(step), x1, x2, f(x);
    - хелпери:
        clear_table()
        add_iteration(iteration, step_value)
        populate(iterations, step_getter=...)
"""

from __future__ import annotations

from typing import Any, Callable, Iterable, Optional

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QWidget,
    QVBoxLayout,
    QTableWidget,
    QTableWidgetItem,
)

from core.iteration_result import IterationResult
from .styles import MARGIN, SPACING, apply_table_style


class IterationsTableWidget(QWidget):
    """
    Обгортка над QTableWidget, адаптована під відображення
    табличного процесу мінімізації.

    Колонки:
        0: k          – номер ітерації
        1: α(step)    – крок (step size / ||Δx|| / alpha)
        2: x1         – перша координата
        3: x2         – друга координата
        4: f(x)       – значення цільової функції
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        self._build_ui()

    # ------------------------------------------------------------------
    # Побудова UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(MARGIN, MARGIN, MARGIN, MARGIN)
        layout.setSpacing(SPACING)

        self.table = QTableWidget(self)
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(
            ["k", "α (step)", "x1", "x2", "f(x)"]
        )

        apply_table_style(self.table)

        layout.addWidget(self.table)

    # ------------------------------------------------------------------
    # Публічне API
    # ------------------------------------------------------------------

    def clear_table(self) -> None:
        """Очистити всі рядки таблиці."""
        self.table.setRowCount(0)

    def add_iteration(
        self,
        iteration: IterationResult,
        step_value: Optional[float] = None,
    ) -> None:
        """
        Додати один рядок у таблицю за IterationResult.

        Parameters
        ----------
        iteration : IterationResult
            Об'єкт з index, x, f, step_norm, meta.
        step_value : Optional[float]
            Значення кроку. Якщо None — буде використано iteration.step_norm.
        """
        row = self.table.rowCount()
        self.table.insertRow(row)

        if step_value is None:
            step_value = float(iteration.step_norm)

        x = iteration.x
        f_val = float(iteration.f)

        def _item(text: Any) -> QTableWidgetItem:
            it = QTableWidgetItem(str(text))
            it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
            return it

        # k
        self.table.setItem(row, 0, _item(iteration.index))
        # α(step)
        self.table.setItem(row, 1, _item(f"{step_value:.3e}"))
        # x1, x2
        if x.size >= 1:
            self.table.setItem(row, 2, _item(f"{x[0]:.6f}"))
        else:
            self.table.setItem(row, 2, _item("—"))

        if x.size >= 2:
            self.table.setItem(row, 3, _item(f"{x[1]:.6f}"))
        else:
            self.table.setItem(row, 3, _item("—"))

        # f(x)
        self.table.setItem(row, 4, _item(f"{f_val:.6e}"))

    def populate(
        self,
        iterations: Iterable[IterationResult],
        step_getter: Optional[Callable[[IterationResult], Optional[float]]] = None,
    ) -> None:
        """
        Повністю перезаповнити таблицю трасою ітерацій.

        Parameters
        ----------
        iterations : Iterable[IterationResult]
            Список/ітератор з IterationResult.
        step_getter : Optional[Callable[[IterationResult], Optional[float]]]
            Функція, яка повертає "крок" для кожної ітерації.
            Якщо None — крок береться з iteration.meta["alpha"]
            (якщо є), інакше з iteration.step_norm.
        """
        self.clear_table()

        if step_getter is None:
            def step_getter_default(it: IterationResult) -> Optional[float]:
                # Якщо метод зберігає alpha в meta — використовуємо його
                if "alpha" in (it.meta or {}):
                    return float(it.meta["alpha"])
                return float(it.step_norm)

            step_getter = step_getter_default

        for it in iterations:
            step_value = step_getter(it)
            self.add_iteration(it, step_value=step_value)
