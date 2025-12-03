"""
main_window.py

Головне вікно GUI-застосунку мінімізації багатовимірних унімодальних функцій.

Зліва — панель керування (ControlPanelWidget):
    - вибір функції;
    - вибір методу;
    - початкова точка x0 = (x1, x2);
    - eps (точність);
    - max_iter;
    - опція "Запустити всі методи";
    - кнопки "Запустити", "Очистити", "Вихід".

Справа — таблиця ітерацій (IterationsTableWidget) + статистика та область для графіка (PlotView).

Реальна логіка запуску оптимізації підключається через сигнал
MainWindow.optimizationRequested(OptimizationConfig).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QStatusBar,
    QSplitter,
    QLabel,
)

from core.iteration_result import IterationResult
from ui.control_panel import ControlPanelWidget, OptimizationConfig
from ui.table_view import IterationsTableWidget
from ui.plot_view import PlotView
from ui.dialogs import show_about
from ui.styles import (
    apply_table_style,
    apply_groupbox_flat_style,
    apply_card_style,
    apply_label_muted,
    MARGIN,
    SPACING,
)


class MainWindow(QMainWindow):
    """
    Головне вікно GUI.

    Сигнали:
        optimizationRequested(OptimizationConfig) —
            емиться при натисканні "Запустити" в панелі керування.
    """

    optimizationRequested = pyqtSignal(OptimizationConfig)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        self.setWindowTitle("Мінімізація багатовимірних функцій")
        self.resize(1200, 700)

        self._create_actions()
        self._create_menu()
        self._create_status_bar()
        self._create_central_layout()
        self._connect_signals()

    # ------------------------------------------------------------------
    # Створення меню, статус-бару, центру
    # ------------------------------------------------------------------

    def _create_actions(self) -> None:
        self.action_exit = QAction("Вихід", self)
        self.action_exit.setShortcut("Ctrl+Q")

        self.action_about = QAction("Про програму", self)

    def _create_menu(self) -> None:
        menu_bar = self.menuBar()

        file_menu = menu_bar.addMenu("Файл")
        file_menu.addAction(self.action_exit)

        help_menu = menu_bar.addMenu("Довідка")
        help_menu.addAction(self.action_about)

    def _create_status_bar(self) -> None:
        status = QStatusBar(self)
        self.setStatusBar(status)
        status.showMessage("Готово")

    def _create_central_layout(self) -> None:
        """
        Центральна частина: Splitter з
        - ліворуч: ControlPanelWidget + картинка знизу;
        - праворуч: IterationsTableWidget + статистика + PlotView.
        """
        central = QWidget(self)
        self.setCentralWidget(central)

        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)

        # -------- Ліва панель: керування + картинка знизу --------
        left_widget = QWidget(self)
        left_layout = QVBoxLayout(left_widget)
        left_layout.setContentsMargins(MARGIN, MARGIN, MARGIN, MARGIN)
        left_layout.setSpacing(SPACING)

        self.control_panel = ControlPanelWidget(left_widget)

        # Картинка внизу зліва
        self.left_image_label = QLabel(left_widget)
        self.left_image_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom)

        pix = QPixmap("images/bg_main.png")
        if not pix.isNull():
            # Трохи масштабуємо, щоб не було занадто велике (можеш змінити 600)
            scaled = pix.scaledToWidth(600, Qt.TransformationMode.SmoothTransformation)
            self.left_image_label.setPixmap(scaled)
        else:
            # Якщо картинка не знайшлася — просто ховаємо label
            self.left_image_label.hide()

        left_layout.addWidget(self.control_panel)
        left_layout.addStretch()              # штовхає картинку вниз
        left_layout.addWidget(self.left_image_label)

        splitter.addWidget(left_widget)

        # -------- Права панель результатів --------
        results_widget = QWidget(self)
        results_layout = QVBoxLayout(results_widget)
        results_layout.setContentsMargins(0, 0, 0, 0)
        results_layout.setSpacing(0)

        self.iterations_table = IterationsTableWidget(results_widget)

        # --- Статистика під таблицею ---
        self.label_func_evals = QLabel(
            "Кількість обчислень f(x) (включно з лінійним пошуком): –",
            results_widget,
        )
        self.label_outer_iters = QLabel("Кількість зовнішніх ітерацій: –", results_widget)
        self.label_last_step = QLabel("Кінцевий крок пошуку: –", results_widget)

        apply_label_muted(self.label_func_evals)
        apply_label_muted(self.label_outer_iters)
        apply_label_muted(self.label_last_step)

        stats_layout = QHBoxLayout()
        stats_layout.setContentsMargins(MARGIN, 4, MARGIN, 4)
        stats_layout.setSpacing(SPACING)
        stats_layout.addWidget(self.label_func_evals)
        stats_layout.addWidget(self.label_outer_iters)
        stats_layout.addWidget(self.label_last_step)
        stats_layout.addStretch()

        self.plot_view = PlotView(results_widget)

        results_layout.addWidget(self.iterations_table)
        results_layout.addLayout(stats_layout)
        results_layout.addWidget(self.plot_view, stretch=1)

        splitter.addWidget(results_widget)
        splitter.setStretchFactor(0, 0)  # панель керування
        splitter.setStretchFactor(1, 1)  # права частина розтягується

        # Початковий ресет статистики
        self.update_run_stats(None, None)

    # ------------------------------------------------------------------
    # Зв'язування сигналів
    # ------------------------------------------------------------------

    def _connect_signals(self) -> None:
        # Меню
        self.action_exit.triggered.connect(self.close)
        self.action_about.triggered.connect(lambda: show_about(self))

        # Панель керування
        self.control_panel.exitRequested.connect(self.close)
        self.control_panel.clearRequested.connect(self._on_clear_requested)
        self.control_panel.runRequested.connect(self._on_run_requested)

    # ------------------------------------------------------------------
    # Обробники подій від панелі керування
    # ------------------------------------------------------------------

    def _on_run_requested(self, cfg: OptimizationConfig) -> None:
        """
        Натиснута кнопка "Запустити" на ControlPanelWidget.
        """
        # Почистимо вивід перед запуском
        self.clear_results()

        msg = (
            f"Запуск: func={cfg.function_key}, method={cfg.method_key}, "
            f"x0={cfg.x0.tolist()}, eps={cfg.eps}, max_iter={cfg.max_iter}"
        )
        self.statusBar().showMessage(msg)

        # Проксі-сигнал для контролера
        self.optimizationRequested.emit(cfg)

    def _on_clear_requested(self) -> None:
        """
        Натиснута кнопка "Очистити" на ControlPanelWidget.
        """
        self.clear_results()
        self.statusBar().showMessage("Очищено")

    # ------------------------------------------------------------------
    # Публічне API для контролера / движка
    # ------------------------------------------------------------------

    def clear_results(self) -> None:
        """
        Очистити таблицю та скинути графік у плейсхолдер, а також статистику.
        """
        self.clear_iterations_table()
        self.plot_view.show_placeholder()
        self.update_run_stats(None, None)

    def clear_iterations_table(self) -> None:
        """
        Очистка таблиці ітерацій (сумісно з попереднім API).
        """
        self.iterations_table.clear_table()

    def add_iteration(
        self,
        iteration: IterationResult,
        step_value: float | None = None,
    ) -> None:
        """
        Додати ітерацію в таблицю через IterationsTableWidget.
        """
        self.iterations_table.add_iteration(iteration, step_value=step_value)

    def add_iteration_row(
        self,
        k: int,
        x: np.ndarray,
        f_val: float,
        step_value: float | None = None,
    ) -> None:
        """
        Сумісний з попередньою версією метод:
        додає рядок у таблицю, відновлюючи IterationResult з примітивів.

        Використовується, якщо десь ще викликається старий API.
        """
        if step_value is None:
            step_norm = 0.0
        else:
            step_norm = float(step_value)

        it = IterationResult(
            index=int(k),
            x=np.array(x, dtype=float),
            f=float(f_val),
            step_norm=step_norm,
            meta={},
        )
        self.add_iteration(it, step_value=step_value)

    def update_fk_plot(self, iterations: list[IterationResult]) -> None:
        """
        Оновити графік f(k) за трасою ітерацій.
        """
        self.plot_view.plot_fk(iterations)

    def update_contour_trajectory(
        self,
        func,
        iterations: list[IterationResult],
    ) -> None:
        """
        Оновити contour plot + траєкторію оптимізації.
        func        – цільова функція f(x)
        iterations  – трасa (IterationResult) з OptimizationEngine.
        """
        self.plot_view.plot_contour_trajectory(func, iterations)

    def update_run_stats(
        self,
        func_evals: int | None,
        last_step: float | None,
        n_outer_iters: int | None = None,
    ) -> None:
        """
        Оновити підписи під таблицею:
            - кількість викликів цільової функції;
            - кількість зовнішніх ітерацій;
            - фінальний крок пошуку.
        """
        if func_evals is None:
            self.label_func_evals.setText(
                "Кількість обчислень f(x) (включно з лінійним пошуком): –"
            )
        else:
            self.label_func_evals.setText(
                f"Кількість обчислень f(x) (включно з лінійним пошуком): {func_evals}"
            )

        if n_outer_iters is None:
            self.label_outer_iters.setText("Кількість зовнішніх ітерацій: –")
        else:
            self.label_outer_iters.setText(
                f"Кількість зовнішніх ітерацій: {n_outer_iters}"
            )

        if last_step is None:
            self.label_last_step.setText("Кінцевий крок пошуку: –")
        else:
            self.label_last_step.setText(
                f"Кінцевий крок пошуку: {last_step:.3e}"
            )


# ---------------------------------------------------------------------------
# Точка входу для ручного запуску GUI (для швидкого тесту)
# ---------------------------------------------------------------------------

def main() -> None:
    import sys

    app = QApplication(sys.argv)
    # Якщо хочеш, можеш тут уже підключити apply_app_style(app) з ui.styles
    from ui.styles import apply_app_style

    apply_app_style(app)

    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
