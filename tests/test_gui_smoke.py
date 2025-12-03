# tests/test_gui_smoke.py
"""
Прості smoke-тести для GUI:

- Перевірка створення QApplication та MainWindow.
- Перевірка, що ControlPanelWidget будує коректний OptimizationConfig.
- Перевірка, що OptimizationController може виконати один прогін
  (f8 + метод Коші) та заповнює таблицю ітерацій.
"""

from __future__ import annotations

import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication

from ui.main_window import MainWindow
from ui.control_panel import ControlPanelWidget, OptimizationConfig
from core.engine import OptimizationEngine
from app import OptimizationController


# ---------------------------------------------------------------------------
# Фікстура QApplication (один на всю сесію тестів)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def qapp():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


# ---------------------------------------------------------------------------
# Smoke: вікно створюється, основні віджети присутні
# ---------------------------------------------------------------------------

def test_main_window_constructs(qapp):
    window = MainWindow()

    # Перевіряємо, що ключові компоненти створені
    assert window.control_panel is not None
    assert window.iterations_table is not None
    assert window.plot_view is not None

    # Легка перевірка заголовка
    assert "Мінімізація" in window.windowTitle()

    window.close()


# ---------------------------------------------------------------------------
# Smoke: ControlPanelWidget.build_config() повертає валідний OptimizationConfig
# ---------------------------------------------------------------------------

def test_control_panel_build_config_default(qapp):
    panel = ControlPanelWidget()

    cfg = panel.build_config()

    assert isinstance(cfg, OptimizationConfig)
    # function_key повинен бути f1..f8
    assert cfg.function_key.startswith("f")
    assert 1 <= int(cfg.function_key[1:]) <= 8

    # method_key один із відомих
    assert cfg.method_key in {
        "cauchy",
        "fletcher_reeves",
        "polak_ribiere",
        "newton",
        "nelder_mead",
        "hook_jeeves",
    }

    # x0 — вектор розмірності 2
    assert isinstance(cfg.x0, np.ndarray)
    assert cfg.x0.shape == (2,)

    # eps та max_iter мають сенсовні значення
    assert cfg.eps > 0
    assert cfg.max_iter >= 1


# ---------------------------------------------------------------------------
# Smoke: один прогін контролера (f8 + метод Коші) заповнює таблицю
# ---------------------------------------------------------------------------

def test_controller_single_run_cauchy_f8_smoke(qapp):
    window = MainWindow()
    engine = OptimizationEngine()
    controller = OptimizationController(window, engine)

    # Невеликий cfg: f8 (квадратична), метод Коші, мало ітерацій
    cfg = OptimizationConfig(
        function_key="f8",
        method_key="cauchy",
        x0=np.array([0.0, 0.0], dtype=float),
        eps=1e-4,
        max_iter=50,
        run_all_methods=False,
    )

    # Викликаємо контролер напряму (емулюємо сигнал від GUI)
    controller.on_optimization_requested(cfg)

    # Перевіряємо, що в таблиці з'явились рядки
    row_count = window.iterations_table.table.rowCount()
    assert row_count > 0

    window.close()
