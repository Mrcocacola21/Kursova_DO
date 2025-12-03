"""
styles.py

Єдине місце для оформлення стилю GUI застосунку.

Тут визначені:
    - палітра кольорів;
    - відступи / скруглення / шрифти;
    - загальний stylesheet для Qt;
    - хелпери для стилізації таблиць, groupbox'ів, кнопок і т.п.

Ідея:
    - світла, "airy" тема з м'якими тінями та акцентним кольором;
    - мінімум ручного форматування в інших модулях —
      вони просто викликають apply_*() функції.
"""

from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtGui import QColor, QFont, QPalette
from PyQt6.QtWidgets import (
    QApplication,
    QWidget,
    QTableWidget,
    QHeaderView,
    QGroupBox,
    QPushButton,
    QLabel,
)


# ---------------------------------------------------------------------------
# Базові константи оформлення
# ---------------------------------------------------------------------------

MARGIN: int = 10
SPACING: int = 8
RADIUS: int = 8

FONT_FAMILY: str = "Segoe UI"
FONT_SIZE: int = 10

# ---------------------------------------------------------------------------
# Палітра кольорів застосунку
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AppPalette:
    # Базові
    background: str = "#f5f7fb"
    surface: str = "#ffffff"
    surface_alt: str = "#f0f2f7"

    # Текст
    text_main: str = "#1f2430"
    text_muted: str = "#70758a"
    text_inverse: str = "#ffffff"

    # Акцент
    accent: str = "#3b82f6"      # м'який синій (primary)
    accent_soft: str = "#dbeafe"
    accent_strong: str = "#1d4ed8"

    # Структура / бордери
    border: str = "#dde1ea"
    border_strong: str = "#c3c9d6"

    # Статуси
    success: str = "#16a34a"
    warning: str = "#f59e0b"
    error: str = "#dc2626"


PALETTE = AppPalette()


# ---------------------------------------------------------------------------
# Загальний stylesheet для всього застосунку
# ---------------------------------------------------------------------------

def build_app_stylesheet() -> str:
    """
    Згенерувати загальний стилевий аркуш для всього застосунку.

    Його бажано застосувати один раз у app.py:
        app.setStyleSheet(build_app_stylesheet())
    """
    p = PALETTE

    # Використовуємо f-string, щоб усі кольори тягнулися з одного місця.
    return f"""
    QWidget {{
        background-color: {p.background};
        color: {p.text_main};
        font-family: "{FONT_FAMILY}";
        font-size: {FONT_SIZE}pt;
    }}

    QMainWindow {{
        background-color: {p.background};
    }}

    QGroupBox {{
        background-color: {p.surface};
        border: 1px solid {p.border};
        border-radius: {RADIUS}px;
        margin-top: 16px;
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        left: 12px;
        padding: 0 4px;
        color: {p.text_muted};
        font-weight: 600;
    }}

    QMenuBar {{
        background-color: {p.surface};
        color: {p.text_main};
    }}
    QMenuBar::item {{
        padding: 4px 10px;
        background: transparent;
    }}
    QMenuBar::item:selected {{
        background: {p.accent_soft};
        color: {p.accent_strong};
        border-radius: 4px;
    }}

    QMenu {{
        background-color: {p.surface};
        border: 1px solid {p.border};
    }}
    QMenu::item {{
        padding: 4px 16px;
    }}
    QMenu::item:selected {{
        background-color: {p.accent_soft};
        color: {p.accent_strong};
    }}

    QStatusBar {{
        background-color: {p.surface};
        color: {p.text_muted};
    }}

    QPushButton {{
        background-color: {p.accent};
        color: {p.text_inverse};
        border-radius: {RADIUS}px;
        border: none;
        padding: 6px 14px;
        font-weight: 500;
    }}
    QPushButton:hover {{
        background-color: {p.accent_strong};
    }}
    QPushButton:pressed {{
        background-color: {p.accent_strong};
        padding-top: 7px;
        padding-bottom: 5px;
    }}
    QPushButton:disabled {{
        background-color: {p.border};
        color: {p.text_muted};
    }}

    QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {{
        background-color: {p.surface};
        border: 1px solid {p.border};
        border-radius: {RADIUS - 2}px;
        padding: 4px 6px;
    }}
    QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
        border: 1px solid {p.accent};
        background-color: {p.surface_alt};
    }}

    QCheckBox {{
        spacing: 6px;
    }}
    QCheckBox::indicator {{
        width: 14px;
        height: 14px;
        border-radius: 3px;
        border: 1px solid {p.border_strong};
        background: {p.surface_alt};
    }}
    QCheckBox::indicator:checked {{
        background: {p.accent};
        border-color: {p.accent_strong};
    }}

    QTableWidget {{
        background-color: {p.surface};
        border: 1px solid {p.border};
        border-radius: {RADIUS}px;
        gridline-color: {p.border};
    }}
    QHeaderView::section {{
        background-color: {p.surface_alt};
        color: {p.text_muted};
        padding: 4px 6px;
        border: none;
        border-right: 1px solid {p.border};
        font-weight: 600;
    }}

    QScrollBar:vertical {{
        border: none;
        background: transparent;
        width: 10px;
        margin: 2px 0 2px 0;
    }}
    QScrollBar::handle:vertical {{
        background: {p.border_strong};
        border-radius: 4px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {p.accent};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0;
    }}

    QToolTip {{
        background-color: {p.surface};
        color: {p.text_main};
        border: 1px solid {p.border};
        border-radius: 4px;
        padding: 4px 6px;
    }}
    """


def apply_app_style(app: QApplication) -> None:
    """
    Застосувати палітру та stylesheet до всього застосунку.

    Викликати один раз в app.py:
        app = QApplication(sys.argv)
        apply_app_style(app)
    """
    # Базова палітра (щоб системні елементи виглядали гармонійно)
    palette = app.palette()

    palette.setColor(QPalette.ColorRole.Window, QColor(PALETTE.background))
    palette.setColor(QPalette.ColorRole.Base, QColor(PALETTE.surface))
    palette.setColor(QPalette.ColorRole.AlternateBase, QColor(PALETTE.surface_alt))
    palette.setColor(QPalette.ColorRole.Text, QColor(PALETTE.text_main))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(PALETTE.text_main))
    palette.setColor(QPalette.ColorRole.Button, QColor(PALETTE.accent))
    palette.setColor(QPalette.ColorRole.ButtonText, QColor(PALETTE.text_inverse))
    palette.setColor(QPalette.ColorRole.Highlight, QColor(PALETTE.accent))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor(PALETTE.text_inverse))

    app.setPalette(palette)

    # Базовий шрифт
    font = QFont(FONT_FAMILY, FONT_SIZE)
    app.setFont(font)

    # Загальний stylesheet
    app.setStyleSheet(build_app_stylesheet())


# ---------------------------------------------------------------------------
# Хелпери для окремих віджетів
# ---------------------------------------------------------------------------

def apply_groupbox_flat_style(group: QGroupBox) -> None:
    """
    Легке додаткове оформлення групбоксу:
        - відступи;
        - трохи більший шрифт для заголовка (можна при бажанні).
    """
    group.setContentsMargins(MARGIN, MARGIN, MARGIN, MARGIN)


def apply_table_style(table: QTableWidget) -> None:
    """
    Стандартний вигляд таблиць (ітерацій, зведень, тощо).

    Викликається після створення QTableWidget.
    """
    table.setAlternatingRowColors(True)
    table.setShowGrid(True)
    table.verticalHeader().setVisible(False)

    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)

    table.setSortingEnabled(False)
    table.setCornerButtonEnabled(False)


def apply_button_secondary(button: QPushButton) -> None:
    """
    Оформити кнопку як "secondary" (наприклад, Очистити / Вихід),
    не змінюючи глобального стилю completely, тільки через inline-стиль.
    """
    p = PALETTE
    button.setStyleSheet(
        f"""
        QPushButton {{
            background-color: {p.surface_alt};
            color: {p.text_main};
            border-radius: {RADIUS}px;
            border: 1px solid {p.border};
            padding: 6px 14px;
            font-weight: 500;
        }}
        QPushButton:hover {{
            background-color: {p.accent_soft};
        }}
        QPushButton:pressed {{
            background-color: {p.accent_soft};
            padding-top: 7px;
            padding-bottom: 5px;
        }}
        QPushButton:disabled {{
            background-color: {p.border};
            color: {p.text_muted};
        }}
        """
    )


def apply_label_muted(label: QLabel) -> None:
    """
    Зробити текст "приглушеним" (для підписів, додаткових пояснень).
    """
    palette = label.palette()
    palette.setColor(label.foregroundRole(), QColor(PALETTE.text_muted))
    label.setPalette(palette)


def apply_card_style(widget: QWidget) -> None:
    """
    Оформити довільний QWidget як "картку":
        - білий фон;
        - скруглені кути;
        - тонка рамка.
    Корисно для вкладених панелей.
    """
    p = PALETTE
    widget.setStyleSheet(
        f"""
        QWidget#{widget.objectName()} {{
            background-color: {p.surface};
            border-radius: {RADIUS}px;
            border: 1px solid {p.border};
        }}
        """
    )
