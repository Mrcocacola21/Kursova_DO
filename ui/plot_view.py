"""
plot_view.py

Віджет для відображення графіків процесу мінімізації:

    - Графік f(k): значення цільової функції від номера ітерації.
    - Contour plot цільової функції у просторі (x1, x2) з накладеною
      траєкторією оптимізації.
    - 3D-графік поверхні f(x1, x2) з накладеною траєкторією.

Використовується в головному вікні як права частина (графічний вивід).
"""

from __future__ import annotations

from typing import Callable, List, Optional

import numpy as np
from PyQt6.QtWidgets import QWidget, QVBoxLayout

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  # для 3D-проєкції

from core.iteration_result import IterationResult
from .styles import MARGIN, SPACING, apply_card_style


class PlotView(QWidget):
    """
    Віджет, що інкапсулює Matplotlib-графік.

    Публічне API:
        - show_placeholder()
        - plot_fk(iterations)
        - plot_contour_trajectory(func, iterations, levels=..., ...)
    """

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("plotView")

        self._build_ui()

    # ------------------------------------------------------------------
    # Побудова UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(MARGIN, MARGIN, MARGIN, MARGIN)
        layout.setSpacing(SPACING)

        # Картка з білим фоном / рамкою
        apply_card_style(self)

        self.figure = Figure(figsize=(6, 5))
        self.canvas = FigureCanvas(self.figure)

        # Три підграфіки через GridSpec:
        #   верхній ряд (2 колонки об'єднані) — f(k)
        #   нижній ряд: зліва contour, справа surface (3D)
        gs = self.figure.add_gridspec(2, 2, height_ratios=[1, 1.2])

        self.ax_fk = self.figure.add_subplot(gs[0, :])              # f(k)
        self.ax_contour = self.figure.add_subplot(gs[1, 0])         # contour
        self.ax_surface = self.figure.add_subplot(gs[1, 1], projection="3d")  # surface

        self.figure.tight_layout(pad=2.0)

        layout.addWidget(self.canvas)

        # Початковий плейсхолдер
        self.show_placeholder()

    # ------------------------------------------------------------------
    # Внутрішні хелпери
    # ------------------------------------------------------------------

    def _clear_all_axes(self) -> None:
        self.ax_fk.clear()
        self.ax_contour.clear()
        self.ax_surface.clear()

    def _redraw(self) -> None:
        self.figure.tight_layout(pad=2.0)
        self.canvas.draw_idle()

    # ------------------------------------------------------------------
    # Публічні методи
    # ------------------------------------------------------------------

    def show_placeholder(self) -> None:
        """
        Показати простий плейсхолдер замість графіка.
        Очищає всі підграфіки і пише текст в верхньому.
        """
        self._clear_all_axes()

        self.ax_fk.text(
            0.5,
            0.5,
            "Графіки процесу мінімізації\nбудуть побудовані\nпісля запуску",
            ha="center",
            va="center",
            transform=self.ax_fk.transAxes,
        )
        self.ax_fk.set_xticks([])
        self.ax_fk.set_yticks([])
        self.ax_fk.set_title("")

        # Нижні осі просто очищені
        self.ax_contour.set_xticks([])
        self.ax_contour.set_yticks([])
        self.ax_contour.set_title("")

        self.ax_surface.set_xticks([])
        self.ax_surface.set_yticks([])
        self.ax_surface.set_zticks([])
        self.ax_surface.set_title("")

        self._redraw()

    def plot_fk(self, iterations: List[IterationResult]) -> None:
        """
        Побудувати графік f(k) за списком IterationResult (верхній графік).
        """
        self.ax_fk.clear()

        if not iterations:
            self.show_placeholder()
            return

        ks = [it.index for it in iterations]
        fs = [float(it.f) for it in iterations]

        self.ax_fk.plot(ks, fs, marker="o")
        self.ax_fk.set_xlabel("k (номер ітерації)")
        self.ax_fk.set_ylabel("f(x_k)")
        self.ax_fk.set_title("Графік f(k)")
        self.ax_fk.grid(True)

        self._redraw()

    def plot_contour_trajectory(
        self,
        func: Callable[[np.ndarray], float],
        iterations: List[IterationResult],
        levels: int = 20,
        padding: float = 0.5,
        grid_size: int = 100,
    ) -> None:
        """
        Побудувати contour plot цільової функції в площині (x1, x2)
        та накласти траєкторію оптимізації (нижній лівий графік),
        а також 3D-поверхню f(x1, x2) з траєкторією (нижній правий графік).

        Parameters
        ----------
        func : Callable[[np.ndarray], float]
            Цільова функція f(x), x – np.ndarray розмірності 2.
        iterations : List[IterationResult]
            Траса ітерацій (x_k, f_k).
        levels : int
            Кількість рівнів ізоліній.
        padding : float
            Додатковий відступ навколо траєкторії по обох осях.
        grid_size : int
            Розмір сітки для побудови (grid_size x grid_size).
        """
        self.ax_contour.clear()
        self.ax_surface.clear()

        if not iterations:
            self.show_placeholder()
            return

        xs = np.array([it.x for it in iterations], dtype=float)
        if xs.ndim != 2 or xs.shape[1] != 2:
            # На всякий випадок fallback, якщо не 2D
            # Не чіпаємо f(k), тільки нижні графіки:
            self.ax_contour.text(
                0.5,
                0.5,
                "Contour/поверхня доступні\nлише для задачі в R²",
                ha="center",
                va="center",
                transform=self.ax_contour.transAxes,
            )
            self.ax_surface.text(
                0.5,
                0.5,
                "Неможливо побудувати\n3D-поверхню",
                ha="center",
                va="center",
                transform=self.ax_surface.transAxes,
            )
            self._redraw()
            return

        # Область побудови беремо по траєкторії + невеликий запас
        x1_min, x1_max = xs[:, 0].min(), xs[:, 0].max()
        x2_min, x2_max = xs[:, 1].min(), xs[:, 1].max()

        # Якщо всі точки майже збігаються, розширюємо діапазон
        if abs(x1_max - x1_min) < 1e-9:
            x1_min -= 1.0
            x1_max += 1.0
        if abs(x2_max - x2_min) < 1e-9:
            x2_min -= 1.0
            x2_max += 1.0

        x1_min -= padding
        x1_max += padding
        x2_min -= padding
        x2_max += padding

        x1_vals = np.linspace(x1_min, x1_max, grid_size)
        x2_vals = np.linspace(x2_min, x2_max, grid_size)
        X1, X2 = np.meshgrid(x1_vals, x2_vals)

        # Обчислюємо f на сітці
        Z = np.zeros_like(X1)
        for i in range(grid_size):
            for j in range(grid_size):
                x_vec = np.array([X1[i, j], X2[i, j]], dtype=float)
                Z[i, j] = func(x_vec)

        # ---------------- Contour plot (нижній лівий) ----------------
        contour = self.ax_contour.contour(
            X1,
            X2,
            Z,
            levels=levels,
        )
        self.ax_contour.clabel(contour, inline=True, fontsize=8)

        # Траєкторія оптимізації
        x1_traj = xs[:, 0]
        x2_traj = xs[:, 1]

        self.ax_contour.plot(
            x1_traj,
            x2_traj,
            marker="o",
            linestyle="-",
            label="Траєкторія",
        )
        # Старт
        self.ax_contour.scatter(
            x1_traj[0],
            x2_traj[0],
            marker="s",
            s=60,
            label="Старт",
        )
        # Фініш
        self.ax_contour.scatter(
            x1_traj[-1],
            x2_traj[-1],
            marker="*",
            s=120,
            label="Мінімум",
        )

        self.ax_contour.set_xlabel("x1")
        self.ax_contour.set_ylabel("x2")
        self.ax_contour.set_title("Contour plot + траєкторія оптимізації")
        self.ax_contour.grid(True)
        self.ax_contour.legend(loc="best")

        # ---------------- Surface plot (нижній правий) ----------------
        self.ax_surface.plot_surface(
            X1,
            X2,
            Z,
            rstride=1,
            cstride=1,
            cmap="viridis",
            edgecolor="none",
            alpha=0.9,
        )

        # Траєкторія на поверхні
        z_traj = np.array([func(x) for x in xs], dtype=float)
        self.ax_surface.plot(
            x1_traj,
            x2_traj,
            z_traj,
            color="red",
            marker="o",
            linestyle="-",
            label="Траєкторія",
        )
        self.ax_surface.scatter(
            [x1_traj[0]],
            [x2_traj[0]],
            [z_traj[0]],
            color="yellow",
            marker="s",
            s=40,
            label="Старт",
        )
        self.ax_surface.scatter(
            [x1_traj[-1]],
            [x2_traj[-1]],
            [z_traj[-1]],
            color="black",
            marker="*",
            s=80,
            label="Мінімум",
        )

        self.ax_surface.set_xlabel("x1")
        self.ax_surface.set_ylabel("x2")
        self.ax_surface.set_zlabel("f(x1, x2)")
        self.ax_surface.set_title("Поверхня f(x1, x2) + траєкторія")

        self._redraw()
