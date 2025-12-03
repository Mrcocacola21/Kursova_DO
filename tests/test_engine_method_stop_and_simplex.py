# tests/test_engine_method_stop_and_simplex.py

import numpy as np

from core.engine import OptimizationEngine
from core.optimizer_base import StepResult


class MethodStopOptimizer:
    """
    Оптимізатор, який просить зупинку через meta['stopped_by'].
    """

    def __init__(self, stop_after: int = 3) -> None:
        self.name = "MethodStop"
        self.func_evals = 0
        self.grad_evals = 0
        self.hess_evals = 0
        self._k = 0
        self._stop_after = stop_after

    def reset(self) -> None:
        self._k = 0
        self.func_evals = 0

    def initialize(self, x0: np.ndarray) -> None:
        self._k = 0

    def eval_f(self, x: np.ndarray) -> float:
        self.func_evals += 1
        return float(np.dot(x, x))

    def step(self, x_k: np.ndarray) -> StepResult:
        self._k += 1
        x_new = x_k - 0.1  # будь-який зсув
        f_new = self.eval_f(x_new)
        step = float(np.linalg.norm(x_new - x_k))
        meta = {}
        if self._k >= self._stop_after:
            meta["stopped_by"] = "grad_norm"
        return StepResult(x_new=x_new, f_new=f_new, step_norm=step, meta=meta)


def test_engine_respects_method_stop_reason() -> None:
    engine = OptimizationEngine(tol_step=1e-12, tol_f=0.0, max_iter=100)
    opt = MethodStopOptimizer(stop_after=3)

    x0 = np.array([0.0, 0.0])
    result = engine.run(opt, x0=x0)

    # Маємо рівно 3 зовнішні ітерації
    assert result.n_iter == 3
    assert result.stopped_by == "method:grad_norm"


class SimplexDiameterOptimizer:
    """
    Емуляція direct-search, де основний критерій — simplex_diameter.
    step_norm завжди великий, але simplex_diameter зменшується.
    """

    def __init__(self) -> None:
        self.name = "SimplexDummy"
        self.func_evals = 0
        self.grad_evals = 0
        self.hess_evals = 0
        self._diameter = 10.0

    def reset(self) -> None:
        self._diameter = 10.0
        self.func_evals = 0

    def initialize(self, x0: np.ndarray) -> None:
        pass

    def eval_f(self, x: np.ndarray) -> float:
        self.func_evals += 1
        return float(np.dot(x, x))

    def step(self, x_k: np.ndarray) -> StepResult:
        # Робимо будь-який крок, але norm(step) тримаємо великою
        x_new = x_k + np.array([1.0, 0.0])
        f_new = self.eval_f(x_new)
        step_norm = 100.0  # завжди > tol_step

        # simplex_diameter повільно падає
        self._diameter -= 1.0
        meta = {"simplex_diameter": self._diameter}
        return StepResult(x_new=x_new, f_new=f_new, step_norm=step_norm, meta=meta)


def test_engine_uses_simplex_diameter_instead_of_step_norm() -> None:
    engine = OptimizationEngine(tol_step=0.9, tol_f=0.0, max_iter=50)
    opt = SimplexDiameterOptimizer()

    x0 = np.array([0.0, 0.0])
    result = engine.run(opt, x0=x0)

    # simplex_diameter стартує з 10 та зменшується на 1,
    # зупинка має спрацювати, коли diameter < 0.9 -> після 10 кроків.
    assert result.n_iter == 10
    assert result.stopped_by == "step_norm"

    # Перевірка, що step_norm фінальної ітерації все ще великий,
    # але simplex_diameter вже маленький (скоріше sanity-check через meta).
    last_meta = result.iterations[-1].meta
    assert last_meta["simplex_diameter"] < 0.9
