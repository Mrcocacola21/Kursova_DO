# tests/test_engine_basic.py

import numpy as np

from core.engine import OptimizationEngine
from core.optimizer_base import StepResult


class DummyOptimizer:
    """
    Дуже простий оптимізатор для тесту движка:
    x_{k+1} = 0.5 * x_k, f(x) = ||x||^2
    """

    def __init__(self) -> None:
        self.name = "Dummy"
        self.func_evals = 0
        self.grad_evals = 0
        self.hess_evals = 0
        self._iter = 0

    def reset(self) -> None:
        self._iter = 0
        self.func_evals = 0
        self.grad_evals = 0
        self.hess_evals = 0

    def initialize(self, x0: np.ndarray) -> None:
        # Нічого особливого, просто тримаємо лічильник
        self._iter = 0

    # Движок очікує саме eval_f
    def eval_f(self, x: np.ndarray) -> float:
        self.func_evals += 1
        return float(np.dot(x, x))

    # Движок чекає step(x_k) -> StepResult
    def step(self, x_k: np.ndarray) -> StepResult:
        self._iter += 1
        x_new = 0.5 * np.asarray(x_k, dtype=float)
        f_new = self.eval_f(x_new)
        step = np.linalg.norm(x_new - x_k)
        meta = {}
        return StepResult(x_new=x_new, f_new=f_new, step_norm=step, meta=meta)


def _expected_iters(x0: np.ndarray, tol_step: float, max_iter: int) -> int:
    """
    Скільки ітерацій повинно бути у DummyOptimizer,
    якщо критерій зупинки тільки по norm(step) < tol_step.
    """
    norm_v = float(np.linalg.norm(x0))
    for k in range(1, max_iter + 1):
        step_norm = (0.5 ** k) * norm_v
        if step_norm < tol_step:
            return k
    return max_iter


def test_engine_stops_by_step_norm_and_counts_evals() -> None:
    engine = OptimizationEngine(tol_step=1e-3, tol_f=0.0, max_iter=100)
    opt = DummyOptimizer()

    x0 = np.array([4.0, 3.0])  # norm = 5
    result = engine.run(opt, x0=x0)

    expected_n_iter = _expected_iters(x0, tol_step=1e-3, max_iter=100)

    # 1) Кількість ітерацій
    assert result.n_iter == expected_n_iter
    assert len(result.iterations) == expected_n_iter + 1  # включно з k=0

    # 2) Причина зупинки
    assert result.stopped_by == "step_norm"

    # 3) Кількість викликів f:
    # один раз для x0 + по одному на кожен step
    assert result.func_evals == expected_n_iter + 1

    # 4) Останній крок справді менший tol_step
    last_it = result.iterations[-1]
    assert last_it.step_norm < 1e-3
