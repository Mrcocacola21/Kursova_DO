# tests/test_results_summary.py

import numpy as np

from core.results_summary import ResultsSummary


class FakeRun:
    def __init__(self, method_name: str, f_star: float) -> None:
        self.method_name = method_name
        self.x_star = np.array([1.0, 2.0])
        self.f_star = f_star
        self.n_iter = 7
        self.func_evals = 20
        self.grad_evals = 10
        self.hess_evals = 0
        self.stopped_by = "step_norm"


def test_results_summary_as_rows_and_best_by_f() -> None:
    summary = ResultsSummary()
    run1 = FakeRun("Cauchy", 1.0)
    run2 = FakeRun("Newton", 0.1)
    run3 = FakeRun("FR", 0.5)

    summary.add_run(run1)
    summary.add_run(run2)
    summary.add_run(run3)

    rows = summary.as_rows()
    assert len(rows) == 3

    # Перевіримо структуру першого рядка
    row = rows[0]
    assert "method" in row
    assert "f_star" in row
    assert "x_star" in row
    assert "n_iter" in row
    assert row["method"] == "Cauchy"
    assert isinstance(row["x_star"], list)
    assert row["x_star"] == [1.0, 2.0]

    # Найкращий метод за f* — Newton
    best = summary.best_by_f()
    assert best is run2
    assert best.method_name == "Newton"


def test_results_summary_best_by_f_empty_or_missing() -> None:
    summary = ResultsSummary()
    assert summary.best_by_f() is None

    # Run без f_star повинен ігноруватись
    class NoF:
        def __init__(self) -> None:
            self.method_name = "Bad"
            self.x_star = np.array([0.0, 0.0])
            self.f_star = None
            self.n_iter = 0
            self.func_evals = 0
            self.grad_evals = 0
            self.hess_evals = 0
            self.stopped_by = "nan"

    summary.add_run(NoF())
    assert summary.best_by_f() is None
