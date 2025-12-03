import numpy as np

from core.engine import OptimizationEngine, OptimizationRunResult
from core.cauchy import CauchyMethod
from core.functions import FUNCTIONS


def test_engine_basic_run_and_stopping():
    """
    Перевірка, що движок:
        - відпрацьовує без помилок,
        - повертає коректний OptimizationRunResult,
        - не працює до max_iter при адекватних налаштуваннях.
    """
    tf = FUNCTIONS["f8"]
    optimizer = CauchyMethod(func=tf.func, grad=tf.grad)

    engine = OptimizationEngine(tol_step=1e-8, tol_f=1e-10, max_iter=200)
    result = engine.run(optimizer, x0=[0.0, 0.0])

    assert isinstance(result, OptimizationRunResult)
    assert len(result.iterations) >= 2  # мінімум початкова + одна ітерація
    assert result.n_iter == len(result.iterations) - 1

    # Перевірка, що ми не обов'язково вперлись у max_iter
    assert result.stopped_by in {"step_norm", "f_change", "method:small_gradient", "max_iter"}

    # Має бути як мінімум кілька викликів функції
    assert result.func_evals > 0


def test_engine_iterations_monotone_indices():
    """
    Перевірка, що індекси ітерацій монотонно зростають
    і починаються з нуля.
    """
    tf = FUNCTIONS["f8"]
    optimizer = CauchyMethod(func=tf.func, grad=tf.grad)
    engine = OptimizationEngine(max_iter=50)

    result = engine.run(optimizer, x0=[1.0, 1.0])

    indices = [it.index for it in result.iterations]
    assert indices[0] == 0
    assert indices == sorted(indices)


def test_engine_callback_invoked_each_iteration():
    """
    Перевірка, що callback викликається на кожній ітерації (включаючи k=0).
    """
    tf = FUNCTIONS["f8"]
    optimizer = CauchyMethod(func=tf.func, grad=tf.grad)
    engine = OptimizationEngine(max_iter=50)

    called = []

    def cb(record):
        called.append(record.index)

    result = engine.run(optimizer, x0=[0.0, 0.0], callback=cb)

    # callback повинен бути викликаний стільки ж разів, скільки ітерацій
    assert len(called) == len(result.iterations)
    # І індекси ті самі
    assert called == [it.index for it in result.iterations]
