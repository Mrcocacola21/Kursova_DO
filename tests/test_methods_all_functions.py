# tests/test_methods_all_functions.py
"""
Перевірка, що КОЖЕН метод оптимізації коректно працює
для КОЖНОЇ з 8 цільових функцій.

Не вимагаємо ідеальної збіжності до глобального мінімуму
(це вже частково перевіряється на f8 в test_methods.py),
але гарантуємо, що:

    - запуск не падає з винятками;
    - результат має скінченне значення f*;
    - f* не гірше (менше або майже рівне), ніж значення в стартовій точці;
    - є принаймні одна ітерація;
    - структура iterations узгоджена з n_iter (є початкова точка k=0).
"""

from __future__ import annotations

import numpy as np
import pytest

from core.engine import OptimizationEngine, OptimizationRunResult
from core.functions import FUNCTIONS
from core.cauchy import CauchyMethod
from core.fletcher_reeves import FletcherReevesMethod
from core.polak_ribiere import PolakRibiereMethod
from core.newton import NewtonMethod
from core.nelder_mead import NelderMeadMethod
from core.hook_jeeves import HookJeevesMethod
from core.iteration_result import IterationResult


# Список усіх методів, з інформацією, чи потрібен grad/hess
METHODS = [
    ("cauchy", CauchyMethod, True, False),
    ("fletcher_reeves", FletcherReevesMethod, True, False),
    ("polak_ribiere", PolakRibiereMethod, True, False),
    ("newton", NewtonMethod, True, True),
    ("nelder_mead", NelderMeadMethod, False, False),
    ("hook_jeeves", HookJeevesMethod, False, False),
]

# Усі наші функції f1..f8
FUNCTION_KEYS = [f"f{i}" for i in range(1, 9)]


@pytest.mark.parametrize("func_key", FUNCTION_KEYS)
@pytest.mark.parametrize("method_key, method_cls, requires_grad, requires_hess", METHODS)
def test_each_method_improves_each_function(
    func_key: str,
    method_key: str,
    method_cls,
    requires_grad: bool,
    requires_hess: bool,
):
    """
    Для кожної пари (функція, метод) запускаємо оптимізацію
    зі стартової точки x0 = (0.5, 0.5) і перевіряємо:

        - f* скінченне;
        - є хоча б одна ітерація;
        - f* <= f(x0) + невеликий допуск;
        - iterations узгоджений з n_iter (є початкова точка k=0,
          останній елемент має index = n_iter).
    """
    tf = FUNCTIONS[func_key]

    # Безпечна стартова точка (для f1 важливо не потрапити в x1 = 0 або x1*x2 = 0)
    x0 = np.array([0.5, 0.5], dtype=float)

    # Створюємо оптимізатор
    kwargs = {"func": tf.func}
    if requires_grad:
        kwargs["grad"] = tf.grad
    if requires_hess:
        kwargs["hess"] = tf.hess

    optimizer = method_cls(**kwargs)

    # Налаштовуємо движок досить "м'яко", щоб усі методи мали шанс попрацювати
    engine = OptimizationEngine(
        tol_step=1e-6,
        tol_f=1e-8,
        max_iter=400,
    )

    # Запускаємо без callback (нам тут не потрібна таблиця, тільки факт роботи)
    result: OptimizationRunResult = engine.run(
        optimizer=optimizer,
        x0=x0,
        callback=None,
    )

    # 1) є хоч одна ітерація
    assert result.n_iter > 0, (
        f"Метод {method_key} для {func_key} не зробив жодної ітерації"
    )

    # 2) структура iterations узгоджена з n_iter:
    #    перший елемент — початкова точка (k=0),
    #    останній має index = n_iter.
    assert len(result.iterations) >= 1
    assert result.iterations[0].index == 0
    assert result.iterations[-1].index == result.n_iter

    # 3) значення f* скінченне
    assert np.isfinite(result.f_star), (
        f"Метод {method_key} для {func_key} дав нескінченне або NaN f*"
    )

    # 4) початкове значення + покращення (або хоча б не гірше з невеликим допуском)
    f_start = float(tf.func(x0))
    assert result.f_star <= f_start + 1e-6, (
        f"Метод {method_key} для {func_key} не покращив значення f: "
        f"f_start={f_start:.6e}, f*={result.f_star:.6e}"
    )

    # 5) додатково переконаємося, що всі точки в трасі не NaN
    for it in result.iterations:
        assert isinstance(it, IterationResult)
        assert np.all(np.isfinite(it.x)), (
            f"Метод {method_key} для {func_key} згенерував NaN/inf у x_k"
        )
        assert np.isfinite(it.f), (
            f"Метод {method_key} для {func_key} згенерував NaN/inf у f_k"
        )
