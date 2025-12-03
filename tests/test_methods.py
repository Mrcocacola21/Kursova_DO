import numpy as np
import pytest

from core.functions import FUNCTIONS
from core.cauchy import CauchyMethod
from core.fletcher_reeves import FletcherReevesMethod
from core.polak_ribiere import PolakRibiereMethod
from core.newton import NewtonMethod
from core.nelder_mead import NelderMeadMethod
from core.hook_jeeves import HookJeevesMethod
from core.engine import OptimizationEngine


@pytest.fixture
def target_function_f8():
    return FUNCTIONS["f8"]  # (x1 - 4)^2 + (x2 - 4)^2


@pytest.fixture
def start_point():
    # Починаємо не в мінімумі, але недалеко — щоб всі методи збіглись
    return np.array([0.0, 0.0], dtype=float)


@pytest.mark.parametrize(
    "optimizer_cls, requires_grad, requires_hess",
    [
        (CauchyMethod, True, False),
        (FletcherReevesMethod, True, False),
        (PolakRibiereMethod, True, False),
        (NewtonMethod, True, True),
        (NelderMeadMethod, False, False),
        (HookJeevesMethod, False, False),
    ],
)
def test_methods_converge_on_f8(
    optimizer_cls,
    requires_grad,
    requires_hess,
    target_function_f8,
    start_point,
):
    """
    Перевірка, що всі методи більш-менш коректно наближаються до мінімуму f8.
    Не очікуємо ідеальної точності, але f(x*) має бути близько до 0,
    а x* близько до (4, 4).
    """
    tf = target_function_f8

    kwargs = {"func": tf.func}
    if requires_grad:
        kwargs["grad"] = tf.grad
    if requires_hess:
        kwargs["hess"] = tf.hess

    # Для прямих пошукових методів (Nelder-Mead, Hook-Jeeves) зробимо більше ітерацій
    if optimizer_cls in (NelderMeadMethod, HookJeevesMethod):
        engine = OptimizationEngine(tol_step=1e-8, tol_f=1e-10, max_iter=500)
    else:
        engine = OptimizationEngine(tol_step=1e-8, tol_f=1e-10, max_iter=300)

    optimizer = optimizer_cls(**kwargs)
    result = engine.run(optimizer, x0=start_point)

    x_star = result.x_star
    f_star = result.f_star

    # Перевіряємо, що метод хоча б наблизився до істинного мінімуму
    assert np.linalg.norm(x_star - np.array([4.0, 4.0])) < 1e-2
    assert f_star < 1e-4


def test_newton_is_fast_on_quadratic(target_function_f8, start_point):
    """
    Для простої квадратичної f8 метод Ньютона повинен збігатися дуже швидко.
    """
    tf = target_function_f8
    optimizer = NewtonMethod(func=tf.func, grad=tf.grad, hess=tf.hess)
    engine = OptimizationEngine(tol_step=1e-10, tol_f=1e-12, max_iter=50)

    result = engine.run(optimizer, x0=start_point)

    assert result.n_iter < 10
    assert result.f_star < 1e-10


def test_conjugate_gradient_methods_monotone_decrease(target_function_f8, start_point):
    """
    Для Cauchy/Fletcher–Reeves/Polak–Ribiere перевіримо
    хоча б відсутність сильних стрибків вверх по f (monotone-ish).
    """
    tf = target_function_f8
    methods = [
        CauchyMethod(func=tf.func, grad=tf.grad),
        FletcherReevesMethod(func=tf.func, grad=tf.grad),
        PolakRibiereMethod(func=tf.func, grad=tf.grad),
    ]

    engine = OptimizationEngine(tol_step=1e-8, tol_f=1e-10, max_iter=200)

    for m in methods:
        res = engine.run(m, x0=start_point)
        values = [it.f for it in res.iterations]
        # Дозволяємо невеликі коливання, тому просто перевіримо,
        # що кінцеве значення не гірше початкового
        assert values[-1] <= values[0] + 1e-8
