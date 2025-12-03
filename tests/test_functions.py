import numpy as np
import pytest

from core.functions import (
    FUNCTIONS,
    numerical_gradient,
    numerical_hessian,
)


@pytest.mark.parametrize("key", ["f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8"])
def test_functions_exist_and_callable(key):
    tf = FUNCTIONS[key]
    x = np.array([1.0, 2.0], dtype=float)
    val = tf.func(x)
    assert isinstance(val, float)
    assert np.isfinite(val)


@pytest.mark.parametrize("key", ["f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8"])
def test_gradients_and_hessians_shapes_and_finite(key):
    tf = FUNCTIONS[key]
    x = np.array([1.0, 1.5], dtype=float)

    g = tf.grad(x)
    H = tf.hess(x)

    assert g.shape == (2,)
    assert H.shape == (2, 2)

    assert np.all(np.isfinite(g))
    assert np.all(np.isfinite(H))

    # Гессіан має бути (приблизно) симетричним
    assert np.allclose(H, H.T, atol=1e-6)


@pytest.mark.parametrize("key", ["f2", "f3", "f4", "f5", "f6", "f7", "f8"])
def test_gradients_match_numerical(key):
    """
    Для більшості функцій перевіримо, що обчислення градієнта tf.grad
    узгоджується з numerical_gradient (вони й так обгортки, але це
    перевіряє правильність wiring).
    """
    tf = FUNCTIONS[key]
    x = np.array([0.7, -1.3], dtype=float)

    g_analytic = tf.grad(x)
    g_num = numerical_gradient(tf.func, x)

    assert np.allclose(g_analytic, g_num, atol=1e-6)


@pytest.mark.parametrize("key", ["f2", "f7", "f8"])
def test_hessians_match_numerical(key):
    """
    Для кількох типових функцій перевіримо відповідність hess() чисельному.
    """
    tf = FUNCTIONS[key]
    x = np.array([0.3, 0.9], dtype=float)

    H_analytic = tf.hess(x)
    H_num = numerical_hessian(tf.func, x)

    assert np.allclose(H_analytic, H_num, atol=1e-4)


def test_f8_has_minimum_at_4_4():
    """
    f8(x1, x2) = (x1 - 4)^2 + (x2 - 4)^2
    Мінімум в точці (4, 4), f = 0.
    """
    tf = FUNCTIONS["f8"]
    x_star = np.array([4.0, 4.0], dtype=float)

    f_val = tf.func(x_star)
    g_val = tf.grad(x_star)

    assert pytest.approx(f_val, abs=1e-10) == 0.0
    assert np.linalg.norm(g_val, ord=2) < 1e-6


def test_f7_rosenbrock_minimum_at_1_1():
    """
    f7(x1, x2) = 100 * (x2 - x1^2)^2 + (1 - x1)^2
    Мінімум в точці (1, 1), f = 0.
    """
    tf = FUNCTIONS["f7"]
    x_star = np.array([1.0, 1.0], dtype=float)

    f_val = tf.func(x_star)
    g_val = tf.grad(x_star)

    assert pytest.approx(f_val, abs=1e-8) == 0.0
    assert np.linalg.norm(g_val, ord=2) < 1e-6
