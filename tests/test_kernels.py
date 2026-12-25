import math

import numpy as np
import pytest

from splatsvm._kernels import (
    KERNEL_NAMES,
    _slope_intercept_python,
    additive_kernel_matrix,
    surrogate_self_kernel,
)


@pytest.mark.parametrize("kernel", list(KERNEL_NAMES))
def test_chord_endpoints_match_exact_kernel(kernel):
    """Each PL chord sk(z)*x + bk(z) must hit exact kappa(x, z) at interval knots e_{k-1}, e_k."""
    rng = np.random.RandomState(0)
    edges = np.linspace(0.0, 1.0, 11)
    z_values = np.concatenate([[0.0, 1e-9, 0.37, 0.8, 1.0], rng.rand(50)])
    kid = KERNEL_NAMES[kernel]
    for z in z_values:
        for k in range(10):
            e_l, e_r = edges[k], edges[k + 1]
            s, b = _slope_intercept_python(kid, e_l, e_r, float(z))
            exact_l = additive_kernel_matrix(np.array([[e_l]]), np.array([[z]]), kernel)[0, 0]
            exact_r = additive_kernel_matrix(np.array([[e_r]]), np.array([[z]]), kernel)[0, 0]
            assert math.isclose(s * e_l + b, exact_l, rel_tol=1e-10, abs_tol=1e-11)
            assert math.isclose(s * e_r + b, exact_r, rel_tol=1e-10, abs_tol=1e-11)


@pytest.mark.parametrize("kernel", list(KERNEL_NAMES))
def test_zero_parameter_gives_zero_chord(kernel):
    kid = KERNEL_NAMES[kernel]
    for k in range(8):
        e_l, e_r = k / 8, (k + 1) / 8
        s, b = _slope_intercept_python(kid, e_l, e_r, 0.0)
        assert s == 0.0 and b == 0.0
        assert additive_kernel_matrix(np.array([[0.5]]), np.array([[0.0]]), kernel)[0, 0] == 0.0


@pytest.mark.parametrize("kernel", list(KERNEL_NAMES))
def test_knots_are_interpolated_exactly(kernel):
    """At grid knots x = e_j, K_S(x, z) equals exact K(x, z) (chord property at knots)."""
    p = 8
    a, b = 0.0, 1.0
    edges = np.linspace(a, b, p + 1)
    h = (b - a) / p
    kid = KERNEL_NAMES[kernel]
    for k in range(p + 1):
        x_knot = edges[k]
        for z in np.linspace(0.0, 1.0, 9):
            s, bb = _slope_intercept_python(kid, edges[k], edges[min(k + 1, p)], z)
            if k == p:
                s, bb = _slope_intercept_python(kid, edges[p - 1], edges[p], z)
            exact = additive_kernel_matrix(np.array([[x_knot]]), np.array([[z]]), kernel)[0, 0]
            assert math.isclose(s * x_knot + bb, exact, rel_tol=1e-10, abs_tol=1e-11)


def test_surrogate_self_kernel_nonnegative_and_close():
    X = np.array([[0.0, 0.2, 0.7], [0.3, 0.4, 0.5]])
    for kernel in KERNEL_NAMES:
        exact = np.diag(additive_kernel_matrix(X, X, kernel))
        for i in range(len(X)):
            sk = surrogate_self_kernel(X[i], kernel, p=20, a=0.0, b=1.0)
            assert sk >= -1e-14
            assert abs(sk - exact[i]) < 0.2 * max(1.0, abs(exact[i]))


def test_unknown_kernel_rejected():
    with pytest.raises(ValueError):
        additive_kernel_matrix(np.ones((2, 2)), np.ones((2, 2)), kernel="rbf_unknown")
