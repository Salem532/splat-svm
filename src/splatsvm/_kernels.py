"""Additive base kernels and piecewise-linear (PL) segment slope/intercept formulas.

Kernel IDs used across the package (must stay in sync with the integer IDs in _solver.py):
    0: chi2            kappa(x, z) = 2*x*z / (x+z),  kappa(0, 0) = 0
    1: intersection    kappa(x, z) = min(x, z)
    2: hellinger       kappa(x, z) = sqrt(x*z)
    3: linear          kappa(x, z) = x*z
    4: jensen_shannon  kappa(x, z) = (x/2)*log2((x+z)/x) + (z/2)*log2((x+z)/z), zero if x==0 or z==0

For all five kernels kappa(x, 0) = 0 identically, hence the PL chord on any interval
has slope 0 and intercept 0 whenever the parameter z = 0.
"""

from __future__ import annotations

import math

import numpy as np

try:  # Optional JIT dependency
    from numba import njit

    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only in numba-free environments
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):  # type: ignore
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return lambda f: f


KERNEL_NAMES = {
    "chi2": 0,
    "intersection": 1,
    "hellinger": 2,
    "linear": 3,
    "jensen_shannon": 4,
}
KERNEL_IDS = {v: k for k, v in KERNEL_NAMES.items()}


def _js_scalar(x: float, z: float) -> float:
    if x <= 0.0 or z <= 0.0:
        return 0.0
    return 0.5 * x * math.log2((x + z) / x) + 0.5 * z * math.log2((x + z) / z)


@njit(cache=False)
def _js_scalar_njit(x: float, z: float) -> float:
    if x <= 0.0 or z <= 0.0:
        return 0.0
    log2 = math.log(2.0)
    return (0.5 * x * math.log((x + z) / x) + 0.5 * z * math.log((x + z) / z)) / log2


def _slope_intercept_python(kernel_id: int, e_l: float, e_r: float, z: float) -> tuple[float, float]:
    """Closed-form PL chord slope and intercept on [e_l, e_r] for parameter z.

    Valid for the first argument x on [a, b]; the interval lookup depends on x while
    the slope/intercept are evaluated at z (one-sided convention).
    """
    h = e_r - e_l
    if h <= 0.0:
        return 0.0, 0.0
    if kernel_id == 3:  # linear
        return z, 0.0
    if z <= 0.0:
        return 0.0, 0.0
    if kernel_id == 0:  # chi2
        denom = (z + e_l) * (z + e_r)
        if denom <= 1e-300:
            return 0.0, 0.0
        s = (2.0 * z * z) / denom
        b = (2.0 * z * e_l * e_r) / denom
        return s, b
    if kernel_id == 1:  # intersection
        if e_l >= z:
            return 0.0, z
        if e_r <= z:
            return 1.0, 0.0
        s = (z - e_l) / h
        b = e_l - s * e_l
        return s, b
    if kernel_id == 2:  # hellinger
        sq_l = math.sqrt(max(e_l, 0.0))
        sq_r = math.sqrt(max(e_r, 0.0))
        denom = sq_l + sq_r
        if denom <= 1e-300:
            return 0.0, 0.0
        s = math.sqrt(z) / denom
        b = math.sqrt(z * max(e_l, 0.0) * max(e_r, 0.0)) / denom
        return s, b
    # jensen_shannon: direct endpoint chord
    fl = _js_scalar(e_l, z)
    fr = _js_scalar(e_r, z)
    s = (fr - fl) / h
    return s, fl - s * e_l


@njit(cache=False)
def _slope_intercept_njit(kernel_id: int, e_l: float, e_r: float, z: float):
    h = e_r - e_l
    if h <= 0.0:
        return 0.0, 0.0
    if kernel_id == 3:
        return z, 0.0
    if z <= 0.0:
        return 0.0, 0.0
    if kernel_id == 0:
        denom = (z + e_l) * (z + e_r)
        if denom <= 1e-300:
            return 0.0, 0.0
        s = (2.0 * z * z) / denom
        b = (2.0 * z * e_l * e_r) / denom
        return s, b
    if kernel_id == 1:
        if e_l >= z:
            return 0.0, z
        if e_r <= z:
            return 1.0, 0.0
        s = (z - e_l) / h
        b = e_l - s * e_l
        return s, b
    if kernel_id == 2:
        sq_l = math.sqrt(max(e_l, 0.0))
        sq_r = math.sqrt(max(e_r, 0.0))
        denom = sq_l + sq_r
        if denom <= 1e-300:
            return 0.0, 0.0
        s = math.sqrt(z) / denom
        b = math.sqrt(z * max(e_l, 0.0) * max(e_r, 0.0)) / denom
        return s, b
    fl = _js_scalar_njit(e_l, z)
    fr = _js_scalar_njit(e_r, z)
    s = (fr - fl) / h
    return s, fl - s * e_l


@njit(cache=False)
def _kernel_scalar_njit(kernel_id: int, x: float, z: float) -> float:
    if kernel_id == 0:
        s = x + z
        return 0.0 if s <= 0.0 else (2.0 * x * z) / s
    if kernel_id == 1:
        return x if x < z else z
    if kernel_id == 2:
        return math.sqrt(max(x * z, 0.0))
    if kernel_id == 3:
        return x * z
    return _js_scalar_njit(x, z)


@njit(cache=False)
def _gram_njit(X, Z, kernel_id):
    n, m = X.shape
    l = Z.shape[0]
    out = np.zeros((n, l), dtype=np.float64)
    for i in range(n):
        for r in range(l):
            acc = 0.0
            for j in range(m):
                xj = X[i, j]
                zj = Z[r, j]
                if kernel_id == 0:
                    if xj + zj > 0.0:
                        acc += (2.0 * xj * zj) / (xj + zj)
                elif kernel_id == 1:
                    acc += xj if xj < zj else zj
                elif kernel_id == 2:
                    acc += math.sqrt(xj * zj if xj * zj > 0.0 else 0.0)
                elif kernel_id == 3:
                    acc += xj * zj
                else:
                    if xj > 0.0 and zj > 0.0:
                        log2 = math.log(2.0)
                        acc += (0.5 * xj * math.log((xj + zj) / xj) + 0.5 * zj * math.log((xj + zj) / zj)) / log2
            out[i, r] = acc
    return out


def _gram_numpy_2d(X, Z, kernel):
    """Pure NumPy 2D per-dimension accumulator (used when Numba is unavailable or in tests)."""
    n, m = X.shape
    out = np.zeros((n, Z.shape[0]), dtype=np.float64)
    for j in range(m):
        xj = X[:, j][:, None]
        zj = Z[:, j][None, :]
        if kernel == "chi2":
            den = xj + zj
            out += np.where(den > 0.0, 2.0 * xj * zj / np.maximum(den, 1e-300), 0.0)
        elif kernel == "intersection":
            out += np.minimum(xj, zj)
        elif kernel == "hellinger":
            out += np.sqrt(np.maximum(xj * zj, 0.0))
        elif kernel == "linear":
            out += xj * zj
        else:
            pos = (xj > 0.0) & (zj > 0.0)
            sx = np.where(pos, xj, 1.0)
            sz = np.where(pos, zj, 1.0)
            s = sx + sz
            vals = np.zeros_like(s)
            vals[pos] = 0.5 * (sx[pos] * np.log2(s[pos] / sx[pos]) + sz[pos] * np.log2(s[pos] / sz[pos]))
            out += vals
    return out


def kernel_value_matrix(X: np.ndarray, Z: np.ndarray, kernel: str = "chi2") -> np.ndarray:
    """Exact additive kernel Gram matrix between rows of X (n, m) and Z (l, m).

    Uses cache-friendly scalar inner loops compiled by Numba (no O(n*l*m) temporary
    arrays, and no multi-gigabyte temporary churn). Falls back to pure NumPy when Numba
    is not installed.
    """
    X = np.ascontiguousarray(X, dtype=np.float64)
    Z = np.ascontiguousarray(Z, dtype=np.float64)
    if kernel not in KERNEL_NAMES:
        raise ValueError(f"Unknown kernel {kernel!r}. Choose from {list(KERNEL_NAMES)}.")
    if kernel == "linear":
        return X @ Z.T
    if NUMBA_AVAILABLE:
        return _gram_njit(X, Z, KERNEL_NAMES[kernel])
    return _gram_numpy_2d(X, Z, kernel)


# Public alias exported at package root
additive_kernel_matrix = kernel_value_matrix


def surrogate_self_kernel(x_row: np.ndarray, kernel: str, p: int, a: float, b: float) -> float:
    """K_S(x, x) = sum_j (s_kj(x_j)*x_j + b_kj(x_j)) evaluated on a uniform grid."""
    kid = KERNEL_NAMES[kernel]
    edges = np.linspace(a, b, p + 1)
    h = (b - a) / p
    total = 0.0
    for xj in x_row:
        k = int((xj - a) / h)
        k = 0 if k < 0 else (p - 1 if k >= p else k)
        s, bb = _slope_intercept_python(kid, edges[k], edges[k + 1], float(xj))
        total += s * xj + bb
    return float(total)
