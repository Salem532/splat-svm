"""Inversion-free Dual Coordinate Descent (DCD) solver for one SPLAT hyperplane.

Implements Algorithm 2 and Eqs. (20)-(21), (24)-(27), and (38) of the SPLAT paper:
  - Positive block (tau): unconstrained update with denominator (gamma + K_ii)
  - Negative block (lambda): box projection onto [0, C] with denominator K_ii,
    plus the exact linear-subproblem rule when K_ii = 0
  - Auxiliary matrices U, V in R^{m x p} maintained by rank-one style PL updates
  - Surrogate norm ||w||_S and Jacobi-scaled variational inequality residual r_D(alpha)
"""

from __future__ import annotations

from time import perf_counter

import numpy as np

from ._kernels import (
    KERNEL_NAMES,
    NUMBA_AVAILABLE,
    _kernel_scalar_njit,
    _js_scalar_njit,
    _slope_intercept_njit,
    _slope_intercept_python,
    njit,
)


# ---------------------------------------------------------------------------
# Numba-accelerated kernels (compiled once per process)
# ---------------------------------------------------------------------------

@njit(cache=False)
def _compute_kdiag_njit(X, kernel_id, diag_mode, edges, h, a, p):
    n, m = X.shape
    kdiag = np.empty(n, dtype=np.float64)
    for i in range(n):
        total = 0.0
        if diag_mode == 1:  # exact K(x_i, x_i)
            for j in range(m):
                xj = X[i, j]
                total += _kernel_scalar_njit(kernel_id, xj, xj)
        else:  # surrogate K_S(x_i, x_i) = s_kj(x_j)*x_j + b_kj(x_j)
            for j in range(m):
                xj = X[i, j]
                k = int((xj - a) / h)
                if k < 0:
                    k = 0
                elif k >= p:
                    k = p - 1
                s, b = _slope_intercept_njit(kernel_id, edges[k], edges[k + 1], xj)
                total += s * xj + b
        if total < 0.0 and total > -1e-14:
            total = 0.0
        kdiag[i] = total
    return kdiag


@njit(cache=False)
def _run_epoch_njit(X, pos_mask, alpha, U, V, Kdiag, perm, rng_state, shuffle,
                    C, gamma, a, edges, kernel_id):
    n, m = X.shape
    p = U.shape[1]
    h = edges[1] - edges[0]
    state = rng_state
    if shuffle:
        # In-place Fisher-Yates using a bounded positive-int64 LCG (never overflows int64)
        for idx in range(n - 1, 0, -1):
            state = (state * 1103515245 + 12345) % 2147483647
            j = state % (idx + 1)
            tmp = perm[idx]
            perm[idx] = perm[j]
            perm[j] = tmp

    sum_abs_delta = 0.0
    max_abs_delta = 0.0

    for t in range(n):
        i = perm[t] if shuffle else t
        a_old = alpha[i]

        # Aggregate(x_i): O(m) lookup on uniform grid
        score = 0.0
        for j in range(m):
            xj = X[i, j]
            k = int((xj - a) / h)
            if k < 0:
                k = 0
            elif k >= p:
                k = p - 1
            score += xj * U[j, k] + V[j, k]
        f_val = score / gamma

        if pos_mask[i] == 1:
            g = f_val + a_old
            a_new = a_old - (gamma * g) / (gamma + Kdiag[i])
        else:
            g = f_val - 1.0
            if Kdiag[i] > 1e-15:
                a_new = a_old - (gamma * g) / Kdiag[i]
                if a_new < 0.0:
                    a_new = 0.0
                elif a_new > C:
                    a_new = C
            elif g < 0.0:
                a_new = C
            elif g > 0.0:
                a_new = 0.0
            else:
                a_new = a_old

        delta = a_new - a_old
        alpha[i] = a_new
        ad = abs(delta)
        if ad > 0.0:
            sum_abs_delta += ad
            if ad > max_abs_delta:
                max_abs_delta = ad
            # Update all m x p entries of U and V: O(mp)
            # For z = 0 all five kernels satisfy kappa(x, 0) = 0 so s = b = 0; skip exact zeros.
            for j in range(m):
                z = X[i, j]
                if z <= 0.0:
                    continue
                for k in range(p):
                    s, b = _slope_intercept_njit(kernel_id, edges[k], edges[k + 1], z)
                    U[j, k] += delta * s
                    V[j, k] += delta * b

    return sum_abs_delta, max_abs_delta, state


@njit(cache=False)
def _vi_residual_njit(X, pos_mask, alpha, Kdiag, U, V, C, gamma, a, edges):
    """Jacobi-scaled natural residual r_D and normalized r_D / max(1, ||alpha||) from Eq. (38)."""
    n, m = X.shape
    p = U.shape[1]
    h = edges[1] - edges[0]
    r2 = 0.0
    a2 = 0.0
    for i in range(n):
        ai = alpha[i]
        a2 += ai * ai
        score = 0.0
        for j in range(m):
            xj = X[i, j]
            k = int((xj - a) / h)
            if k < 0:
                k = 0
            elif k >= p:
                k = p - 1
            score += xj * U[j, k] + V[j, k]
        fi = score / gamma
        if pos_mask[i] == 1:
            dii = 1.0 + Kdiag[i] / gamma
            if dii <= 1e-300:
                continue
            proj = ai - (fi + ai) / dii
        else:
            if Kdiag[i] > 1e-15:
                dii = Kdiag[i] / gamma
                proj = ai - (fi - 1.0) / dii
                if proj < 0.0:
                    proj = 0.0
                elif proj > C:
                    proj = C
            else:
                gi = fi - 1.0
                if gi < 0.0:
                    proj = C
                elif gi > 0.0:
                    proj = 0.0
                else:
                    proj = ai
        diff = ai - proj
        r2 += diff * diff
    rd = np.sqrt(r2)
    nrm = np.sqrt(a2)
    rel = rd / (nrm if nrm > 1.0 else 1.0)
    return rd, rel


@njit(cache=False)
def _surrogate_norm_njit(X, alpha, U, V, gamma, a, edges, eps_s):
    n, m = X.shape
    p = U.shape[1]
    h = edges[1] - edges[0]
    acc = 0.0
    for i in range(n):
        score = 0.0
        for j in range(m):
            xj = X[i, j]
            k = int((xj - a) / h)
            if k < 0:
                k = 0
            elif k >= p:
                k = p - 1
            score += xj * U[j, k] + V[j, k]
        f_val = score / gamma
        acc += alpha[i] * f_val
    quad = acc / gamma  # (1/gamma1) * sum_i alpha_i * Aggregate(x_i), cf. Eq. (27)
    if quad < eps_s:
        quad = eps_s
    return np.sqrt(quad)


@njit(cache=False)
def _surrogate_scores_njit(X, U_all, V_all, gamma, a, edges):
    n_samples, m = X.shape
    k_models = U_all.shape[0]
    p = U_all.shape[2]
    h = edges[1] - edges[0]
    out = np.empty((n_samples, k_models), dtype=np.float64)
    for s in range(n_samples):
        for r in range(k_models):
            score = 0.0
            for j in range(m):
                xj = X[s, j]
                k = int((xj - a) / h)
                if k < 0:
                    k = 0
                elif k >= p:
                    k = p - 1
                score += xj * U_all[r, j, k] + V_all[r, j, k]
            out[s, r] = score / gamma
    return out


# ---------------------------------------------------------------------------
# Pure NumPy reference epoch loop (independent endpoint-interpolation code path)
# ---------------------------------------------------------------------------

def _endpoint_kernel_numpy(kernel_id: int, x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Exact kappa(x, z) via vectorized NumPy expressions (independent of closed-form slopes)."""
    x = np.asarray(x, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    if kernel_id == 3:
        return x * z
    if kernel_id == 0:
        den = x + z
        return np.where(den > 0.0, 2.0 * x * z / np.maximum(den, 1e-300), 0.0)
    if kernel_id == 1:
        return np.minimum(x, z)
    if kernel_id == 2:
        return np.sqrt(np.maximum(x * z, 0.0))
    # kernel_id == 4 (JS): zero if either argument is 0
    pos = (x > 0.0) & (z > 0.0)
    sx = np.where(pos, x, 1.0)
    sz = np.where(pos, z, 1.0)
    s = sx + sz
    out = np.zeros_like(s)
    out[pos] = 0.5 * sx[pos] * np.log2(s[pos] / sx[pos]) + 0.5 * sz[pos] * np.log2(s[pos] / sz[pos])
    return out


def _compute_kdiag_python(X, kernel_id, diag_mode, edges, h, a, p):
    n, m = X.shape
    if diag_mode == 1:
        return np.diag(_kernel_matrix_local(X, X, kernel_id)).copy()
    e_l = edges[:-1][None, :]
    e_r = edges[1:][None, :]
    out = np.zeros(n, dtype=np.float64)
    k_mat = np.clip(((X - a) / h).astype(np.int64), 0, p - 1)
    for j in range(m):
        xj = X[:, j]
        z = xj[:, None]
        kl = _endpoint_kernel_numpy(kernel_id, e_l, np.broadcast_to(z, (n, p)))
        kr = _endpoint_kernel_numpy(kernel_id, e_r, np.broadcast_to(z, (n, p)))
        s = (kr - kl) / h
        b = kl - s * e_l
        out += np.where(xj <= 0.0, 0.0, s[np.arange(n), k_mat[:, j]] * xj + b[np.arange(n), k_mat[:, j]])
    return out


def _kernel_matrix_local(X, Z, kernel_id):
    kid = kernel_id
    n = X.shape[0]
    l = Z.shape[0]
    out = np.zeros((n, l), dtype=np.float64)
    for j in range(X.shape[1]):
        out += _endpoint_kernel_numpy(kid, X[:, j][:, None], Z[:, j][None, :])
    return out


# ---------------------------------------------------------------------------
# Unified plane-fitting driver
# ---------------------------------------------------------------------------

def compute_kdiag(X: np.ndarray, kernel: str, p: int, domain: tuple[float, float],
                  diag_mode: str, backend: str = "numba") -> np.ndarray:
    kid = KERNEL_NAMES[kernel]
    a, b = domain
    h = (b - a) / p
    edges = np.linspace(a, b, p + 1, dtype=np.float64)
    X = np.ascontiguousarray(X, dtype=np.float64)
    use_numba = backend == "numba" and NUMBA_AVAILABLE
    if use_numba:
        mode_id = 0 if diag_mode == "surrogate" else 1
        return _compute_kdiag_njit(X, kid, mode_id, edges, h, a, p)
    mode_id = 0 if diag_mode == "surrogate" else 1
    return _compute_kdiag_python(X, kid, mode_id, edges, h, a, p)


def fit_hyperplane(
    X: np.ndarray,
    pos_mask: np.ndarray,
    *,
    C: float,
    gamma: float,
    p: int,
    kernel: str,
    domain: tuple[float, float],
    diag_mode: str = "surrogate",
    max_iter: int = 50,
    tol: float | None = None,
    shuffle: bool = True,
    random_state: int = 0,
    eps_s: float = 1e-12,
    backend: str = "numba",
    compute_vi: bool = True,
    Kdiag: np.ndarray | None = None,
) -> dict:
    """Fit one OVR SPLAT plane; returns U, V, alpha, surrogate norm, and epoch history."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    pos_u8 = np.ascontiguousarray(pos_mask.astype(np.uint8))
    n, m = X.shape
    a, b = domain
    kid = KERNEL_NAMES[kernel]
    edges = np.linspace(a, b, p + 1, dtype=np.float64)

    use_numba = backend == "numba" and NUMBA_AVAILABLE
    if Kdiag is None:
        Kdiag = compute_kdiag(X, kernel, p, domain, diag_mode, backend="numba" if use_numba else "python")
    Kdiag = np.ascontiguousarray(Kdiag, dtype=np.float64)

    alpha = np.zeros(n, dtype=np.float64)
    U = np.zeros((m, p), dtype=np.float64)
    V = np.zeros((m, p), dtype=np.float64)
    perm = np.arange(n, dtype=np.int64)
    # Positive int64 seed for bounded LCG
    rng_state = np.int64((abs(int(random_state)) * 636413 + 1442695041) % 2147483647)
    if rng_state == 0:
        rng_state = np.int64(48271)

    vi_list, vi_rel_list, step_list, time_list = [], [], [], []
    cum_time = 0.0
    epochs_run = 0

    for t in range(max_iter):
        t0 = perf_counter()
        if use_numba:
            sad, mad, rng_state = _run_epoch_njit(
                X, pos_u8, alpha, U, V, Kdiag, perm, rng_state, bool(shuffle),
                float(C), float(gamma), float(a), edges, kid,
            )
        else:
            order = (
                np.random.RandomState((int(random_state) * 1000003 + t) % (2**31 - 1)).permutation(n)
                if shuffle
                else np.arange(n)
            )
            sad, mad = _run_epoch_python_ordered(X, pos_u8, alpha, U, V, Kdiag, order, C, gamma, a, edges, kid)
        dt = perf_counter() - t0
        cum_time += dt
        epochs_run = t + 1
        step_list.append(mad)

        if compute_vi:
            if use_numba:
                rd, rel = _vi_residual_njit(X, pos_u8, alpha, Kdiag, U, V, float(C), float(gamma), float(a), edges)
            else:
                rd, rel = _vi_residual_python(X, pos_u8, alpha, Kdiag, U, V, C, gamma, a, edges)
            vi_list.append(rd)
            vi_rel_list.append(rel)
            time_list.append(dt)
            if tol is not None and rel <= tol:
                break
        else:
            time_list.append(dt)
            if tol is not None and sad <= tol * max(1.0, np.sum(np.abs(alpha))):
                break

    if use_numba:
        norm_w = float(_surrogate_norm_njit(X, alpha, U, V, float(gamma), float(a), edges, float(eps_s)))
    else:
        norm_w = _surrogate_norm_python(X, alpha, U, V, gamma, a, edges, eps_s)

    history = {
        "max_abs_step": np.asarray(step_list, dtype=np.float64),
        "epoch_time": np.asarray(time_list, dtype=np.float64),
        "cum_time": np.cumsum(time_list, dtype=np.float64),
    }
    if compute_vi:
        history["vi_residual"] = np.asarray(vi_list, dtype=np.float64)
        history["vi_rel_residual"] = np.asarray(vi_rel_list, dtype=np.float64)

    return {
        "U": U,
        "V": V,
        "alpha": alpha,
        "norm": norm_w,
        "n_epochs_run": epochs_run,
        "history": history,
    }


def _run_epoch_python_ordered(X, pos_mask, alpha, U, V, Kdiag, order, C, gamma, a, edges, kernel_id):
    n, m = X.shape
    p = U.shape[1]
    h = (edges[-1] - edges[0]) / p
    e_l = edges[:-1][None, :]
    e_r = edges[1:][None, :]
    j_idx = np.arange(m)
    sum_abs_delta = 0.0
    max_abs_delta = 0.0
    for i in order:
        i = int(i)
        xi = X[i]
        ki = np.clip(((xi - a) / h).astype(np.int64), 0, p - 1)
        f_val = float(np.sum(xi * U[j_idx, ki] + V[j_idx, ki])) / gamma
        a_old = alpha[i]
        if pos_mask[i] == 1:
            g = f_val + a_old
            a_new = a_old - gamma * g / (gamma + Kdiag[i])
        else:
            g = f_val - 1.0
            if Kdiag[i] > 1e-15:
                a_new = min(C, max(0.0, a_old - gamma * g / Kdiag[i]))
            elif g < 0.0:
                a_new = C
            elif g > 0.0:
                a_new = 0.0
            else:
                a_new = a_old
        delta = a_new - a_old
        alpha[i] = a_new
        if abs(delta) > 0.0:
            sum_abs_delta += abs(delta)
            if abs(delta) > max_abs_delta:
                max_abs_delta = abs(delta)
            z = xi[:, None]
            kl = _endpoint_kernel_numpy(kernel_id, e_l, np.broadcast_to(z, (m, p)))
            kr = _endpoint_kernel_numpy(kernel_id, e_r, np.broadcast_to(z, (m, p)))
            s = (kr - kl) / h
            b = kl - s * e_l
            nonpos = (xi <= 0.0)[:, None]
            s[nonpos[:, 0], :] = 0.0
            b[nonpos[:, 0], :] = 0.0
            U += delta * s
            V += delta * b
    return sum_abs_delta, max_abs_delta


def _vi_residual_python(X, pos_mask, alpha, Kdiag, U, V, C, gamma, a, edges):
    n, m = X.shape
    p = U.shape[1]
    h = (edges[-1] - edges[0]) / p
    j_idx = np.arange(m)
    r2 = 0.0
    for i in range(n):
        xi = X[i]
        ki = np.clip(((xi - a) / h).astype(np.int64), 0, p - 1)
        fi = float(np.sum(xi * U[j_idx, ki] + V[j_idx, ki])) / gamma
        ai = alpha[i]
        if pos_mask[i] == 1:
            dii = 1.0 + Kdiag[i] / gamma
            if dii <= 1e-300:
                continue
            proj = ai - (fi + ai) / dii
        else:
            if Kdiag[i] > 1e-15:
                proj = min(C, max(0.0, ai - (fi - 1.0) / (Kdiag[i] / gamma)))
            else:
                gi = fi - 1.0
                proj = C if gi < 0.0 else (0.0 if gi > 0.0 else ai)
        r2 += (ai - proj) ** 2
    rd = float(np.sqrt(r2))
    rel = rd / max(1.0, float(np.linalg.norm(alpha)))
    return rd, rel


def _surrogate_norm_python(X, alpha, U, V, gamma, a, edges, eps_s):
    n, m = X.shape
    p = U.shape[1]
    h = (edges[-1] - edges[0]) / p
    j_idx = np.arange(m)
    acc = 0.0
    for i in range(n):
        xi = X[i]
        ki = np.clip(((xi - a) / h).astype(np.int64), 0, p - 1)
        f_val = float(np.sum(xi * U[j_idx, ki] + V[j_idx, ki])) / gamma
        acc += alpha[i] * f_val
    return float(np.sqrt(max(eps_s, acc / gamma)))


def aggregate_scores(X: np.ndarray, U_all: np.ndarray, V_all: np.ndarray, gamma: float,
                     domain: tuple[float, float], backend: str = "numba") -> np.ndarray:
    """Compute surrogate scores f_r(x) for all K planes in a vectorized pass."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    a, b = domain
    p = U_all.shape[2]
    edges = np.linspace(a, b, p + 1, dtype=np.float64)
    if backend == "numba" and NUMBA_AVAILABLE:
        return _surrogate_scores_njit(X, np.ascontiguousarray(U_all), np.ascontiguousarray(V_all), float(gamma), float(a), edges)
    n_samples, m = X.shape
    k_models = U_all.shape[0]
    h = (b - a) / p
    out = np.zeros((n_samples, k_models), dtype=np.float64)
    j_idx = np.arange(m)
    for s in range(n_samples):
        ks = np.clip(((X[s] - a) / h).astype(np.int64), 0, p - 1)
        for r in range(k_models):
            out[s, r] = np.sum(X[s] * U_all[r, j_idx, ks] + V_all[r, j_idx, ks]) / gamma
    return out
