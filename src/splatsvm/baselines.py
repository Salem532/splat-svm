"""Reference exact-kernel Twin SVM baseline (Algorithm 1 in the SPLAT paper).

Solves the same TWSVM primal objective as SPLATClassifier but with the exact Gram
matrix K and explicit O(n) score updates per coordinate, hence O(n^2) memory and
O(n^2) work per epoch. Useful for controlled same-kernel comparisons and to
demonstrate SPLAT's memory and scalability advantages.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted

try:
    from sklearn.utils.validation import validate_data
except ImportError:  # scikit-learn < 1.6
    validate_data = None

try:
    from numba import njit

    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover
    NUMBA_AVAILABLE = False

    def njit(*args, **kwargs):  # type: ignore
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return lambda f: f

from ._kernels import additive_kernel_matrix


@njit(cache=False, fastmath=True)
def _exact_dcd_epoch_njit(K_fortran, Kdiag, pos_u8, alpha, f, C, gamma, shuffle, rng_state):
    n = alpha.shape[0]
    perm = np.arange(n)
    state = rng_state
    if shuffle:
        for idx in range(n - 1, 0, -1):
            state = (state * 1103515245 + 12345) % 2147483647
            j = state % (idx + 1)
            tmp = perm[idx]
            perm[idx] = perm[j]
            perm[j] = tmp

    sum_abs_delta = 0.0
    for t in range(n):
        i = perm[t] if shuffle else t
        a_old = alpha[i]
        fi = f[i]
        if pos_u8[i] == 1:
            a_new = a_old - gamma * (fi + a_old) / (gamma + Kdiag[i])
        else:
            if Kdiag[i] > 1e-15:
                a_new = a_old - gamma * (fi - 1.0) / Kdiag[i]
                if a_new < 0.0:
                    a_new = 0.0
                elif a_new > C:
                    a_new = C
            else:
                gi = fi - 1.0
                if gi < 0.0:
                    a_new = C
                elif gi > 0.0:
                    a_new = 0.0
                else:
                    a_new = a_old
        delta = a_new - a_old
        if delta != 0.0:
            alpha[i] = a_new
            fac = delta / gamma
            for j in range(n):
                f[j] += fac * K_fortran[j, i]
            sum_abs_delta += abs(delta)
    return sum_abs_delta, state


class ExactKernelTWSVM(ClassifierMixin, BaseEstimator):
    """Exact-kernel TWSVM solved by DCD with a stored Gram matrix (O(n^2) memory).

    Parameters
    ----------
    C : float, default=1.0
        Box penalty for the negative-class block.
    gamma : float, default=1.0
        TWSVM regularization coefficient gamma_1 (not the RBF bandwidth).
    kernel : {"chi2", "rbf", "linear"}, default="chi2"
        Kernel function; "chi2" enables controlled same-kernel comparison with SPLAT.
    rbf_gamma : float or "scale", default="scale"
        RBF bandwidth parameter, used only when kernel="rbf".
    max_iter : int, default=50
        DCD epoch budget.
    shuffle : bool, default=True
    random_state : int, default=0
    normalize : bool, default=True
        Train-only min-max normalization to [0, 1].
    max_gram_mb : float or None, default=512.0
        Memory budget (decimal MB) for the n x n Gram matrix. Raises MemoryError
        when exceeded, modeling quadratic-memory limits of exact kernel methods.
    decision_rule : str, default="min_normalized_distance"
        Same two rules supported by SPLATClassifier.
    """

    def __init__(
        self,
        C: float = 1.0,
        gamma: float = 1.0,
        kernel: str = "chi2",
        rbf_gamma: float | str = "scale",
        max_iter: int = 50,
        shuffle: bool = True,
        random_state: int = 0,
        normalize: bool = True,
        max_gram_mb: float | None = 512.0,
        decision_rule: str = "min_normalized_distance",
    ):
        self.C = C
        self.gamma = gamma
        self.kernel = kernel
        self.rbf_gamma = rbf_gamma
        self.max_iter = max_iter
        self.shuffle = shuffle
        self.random_state = random_state
        self.normalize = normalize
        self.max_gram_mb = max_gram_mb
        self.decision_rule = decision_rule

    def _gram(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        if self.kernel == "rbf":
            rg = (1.0 / A.shape[1]) if self.rbf_gamma == "scale" else float(self.rbf_gamma)
            aa = np.sum(A * A, axis=1)[:, None]
            bb = np.sum(B * B, axis=1)[None, :]
            sq = np.maximum(aa + bb - 2.0 * (A @ B.T), 0.0)
            return np.exp(-rg * sq)
        return additive_kernel_matrix(A, B, self.kernel)

    def fit(self, X, y):
        if self.kernel not in ("chi2", "rbf", "linear"):
            raise ValueError(f"kernel must be 'chi2', 'rbf', or 'linear', got {self.kernel!r}.")
        if self.gamma <= 0 or self.C < 0:
            raise ValueError("Require gamma > 0 and C >= 0.")
        if validate_data is not None:
            X, y = validate_data(self, X, y, dtype=np.float64, ensure_min_samples=2)
        else:  # pragma: no cover
            X, y = self._validate_data(X, y, dtype=np.float64, ensure_min_samples=2)
        check_classification_targets(y)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("ExactKernelTWSVM requires at least 2 classes.")
        self.n_classes_ = len(self.classes_)
        self.n_features_in_ = X.shape[1]

        X = np.asarray(X, dtype=np.float64)
        if self.normalize:
            self.min_ = X.min(axis=0)
            sc = X.max(axis=0) - self.min_
            sc[sc <= 0.0] = 1.0
            self.scale_ = sc
            Xp = np.clip((X - self.min_) / self.scale_, 0.0, 1.0)
        else:
            Xp = X

        n = Xp.shape[0]
        gram_bytes = 8.0 * n * n
        if self.max_gram_mb is not None and gram_bytes > self.max_gram_mb * 1e6:
            raise MemoryError(
                f"Exact Gram matrix would require {gram_bytes / 1e6:.1f} MB, exceeding "
                f"max_gram_mb={self.max_gram_mb:.1f} MB (n={n})."
            )
        self.X_fit_ = Xp
        K = np.asfortranarray(self._gram(Xp, Xp), dtype=np.float64)
        self.gram_bytes_ = int(gram_bytes)
        Kdiag = np.diag(K).copy()

        alphas = np.zeros((self.n_classes_, n), dtype=np.float64)
        norms = np.zeros(self.n_classes_, dtype=np.float64)

        for k in range(self.n_classes_):
            pos_u8 = np.ascontiguousarray((y_enc == k).astype(np.uint8))
            alpha = np.zeros(n, dtype=np.float64)
            f = np.zeros(n, dtype=np.float64)
            seed = abs(int(self.random_state) if self.random_state is not None else 0) * 31 + k + 7
            state = np.int64(seed % 2147483646 + 1)
            for _ in range(int(self.max_iter)):
                if NUMBA_AVAILABLE:
                    sad, state = _exact_dcd_epoch_njit(
                        K, Kdiag, pos_u8, alpha, f, float(self.C), float(self.gamma), bool(self.shuffle), state
                    )
                else:  # pragma: no cover
                    order = np.random.RandomState(k * 1009 + 7).permutation(n) if self.shuffle else np.arange(n)
                    for i in order:
                        a_old = alpha[i]
                        fi = f[i]
                        if pos_u8[i] == 1:
                            a_new = a_old - self.gamma * (fi + a_old) / (self.gamma + Kdiag[i])
                        else:
                            a_new = min(self.C, max(0.0, a_old - self.gamma * (fi - 1.0) / max(Kdiag[i], 1e-15)))
                        delta = a_new - a_old
                        if delta != 0.0:
                            alpha[i] = a_new
                            f += (delta / self.gamma) * K[:, i]
            f = (K @ alpha) / self.gamma
            alphas[k] = alpha
            norms[k] = float(np.sqrt(max(1e-12, float(alpha @ (K @ alpha)) / (self.gamma ** 2))))

        self.dual_coef_ = alphas
        self.plane_norms_ = norms
        self.n_iter_ = np.full(self.n_classes_, int(self.max_iter), dtype=np.int64)
        return self

    def _distances(self, X) -> np.ndarray:
        check_is_fitted(self, ["classes_", "dual_coef_"])
        if validate_data is not None:
            X = validate_data(self, X, dtype=np.float64, reset=False)
        else:  # pragma: no cover
            X = self._validate_data(X, dtype=np.float64, reset=False)
        X = np.asarray(X, dtype=np.float64)
        Xp = np.clip((X - self.min_) / self.scale_, 0.0, 1.0) if self.normalize else X
        Kt = self._gram(Xp, self.X_fit_)
        scores = np.empty((Xp.shape[0], self.n_classes_), dtype=np.float64)
        for k in range(self.n_classes_):
            scores[:, k] = (Kt @ self.dual_coef_[k]) / self.gamma
        dist = np.abs(scores)
        if self.decision_rule == "min_normalized_distance":
            dist = dist / np.maximum(self.plane_norms_, 1e-12)[None, :]
        return dist

    def predict(self, X):
        return self.classes_[np.argmin(self._distances(X), axis=1)]
