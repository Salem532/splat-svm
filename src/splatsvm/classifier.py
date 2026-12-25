"""Scikit-learn compatible classifier interface for SPLAT."""

from __future__ import annotations

import time

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.utils.validation import check_is_fitted

try:
    from sklearn.utils.validation import validate_data
except ImportError:  # scikit-learn < 1.6
    validate_data = None

from ._kernels import KERNEL_NAMES
from ._solver import aggregate_scores, compute_kdiag, fit_hyperplane


class SPLATClassifier(ClassifierMixin, BaseEstimator):
    """Large-scale Twin SVM with Surrogate Piecewise Linear Approximated Kernels.

    Implements the model and DCD solver from Li et al., "SPLAT: Large-scale Twin
    Support Vector Machine with Surrogate Piecewise Linear Approximated Kernel".

    Parameters
    ----------
    C : float, default=1.0
        Box penalty c_1 for the negative-class dual block (0 <= lambda_i <= C).
    gamma : float, default=1.0
        RKHS regularization coefficient gamma_1 (> 0) of the TWSVM formulation.
    p : int, default=10
        Number of uniform piecewise-linear intervals on the feature domain.
        Typical values are 5 to 20.
    kernel : {"chi2", "intersection", "hellinger", "linear", "jensen_shannon"}, default="chi2"
        Additive base kernel kappa(x, z). Default is the chi-square kernel used
        in the main SPLAT benchmarks.
    max_iter : int, default=50
        Maximum number of DCD epochs (fixed budget T). By default every epoch is run
        without tolerance-based early stopping, matching the paper protocol.
    tol : float or None, default=None
        Optional early-stopping threshold on the relative variational inequality
        residual (when compute_vi=True) or total dual change. None disables it.
    shuffle : bool, default=True
        Whether to shuffle coordinate order each epoch (deterministic under random_state).
    random_state : int, default=0
        Seed for coordinate permutation.
    normalize : bool, default=True
        Apply train-only min-max normalization to [0, 1] and clip test features to
        the training min-max range, preventing train/test leakage.
    domain : tuple[float, float], default=(0.0, 1.0)
        Interval [a, b] on which piecewise-linear segments are defined.
    diag_mode : {"surrogate", "exact"}, default="surrogate"
        Diagonal entries K_ii used in the DCD denominator. "surrogate" uses the PL
        self-kernel K_S(x_i, x_i) (paper Algorithm 2); "exact" uses the exact base
        kernel K(x_i, x_i) (used inside the reference C++ solver loop).
    decision_rule : {"min_normalized_distance", "min_abs_score"}, default="min_normalized_distance"
        OVR decision rule. "min_normalized_distance" assigns the class minimizing
        |f_r(x)| / ||w_r||_S (Eq. 28); "min_abs_score" minimizes |f_r(x)| (matching the
        reference C++ MEX predict function).
    compute_vi : bool, default=True
        Track the Jacobi-scaled variational inequality residual r_D and its normalized
        counterpart per epoch into ``vi_residuals_`` and ``vi_rel_residuals_``.
    eps : float, default=1e-12
        Small positive numerical safeguard (e.g., for surrogate norm lower bound).
    backend : {"numba", "python"}, default="numba"
        "numba" uses JIT-compiled loops (falls back to pure Python if Numba is absent);
        "python" forces the pure NumPy reference loop (slower, useful for testing).

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
    U_, V_ : ndarray of shape (n_classes, n_features, p)
        Fitted surrogate slope and intercept aggregate matrices for each OVR plane.
    dual_coef_ : ndarray of shape (n_classes, n_samples)
        Learned dual vectors (tau on positive-class coordinates, lambda on the rest).
    plane_norms_ : ndarray of shape (n_classes,)
        Surrogate normalization factors ||w_r||_S.
    n_iter_ : ndarray of shape (n_classes,)
        Number of epochs run per OVR subproblem (standard scikit-learn convention).
    vi_residuals_, vi_rel_residuals_ : ndarray or None
        Per-epoch variational inequality residuals per OVR subproblem (padded with NaN).
    accounted_memory_bytes_ : int
        Accounted auxiliary working memory (excluding X) across all OVR subproblems.
    """

    _parameter_constraints = {}

    def __init__(
        self,
        C: float = 1.0,
        gamma: float = 1.0,
        p: int = 10,
        kernel: str = "chi2",
        max_iter: int = 50,
        tol: float | None = None,
        shuffle: bool = True,
        random_state: int = 0,
        normalize: bool = True,
        domain: tuple[float, float] = (0.0, 1.0),
        diag_mode: str = "surrogate",
        decision_rule: str = "min_normalized_distance",
        compute_vi: bool = True,
        eps: float = 1e-12,
        backend: str = "numba",
    ):
        self.C = C
        self.gamma = gamma
        self.p = p
        self.kernel = kernel
        self.max_iter = max_iter
        self.tol = tol
        self.shuffle = shuffle
        self.random_state = random_state
        self.normalize = normalize
        self.domain = domain
        self.diag_mode = diag_mode
        self.decision_rule = decision_rule
        self.compute_vi = compute_vi
        self.eps = eps
        self.backend = backend

    def _validate_hyperparameters(self) -> None:
        if not (self.C >= 0.0 and np.isfinite(self.C)):
            raise ValueError(f"C must be a non-negative finite number, got {self.C}.")
        if not (self.gamma > 0.0 and np.isfinite(self.gamma)):
            raise ValueError(f"gamma must be > 0, got {self.gamma}.")
        if not isinstance(self.p, (int, np.integer)) or self.p < 1:
            raise ValueError(f"p must be a positive integer, got {self.p}.")
        if self.kernel not in KERNEL_NAMES:
            raise ValueError(f"kernel must be one of {list(KERNEL_NAMES)}, got {self.kernel!r}.")
        if not isinstance(self.max_iter, (int, np.integer)) or self.max_iter < 1:
            raise ValueError(f"max_iter must be a positive integer, got {self.max_iter}.")
        if self.tol is not None and self.tol < 0.0:
            raise ValueError(f"tol must be >= 0 or None, got {self.tol}.")
        if self.domain is None or len(self.domain) != 2 or not (self.domain[1] > self.domain[0]):
            raise ValueError(f"domain must be a pair (a, b) with b > a, got {self.domain}.")
        if self.diag_mode not in ("surrogate", "exact"):
            raise ValueError(f"diag_mode must be 'surrogate' or 'exact', got {self.diag_mode!r}.")
        if self.decision_rule not in ("min_normalized_distance", "min_abs_score"):
            raise ValueError(
                f"decision_rule must be 'min_normalized_distance' or 'min_abs_score', got {self.decision_rule!r}."
            )
        if self.backend not in ("numba", "python"):
            raise ValueError(f"backend must be 'numba' or 'python', got {self.backend!r}.")

    def _fit_validate(self, X, y):
        if validate_data is not None:
            X, y = validate_data(self, X, y, dtype=np.float64, ensure_min_samples=2)
        else:  # pragma: no cover
            X, y = self._validate_data(X, y, dtype=np.float64, ensure_min_samples=2)
        check_classification_targets(y)
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("SPLATClassifier requires at least 2 classes in y.")
        self.n_classes_ = len(self.classes_)
        self.n_features_in_ = X.shape[1]
        return np.asarray(X, dtype=np.float64), np.asarray(y_enc, dtype=np.int64)

    def _map_domain(self, X_raw: np.ndarray, fit: bool = False) -> np.ndarray:
        X_raw = np.asarray(X_raw, dtype=np.float64)
        if self.normalize:
            if fit:
                mn = X_raw.min(axis=0)
                mx = X_raw.max(axis=0)
                sc = mx - mn
                sc[sc <= 0.0] = 1.0
                self.min_ = mn
                self.scale_ = sc
            Xs = np.clip((X_raw - self.min_) / self.scale_, 0.0, 1.0)
        else:
            Xs = X_raw
        a, b = self.domain
        if self.normalize or self.domain != (0.0, 1.0):
            Xs = a + (b - a) * Xs if self.normalize else Xs
        return np.clip(Xs, a, b)

    def fit(self, X, y):
        self._validate_hyperparameters()
        X, y_enc = self._fit_validate(X, y)
        X_proc = self._map_domain(X, fit=True)
        n, m = X_proc.shape
        a, b = self.domain

        t_start = time.perf_counter()
        Kdiag = compute_kdiag(X_proc, self.kernel, int(self.p), self.domain,
                              self.diag_mode, backend=self.backend)
        U_list, V_list = [], []
        alphas, norms, vi_list, vi_rel_list = [], [], [], []
        n_iter_list = []
        epoch_histories = []

        for k in range(self.n_classes_):
            pos_mask = (y_enc == k)
            seed = int(self.random_state) if self.random_state is not None else 0
            res = fit_hyperplane(
                X_proc,
                pos_mask,
                C=float(self.C),
                gamma=float(self.gamma),
                p=int(self.p),
                kernel=self.kernel,
                domain=self.domain,
                diag_mode=self.diag_mode,
                max_iter=int(self.max_iter),
                tol=self.tol,
                shuffle=bool(self.shuffle),
                random_state=seed + k,
                eps_s=float(self.eps),
                backend=self.backend,
                compute_vi=bool(self.compute_vi),
                Kdiag=Kdiag,
            )
            U_list.append(res["U"])
            V_list.append(res["V"])
            alphas.append(res["alpha"])
            norms.append(res["norm"])
            n_iter_list.append(res["n_epochs_run"])
            epoch_histories.append(res["history"])
            if self.compute_vi:
                vi_list.append(res["history"]["vi_residual"])
                vi_rel_list.append(res["history"]["vi_rel_residual"])

        self.U_ = np.asarray(U_list, dtype=np.float64)
        self.V_ = np.asarray(V_list, dtype=np.float64)
        self.dual_coef_ = np.asarray(alphas, dtype=np.float64)
        self.plane_norms_ = np.asarray(norms, dtype=np.float64)
        self.n_iter_ = np.asarray(n_iter_list, dtype=np.int64)
        self.Kdiag_ = Kdiag
        self.epoch_histories_ = epoch_histories
        if self.compute_vi:
            self.vi_residuals_ = _pad_histories(vi_list)
            self.vi_rel_residuals_ = _pad_histories(vi_rel_list)
        else:
            self.vi_residuals_ = None
            self.vi_rel_residuals_ = None
        self.fit_time_ = time.perf_counter() - t_start

        # Accounted working memory (excluding input X): U, V, alpha, Kdiag and coordinate indices
        self.working_bytes_per_model_ = int(8 * n + 8 * n + 8 * m * self.p * 2)
        self.accounted_memory_bytes_ = int(
            self.n_classes_ * (16 * n + 16 * m * self.p) + 8 * n  # Kdiag shared across OVR planes
        )
        return self

    def _compute_distances(self, X) -> np.ndarray:
        check_is_fitted(self, ["classes_", "U_", "V_"])
        if validate_data is not None:
            X = validate_data(self, X, dtype=np.float64, reset=False)
        else:  # pragma: no cover
            X = self._validate_data(X, dtype=np.float64, reset=False)
        X_proc = self._map_domain(X, fit=False)
        scores = aggregate_scores(X_proc, self.U_, self.V_, self.gamma, self.domain, backend=self.backend)
        dist = np.abs(scores)
        if self.decision_rule == "min_normalized_distance":
            dist = dist / np.maximum(self.plane_norms_, self.eps)[None, :]
        return dist

    def decision_function(self, X):
        """Signed score(s); larger values favor higher class indices.

        Binary: 1D array where >0 favors ``classes_[1]``. Multiclass: (n_samples, n_classes).
        """
        dist = self._compute_distances(X)
        neg_dist = -dist
        if self.n_classes_ == 2:
            return neg_dist[:, 1] - neg_dist[:, 0]
        return neg_dist

    def predict(self, X):
        dist = self._compute_distances(X)
        idx = np.argmin(dist, axis=1)
        return self.classes_[idx]


def _pad_histories(histories: list[np.ndarray]) -> np.ndarray:
    max_len = max((len(h) for h in histories), default=0)
    out = np.full((len(histories), max_len), np.nan, dtype=np.float64)
    for i, h in enumerate(histories):
        out[i, : len(h)] = h
    return out
