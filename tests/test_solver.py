import numpy as np
import pytest
from scipy.optimize import minimize

from splatsvm import ExactKernelTWSVM, SPLATClassifier
from splatsvm._kernels import KERNEL_NAMES, additive_kernel_matrix


@pytest.mark.parametrize("kernel", list(KERNEL_NAMES))
@pytest.mark.parametrize("diag_mode", ["surrogate", "exact"])
def test_numba_matches_pure_python_reference(kernel, diag_mode):
    rng = np.random.RandomState(7)
    X = rng.rand(90, 9)
    X[:5] = 0.0  # include exact-zero feature vectors to exercise K_ii = 0 branch
    y = ((X[:, 0] + X[:, 1] * X[:, 2]) > 0.5).astype(int) * 2 - 1
    common = dict(
        kernel=kernel, C=1.5, gamma=4.0, p=8, max_iter=12, shuffle=False,
        normalize=True, diag_mode=diag_mode, compute_vi=True, random_state=0,
    )
    nb = SPLATClassifier(backend="numba", **common).fit(X, y)
    py = SPLATClassifier(backend="python", **common).fit(X, y)
    np.testing.assert_allclose(nb.dual_coef_, py.dual_coef_, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(nb.U_, py.U_, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(nb.V_, py.V_, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(nb.plane_norms_, py.plane_norms_, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(nb.vi_rel_residuals_, py.vi_rel_residuals_, rtol=1e-8, atol=1e-9)


def test_linear_kernel_recovers_classical_twsvm_primal_weights():
    """Matrix-inversion-free DCD on a linear kernel must match classical TWSVM Eq. (6)/(7)."""
    rng = np.random.RandomState(123)
    X = rng.rand(120, 6)
    y = ((X[:, 0] - X[:, 1] + 0.3 * X[:, 2]) > 0.4).astype(int)
    classes = np.array([0, 1])
    gamma = 1.0
    clf = SPLATClassifier(
        kernel="linear", C=10.0, gamma=gamma, p=5, max_iter=5000, tol=1e-7,
        shuffle=False, normalize=True, diag_mode="exact", random_state=0,
    ).fit(X, y)
    Xn = (X - clf.min_) / clf.scale_

    for k in range(2):
        pos = y == classes[k]
        Xp, Xn_ = Xn[pos], Xn[~pos]
        alpha = clf.dual_coef_[k]
        tau, lam = alpha[pos], alpha[~pos]
        w_dual = (Xp.T @ tau + Xn_.T @ lam) / gamma
        # Classical TWSVM primal solution: w+ = (X+X+^T + gamma I)^{-1} X-^T lambda
        w_classical = np.linalg.solve(Xp.T @ Xp + gamma * np.eye(X.shape[1]), Xn_.T @ lam)
        np.testing.assert_allclose(w_dual, w_classical, atol=2e-3, rtol=1e-2)


def test_exact_twsvm_matches_classical_dual_qp():
    """Exact TWSVM DCD lambda block must solve the classical box-constrained QPP (Eq. 3/7)."""
    rng = np.random.RandomState(5)
    X = rng.rand(70, 5)
    y = ((X[:, 0] + X[:, 2] > 1.0).astype(int))
    C, gamma = 1.0, 2.0
    clf = ExactKernelTWSVM(
        kernel="linear", C=C, gamma=gamma, max_iter=3000, shuffle=False,
        normalize=True, decision_rule="min_abs_score", random_state=0,
    ).fit(X, y)

    Xn = (X - clf.min_) / clf.scale_
    K = additive_kernel_matrix(Xn, Xn, "linear")
    # OVR subproblem k=0: positive block = class classes_[0], negative block = rest
    pos = y == clf.classes_[0]
    Kpp, Kpn, Knn = K[np.ix_(pos, pos)], K[np.ix_(pos, ~pos)], K[np.ix_(~pos, ~pos)]
    npos, nneg = Kpp.shape[0], Knn.shape[0]
    invM = np.linalg.inv(Kpp + gamma * np.eye(npos))
    # Eliminating unconstrained tau via tau*(lam) = -(K++ + gamma I)^-1 K+- lambda gives
    # classical dual QPP (Eq. 7): min 0.5 * lam^T Q lam - 1^T lam on [0, C]
    Q = (Knn - Kpn.T @ (invM @ Kpn)) / gamma
    Qsym = 0.5 * (Q + Q.T)

    def obj(lam):
        return float(0.5 * lam @ Qsym @ lam - lam.sum())

    res = minimize(obj, np.full(nneg, 0.1), bounds=[(0.0, C)] * nneg, method="SLSQP",
                   options={"ftol": 1e-11, "maxiter": 1000})
    assert res.success
    lam_dcd = clf.dual_coef_[0][~pos]
    # DCD lambda objective value must agree with the global QP optimum
    assert abs(obj(lam_dcd) - obj(res.x)) < 1e-6
    # Explicit dual J(alpha) with actual tau block equals the eliminated QPP objective
    a_dcd = clf.dual_coef_[0]
    j_explicit = float(0.5 / gamma * a_dcd @ K @ a_dcd + 0.5 * np.sum(a_dcd[pos] ** 2) - np.sum(a_dcd[~pos]))
    assert abs(j_explicit - obj(lam_dcd)) < 1e-6


def test_shuffle_is_deterministic_given_seed():
    X = np.random.RandomState(1).rand(200, 10)
    y = (X[:, 0] > 0.5).astype(int)
    a = SPLATClassifier(max_iter=25, random_state=123).fit(X, y)
    b = SPLATClassifier(max_iter=25, random_state=123).fit(X, y)
    np.testing.assert_array_equal(a.dual_coef_, b.dual_coef_)
    np.testing.assert_array_equal(a.predict(X), b.predict(X))


def test_box_constraints_and_zero_diagonal_safety():
    rng = np.random.RandomState(2)
    X = rng.rand(100, 4)
    X[:10] = 0.0
    X[50:60] = 0.0  # all-zero rows in both classes -> K_ii = 0
    y = np.tile([0, 1], 50)
    C = 0.8
    clf = SPLATClassifier(C=C, p=5, max_iter=30, random_state=0).fit(X, y)
    # Negative-class block entries must lie within [0, C]
    for k in range(2):
        neg_alpha = clf.dual_coef_[k][y != clf.classes_[k]]
        assert np.all(neg_alpha >= -1e-12)
        assert np.all(neg_alpha <= C + 1e-12)
    assert np.all(np.isfinite(clf.vi_residuals_))
