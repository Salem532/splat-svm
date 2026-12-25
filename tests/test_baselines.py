import numpy as np
import pytest

from splatsvm import ExactKernelTWSVM, SPLATClassifier


def test_exact_twsvm_memory_budget_guard():
    X = np.random.RandomState(0).rand(200, 5)
    y = (X[:, 0] > 0.5).astype(int)
    with pytest.raises(MemoryError):
        ExactKernelTWSVM(max_gram_mb=0.1).fit(X, y)  # 200x200 float64 = 0.32 MB


def test_splat_approximates_exact_twsvm_behavior():
    rng = np.random.RandomState(9)
    X = rng.rand(250, 6)
    y = (((X[:, 0] - 0.5) ** 2 + (X[:, 1] - 0.5) ** 2) < 0.12).astype(int)
    sp = SPLATClassifier(kernel="chi2", C=2.0, gamma=8.0, p=25, max_iter=80, random_state=0).fit(X, y)
    ex = ExactKernelTWSVM(kernel="chi2", C=2.0, gamma=8.0, max_iter=80, random_state=0).fit(X, y)
    assert sp.score(X, y) > 0.7
    assert ex.score(X, y) > 0.7
    # Agreement between PL approximation and exact kernel should be high
    agree = np.mean(sp.predict(X) == ex.predict(X))
    assert agree > 0.85
