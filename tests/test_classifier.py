import pickle

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.datasets import make_classification

from splatsvm import ExactKernelTWSVM, SPLATClassifier


@pytest.fixture(scope="module")
def multiclass_data():
    return make_classification(
        n_samples=360, n_features=8, n_informative=6, n_redundant=0,
        n_classes=3, n_clusters_per_class=1, random_state=11,
    )


def test_sklearn_clone_pipeline_cv_and_pickle(multiclass_data):
    X, y = multiclass_data
    X_copy = X.copy()
    labels = np.array(["low", "mid", "high"])[y]
    clf = SPLATClassifier(kernel="chi2", C=2.0, gamma=8.0, p=8, max_iter=30, random_state=3)
    est = clone(clf)
    pipe = Pipeline([("splat", est)])
    pipe.fit(X, labels)
    scores = cross_val_score(SPLATClassifier(kernel="chi2", p=8, max_iter=20, random_state=3), X, labels, cv=3)
    assert np.all((scores > 0.3) & (scores <= 1.0))
    np.testing.assert_array_equal(X, X_copy, err_msg="fit must not mutate caller's X")

    pred = pipe.predict(X)
    assert set(pred) <= {"low", "mid", "high"}
    restored = pickle.loads(pickle.dumps(pipe))
    np.testing.assert_array_equal(restored.predict(X), pred)


@pytest.mark.parametrize("n_classes", [2, 3, 5])
def test_predict_consistent_with_decision_function(n_classes):
    X, y = make_classification(
        n_samples=200, n_features=6, n_informative=5, n_redundant=0,
        n_classes=n_classes, random_state=n_classes,
    )
    y_mapped = y - 2  # non-standard integer labels including negatives
    clf = SPLATClassifier(p=10, max_iter=30).fit(X, y_mapped)
    preds = clf.predict(X)
    df = clf.decision_function(X)
    if n_classes == 2:
        assert df.ndim == 1
        expected = np.where(df > 0, clf.classes_[1], clf.classes_[0])
    else:
        assert df.shape == (len(X), n_classes)
        expected = clf.classes_[np.argmax(df, axis=1)]
    np.testing.assert_array_equal(preds, expected)


@pytest.mark.parametrize("kernel", ["chi2", "intersection", "hellinger", "linear", "jensen_shannon"])
@pytest.mark.parametrize("decision_rule", ["min_normalized_distance", "min_abs_score"])
def test_all_kernels_and_decision_rules_fit(kernel, decision_rule):
    rng = np.random.RandomState(4)
    X = rng.rand(160, 5)
    y = ((np.sin(3 * X[:, 0]) + X[:, 1]) > 0.7).astype(int) * 2 - 1
    clf = SPLATClassifier(kernel=kernel, decision_rule=decision_rule, p=12, max_iter=40, C=2.0, gamma=8.0)
    clf.fit(X, y)
    assert clf.score(X, y) > 0.5
    assert clf.U_.shape == (2, 5, 12)
    assert clf.dual_coef_.shape == (2, 160)


def test_noncontiguous_domain_and_out_of_range_test_features():
    X = np.linspace(-5, 5, 300).reshape(100, 3)
    y = (X[:, 0] > 0).astype(int)
    clf = SPLATClassifier(normalize=False, domain=(0.0, 10.0), p=10, max_iter=20).fit(np.clip(X + 5, 0, 10), y)
    X_test = np.array([[100.0, -50.0, 3.0], [-1e6, 0.0, 20.0]])
    pred = clf.predict(X_test)
    assert pred.shape == (2,)
    assert set(pred) <= {0, 1}


def test_constant_feature_column_handled():
    rng = np.random.RandomState(0)
    X = np.column_stack([np.ones(100), rng.rand(100), np.zeros(100)])
    y = (X[:, 1] > 0.5).astype(int)
    clf = SPLATClassifier(max_iter=20).fit(X, y)
    assert clf.predict(X[:5]).shape == (5,)
    assert np.all(np.isfinite(clf.U_))


def test_parameter_and_input_validation():
    X = np.random.rand(30, 4)
    y = np.array([0, 1] * 15)
    with pytest.raises(ValueError):
        SPLATClassifier(C=-1).fit(X, y)
    with pytest.raises(ValueError):
        SPLATClassifier(gamma=0).fit(X, y)
    with pytest.raises(ValueError):
        SPLATClassifier(p=0).fit(X, y)
    with pytest.raises(ValueError):
        SPLATClassifier(kernel="rbf").fit(X, y)
    with pytest.raises(ValueError):
        SPLATClassifier(backend="cuda").fit(X, y)
    with pytest.raises(ValueError):
        SPLATClassifier().fit(X, np.zeros(30))
    with pytest.raises(ValueError):
        SPLATClassifier().fit(np.full((30, 4), np.nan), y)
    with pytest.raises(NotFittedError):
        SPLATClassifier().predict(X)


def test_early_stopping_tol_reduces_work():
    X = np.random.RandomState(0).rand(300, 8)
    y = (X[:, 0] > 0.5).astype(int)
    full = SPLATClassifier(max_iter=60, tol=None).fit(X, y)
    early = SPLATClassifier(max_iter=60, tol=0.1).fit(X, y)
    assert full.dual_coef_.shape == early.dual_coef_.shape
    assert np.isfinite(early.vi_rel_residuals_).any()
