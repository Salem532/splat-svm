from sklearn.utils.estimator_checks import check_estimator

from splatsvm import SPLATClassifier


def test_official_sklearn_check_estimator_splat():
    """SPLATClassifier passes the full official scikit-learn check_estimator suite."""
    check_estimator(SPLATClassifier(p=8, max_iter=20, random_state=0))
