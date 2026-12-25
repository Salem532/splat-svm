"""Minimal quickstart example for SPLATClassifier.

Run: python examples/quickstart.py
"""

import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split

from splatsvm import ExactKernelTWSVM, SPLATClassifier


def main():
    X, y = load_wine(return_X_y=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = SPLATClassifier(
        kernel="chi2",
        p=10,
        C=2.0,
        gamma=8.0,
        max_iter=50,
        random_state=0,
    )
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)
    print(f"SPLAT accuracy: {acc:.4f}")
    print(f"Surrogate U shape: {model.U_.shape}, V shape: {model.V_.shape}")
    print(f"Accounted working memory (bytes): {model.accounted_memory_bytes_}")
    if model.vi_rel_residuals_ is not None:
        print("Final relative VI residual per OVR plane:", model.vi_rel_residuals_[:, -1])

    exact = ExactKernelTWSVM(kernel="chi2", C=2.0, gamma=8.0, max_iter=50).fit(X_train, y_train)
    print(f"Exact-kernel TWSVM accuracy: {exact.score(X_test, y_test):.4f}")


if __name__ == "__main__":
    main()
