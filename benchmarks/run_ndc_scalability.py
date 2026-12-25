"""Scalability benchmark on synthetic NDC (Normally Distributed Clusters) data.

Protocol follows the SPLAT paper Section 5.2 (Fig. 1 / Table 5):
  - m = 64 features, 10 Gaussian clusters labeled by a random separating hyperplane
  - SPLAT uses the chi-square kernel, p = 5, C = 1, gamma = 100, fixed budget T = 10 epochs
  - Reported time is train + predict on a 80/20 split (min-max fitted on train only)
  - Accounted working memory excludes raw X; budgets and cutoffs are stated explicitly

Run: python benchmarks/run_ndc_scalability.py [--max-ntrain 1000000]
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.svm import LinearSVC, SVC

from splatsvm import ExactKernelTWSVM, SPLATClassifier

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def generate_ndc(n_samples: int, n_features: int = 64, n_centers: int = 10, seed: int = 42):
    """Generate NDC clusters following Musicant (1998) cluster-labeling construction."""
    rng = np.random.RandomState(seed)
    centers = np.clip(rng.randn(n_centers, n_features) * 25.0, -50.0, 50.0)
    w = (rng.rand(n_features) - 0.5) * 4.0
    b = (rng.rand(1)[0] - 0.5) * 10.0
    center_labels = np.sign(centers @ w - b)
    if np.all(center_labels == 1) or np.all(center_labels == -1):
        center_labels[0] = -center_labels[0]

    chol = []
    for k in range(n_centers):
        a = rng.randn(n_features, n_features) * 0.5
        cov = a.T @ a + np.eye(n_features) * 0.1
        chol.append(np.linalg.cholesky(cov))

    counts = rng.multinomial(n_samples, [1.0 / n_centers] * n_centers)
    xs, ys = [], []
    for k in range(n_centers):
        nk = counts[k]
        if nk == 0:
            continue
        z = rng.randn(nk, n_features)
        xs.append(z @ chol[k].T + centers[k])
        ys.append(np.full(nk, center_labels[k], dtype=np.int64))
    X = np.vstack(xs)
    y = np.concatenate(ys)
    perm = rng.permutation(n_samples)
    return X[perm], y[perm]


def minmax_fit_transform(X_train, X_test):
    mn = X_train.min(axis=0)
    sc = X_train.max(axis=0) - mn
    sc[sc <= 0.0] = 1.0
    return (
        np.clip((X_train - mn) / sc, 0.0, 1.0),
        np.clip((X_test - mn) / sc, 0.0, 1.0),
    )


def run_benchmark(max_ntrain: int = 1_000_000, gram_budget_mb: float = 600.0, svc_max_ntrain: int = 200_000):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    m = 64
    train_ratio = 0.8
    # Total sizes chosen so ntrain covers 400 ... 1,000,000
    ntrain_targets = [n for n in [400, 800, 4000, 8000, 40000, 80000, 400000, 800000, 1000000] if n <= max_ntrain]

    master_n = int(max(ntrain_targets)) + max(2000, int(max(ntrain_targets) * 0.25))
    print(f"Generating master NDC dataset with {master_n} samples...")
    X_master, y_master = generate_ndc(master_n, m, n_centers=10, seed=42)

    # JIT warm-up: compile all Numba kernels on a tiny sample before timing
    warm_X, warm_y = X_master[:256], y_master[:256]
    warm_m = SPLATClassifier(kernel="chi2", p=5, C=1.0, gamma=100.0, max_iter=3, compute_vi=True, normalize=False).fit(warm_X, warm_y)
    warm_m.predict(warm_X[:32])
    _ = ExactKernelTWSVM(kernel="rbf", max_iter=2, normalize=False).fit(warm_X, warm_y).predict(warm_X[:32])
    print("Numba JIT warm-up done.")

    methods = ["SPLAT (chi2)", "LIBSVM (RBF)", "LinearSVC", "Exact TWSVM (RBF)"]
    records = []

    for ntr in ntrain_targets:
        nte = max(2000, int(ntr * 0.25))
        n_total = ntr + nte
        rng = np.random.RandomState(1000 + ntr)
        idx = rng.permutation(master_n)[:n_total]
        X_sub, y_sub = X_master[idx], y_master[idx]
        Xtr, Xte = minmax_fit_transform(X_sub[:ntr], X_sub[ntr:])
        ytr, yte = y_sub[:ntr], y_sub[ntr:]

        print(f"\n=== n_train = {ntr:,}, n_test = {nte:,} ===")

        # 1. SPLAT (fixed budget T=10, chi2, p=5, C=1, gamma=100)
        splat = SPLATClassifier(
            kernel="chi2", p=5, C=1.0, gamma=100.0, max_iter=10,
            tol=None, compute_vi=False, normalize=False, random_state=0,
        )
        t0 = time.perf_counter()
        splat.fit(Xtr, ytr)
        tpred0 = time.perf_counter()
        pred_splat = splat.predict(Xte)
        t1 = time.perf_counter()
        acc_splat = float(np.mean(pred_splat == yte))
        records.append({
            "method": "SPLAT (chi2)", "n_train": ntr, "n_test": nte,
            "fit_s": tpred0 - t0, "train_predict_s": t1 - t0, "acc": acc_splat,
            "working_mb": splat.accounted_memory_bytes_ / 1e6, "status": "ok",
        })
        print(f"  SPLAT: fit={tpred0-t0:.4f}s, train+pred={t1-t0:.4f}s, ACC={acc_splat*100:.2f}%, work={splat.accounted_memory_bytes_/1e6:.3f}MB")

        # 2. LIBSVM SVC (RBF)
        if ntr <= svc_max_ntrain:
            svc = SVC(kernel="rbf", C=1.0, gamma=1.0 / m, cache_size=100, random_state=0)
            t0 = time.perf_counter()
            svc.fit(Xtr, ytr)
            tpred0 = time.perf_counter()
            pred_svc = svc.predict(Xte)
            t1 = time.perf_counter()
            n_sv = int(np.sum(svc.n_support_))
            svc_mem_mb = (100 * 1e6 + n_sv * m * 8) / 1e6  # conservative cache + SV lower bound
            records.append({
                "method": "LIBSVM (RBF)", "n_train": ntr, "n_test": nte,
                "fit_s": tpred0 - t0, "train_predict_s": t1 - t0, "acc": float(np.mean(pred_svc == yte)),
                "working_mb": svc_mem_mb, "status": "ok",
            })
            print(f"  LIBSVM: fit={tpred0-t0:.4f}s, train+pred={t1-t0:.4f}s, nSV={n_sv}")
        else:
            records.append({
                "method": "LIBSVM (RBF)", "n_train": ntr, "n_test": nte,
                "fit_s": float("nan"), "train_predict_s": float("nan"), "acc": float("nan"),
                "working_mb": float("nan"), "status": f"cutoff (n_train > {svc_max_ntrain})",
            })

        # 3. LinearSVC (LIBLINEAR)
        lin = LinearSVC(C=1.0, dual="auto", max_iter=2000, random_state=0)
        t0 = time.perf_counter()
        lin.fit(Xtr, ytr)
        tpred0 = time.perf_counter()
        pred_lin = lin.predict(Xte)
        t1 = time.perf_counter()
        records.append({
            "method": "LinearSVC", "n_train": ntr, "n_test": nte,
            "fit_s": tpred0 - t0, "train_predict_s": t1 - t0, "acc": float(np.mean(pred_lin == yte)),
            "working_mb": lin.coef_.size * 8 / 1e6, "status": "ok",
        })
        print(f"  LinearSVC: train+pred={t1-t0:.4f}s, ACC={np.mean(pred_lin==yte)*100:.2f}%")

        # 4. Exact TWSVM (RBF) with Gram memory budget cutoff
        exact = ExactKernelTWSVM(
            C=1.0, gamma=1.0, kernel="rbf", rbf_gamma=1.0, max_iter=50,
            normalize=False, max_gram_mb=gram_budget_mb, random_state=0,
        )
        try:
            t0 = time.perf_counter()
            exact.fit(Xtr, ytr)
            tpred0 = time.perf_counter()
            pred_ex = exact.predict(Xte)
            t1 = time.perf_counter()
            records.append({
                "method": "Exact TWSVM (RBF)", "n_train": ntr, "n_test": nte,
                "fit_s": tpred0 - t0, "train_predict_s": t1 - t0, "acc": float(np.mean(pred_ex == yte)),
                "working_mb": exact.gram_bytes_ / 1e6, "status": "ok",
            })
            print(f"  Exact TWSVM: train+pred={t1-t0:.4f}s, ACC={np.mean(pred_ex==yte)*100:.2f}%, gram={exact.gram_bytes_/1e6:.1f}MB")
        except MemoryError as exc:
            records.append({
                "method": "Exact TWSVM (RBF)", "n_train": ntr, "n_test": nte,
                "fit_s": float("nan"), "train_predict_s": float("nan"), "acc": float("nan"),
                "working_mb": (8.0 * ntr * ntr) / 1e6, "status": "cutoff (Gram budget)",
            })
            print(f"  Exact TWSVM cut off by Gram budget ({gram_budget_mb:.0f} MB) at n_train={ntr}")

    # Save CSV and JSON
    csv_path = RESULTS_DIR / "ndc_scalability.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    with open(RESULTS_DIR / "ndc_scalability.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    # Plot 2-panel figure (train+predict time and working memory)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=180)
    styles = {
        "SPLAT (chi2)": {"marker": "o", "color": "#d62728", "lw": 2.4, "label": "SPLAT (chi2, T=10)"},
        "LIBSVM (RBF)": {"marker": "s", "color": "#1f77b4", "lw": 1.8, "label": "LIBSVM (RBF)"},
        "LinearSVC": {"marker": "^", "color": "#2ca02c", "lw": 1.8, "label": "LinearSVC"},
        "Exact TWSVM (RBF)": {"marker": "d", "color": "#9467bd", "lw": 1.8, "label": "Exact TWSVM (RBF)"},
    }
    for name, st in styles.items():
        xs = [r["n_train"] for r in records if r["method"] == name and r["status"] == "ok"]
        yt = [r["train_predict_s"] for r in records if r["method"] == name and r["status"] == "ok"]
        ym = [r["working_mb"] for r in records if r["method"] == name and r["status"] == "ok"]
        axes[0].plot(xs, yt, marker=st["marker"], color=st["color"], lw=st["lw"], label=st["label"], markersize=5)
        axes[1].plot(xs, ym, marker=st["marker"], color=st["color"], lw=st["lw"], label=st["label"], markersize=5)

    # Compute SPLAT log-log slope on n_train >= 4000
    sp_pts = [(r["n_train"], r["train_predict_s"]) for r in records if r["method"] == "SPLAT (chi2)" and r["status"] == "ok" and r["n_train"] >= 4000]
    if len(sp_pts) >= 2:
        slope, intercept = np.polyfit(np.log([p[0] for p in sp_pts]), np.log([p[1] for p in sp_pts]), 1)
        axes[0].text(
            0.04, 0.92, f"SPLAT log-log slope (n>=4k): {slope:.3f}",
            transform=axes[0].transAxes, fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="#cccccc"),
        )
        meta_slope = float(slope)
    else:
        meta_slope = None

    for ax, title in zip(axes, ["(a) Train + predict time vs. training size", "(b) Accounted working memory (excluding X)"]):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Training set size $n_{train}$")
        ax.set_title(title, fontsize=11)
        ax.grid(True, which="both", linestyle="--", alpha=0.4)
        ax.legend(fontsize=8.5, loc="lower right")
    axes[0].set_ylabel("Time (s)")
    axes[1].set_ylabel("Working memory (decimal MB)")
    # Memory floor axis to keep tiny linear model bars readable
    axes[1].set_ylim(bottom=1e-4)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "ndc_scalability.png", bbox_inches="tight")
    plt.close(fig)

    with open(RESULTS_DIR / "ndc_meta.json", "w", encoding="utf-8") as f:
        json.dump({
            "platform_note": "Measured on the local machine (Numba JIT); all SPLAT runs fixed T=10 epochs, p=5, C=1, gamma=100, chi2.",
            "splat_loglog_slope_n_ge_4k": meta_slope,
            "gram_budget_mb": gram_budget_mb,
            "svc_max_ntrain": svc_max_ntrain,
            "memory_accounting": "SPLAT: exact internal array counter excluding X; LIBSVM: 100 MB cache + SV storage lower bound; Exact TWSVM: 8*n^2 Gram bytes; LinearSVC: coef bytes.",
        }, f, indent=2)
    print(f"\nSaved results to {RESULTS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-ntrain", type=int, default=1_000_000)
    parser.add_argument("--gram-budget-mb", type=float, default=600.0)
    parser.add_argument("--svc-max-ntrain", type=int, default=200_000)
    args = parser.parse_args()
    run_benchmark(args.max_ntrain, args.gram_budget_mb, args.svc_max_ntrain)
