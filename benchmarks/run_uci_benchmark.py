"""Real-world benchmark and kernel / convergence analysis for SPLAT.

Default protocol (aligned with paper Table 8 settings):
  - 70/30 stratified holdouts repeated over several seeds (train-only min-max to [0, 1])
  - SPLAT uses chi2, p=10, C=2, gamma=8, fixed budget T=50 epochs
  - Controlled ExactKernelTWSVM uses the SAME chi2 kernel, C=2, gamma=8, T=50 epochs
  - LIBSVM (RBF) and LinearSVC are standard reference baselines (kernel choice noted)

You can point --mat-dir to a directory containing UCI `.mat` files (with variables
`data` and `label`, as used in the paper experiments). Without `--mat-dir`, built-in
scikit-learn datasets (wine, breast cancer, digits) are used so anyone can reproduce.

Run:
  python benchmarks/run_uci_benchmark.py --mat-dir D:/path/to/mat/data --trials 5
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio
import scipy.sparse as sp
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC, SVC

from splatsvm import ExactKernelTWSVM, SPLATClassifier, additive_kernel_matrix

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def load_mat_dataset(mat_dir: Path, name: str):
    m = sio.loadmat(str(mat_dir / f"{name}.mat"))
    raw = m["data"]
    X = raw.toarray() if sp.issparse(raw) else np.asarray(raw, dtype=np.float64)
    y = np.asarray(m["label"]).ravel()
    return X.astype(np.float64), y.astype(int)


def load_default_sklearn_datasets():
    out = {}
    X, y = load_breast_cancer(return_X_y=True)
    out["Breast Cancer"] = (X, y)
    X, y = load_wine(return_X_y=True)
    out["Wine"] = (X, y)
    X, y = load_digits(return_X_y=True)
    out["Digits (sklearn)"] = (X, y)
    return out


def surrogate_gram_matrix(X: np.ndarray, p: int) -> np.ndarray:
    """One-sided chi-square surrogate Gram matrix K_S(x_query, x_param) on [0, 1]^m.

    Row index i corresponds to query x_i, column index l to parameter sample z = x_l:
        K_S(x_i, x_l) = sum_j (s_{kj}(z_lj) * x_ij + b_{kj}(z_lj)),  k_j such that x_ij in I_{k_j}.
    """
    n, m = X.shape
    edges = np.linspace(0.0, 1.0, p + 1)
    h = 1.0 / p
    zv = X.T[:, :, None]  # (m, n_param, 1)
    el = edges[:-1][None, None, :]
    er = edges[1:][None, None, :]
    kl = np.where(zv + el > 0.0, 2.0 * zv * el / np.maximum(zv + el, 1e-300), 0.0)
    kr = np.where(zv + er > 0.0, 2.0 * zv * er / np.maximum(zv + er, 1e-300), 0.0)
    S = (kr - kl) / h
    B = kl - S * el
    zero_z = zv[:, :, 0] <= 0.0
    S[zero_z] = 0.0
    B[zero_z] = 0.0

    kq = np.clip((X.T / h).astype(np.int64), 0, p - 1)  # (m, n_query)
    KS = np.zeros((n, n), dtype=np.float64)
    for j in range(m):
        cols = kq[j]
        ks_vals = S[j][:, cols]  # (n_param, n_query)
        kb_vals = B[j][:, cols]
        KS += X[:, j][:, None] * ks_vals.T + kb_vals.T
    return KS


def run_uci(mat_dir: str | None = None, trials: int = 3, include_seismic: bool = False):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    datasets = {}
    if mat_dir:
        md = Path(mat_dir)
        mapping = [
            ("sonar", "Sonar"),
            ("heart", "Heart"),
            ("dna.scale", "DNA"),
            ("usps", "USPS"),
        ]
        for fname, label in mapping:
            if (md / f"{fname}.mat").exists():
                datasets[label] = load_mat_dataset(md, fname)
        if include_seismic and (md / "seismic.mat").exists():
            datasets["Seismic"] = load_mat_dataset(md, "seismic")
    if not datasets:
        datasets = load_default_sklearn_datasets()

    P, EPOCHS = 10, 50
    param_map = {name: (2.0, 8.0) for name in datasets}
    if "Seismic" in param_map:
        param_map["Seismic"] = (0.25, 2.0)
    summary_rows = []

    # JIT warm-up before any timed runs so first-dataset timing excludes compilation cost
    Xw, yw = next(iter(datasets.values()))
    Xw = Xw[: min(120, len(Xw))]
    yw = yw[: len(Xw)]
    SPLATClassifier(kernel="chi2", p=P, C=2.0, gamma=8.0, max_iter=3, normalize=False).fit(Xw, yw)
    ExactKernelTWSVM(kernel="chi2", C=2.0, gamma=8.0, max_iter=3, normalize=False).fit(Xw, yw)
    print("Numba JIT warm-up done.")

    for name, (X, y) in datasets.items():
        print(f"\n================ {name} (n={len(y)}, m={X.shape[1]}) ================")
        runs = {"SPLAT (chi2)": [], "Exact TWSVM (chi2)": [], "LIBSVM (RBF)": [], "LinearSVC": []}
        times = {k: [] for k in runs}
        statuses = {}
        work_mb = {k: [] for k in runs}

        C_VAL, GAMMA = param_map[name]
        n_trials_ds = 2 if len(y) > 20000 else trials
        print(f"  params: C={C_VAL}, gamma={GAMMA}, trials={n_trials_ds}")
        for t in range(n_trials_ds):
            Xtr, Xte, ytr, yte = train_test_split(
                X, y, test_size=0.3, random_state=2026 + t, stratify=y
            )
            ntr = Xtr.shape[0]
            mn = Xtr.min(axis=0)
            sc = Xtr.max(axis=0) - mn
            sc[sc <= 0.0] = 1.0
            Xtr_n = np.clip((Xtr - mn) / sc, 0.0, 1.0)
            Xte_n = np.clip((Xte - mn) / sc, 0.0, 1.0)

            # SPLAT
            import time
            clf = SPLATClassifier(kernel="chi2", p=P, C=C_VAL, gamma=GAMMA, max_iter=EPOCHS, normalize=False, random_state=0)
            t0 = time.perf_counter()
            clf.fit(Xtr_n, ytr)
            pr = clf.predict(Xte_n)
            t1 = time.perf_counter()
            runs["SPLAT (chi2)"].append(float(np.mean(pr == yte)) * 100)
            times["SPLAT (chi2)"].append(t1 - t0)
            uv_bytes = clf.U_.size * 8 + clf.V_.size * 8
            work_mb["SPLAT (chi2)"].append((clf.accounted_memory_bytes_ - 0) / 1e6)

            # Exact TWSVM same kernel (bounded Gram budget / cutoff like paper OOM protocol)
            try:
                ex = ExactKernelTWSVM(kernel="chi2", C=C_VAL, gamma=GAMMA, max_iter=EPOCHS, normalize=False, max_gram_mb=512, random_state=0)
                t0 = time.perf_counter()
                ex.fit(Xtr_n, ytr)
                pr_ex = ex.predict(Xte_n)
                t1 = time.perf_counter()
                runs["Exact TWSVM (chi2)"].append(float(np.mean(pr_ex == yte)) * 100)
                times["Exact TWSVM (chi2)"].append(t1 - t0)
                work_mb["Exact TWSVM (chi2)"].append(ex.gram_bytes_ / 1e6)
                ex_status = "ok"
            except MemoryError:
                runs["Exact TWSVM (chi2)"].append(float("nan"))
                times["Exact TWSVM (chi2)"].append(float("nan"))
                work_mb["Exact TWSVM (chi2)"].append(float(8 * ntr * ntr / 1e6))
                ex_status = f"OOM (Gram {8*ntr*ntr/1e9:.2f} GB > 512 MB budget)"
            if t == 0:
                statuses["Exact TWSVM (chi2)"] = ex_status

            # LIBSVM RBF (size cutoff for large samples, analogous to paper timeout rule)
            if ntr <= 15000:
                svm = SVC(kernel="rbf", C=1.0, gamma="scale", cache_size=200)
                t0 = time.perf_counter()
                svm.fit(Xtr_n, ytr)
                pr_svm = svm.predict(Xte_n)
                t1 = time.perf_counter()
                runs["LIBSVM (RBF)"].append(float(np.mean(pr_svm == yte)) * 100)
                times["LIBSVM (RBF)"].append(t1 - t0)
                work_mb["LIBSVM (RBF)"].append((200e6 + np.sum(svm.n_support_) * X.shape[1] * 8) / 1e6)
                svm_status = "ok"
            else:
                runs["LIBSVM (RBF)"].append(float("nan"))
                times["LIBSVM (RBF)"].append(float("nan"))
                work_mb["LIBSVM (RBF)"].append(200.0)
                svm_status = f"cutoff (n_train > 15000)"
            if t == 0:
                statuses["LIBSVM (RBF)"] = svm_status
                statuses["SPLAT (chi2)"] = "ok"
                statuses["LinearSVC"] = "ok" 

            # LinearSVC
            lin = LinearSVC(C=1.0, dual="auto", max_iter=2000, random_state=0)
            t0 = time.perf_counter()
            lin.fit(Xtr_n, ytr)
            pr_lin = lin.predict(Xte_n)
            t1 = time.perf_counter()
            runs["LinearSVC"].append(float(np.mean(pr_lin == yte)) * 100)
            times["LinearSVC"].append(t1 - t0)
            work_mb["LinearSVC"].append(lin.coef_.size * 8 / 1e6)

            if t == 0:
                uv_kb = uv_bytes / 1e3
                gram_mb_first = ex.gram_bytes_ / 1e6
                print(f"  [Run 1 storage] SPLAT U/V params: {uv_kb:.1f} KB vs exact Gram matrix: {gram_mb_first:.1f} MB (ratio {gram_mb_first*1e3/uv_kb:.1f}x)")

        for method in runs:
            accs = np.array(runs[method], dtype=np.float64)
            ts = np.array(times[method], dtype=np.float64)
            mean_acc = float(np.nanmean(accs)) if np.any(np.isfinite(accs)) else float("nan")
            mean_std = float(np.nanstd(accs)) if np.any(np.isfinite(accs)) else float("nan")
            mean_t = float(np.nanmean(ts)) if np.any(np.isfinite(ts)) else float("nan")
            status = statuses.get(method, "ok")
            if status == "ok" and np.all(np.isfinite(accs)):
                print(f"  {method:24s}: ACC={mean_acc:.2f}±{mean_std:.2f}%, time={mean_t:.4f}s")
            else:
                print(f"  {method:24s}: {status}")
            summary_rows.append({
                "dataset": name, "n_total": len(y), "n_features": X.shape[1], "n_classes": len(np.unique(y)),
                "method": method, "C": C_VAL if method.startswith("SPLAT") or method.startswith("Exact") else 1.0,
                "gamma": GAMMA if method.startswith("SPLAT") or method.startswith("Exact") else ("scale" if method.startswith("LIBSVM") else None),
                "n_trials": n_trials_ds,
                "acc_mean": mean_acc, "acc_std": mean_std,
                "time_mean_s": mean_t, "working_mb_mean": float(np.nanmean(np.array(work_mb[method], dtype=np.float64))),
                "status": status,
            })

        # Save last-iteration UV / Gram storage ratio explicitly for run 1 using consistent n_train
        ntr = int(round(len(y) * 0.7))
        uv_params_bytes = len(np.unique(y)) * X.shape[1] * P * 2 * 8
        gram_bytes = 8 * ntr * ntr
        print(f"  OVR U/V parameter storage: {uv_params_bytes/1e3:.1f} KB vs n_train^2 Gram: {gram_bytes/1e6:.2f} MB -> {gram_bytes/uv_params_bytes:.1f}x smaller")

    with open(RESULTS_DIR / "uci_results.json", "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2)
    with open(RESULTS_DIR / "uci_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    # Figure 2: (a) chi2 PL approximation error vs p; (b) VI relative residual vs epoch
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), dpi=180)
    p_list = [2, 5, 10, 15, 20, 30, 40]
    datasets_for_err = []
    if mat_dir:
        md = Path(mat_dir)
        if (md / "sonar.mat").exists():
            datasets_for_err.append(("Sonar (full train)", load_mat_dataset(md, "sonar")[0], True))
        if (md / "seismic.mat").exists():
            Xs, _ = load_mat_dataset(md, "seismic")
            sub = np.random.RandomState(20261125).choice(len(Xs), 2000, replace=False)
            datasets_for_err.append(("Seismic (2000 subset)", Xs[sub], True))
    if not datasets_for_err:
        Xd = np.random.RandomState(0).rand(300, 20)
        datasets_for_err.append(("Synthetic (300 samples)", Xd, False))

    for name, Xraw, do_norm in datasets_for_err:
        Xp = Xraw
        if do_norm:
            mn = Xraw.min(axis=0)
            sc = Xraw.max(axis=0) - mn
            sc[sc <= 0.0] = 1.0
            Xp = np.clip((Xraw - mn) / sc, 0.0, 1.0)
        errs_max, errs_rms = [], []
        for p in p_list:
            KS = surrogate_gram_matrix(Xp, p)
            K = additive_kernel_matrix(Xp, Xp, "chi2")
            diff = np.abs(K - KS)
            errs_max.append(float(diff.max()))
            errs_rms.append(float(np.sqrt(np.mean(diff ** 2))))
        axes[0].plot(p_list, errs_max, marker="o", label=f"Max err: {name}")
        axes[0].plot(p_list, errs_rms, marker="s", linestyle="--", alpha=0.85, label=f"RMS err: {name}")

    axes[0].set_yscale("log")
    axes[0].set_xlabel("Number of PL intervals $p$")
    axes[0].set_ylabel("Kernel approximation error")
    axes[0].set_title("(a) Surrogate chi2-kernel error vs. $p$", fontsize=11)
    axes[0].grid(True, which="both", linestyle="--", alpha=0.4)
    axes[0].legend(fontsize=8)

    # VI residual curve on Sonar (or first dataset)
    Xvi = datasets_for_err[0][1]
    if datasets_for_err[0][2]:
        mn = Xvi.min(axis=0)
        sc = Xvi.max(axis=0) - mn
        sc[sc <= 0.0] = 1.0
        Xvi = np.clip((Xvi - mn) / sc, 0.0, 1.0)
    Xvi = Xvi[: min(len(Xvi), 4000)]
    y_dummy = np.zeros(len(Xvi), dtype=int)
    # Use real labels for meaningful VI convergence
    if mat_dir and (Path(mat_dir) / "sonar.mat").exists():
        _, yvi = load_mat_dataset(Path(mat_dir), "sonar")
        yvi = yvi[: len(Xvi)]
    else:
        yvi = (Xvi[:, 0] > np.median(Xvi[:, 0])).astype(int)
    vi_model = SPLATClassifier(kernel="chi2", p=P, C=2.0, gamma=8.0, max_iter=50, normalize=False, random_state=0)
    vi_model.fit(Xvi, yvi)
    epochs = np.arange(1, vi_model.vi_rel_residuals_.shape[1] + 1)
    axes[1].plot(epochs, np.mean(vi_model.vi_rel_residuals_, axis=0), color="#d62728", lw=2.2, label="Mean over OVR planes")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("DCD epoch")
    axes[1].set_ylabel(r"Relative VI residual $\bar r_D$")
    axes[1].set_title("(b) Variational inequality residual vs. epoch", fontsize=11)
    axes[1].grid(True, which="both", linestyle="--", alpha=0.4)
    axes[1].legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "kernel_and_convergence.png", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved UCI results and figures to {RESULTS_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mat-dir", type=str, default=None)
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    run_uci(args.mat_dir, args.trials)
