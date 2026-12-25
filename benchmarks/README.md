# Reproducing Benchmarks

All scripts write figures and machine-readable results into `benchmarks/results/` (committed to this repo so README figures render on GitHub without re-running experiments). Memory figures are **accounted working storage** with explicit formulas (not OS peak RSS).

## 1. NDC scalability (`run_ndc_scalability.py`)

```bash
python benchmarks/run_ndc_scalability.py --max-ntrain 1000000
```

- Generates synthetic NDC data ($m=64$, 10 clusters) with fixed seed `42`.
- `SPLAT (chi2)` uses `p=5, C=1, gamma=100`, fixed budget `T=10` epochs, `compute_vi=False` during timing.
- Compares `LIBSVM (RBF)` (`sklearn.svm.SVC`, default cutoff `n_train <= 200,000` via `--svc-max-ntrain`), `LinearSVC`, and `Exact TWSVM (RBF)` subject to a Gram budget (`--gram-budget-mb 600`, beyond which `MemoryError` is caught and reported as a budget cutoff).
- Outputs: `results/ndc_scalability.png`, `.csv`, `.json`, and `results/ndc_meta.json`.

## 2. Real-world UCI benchmarks (`run_uci_benchmark.py`)

Using your local `.mat` files (each containing `data` and `label` arrays, either dense or sparse):

```bash
python benchmarks/run_uci_benchmark.py --mat-dir /path/to/uci_mat --trials 3
# Add --include-seismic to also run Seismic (uses smaller C=0.25, gamma=2, 2 trials)
```

Or without external datasets (falls back to scikit-learn built-in `load_breast_cancer`, `load_wine`, `load_digits`):

```bash
python benchmarks/run_uci_benchmark.py --trials 3
```

- Protocol: 70/30 stratified holdouts repeated over 3 seeds (`2026 + t`), train-only min-max normalization to $[0,1]$.
- `SPLAT (chi2)` and `Exact TWSVM (chi2)` both use `C=2, gamma=8, p=10` (SPLAT) / same kernel, `T=50` epochs.
- Exact TWSVM Gram budget is 512 MB and LIBSVM cutoff is `n_train <= 15,000`; larger runs are explicitly labeled `OOM`/`cutoff` (analogous to the paper's OOM/timeout labels) rather than silently dropped.
- Outputs: `results/uci_results.csv`, `results/uci_results.json`, `results/kernel_and_convergence.png`.

## Hardware note

Timings are hardware- and thread-dependent. Report the CPU model and memory of your machine alongside numbers when comparing against another machine's run.

## Measured hardware for committed results

Committed results were measured on an Intel(R) Xeon(R) Silver 4110 CPU @ 2.10GHz (64 GB RAM, Windows), Numba JIT enabled, with warm-up runs before timing.
