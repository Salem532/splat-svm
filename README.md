# splat-svm

A scikit-learn compatible implementation of **SPLAT** — *Large-scale Twin Support Vector Machine with Surrogate Piecewise Linear Approximated Kernel*.

[中文说明 (README.zh-CN.md)](README.zh-CN.md)

[![CI](https://github.com/Salem532/splat-svm/actions/workflows/ci.yml/badge.svg)](https://github.com/Salem532/splat-svm/actions/workflows/ci.yml)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-compatible-orange)

SPLAT solves large-scale nonlinear Twin Support Vector Machine (TWSVM) problems **without matrix inversion and without storing the $`O(n^2)`$ Gram matrix**. By approximating additive kernels with piecewise-linear (PL) functions, it decomposes the kernel into compact auxiliary matrices $`\mathbf{U}, \mathbf{V} \in \mathbb{R}^{m \times p}`$, recovering linear-style score evaluation in $`O(m)`$ per coordinate.

---

## Highlights

- **Linear per-epoch sample scaling:** $`O(nmp)`$ time and $`O(nm + mp)`$ total storage ($`O(n + mp)`$ working space excluding raw $`\mathbf{X}`$), versus $`O(n^2m)`$ per epoch for on-the-fly kernel DCD and $`O(n^2)`$ Gram storage.
- **Inversion-free exact formulation:** auxiliary dual variables $`\boldsymbol{\tau}`$ eliminate the $`(K_{++} + \gamma_1 I)^{-1}`$ inverse without changing the optimal primal hyperplane.
- **Drop-in scikit-learn API:** `SPLATClassifier(BaseEstimator, ClassifierMixin)` works with `clone`, `Pipeline`, `cross_val_score`, `get_params`/`set_params`, and `pickle`.
- **Five additive kernels:** `chi2` (default), `intersection`, `hellinger`, `linear`, and `jensen_shannon`.
- **Two backends:** fast Numba JIT inner loop (`backend="numba"`, automatically falls back if Numba is absent) and a pure NumPy reference solver (`backend="python"`), cross-checked to machine precision in tests.
- **Built-in leakage-free preprocessing:** train-fitted min–max normalization to $`[0,1]`$ with test clipping (`normalize=True`), no external pipeline step required.
- **Built-in VI residual diagnostics:** per-epoch Jacobi-scaled variational inequality residuals $`r_D`$ and $`\bar r_D`$ (Eq. 38 of the paper) are recorded out of the box.

---

## Method Overview

### 1. Matrix-inversion-free dual problem

For a class split into $`\mathbf{X}_+`$ and $`\mathbf{X}_-`$ ($`n = n_+ + n_-`$), one TWSVM hyperplane minimizes $`\frac{1}{2}\|\varphi(\mathbf{X}_+)^\top \mathbf{w}_+\|^2 + c_1 \mathbf{1}^\top \boldsymbol{\xi} + \frac{\gamma_1}{2}\|\mathbf{w}_+\|_{\mathcal H}^2`$ subject to $`\varphi(\mathbf{X}_-)^\top \mathbf{w}_+ \ge \mathbf{1} - \boldsymbol{\xi}`$, $`\boldsymbol{\xi} \ge \mathbf{0}`$. Introducing $`\mathbf{t} = \varphi(\mathbf{X}_+)^\top \mathbf{w}_+`$ yields an equivalent dual QPP over $`\boldsymbol{\alpha} = [\boldsymbol{\tau}^\top, \boldsymbol{\lambda}^\top]^\top`$:

```math
\min_{\boldsymbol{\alpha} \in \Omega}\; J(\boldsymbol{\alpha}) = \frac{1}{2\gamma_1}\boldsymbol{\alpha}^\top \mathbf{K}\boldsymbol{\alpha} + \frac{1}{2}\boldsymbol{\tau}^\top\boldsymbol{\tau} - \mathbf{1}_{n_-}^\top\boldsymbol{\lambda},
\qquad \Omega = \mathbb{R}^{n_+} \times [0, c_1]^{n_-},
```
where $`\boldsymbol{\tau} \in \mathbb{R}^{n_+}`$ is unconstrained and $`\boldsymbol{\lambda} \in [0, c_1]^{n_-}`$ is box-constrained. The optimal hyperplane is recovered without matrix inversion via $`\mathbf{w}_+ = \gamma_1^{-1}\varphi(\mathbf{X})\boldsymbol{\alpha}`$.

### 2. Closed-form DCD updates

With current score $`f_+(\mathbf{x}_i) = \frac{1}{\gamma_1}(\mathbf{K}\boldsymbol{\alpha})_i`$ and self-kernel value $`K_{ii}`$:

**Positive-class block** ($`\tau_i`$, unconstrained):

```math
\alpha_i \leftarrow \alpha_i - \frac{\gamma_1 (f_+(\mathbf{x}_i) + \alpha_i)}{\gamma_1 + K_{ii}}
```
**Negative-class block** ($`\lambda_i \in [0, c_1]`$):

```math
\alpha_i \leftarrow \pi_{[0, c_1]}\!\left(\alpha_i - \frac{\gamma_1 (f_+(\mathbf{x}_i) - 1)}{K_{ii}}\right)
```
with the exact linear-subproblem rule when $`K_{ii} = 0`$ ($`c_1`$ if $`g_i<0`$, $`0`$ if $`g_i>0`$, unchanged if $`g_i=0`$).

### 3. Piecewise-linear surrogate & auxiliary aggregates $`\mathbf{U}, \mathbf{V}`$

For a uniform partition $`a = e_0 < e_1 < \dots < e_p = b`$ of the feature domain, the additive kernel $`\mathcal{K}(\mathbf{x}, \mathbf{z}) = \sum_{j=1}^{m} \kappa(x^{(j)}, z^{(j)})`$ is approximated per coordinate by the secant line on the bin containing $`x^{(j)}`$:

```math
\kappa(x, z) \approx \kappa_S(x, z) = s_k(z)\,x + b_k(z), \qquad x \in I_k.
```
Maintaining $`\mathbf{U}, \mathbf{V} \in \mathbb{R}^{m \times p}`$ with $`u_{jk} = \sum_i \alpha_i s_k(z_i^{(j)})`$ and $`v_{jk} = \sum_i \alpha_i b_k(z_i^{(j)})`$ gives $`O(m)`$ score evaluation and $`O(mp)`$ incremental updates (skipped when $`\delta = 0`$):

```math
\text{Aggregate}(\mathbf{x}) = \frac{1}{\gamma_1}\sum_{j=1}^{m}\left(u_{j,k_j} x^{(j)} + v_{j,k_j}\right), \qquad
u_{jk} \mathrel{+}= \delta s_k(z_i^{(j)}),\quad v_{jk} \mathrel{+}= \delta b_k(z_i^{(j)}).
```
### 4. Inference and VI residual

Multi-class problems use One-vs-Rest (OVR) subproblems (for binary $`K=2`$ this trains the two non-parallel hyperplanes). The default decision rule assigns the class minimizing normalized surrogate distance:

```math
\hat{y}(\mathbf{x}) = \arg\min_{r} \frac{|\tilde f_r(\mathbf{x})|}{\|\tilde{\mathbf{w}}_r\|_S}, \qquad
\|\tilde{\mathbf{w}}_r\|_S = \sqrt{\max\left\{\varepsilon_S,\; \frac{1}{\gamma_1}\sum_{i=1}^{n}\alpha_i\,\text{Aggregate}(\mathbf{x}_i)\right\}}.
```
For convergence monitoring we compute the Jacobi-scaled variational inequality residual and its normalized version:

```math
r_D(\boldsymbol{\alpha}) = \|\boldsymbol{\alpha} - \pi_{\Omega}(\boldsymbol{\alpha} - D^{-1}(H\boldsymbol{\alpha} - \mathbf{b}))\|_2, \qquad
\bar r_D(\boldsymbol{\alpha}) = \frac{r_D(\boldsymbol{\alpha})}{\max(1, \|\boldsymbol{\alpha}\|_2)}.
```
Since $`r_D(\boldsymbol{\alpha}) = 0`$ iff $`\boldsymbol{\alpha}`$ is a fixed point of the DCD iteration, $`\bar r_D`$ is a valid convergence certificate for the generally asymmetric surrogate operator.

---

## Installation

```bash
# Clone the repository
git clone https://github.com/Salem532/splat-svm.git
cd splat-svm

# Install core package (pure NumPy fallback works without Numba, but Numba is strongly recommended)
pip install -e .

# Recommended: include Numba JIT acceleration and dev tools (pytest, matplotlib)
pip install -e ".[dev]"
```

---

## Quickstart

```python
from sklearn.model_selection import train_test_split
from splatsvm import SPLATClassifier

# X can be any raw non-normalized feature matrix; normalize=True fits min-max on train only
clf = SPLATClassifier(
    kernel="chi2",   # "chi2" | "intersection" | "hellinger" | "linear" | "jensen_shannon"
    C=2.0,           # box penalty c_1
    gamma=8.0,       # TWSVM regularization gamma_1
    p=10,            # number of PL intervals
    max_iter=50,     # fixed epoch budget T (tol=None by default, no early stopping)
    random_state=0,
)
clf.fit(X_train, y_train)
print("Accuracy:", clf.score(X_test, y_test))

# VI convergence curves (shape: n_classes x epochs)
print("Final relative VI residual per plane:", clf.vi_rel_residuals_[:, -1])
```

More examples: `python examples/quickstart.py`.

---

## Parameters & Modes

| Parameter | Default | Meaning / Guidance |
|---|---|---|
| `C` | `1.0` | Penalty $`c_1`$ bounding negative dual variables in $`[0, C]`$. Larger values penalize errors harder. |
| `gamma` | `1.0` | TWSVM RKHS regularization $`\gamma_1`$ (not kernel bandwidth). Typical search range $`[1, 100]`$ in paper benchmarks. |
| `p` | `10` | Number of PL intervals. $`p \in [5, 10]`$ gives a good accuracy/cost trade-off; epoch cost scales linearly with `p`. |
| `kernel` | `"chi2"` | `chi2`, `intersection`, `hellinger`, `linear`, `jensen_shannon`. Nonlinear choices are suited to non-negative min-max scaled features. |
| `max_iter` / `tol` | `50` / `None` | Fixed epoch budget by default (paper protocol); set `tol` (e.g. `1e-4`) for early stopping on $`\bar r_D`$. |
| `diag_mode` | `"surrogate"` | `"surrogate"` uses $`\tilde K_{ii} = K_S(\mathbf{x}_i, \mathbf{x}_i)`$ (paper Algorithm 2); `"exact"` uses exact $`K_{ii}`$ (as in the reference C++ loop). |
| `decision_rule` | `"min_normalized_distance"` | `"min_normalized_distance"` uses $`\lvert \tilde f_r \rvert / \lVert \tilde w_r \rVert_S`$ (paper Eq. 28); `"min_abs_score"` uses $`\lvert \tilde f_r \rvert`$ (as in the reference C++ MEX `predict`). |
| `normalize` | `True` | Fits min–max scaling on training data and clips test points to $`[0, 1]`$. Set `False` if data are already scaled. |
| `compute_vi` | `True` | Record per-epoch VI residuals. Set `False` for pure speed benchmarks to avoid extra $`O(nm)`$ passes. |
| `backend` | `"numba"` | `"numba"` JIT loops or `"python"` pure NumPy reference loop. |

**Note on the two mode options:** `diag_mode="surrogate"` + `decision_rule="min_normalized_distance"` correspond to the paper formulas (Algorithm 2 and Eq. 28). Using `diag_mode="exact"` + `decision_rule="min_abs_score"` matches the reference C++/MEX experiment code paths. Both are exposed explicitly so results are transparent and reproducible.

---

## Reproducible Benchmarks

All figures and tables below were generated by scripts in `benchmarks/` on an Intel Xeon Silver 4110 (2.10 GHz) workstation with 64 GB RAM and are saved alongside raw JSON/CSV files in `benchmarks/results/`. Numbers reflect **this package's Python/Numba implementation**, not copied numbers from the paper tables. Every run uses train-only min-max normalization.

### 1. Synthetic NDC scalability (up to $`n_{train} = 10^6`$)

NDC data use $`m=64`$, 10 Gaussian clusters labeled by a random separating hyperplane. `SPLAT` uses fixed budget $`T=10`$ epochs, `p=5`, `C=1`, `gamma=100` (the paper's NDC budget settings; VI logging disabled for timing). Exact TWSVM is bounded by a Gram memory budget (cutoff, not a timeout). LIBSVM has a preset size cutoff (`--svc-max-ntrain`).

**Memory accounting (excluding raw $`X`$, not OS peak RSS):** for SPLAT we sum the auxiliary arrays explicitly: $`U, V`$ ($`16Kmp`$ bytes across $`K`$ OVR planes), per-plane $`\boldsymbol{\alpha}`$ and permutation index ($`16Kn`$ bytes), and shared diagonal $`K_{\text{diag}}`$ ($`8n`$ bytes), totaling $`(16K+8)n + 16Kmp`$ bytes. LIBSVM uses the conservative lower bound of its kernel cache plus support-vector storage, and exact TWSVM uses $`8n^2`$ Gram bytes.

![NDC scalability](benchmarks/results/ndc_scalability.png)

| n_train | SPLAT fit time (s) | SPLAT train+predict (s) | SPLAT Test ACC | Accounted working memory (MB) |
|---:|---:|---:|---:|---:|
| 400 | 0.0262 | 0.0281 | 100.00% | 0.026 |
| 800 | 0.0763 | 0.0820 | 100.00% | 0.042 |
| 4,000 | 0.2095 | 0.2115 | 100.00% | 0.170 |
| 8,000 | 0.3480 | 0.3500 | 100.00% | 0.330 |
| 40,000 | 1.5676 | 1.5767 | 100.00% | 1.610 |
| 80,000 | 3.0849 | 3.1020 | 100.00% | 3.210 |
| 400,000 | 16.2527 | 16.3365 | 100.00% | 16.010 |
| 800,000 | 33.6081 | 33.7790 | 100.00% | 32.010 |
| 1,000,000 | 41.0027 | 41.2126 | 100.00% | 40.010 |

- **Near-linear scaling:** fitted log-log slope of SPLAT train+predict time for n_train >= 4,000 is **0.972** (ideal linear slope = 1.0). At **1,000,000 training samples** it finishes all T=10 epochs plus inference in **41.21 s** using **40.01 MB** of accounted working memory.
- **Memory and cutoff contrast:** exact TWSVM hits the 600 MB Gram budget by **n_train = 40,000**, whereas SPLAT continues smoothly to **10^6** samples. LIBSVM is capped by the preset size cutoff **n_train = 80,000**.
- **Honest reading of baselines:** NDC here is largely linearly separable, so LIBSVM (RBF) and LinearSVC find very few support vectors and are also fast on small/medium sizes; the goal of this benchmark is to demonstrate SPLAT's *linear sample scaling* and *non-quadratic memory* relative to exact kernel TWSVM, not to claim superiority over linear solvers on linearly separable data.

### 2. Real-world datasets (70/30 stratified holdouts)

`SPLAT` and `Exact TWSVM` share the **same $`\chi^2`$ kernel, `C=2`, `gamma=8`, `p=10`, `T=50` epochs** for a controlled comparison isolating the PL approximation. `LIBSVM (RBF)` and `LinearSVC` use different kernels as standard references (matching the broad-benchmark convention).

| Method | Settings (C, gamma, p, T / kernel) | Sonar | Heart | DNA | USPS |
|---|---|---:|---:|---:|---:|
| SPLAT (chi2) | chi2, C=2.0, gamma=8.0, p=10, T=50 | 83.60+/-2.70% (0.189s) | 78.19+/-3.82% (0.022s) | 92.43+/-0.43% (1.771s) | 95.41+/-0.33% (17.382s) |
| Exact TWSVM (chi2) | chi2 (same kernel), C=2.0, gamma=8.0, T=50 | 83.60+/-1.50% (0.007s) | 78.60+/-4.20% (0.006s) | 92.54+/-0.36% (2.975s) | 95.71+/-0.29% (35.356s) |
| LIBSVM (RBF) | RBF, C=1, gamma='scale' | 84.13+/-0.00% (0.007s) | 79.84+/-4.20% (0.008s) | 95.75+/-0.10% (1.102s) | 97.46+/-0.05% (3.927s) |
| LinearSVC | Linear, C=1 | 77.78+/-1.30% (0.003s) | 83.54+/-3.24% (0.003s) | 94.39+/-0.77% (0.055s) | 94.47+/-0.32% (1.858s) |

*Cells show mean +/- std test accuracy and mean train+predict time (s). Holdout counts: Sonar=3, Heart=3, DNA=3, USPS=3. All timings use a JIT warm-up so compilation is excluded. `SPLAT` and `Exact TWSVM` share the exact same chi2 kernel and fixed hyperparameters (controlled comparison); LIBSVM/LinearSVC use different kernels as references. Small samples favor exact Gram caching, whereas SPLAT's advantage grows with scale (see NDC above). `C` sensitivity note: on untuned large datasets (e.g. Seismic), smaller `C` values such as `C=0.25` can be much more effective than `C=2` (about 69% vs ~50% test ACC in a single-split probe), consistent with dataset-specific parameter tuning in the paper.*

![Kernel approximation error and VI residual](benchmarks/results/kernel_and_convergence.png)

---

## Tests

```bash
pytest tests -v
```

The test suite verifies, among other things:
- PL chord slopes/intercepts against exact kernel values at knots for all five kernels, and $`\kappa(x, 0)=0`$ behavior;
- Numba JIT solver vs. an independent endpoint-interpolation NumPy reference solver (agreement to $`\sim 10^{-13}`$);
- Full compliance with all official scikit-learn `check_estimator` checks for `SPLATClassifier`;
- Linear-kernel SPLAT primal weights $`w_+ = \gamma_1^{-1}(\varphi(X_+)^\top \boldsymbol{\tau} + \varphi(X_-)^\top\boldsymbol{\lambda})`$ against the classical matrix-inversion TWSVM solution (Eq. 6);
- `ExactKernelTWSVM` DCD optimum against `scipy.optimize.minimize` (SLSQP) on the classical box-constrained QPP (Eq. 7);
- Box constraints, zero-diagonal handling, scikit-learn `clone` / `Pipeline` / `cross_val_score` / `pickle` compatibility, and input validation.

---

## Repository Structure

```text
splat-svm/
├── src/splatsvm/
│   ├── __init__.py
│   ├── _kernels.py        # 5 additive kernels & closed-form PL chord formulas
│   ├── _solver.py         # Numba DCD loops, VI residuals, pure NumPy reference solver
│   ├── classifier.py      # SPLATClassifier (scikit-learn API)
│   └── baselines.py       # ExactKernelTWSVM (Algorithm 1 with Gram budget)
├── tests/                 # Mathematical equivalence and API tests
├── benchmarks/            # Reproducible scripts + generated figures & JSON/CSV
│   └── results/
├── examples/
│   └── quickstart.py
├── pyproject.toml
├── CITATION.cff
└── LICENSE
```

---

## Feedback

Questions, bug reports, and suggestions for improvement are very welcome! Feel free to open an [issue](https://github.com/Salem532/splat-svm/issues) or email me at lwr1535@163.com — happy to discuss the method, the code, or possible extensions.

## Citation

If you use this software in your research, please cite this software package (see `CITATION.cff`):

```bibtex
@software{li2026splatsvm,
  author = {Li, Wanrong},
  title  = {SPLAT: Scalable Twin Support Vector Machine with Surrogate Piecewise Linear Approximated Kernels},
  year   = {2026},
  url    = {https://github.com/Salem532/splat-svm},
  note   = {Python implementation of the SPLAT method; associated manuscript under review at Expert Systems with Applications}
}
```

## License

MIT License (see `LICENSE`).
