# splat-svm（中文说明）

SPLAT（基于分段线性近似核的大规模孪生支持向量机，*Surrogate Piecewise Linear Approximated TWSVM*）的 Python 开源实现，兼容 scikit-learn 接口。

英文主文档：[README.md](README.md)

[![CI](https://github.com/Salem532/splat-svm/actions/workflows/ci.yml/badge.svg)](https://github.com/Salem532/splat-svm/actions/workflows/ci.yml)

## 核心特点

- **无需求逆、不存 $`O(n^2)`$ 核矩阵**：通过分段线性（PL）近似把加性核分解为辅助矩阵 $`\mathbf{U}, \mathbf{V} \in \mathbb{R}^{m \times p}`$，每次梯度求值 $`O(m)`$，单轮 DCD 复杂度 $`O(nmp)`$，额外工作空间仅 $`O(n + mp)`$（不含原始数据 $`\mathbf{X}`$）。
- **严格对齐论文最新模型**：正类 $`\boldsymbol{\tau}`$ 块无约束更新，负类 $`\boldsymbol{\lambda}`$ 块做 $`[0, C]`$ 箱约束投影；支持 `chi2`（默认）、`intersection`、`hellinger`、`linear`、`jensen_shannon` 五种加性核。
- **开箱即用的 sklearn 接口**：`fit` / `predict` / `score` / `decision_function` 齐全，支持 `clone`、`Pipeline`、`cross_val_score`、`pickle` 序列化；多分类采用 One-vs-Rest（OVR）。
- **Numba JIT 加速 + 纯 NumPy 参考实现双后端**：默认 `backend="numba"` 跑近 C 速度；无 Numba 环境自动回退纯 Python；单元测试用两套实现互相校验（误差 $`<10^{-13}`$）。
- **训练集独立归一化防数据泄漏**：默认 `normalize=True` 只在训练集拟合 Min-Max 到 $`[0,1]`$，测试集线性映射并裁剪到 $`[0,1]`$。
- **内置论文 VI 残差收敛诊断**：自动记录每轮的 Jacobi 缩放变分不等式残差 $`r_D`$ 与相对残差 $`\bar r_D`$（论文式 38）。

## 安装与快速上手

```bash
git clone https://github.com/Salem532/splat-svm.git
cd splat-svm
pip install -e ".[dev]"   # 包含 numba、pytest、matplotlib
```

```python
from splatsvm import SPLATClassifier

clf = SPLATClassifier(kernel="chi2", p=10, C=2.0, gamma=8.0, max_iter=50, random_state=0)
clf.fit(X_train, y_train)
print(clf.score(X_test, y_test))
print(clf.vi_rel_residuals_[:, -1])  # 各 OVR 超平面最后一轮的相对 VI 残差
```

## 参数怎么调（实用建议）

| 参数 | 默认值 | 调参建议 |
|---|---|---|
| `C` | `1.0` | 负类松弛惩罚 $`c_1`$（$`\lambda \in [0,C]`$），常用候选 `[0.25, 0.5, 1, 2, 5]`，配合交叉验证选取。 |
| `gamma` | `1.0` | 模型正则系数 $`\gamma_1`$（**不是 RBF 带宽**），论文常用 `[2, 8, 100]` 等值；可在 `[1, 10, 50, 100]` 内做网格搜索。 |
| `p` | `10` | PL 区间数：$`p \in [5, 10]`$ 性价比最好，增大 $`p`$ 提升近似精度但单轮耗时线性上升。 |
| `max_iter` / `tol` | `50` / `None` | 默认固定跑满 `max_iter` 轮（与论文一致）；设 `tol=1e-4` 可按相对 VI 残差提前停止。 |
| `diag_mode` | `"surrogate"` | 对角项用 $`\tilde K_{ii}=K_S(x_i,x_i)`$（论文 Algorithm 2）；选 `"exact"` 则用精确 $`K_{ii}`$（与原参考 C++ 代码一致）。 |
| `decision_rule` | `"min_normalized_distance"` | 按论文式 (28) 最小化 $`\lvert \tilde f_r \rvert / \lVert \tilde w_r \rVert_S`$；选 `"min_abs_score"` 则最小化 $`\lvert \tilde f_r \rvert`$（与原 C++ MEX 预测代码一致）。 |

## 基准结果速览

所有图表由 `benchmarks/` 下脚本在本机真实跑出，结果 JSON/CSV 与图片一起保存在 `benchmarks/results/`。

### NDC 扩展性（最大训练样本 100 万）

![NDC scalability](benchmarks/results/ndc_scalability.png)

### 真实数据集对比与核近似 / VI 残差分析

![Kernel approximation error and VI residual](benchmarks/results/kernel_and_convergence.png)

- **NDC 扩展性**：$`n_{train} \ge 4000`$ 区间的训练+预测时间 log-log 斜率为 **0.972**（理想线性为 1.0）；在 **100 万训练样本**下完成全部 10 轮训练与测试预测耗时 **41.21 秒**，记账工作内存仅 **40.01 MB**，而精确 TWSVM 在 600MB Gram 预算下于 4 万样本处即截止。
- **真实数据集同核对照**（chi2 核、C=2、gamma=8、T=50）：DNA 上 SPLAT 为 **92.43% vs 精确核 92.54%**，USPS 上为 **95.41% vs 精确核 95.71%**（速度约快一倍），各数据集 U/V 参数存储比完整 Gram 矩阵小 **460–827 倍**（USPS 上 409.6KB vs 338.9MB）。小数据集上缓存了精确核矩阵的 Exact TWSVM 也有竞争力，SPLAT 的优势随规模增大显现。完整表格见英文 README。

详细数据表见英文版 [README.md#reproducible-benchmarks](README.md#reproducible-benchmarks) 及 `benchmarks/results/*.csv`。复现命令见 [benchmarks/README.md](benchmarks/README.md)。

## 运行测试

```bash
pytest tests -v
```

测试覆盖：5 种核的弦线斜率/截距端点精确性、Numba 与纯 NumPy 参考解一致性、线性核下与经典矩阵求逆 TWSVM 闭式解的一致性、精确核 DCD 与 SLSQP 求解二次规划全局最优的一致性、箱约束与零对角项边界情况、sklearn 生态兼容。

## 交流与反馈

欢迎交流指正！如果你在使用过程中遇到问题、发现 bug，或对算法改进和代码实现有任何建议，欢迎在 GitHub 上提 [Issue](https://github.com/Salem532/splat-svm/issues)，或直接发邮件到 lwr1535@163.com，非常乐意与大家交流讨论。

## 许可证与引用

MIT 许可证。软件引用格式见英文 [README.md](README.md#citation) 与 `CITATION.cff`。
