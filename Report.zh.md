# IE4211 小组项目 — 报告要点（中文版）

## 1. 预测方法

- **目标变量：** 日度 `sales`（非负、右偏计数）。
- **模型：** 在 **log1p(sales)** 上训练回归模型，在**原始销量尺度**上计算 MSE。验证集为按 CSV **索引排序**后的**最后 20%** 样本（课程未提供日历日期列，报告中需说明：将索引顺序视为时间的弱代理）。
- **特征：** 使用 `Data-test.csv` 中全部可见特征，并构造：`price_ratio`（成交价/标价）、`log1p(clickVolume)`、`log1p(ma14SalesVolume)`、`clickVolume * ma14SalesVolume`；`productID`、`brandID`、`weekday`、`attribute1–3` 等对树模型使用类别型处理，对线性模型使用 one-hot。
- **输出：** 测试集非负销量预测；提交列 `sales` 为**四舍五入后的非负整数**（见 `build_submission.py` / `run.py` 预测流程）。

## 2. 库存决策

- **经济参数（题目给定）：** 进货成本 12，售价 20，当日未售出残值 8。
- **报童临界分位：** 缺货成本 \(C_u = 8\)，过剩成本 \(C_o = 4\)，最优服务水平 \(\tau = C_u/(C_u+C_o) = 2/3\)（单期报童模型标准结论）。
- **实现：** 在验证集上估计与点预测同结构的**全局残差标准差** \(\sigma\)，将需求在预测均值附近用正态近似，订货量为 \(\tau\) 分位数（截断非负后向上取整至整数库存）。使库存同时依赖期望需求与可观测预测误差。

## 3. 探索性分析（概要）

- 训练/测试表无缺失值。
- `sales` 右偏；`ma14SalesVolume` 与 `clickVolume` 与销量相关性高（见 notebook 散点与相关表）。
- 训练集约 78 个不同 `productID`；客户结构类特征变化平滑。

## 4. 主要发现

- 在 **log 目标**下，多种模型在 holdout 上的原始尺度 MSE 优于直接对原始 `sales` 做回归的基线（具体数值以当前验证划分为准）。
- \(\tau = 2/3\) 的库存规则在 \(\sigma\) 较大时会相对点预测提高备货量；可在验证集上用真实销量模拟利润并与朴素取整对比（若 notebook/脚本中实现）。

## 5. 可复现性

- 在 `Project` 目录下运行 [`IE4211_Project.ipynb`](IE4211_Project.ipynb)（与 `dataset/` 同级）。将 `GROUP_ID` 设为两位数组号；可调用 [`build_submission.py`](build_submission.py) 或 `run.py` 生成 `group##.csv`。
- 提交前用 [`TestYourSubmission.ipynb`](TestYourSubmission.ipynb) 校验 CSV。

## 6. 自动生成的报告图

在 `run.py` 训练（`--is_training 1`）且 `--visualize 1`、`--report_plots 1` 时，图像写入 `result/<模型名>/<setting>/`：

| 文件 | 内容 |
|------|------|
| `report_correlation_heatmap.png` | 工程化后数值特征的 Pearson 相关热力图 |
| `report_actual_vs_predicted.png` | 验证集：真实销量 vs 预测销量 |
| `report_residual_hist_qq.png` | 左：残差 \(y-\hat{y}\) 直方图（横轴残差、纵轴频数）；右：相对标准正态的 Q–Q 图（支撑正态库存假设） |
| `report_ridge_alpha_curve.png` | **仅 Ridge**（`--model RidgeLog1P`）：验证 MSE 随 \(\alpha\) 变化 |
| `report_ridge_standardized_coefficients.png` | **仅 Ridge**：数值特征标准化后的系数条形图（含 one-hot）；按 \|系数\| 取 Top |

示例：

```bash
python run.py --task_name SalesInventory --is_training 1 --model RidgeLog1P --setting final --visualize 1 --report_plots 1
```

路径亦写入 `diag.json` 的 `report_plots` 字段。

### 多模型对比图

训练多个模型后，汇总各 `result/<model>/<setting>/diag.json`：

```bash
python -m utils.result_comparison_viz --result_dir result
python -m utils.result_comparison_viz --result_dir result --setting compare_real
```

默认输出：`model_comparison_summary.csv`、`model_comparison_metrics.png`、`model_comparison_mse_vs_sigma.png`。

---

**English version:** [Report.en.md](Report.en.md)
