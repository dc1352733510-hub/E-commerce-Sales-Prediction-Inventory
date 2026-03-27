# IE4211 — 电商销量预测与库存决策（Newsvendor）

**English README:** [README.en.md](README.en.md)

---

课程 **Modeling and Analytics** 小组项目：在 `Data-train.csv` 上训练模型，对 `Data-test.csv` 预测隐藏列 **`sales`**，并给出每日整数 **`inventory`**。评分关注 **MSE**、**利润**、代码可运行性与报告质量。

详细要求见仓库内 [`Project_Description.pdf`](Project_Description.pdf)。

---

## 环境依赖

- **Python 3.10+**（推荐 3.11）

安装核心依赖：

```bash
pip install -r requirements.txt
```

可选（用于 LightGBM / CatBoost 模型）：取消注释 `requirements.txt` 末尾两行，或执行：

```bash
pip install lightgbm catboost
```

---

## 目录结构（简要）

| 路径 | 说明 |
|------|------|
| `dataset/` | `Data-train.csv`、`Data-test.csv` |
| `run.py` | 统一入口：训练 / 验证 / 预测 |
| `build_submission.py` | 仅预测并写出 `group##.csv` 的快捷封装 |
| `models/` | 各模型实现（XGBoost、LightGBM、CatBoost、Ridge、Elastic Net、多元线性、AutoBest） |
| `exp/` | 实验流程（训练、验证集指标、库存规则） |
| `utils/` | 指标、报童库存、报告图、**模型对比可视化** |
| `result/<模型名>/<setting>/` | 每次实验的诊断 JSON、可选图表与 `model_result_group##.csv` |
| `checkpoints/<setting>/` | 训练得到的 `model.json`、`diag.json` |
| `scripts/` | 一键脚本（如 `plot_model_comparison.py`、`run_group04.sh`） |
| `IE4211_Project.ipynb` / `.html` | 课程要求的可复现 notebook 与导出 |
| `Report.md` | 报告入口（中英文见下） |
| `Report.zh.md` / `Report.en.md` | 报告要点：中文版 / English |
| `TestYourSubmission.ipynb` | **提交前必跑**：校验 `group##.csv` 格式与行序 |

---

## 快速开始

在项目根目录（本 `Project` 文件夹）下执行：

### 1. 训练

```bash
python run.py --task_name SalesInventory --is_training 1 ^
  --model RidgeLog1P --setting my_run --group_id 04 ^
  --visualize 1 --report_plots 1 --result_dir result
```

### 2. 预测并生成提交文件

```bash
python run.py --task_name SalesInventory --is_training 2 ^
  --model RidgeLog1P --setting my_run --group_id 04 ^
  --visualize 1 --result_dir result
```

会在当前目录生成 **`group04.csv`**（`--group_id` 决定文件名）。

### 3. 校验提交

用 Jupyter 打开 `TestYourSubmission.ipynb`，将其中组号或路径指向你的 `group04.csv` 后运行。

---

## `run.py` 常用参数

| 参数 | 含义 |
|------|------|
| `--is_training` | `1` 训练，`2` 预测，`0` 在验证集上重算指标 |
| `--model` | 见下方「可选模型」 |
| `--setting` | 实验名，对应 `checkpoints/<setting>/` 与 `result/<model>/<setting>/` |
| `--group_id` | 两位数组号，决定 `group##.csv` 文件名（默认 `04`） |
| `--val_fraction` | 按索引顺序的后若干比例作为验证集（默认 `0.2`） |
| `--visualize` | `1` 保存诊断/预测分布等图 |
| `--report_plots` | `1` 且 `--visualize 1` 时保存报告用图（热力图、残差 Q-Q、Ridge 相关图等） |
| `--result_dir` | 汇总输出根目录，默认 `result` |

---

## 可选模型（`--model`）

在 `models/model_dict` 中注册，例如：

- `XGBLog1P` — XGBoost，`log1p(sales)`
- `LightGBMLog1P` — LightGBM（需安装 `lightgbm`）
- `CatBoostLog1P` — CatBoost（需安装 `catboost`）
- `RidgeLog1P` / `ElasticNetLog1P` — 线性 + one-hot
- `MultipleLinearLog1P` — 多元线性（OLS）
- `AutoBest` — 在若干候选中选验证 MSE 最优（策略型入口）

---

## 一键脚本（Git Bash / WSL）

```bash
bash scripts/sales_inventory/run_group04.sh
```

可通过环境变量覆盖，例如：

```bash
MODEL=MultipleLinearLog1P SETTING=final bash scripts/sales_inventory/run_group04.sh
```

---

## 结果与报告图

训练若开启 `--visualize 1`，会在 `result/<模型名>/<setting>/` 下生成 `diag.json`、`train_result.json` 等。

若同时 `--report_plots 1`，会额外生成相关性热力图、真实 vs 预测散点、残差直方图与 Q-Q 图等；**Ridge** 模型还会生成 **α 验证曲线**与**标准化系数条形图**（见 `Report.zh.md` §6）。

---

## 多模型对比图

在跑完多个模型后，汇总 `result` 下各子目录的 `diag.json` 并出对比图：

```bash
python -m utils.result_comparison_viz --result_dir result
# 只比较同一 setting，例如：
python -m utils.result_comparison_viz --result_dir result --setting compare_real
```

输出（默认在 `result/`）：

- `model_comparison_summary.csv`
- `model_comparison_metrics.png`
- `model_comparison_mse_vs_sigma.png`

---

## 课程提交清单（核对）

1. **`group##.csv`** — 与测试集行序一致，含预测 `sales` 与 `inventory`  
2. **`IE4211_Project.ipynb` + `.html`** — 可复现流程与说明  
3. **书面报告** — 预测思路、库存与报童分位、EDA 摘要、主要发现  

---

## 许可与引用

作业数据与说明以课程 `Project_Description.pdf` 为准；若引用课外资料，请在 notebook 或报告中注明。

---

## 常见问题

- **改组号**：修改 `--group_id` 或 notebook 中的 `GROUP_ID`，并重新运行预测步骤。  
- **LightGBM / CatBoost 报错**：先 `pip install lightgbm catboost`。  
- **提交 CSV 报错**：务必用 `TestYourSubmission.ipynb` 检查，且不要打乱 `Data-test.csv` 行序。
