# IE4211 — E-commerce Sales Prediction & Inventory (Newsvendor)

**IE4211, Modeling and Analytics** group project: train on `Data-train.csv`, predict the hidden column **`sales`** on `Data-test.csv`, and output daily integer **`inventory`**. Grading emphasizes **MSE**, **profit**, code correctness, and report quality.
g'tgt
Full requirements: [`Project_Description.pdf`](Project_Description.pdf).

**中文说明：** [README.md](README.md)

---

## Environment

- **Python 3.10+** (3.11 recommended)

Install core dependencies:

```bash
pip install -r requirements.txt
```

Optional (LightGBM / CatBoost models): uncomment the last lines in `requirements.txt`, or:

```bash
pip install lightgbm catboost
```

---

## Project layout

| Path | Description |
|------|-------------|
| `dataset/` | `Data-train.csv`, `Data-test.csv` |
| `run.py` | Single entry: train / eval / predict |
| `build_submission.py` | Shortcut to predict only and write `group##.csv` |
| `models/` | Model implementations (XGBoost, LightGBM, CatBoost, Ridge, Elastic Net, OLS, AutoBest) |
| `exp/` | Experiment flow (metrics, newsvendor inventory) |
| `utils/` | Metrics, inventory helper, report plots, **model comparison viz** |
| `result/<model>/<setting>/` | Per-run diagnostics, optional figures, `model_result_group##.csv` |
| `checkpoints/<setting>/` | Saved `model.json`, `diag.json` |
| `scripts/` | Helper scripts (`plot_model_comparison.py`, `run_group04.sh`, …) |
| `IE4211_Project.ipynb` / `.html` | Course notebook + exported HTML |
| `Report.md` | Bilingual index for the report |
| `Report.zh.md` / `Report.en.md` | Report outline: Chinese / English |
| `TestYourSubmission.ipynb` | **Run before submit**: validate `group##.csv` |

---

## Quick start

Run commands from the project root (`Project/`).

### 1. Train

```bash
python run.py --task_name SalesInventory --is_training 1 \
  --model RidgeLog1P --setting my_run --group_id 04 \
  --visualize 1 --report_plots 1 --result_dir result
```

(Use `^` line continuation on Windows CMD if preferred.)

### 2. Predict & build submission CSV

```bash
python run.py --task_name SalesInventory --is_training 2 \
  --model RidgeLog1P --setting my_run --group_id 04 \
  --visualize 1 --result_dir result
```

This writes **`group04.csv`** in the current directory (`--group_id` sets `##`).

### 3. Validate submission

Open `TestYourSubmission.ipynb`, point it to your `group04.csv`, and run all cells.

---

## Common `run.py` arguments

| Argument | Meaning |
|----------|---------|
| `--is_training` | `1` train, `2` predict, `0` recompute validation metrics |
| `--model` | See “Available models” below |
| `--setting` | Experiment name → `checkpoints/<setting>/` and `result/<model>/<setting>/` |
| `--group_id` | Two-digit group id → `group##.csv` (default `04`) |
| `--val_fraction` | Last fraction of rows (by index) as validation (default `0.2`) |
| `--visualize` | `1` saves diagnostic / distribution plots |
| `--report_plots` | `1` (with `--visualize 1`) saves report figures (heatmap, Q–Q, Ridge plots, …) |
| `--result_dir` | Root for `result/` outputs (default `result`) |

---

## Available models (`--model`)

Registered in `models/model_dict`, e.g.:

- `XGBLog1P` — XGBoost on `log1p(sales)`
- `LightGBMLog1P` — LightGBM (requires `lightgbm`)
- `CatBoostLog1P` — CatBoost (requires `catboost`)
- `RidgeLog1P` / `ElasticNetLog1P` — linear + one-hot
- `MultipleLinearLog1P` — OLS multiple linear regression
- `AutoBest` — picks best candidate by validation MSE (meta-strategy)

---

## Shell script (Git Bash / WSL)

```bash
bash scripts/sales_inventory/run_group04.sh
```

Override with environment variables, e.g.:

```bash
MODEL=MultipleLinearLog1P SETTING=final bash scripts/sales_inventory/run_group04.sh
```

---

## Outputs & report figures

With `--visualize 1`, artifacts go under `result/<model>/<setting>/`.

With `--report_plots 1`, additional figures include correlation heatmap, actual vs predicted scatter, residual histogram + Q–Q; **Ridge** adds **α validation curve** and **standardized coefficient bar chart** (see [Report.en.md](Report.en.md) §6).

---

## Multi-model comparison

After training several models, aggregate `diag.json` files and plot:

```bash
python -m utils.result_comparison_viz --result_dir result
python -m utils.result_comparison_viz --result_dir result --setting compare_real
```

Default outputs in `result/`:

- `model_comparison_summary.csv`
- `model_comparison_metrics.png`
- `model_comparison_mse_vs_sigma.png`

---

## Submission checklist

1. **`group##.csv`** — same row order as test set; columns include predicted `sales` and `inventory`
2. **`IE4211_Project.ipynb` + `.html`** — reproducible workflow and explanations
3. **Written report** — prediction method, inventory / newsvendor, EDA summary, key findings

---

## License & citations

Course data and rules follow `Project_Description.pdf`. Cite any external sources in the notebook or report.

---

## FAQ

- **Change group id:** set `--group_id` or `GROUP_ID` in the notebook, then re-run predict.
- **LightGBM / CatBoost errors:** `pip install lightgbm catboost`.
- **CSV validation fails:** use `TestYourSubmission.ipynb` and never shuffle `Data-test.csv` rows.
