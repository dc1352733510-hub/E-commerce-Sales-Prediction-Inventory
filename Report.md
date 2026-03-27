# IE4211 Group Project — Summary Report (English)

**中文版：** [Report.zh.md](Report.zh.md)

---

## 1. Prediction approach

- **Target:** daily `sales` (non-negative, skewed counts).
- **Model:** Regress on **log1p(sales)** and report **MSE on the original count scale**. Validation split: rows sorted by CSV **index**, **last 20%** as holdout (no calendar date in data; state in the report that index order is a weak proxy for time).
- **Inputs:** all features available in `Data-test.csv`, plus engineered fields: ratio of final to listed price (`price_ratio`), `log1p(clickVolume)`, `log1p(ma14SalesVolume)`, and `clickVolume * ma14SalesVolume`. Low-cardinality fields `productID`, `brandID`, `weekday`, `attribute1–3` use **pandas `category`** for tree models and one-hot encoding for linear models.
- **Output:** non-negative predicted means on the test set; submitted `sales` column = **rounded** nonnegative integers (see `build_submission.py` / `run.py` predict step).

## 2. Inventory decision

- **Economic parameters (from project brief):** unit cost 12, selling price 20, salvage value 8 for unsold units at day end.
- **Newsvendor critical fractile:** underage cost \(C_u = 8\), overage cost \(C_o = 4\), optimal service level \(\tau = C_u/(C_u+C_o) = 2/3\) (standard single-period newsvendor result; see any analytics / operations text covering the newsvendor model).
- **Implementation:** using holdout residuals from the **same** prediction pipeline, estimate a global Gaussian scale \(\sigma\) for demand around the point forecast. Order quantity is the \(2/3\) quantile of \(\mathcal{N}(\hat{\mu}, \sigma^2)\), truncated below at zero, then rounded up to an integer: `inventory = ceil(max(0, Φ^{-1}(2/3; μ̂, σ)))`. This links stocking to both the expected demand and empirically observed forecast error.

## 3. Data exploration (high level)

- No missing values in the provided train/test files.
- `sales` is right-skewed; `ma14SalesVolume` and `clickVolume` correlate strongly with `sales` (see notebook scatter and correlation table).
- About 78 distinct `productID` values in training; customer-mix features vary smoothly.

## 4. Key findings

- Training on a **log target** typically lowers holdout **MSE on the original scale** compared with regressing raw `sales` (exact numbers depend on the current validation split and model).
- **Inventory** driven by \(\tau = 2/3\) shifts stock upward relative to the point forecast when \(\sigma\) is large, improving simulated holdout profit versus naive rounding (`inventory ≈ sales_hat`) when evaluated on validation data (if implemented in your notebook or script).

## 5. Reproducibility

- Run [`IE4211_Project.ipynb`](IE4211_Project.ipynb) from the `Project` folder (with `dataset/` alongside). Set `GROUP_ID` to your two-digit group number; the notebook may call [`build_submission.py`](build_submission.py) or use `run.py` to write `group##.csv`.
- Validate the CSV with [`TestYourSubmission.ipynb`](TestYourSubmission.ipynb) after pointing it to your `group##.csv`.

## 6. Report figures (auto-generated)

With `run.py` training (`--is_training 1`), `--visualize 1`, and `--report_plots 1` (default), figures are written under `result/<ModelName>/<setting>/`:

| File | Content |
|------|--------|
| `report_correlation_heatmap.png` | Pearson correlation heatmap (numeric columns after feature engineering). |
| `report_actual_vs_predicted.png` | Validation scatter: actual `sales` vs predicted `sales`. |
| `report_residual_hist_qq.png` | Left: histogram of residuals \(y-\hat{y}\) (X = residual, Y = count). Right: Q–Q plot vs standard normal (justify Gaussian inventory rule). |
| `report_ridge_alpha_curve.png` | **Ridge only** (`--model RidgeLog1P`): validation MSE vs \(\alpha\) on the same grid as training. |
| `report_ridge_standardized_coefficients.png` | **Ridge only**: bar chart of Ridge coefficients with **numeric features standardized** (one-hot columns unchanged); top features by \|coef\|. |

Example:

```bash
python run.py --task_name SalesInventory --is_training 1 --model RidgeLog1P --setting final --visualize 1 --report_plots 1
```

Paths are also listed in `diag.json` under `report_plots`.

### Model comparison charts (all runs under `result/`)

After you have trained several models, aggregate validation metrics from every `result/<model>/<setting>/diag.json` and plot:

```bash
python -m utils.result_comparison_viz --result_dir result
# Only one setting (e.g. same ablation folder):
python -m utils.result_comparison_viz --result_dir result --setting compare_real
```

Outputs: `result/model_comparison_summary.csv`, `model_comparison_metrics.png`, `model_comparison_mse_vs_sigma.png`.
