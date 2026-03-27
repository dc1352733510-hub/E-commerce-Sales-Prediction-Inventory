"""Report-quality figures: correlation heatmap, validation diagnostics, Ridge curves, Q-Q plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from models.linear_models import RIDGE_ALPHA_GRID, _split_cat_num
from models.xgb_model import _add_features
from utils.metrics import mse


def _make_ridge_pipeline_standardized(x_example: pd.DataFrame, alpha: float, *, random_state: int = 42) -> Pipeline:
    """Ridge on log1p(sales): one-hot categoricals, StandardScaler on numeric (for interpretable coef)."""
    cat_cols, num_cols = _split_cat_num(x_example)
    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", StandardScaler(), num_cols),
        ],
        remainder="drop",
    )
    reg = Ridge(alpha=float(alpha), random_state=random_state)
    return Pipeline(steps=[("pre", pre), ("reg", reg)])


def _make_ridge_pipeline_unscaled(x_example: pd.DataFrame, alpha: float, *, random_state: int = 42) -> Pipeline:
    """Same as training RidgeLog1PModel (no StandardScaler on numeric)."""
    cat_cols, num_cols = _split_cat_num(x_example)
    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
            ("num", "passthrough", num_cols),
        ],
        remainder="drop",
    )
    reg = Ridge(alpha=float(alpha), random_state=random_state)
    return Pipeline(steps=[("pre", pre), ("reg", reg)])


def plot_feature_correlation_heatmap(train_df: pd.DataFrame, out_path: Path) -> str:
    """Pearson correlation among numeric columns (after engineered features)."""
    tr = _add_features(train_df)
    num = tr.select_dtypes(include=[np.number])
    if "sales" not in num.columns and "sales" in tr.columns:
        num = num.copy()
        num["sales"] = pd.to_numeric(tr["sales"], errors="coerce")
    corr = num.corr()
    n = len(corr.columns)
    fig, ax = plt.subplots(figsize=(max(8, n * 0.35), max(8, n * 0.35)))
    im = ax.imshow(corr.values, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    ax.set_title("Feature correlation (numeric, Pearson)")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return str(out_path)


def plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray, out_path: Path) -> str:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_true, y_pred, s=12, alpha=0.45, edgecolors="none")
    low = float(min(np.min(y_true), np.min(y_pred)))
    high = float(max(np.max(y_true), np.max(y_pred)))
    ax.plot([low, high], [low, high], "r--", linewidth=1.5, label="y = x")
    ax.set_xlabel("Actual sales (y)")
    ax.set_ylabel("Predicted sales (ŷ)")
    ax.set_title("Validation: Actual vs Predicted sales")
    ax.legend(loc="upper left")
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return str(out_path)


def plot_residual_histogram_and_qq(residuals: np.ndarray, out_path: Path) -> str:
    """Residual histogram (X = y - ŷ, Y = frequency) + Q-Q vs standard normal."""
    r = np.asarray(residuals, dtype=float).ravel()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(r, bins=40, edgecolor="black", alpha=0.75, color="steelblue")
    axes[0].axvline(0.0, color="red", linestyle="--", linewidth=1)
    axes[0].set_xlabel(r"Residual ($y - \hat{y}$)")
    axes[0].set_ylabel("Frequency (count)")
    axes[0].set_title("Residual distribution (validation)")

    stats.probplot(r, dist="norm", plot=axes[1])
    axes[1].set_title("Q-Q plot (sample vs standard normal)")
    axes[1].set_xlabel("Theoretical quantiles")
    axes[1].set_ylabel("Ordered residuals")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return str(out_path)


def plot_ridge_alpha_validation_curve(
    x_tr: pd.DataFrame,
    y_tr,
    x_val: pd.DataFrame,
    y_val,
    out_path: Path,
    *,
    random_state: int = 42,
) -> str:
    """Validation MSE (original sales scale) vs Ridge alpha; same grid as RidgeLog1PModel."""
    y_tr_log = np.asarray(y_tr, dtype=float)
    y_val_log = np.asarray(y_val, dtype=float)
    y_val_raw = np.expm1(y_val_log)

    alphas = []
    mses = []
    for alpha in RIDGE_ALPHA_GRID:
        pipe = _make_ridge_pipeline_unscaled(x_tr, float(alpha), random_state=random_state)
        pipe.fit(x_tr, y_tr_log)
        pred_raw = np.clip(np.expm1(pipe.predict(x_val)), 0.0, None)
        mses.append(float(mse(y_val_raw, pred_raw)))
        alphas.append(float(alpha))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(alphas, mses, "o-", color="darkgreen", markersize=8)
    ax.set_xscale("log")
    ax.set_xlabel(r"Ridge penalty $\alpha$ (log scale)")
    ax.set_ylabel("Validation MSE (sales scale)")
    ax.set_title("Ridge: validation MSE vs hyperparameter")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return str(out_path)


def plot_ridge_standardized_coefficients(
    x_train: pd.DataFrame,
    y_train,
    alpha: float,
    out_path: Path,
    *,
    random_state: int = 42,
    top_n: int = 35,
) -> str:
    """Bar chart of Ridge coefficients after one-hot + StandardScaler on numeric features."""
    y_log = np.asarray(y_train, dtype=float)
    pipe = _make_ridge_pipeline_standardized(x_train, float(alpha), random_state=random_state)
    pipe.fit(x_train, y_log)

    pre = pipe.named_steps["pre"]
    reg = pipe.named_steps["reg"]
    try:
        names = list(pre.get_feature_names_out())
    except Exception:
        names = [f"f{i}" for i in range(len(reg.coef_.ravel()))]

    coef = np.asarray(reg.coef_.ravel(), dtype=float)
    order = np.argsort(np.abs(coef))[::-1][:top_n]
    names_s = [names[i] for i in order]
    coef_s = coef[order]

    fig, ax = plt.subplots(figsize=(10, max(4, top_n * 0.22)))
    colors = ["tab:blue" if c >= 0 else "tab:orange" for c in coef_s]
    ax.barh(np.arange(len(coef_s)), coef_s, color=colors, alpha=0.85)
    ax.set_yticks(np.arange(len(coef_s)))
    ax.set_yticklabels(names_s, fontsize=8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Ridge coefficient (numeric standardized; one-hot as dummy)")
    ax.set_title(f"Top {len(coef_s)} | Ridge α={alpha} (log1p target)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return str(out_path)


def save_report_figures(
    *,
    train_df: pd.DataFrame,
    x_tr: pd.DataFrame,
    x_val: pd.DataFrame,
    y_tr,
    y_val,
    y_val_raw: np.ndarray,
    pred_val: np.ndarray,
    model_name: str,
    out_dir: Path,
    random_state: int = 42,
    ridge_best_alpha: float | None = None,
    x_train_full: pd.DataFrame | None = None,
    y_train_full=None,
) -> dict[str, str]:
    """Write all report figures under out_dir; paths returned for diag JSON."""
    ensure = out_dir
    ensure.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    paths["correlation_heatmap"] = plot_feature_correlation_heatmap(train_df, ensure / "report_correlation_heatmap.png")
    paths["actual_vs_predicted"] = plot_actual_vs_predicted(
        y_val_raw, pred_val, ensure / "report_actual_vs_predicted.png"
    )
    residuals = np.asarray(y_val_raw, dtype=float) - np.asarray(pred_val, dtype=float)
    paths["residual_hist_qq"] = plot_residual_histogram_and_qq(residuals, ensure / "report_residual_hist_qq.png")

    if model_name == "RidgeLog1P" and ridge_best_alpha is not None:
        paths["ridge_alpha_curve"] = plot_ridge_alpha_validation_curve(
            x_tr, y_tr, x_val, y_val, ensure / "report_ridge_alpha_curve.png", random_state=random_state
        )
        x_coef = x_train_full if x_train_full is not None else x_tr
        y_coef = y_train_full if y_train_full is not None else y_tr
        paths["ridge_standardized_coef"] = plot_ridge_standardized_coefficients(
            x_coef,
            y_coef,
            ridge_best_alpha,
            ensure / "report_ridge_standardized_coefficients.png",
            random_state=random_state,
        )

    return paths
