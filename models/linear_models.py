from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from models.xgb_model import _add_features, CAT_COLS

# Used by Ridge validation curve / report plots (keep in sync).
RIDGE_ALPHA_GRID = [0.01, 0.1, 1.0, 10.0, 50.0, 100.0]


def _split_cat_num(x: pd.DataFrame) -> tuple[list[str], list[str]]:
    cat_cols = [c for c in CAT_COLS if c in x.columns]
    num_cols = [c for c in x.columns if c not in set(cat_cols)]
    return cat_cols, num_cols


@dataclass
class LinearFitted:
    pipeline: Pipeline

    def predict_mean(self, x: pd.DataFrame) -> np.ndarray:
        pred_log = np.asarray(self.pipeline.predict(x), dtype=float)
        return np.clip(np.expm1(pred_log), 0.0, None)

    def save(self, path: Path) -> None:
        joblib.dump(self, path)


class _BaseLinearLog1P:
    model_name: str

    def prepare_xy(self, train_df: pd.DataFrame):
        tr = _add_features(train_df)
        feat_cols = [c for c in tr.columns if c != "sales"]
        x = tr[feat_cols]
        y_raw = tr["sales"]
        y = np.log1p(y_raw)
        meta = {"y_raw": y_raw}
        return x, y, meta

    def prepare_x(self, test_df: pd.DataFrame) -> pd.DataFrame:
        te = _add_features(test_df)
        feat_cols = [c for c in te.columns if c != "sales"]
        return te[feat_cols]

    def _make_pipeline(self, reg) -> Pipeline:
        # Build preprocessing that is consistent across train/val/test.
        cat_cols, num_cols = _split_cat_num(self._x_example)
        pre = ColumnTransformer(
            transformers=[
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    cat_cols,
                ),
                ("num", "passthrough", num_cols),
            ],
            remainder="drop",
        )
        return Pipeline(steps=[("pre", pre), ("reg", reg)])

    def load(self, path: Path) -> LinearFitted:
        return joblib.load(path)


class RidgeLog1PModel(_BaseLinearLog1P):
    model_name = "Ridge"

    def fit_with_early_stopping(
        self,
        x_tr: pd.DataFrame,
        y_tr,
        x_val: pd.DataFrame,
        y_val,
        *,
        random_state: int = 42,
    ):
        # Keep an example for feature splitting (cat/num).
        self._x_example = x_tr

        y_tr_log = np.asarray(y_tr, dtype=float)
        y_val_log = np.asarray(y_val, dtype=float)
        y_val_raw = np.expm1(y_val_log)

        from utils.metrics import mse

        alpha_grid = RIDGE_ALPHA_GRID
        best_alpha = None
        best_mse = float("inf")
        best_fitted = None

        for alpha in alpha_grid:
            reg = Ridge(alpha=float(alpha), random_state=random_state)
            pipe = self._make_pipeline(reg)
            pipe.fit(x_tr, y_tr_log)
            pred_raw = np.clip(np.expm1(pipe.predict(x_val)), 0.0, None)
            m = float(mse(y_val_raw, pred_raw))
            if m < best_mse:
                best_mse = m
                best_alpha = float(alpha)
                best_fitted = LinearFitted(pipe)

        self.best_alpha = best_alpha
        return best_fitted, {"model_name": self.model_name, "alpha": best_alpha, "val_mse": best_mse}

    def fit_full(self, x_all: pd.DataFrame, y_all, *, random_state: int = 42):
        self._x_example = x_all
        reg = Ridge(alpha=float(self.best_alpha), random_state=random_state)
        pipe = self._make_pipeline(reg)
        pipe.fit(x_all, np.asarray(y_all, dtype=float))
        return LinearFitted(pipe)


class ElasticNetLog1PModel(_BaseLinearLog1P):
    model_name = "ElasticNet"

    def fit_with_early_stopping(
        self,
        x_tr: pd.DataFrame,
        y_tr,
        x_val: pd.DataFrame,
        y_val,
        *,
        random_state: int = 42,
    ):
        self._x_example = x_tr

        y_tr_log = np.asarray(y_tr, dtype=float)
        y_val_log = np.asarray(y_val, dtype=float)
        y_val_raw = np.expm1(y_val_log)

        from utils.metrics import mse

        alpha_grid = [0.001, 0.01, 0.1, 1.0, 10.0]
        l1_grid = [0.1, 0.3, 0.5, 0.7, 0.9]

        best = None
        best_mse = float("inf")
        best_fitted = None

        for alpha in alpha_grid:
            for l1 in l1_grid:
                reg = ElasticNet(
                    alpha=float(alpha),
                    l1_ratio=float(l1),
                    random_state=random_state,
                    max_iter=20000,
                )
                pipe = self._make_pipeline(reg)
                pipe.fit(x_tr, y_tr_log)
                pred_raw = np.clip(np.expm1(pipe.predict(x_val)), 0.0, None)
                m = float(mse(y_val_raw, pred_raw))
                if m < best_mse:
                    best_mse = m
                    best = (float(alpha), float(l1))
                    best_fitted = LinearFitted(pipe)

        self.best_alpha, self.best_l1_ratio = best
        return best_fitted, {
            "model_name": self.model_name,
            "alpha": self.best_alpha,
            "l1_ratio": self.best_l1_ratio,
            "val_mse": best_mse,
        }

    def fit_full(self, x_all: pd.DataFrame, y_all, *, random_state: int = 42):
        self._x_example = x_all
        reg = ElasticNet(
            alpha=float(self.best_alpha),
            l1_ratio=float(self.best_l1_ratio),
            random_state=random_state,
            max_iter=20000,
        )
        pipe = self._make_pipeline(reg)
        pipe.fit(x_all, np.asarray(y_all, dtype=float))
        return LinearFitted(pipe)


class MultipleLinearLog1PModel(_BaseLinearLog1P):
    """Multiple linear regression (OLS) on log1p(sales)."""

    model_name = "MultipleLinear"

    def fit_with_early_stopping(
        self,
        x_tr: pd.DataFrame,
        y_tr,
        x_val: pd.DataFrame,
        y_val,
        *,
        random_state: int = 42,
    ):
        # Keep API consistent with other models; OLS has no early-stopping hyperparams.
        del random_state
        self._x_example = x_tr

        y_tr_log = np.asarray(y_tr, dtype=float)
        y_val_log = np.asarray(y_val, dtype=float)
        y_val_raw = np.expm1(y_val_log)

        from utils.metrics import mse

        reg = LinearRegression()
        pipe = self._make_pipeline(reg)
        pipe.fit(x_tr, y_tr_log)
        pred_raw = np.clip(np.expm1(pipe.predict(x_val)), 0.0, None)
        val_mse = float(mse(y_val_raw, pred_raw))

        return LinearFitted(pipe), {
            "model_name": self.model_name,
            "fit_intercept": True,
            "val_mse": val_mse,
        }

    def fit_full(self, x_all: pd.DataFrame, y_all, *, random_state: int = 42):
        del random_state
        self._x_example = x_all
        reg = LinearRegression()
        pipe = self._make_pipeline(reg)
        pipe.fit(x_all, np.asarray(y_all, dtype=float))
        return LinearFitted(pipe)

