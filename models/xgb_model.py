from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb


CAT_COLS = ["productID", "brandID", "weekday", "attribute1", "attribute2", "attribute3"]


def _add_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["price_ratio"] = d["avgFinalUnitPrice"] / (d["avgOriginalUnitPrice"] + 1e-6)
    d["log_click"] = np.log1p(d["clickVolume"])
    d["log_ma14"] = np.log1p(d["ma14SalesVolume"])
    d["click_ma14"] = d["clickVolume"] * d["ma14SalesVolume"]
    for c in CAT_COLS:
        d[c] = d[c].astype("category")
    return d


@dataclass
class XGBFitted:
    reg: xgb.XGBRegressor

    def predict_mean(self, x: pd.DataFrame) -> np.ndarray:
        pred_log = self.reg.predict(x)
        return np.clip(np.expm1(pred_log), 0.0, None)

    def save(self, path: Path) -> None:
        self.reg.save_model(str(path))


class XGBLog1PModel:
    """XGBoost on log1p(sales) with pandas categorical support."""

    def prepare_xy(self, train_df: pd.DataFrame):
        tr = _add_features(train_df)
        feat_cols = [c for c in tr.columns if c != "sales"]
        x = tr[feat_cols]
        y_raw = tr["sales"]
        y = np.log1p(y_raw)
        meta = {"feat_cols": feat_cols, "y_raw": y_raw}
        return x, y, meta

    def prepare_x(self, test_df: pd.DataFrame) -> pd.DataFrame:
        te = _add_features(test_df)
        return te

    def fit_with_early_stopping(
        self,
        x_tr: pd.DataFrame,
        y_tr,
        x_val: pd.DataFrame,
        y_val,
        *,
        random_state: int = 42,
    ):
        xgb_params = dict(
            objective="reg:squarederror",
            max_depth=6,
            learning_rate=0.05,
            n_estimators=3000,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=random_state,
            n_jobs=-1,
            enable_categorical=True,
            early_stopping_rounds=80,
        )
        reg_cv = xgb.XGBRegressor(**xgb_params)
        reg_cv.fit(x_tr, y_tr, eval_set=[(x_val, y_val)], verbose=False)
        best_it = int(reg_cv.best_iteration)
        self.best_n_trees = best_it + 1

        final_params = {k: v for k, v in xgb_params.items() if k != "early_stopping_rounds"}
        final_params["n_estimators"] = self.best_n_trees
        reg = xgb.XGBRegressor(**final_params)
        reg.fit(x_tr, y_tr, verbose=False)
        return XGBFitted(reg), {"n_trees": best_it + 1}

    def fit_full(
        self,
        x_all: pd.DataFrame,
        y_all,
        *,
        random_state: int = 42,
    ):
        if not hasattr(self, "best_n_trees"):
            raise RuntimeError("fit_with_early_stopping must be called before fit_full")

        final_params = dict(
            objective="reg:squarederror",
            max_depth=6,
            learning_rate=0.05,
            n_estimators=int(self.best_n_trees),
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=random_state,
            n_jobs=-1,
            enable_categorical=True,
        )
        reg = xgb.XGBRegressor(**final_params)
        reg.fit(x_all, y_all, verbose=False)
        return XGBFitted(reg)

    def load(self, path: Path) -> XGBFitted:
        reg = xgb.XGBRegressor()
        reg.load_model(str(path))
        return XGBFitted(reg)

