from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

import joblib

from models.xgb_model import _add_features, CAT_COLS


@dataclass
class LightGBMFitted:
    """Preprocessing + LGBM regressor (no sklearn Pipeline — avoids feature-name / double-fit issues)."""

    pre: ColumnTransformer
    reg: object  # lightgbm.LGBMRegressor

    def predict_mean(self, x: pd.DataFrame) -> np.ndarray:
        Xt = np.asarray(self.pre.transform(x), dtype=np.float64)
        # LightGBM sklearn API sets feature_names_in_ (e.g. Column_0..) even for numpy fit;
        # predicting with ndarray then triggers sklearn's feature-name warning — use DataFrame.
        names = getattr(self.reg, "feature_names_in_", None)
        if names is not None and len(names) == Xt.shape[1]:
            Xt_in = pd.DataFrame(Xt, columns=list(names))
            pred_log = np.asarray(self.reg.predict(Xt_in), dtype=float)
        else:
            pred_log = np.asarray(self.reg.predict(Xt), dtype=float)
        return np.clip(np.expm1(pred_log), 0.0, None)

    def save(self, path: Path) -> None:
        joblib.dump(self, path)


class LightGBMLog1PModel:
    """LightGBM on log1p(sales). (Skipped automatically if lightgbm is not installed.)"""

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

    def _build_preprocessor(self, x: pd.DataFrame) -> ColumnTransformer:
        cat_cols = [c for c in CAT_COLS if c in x.columns]
        num_cols = [c for c in x.columns if c not in set(cat_cols)]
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
        try:
            pre.set_output(transform="default")
        except Exception:
            pass
        return pre

    def fit_with_early_stopping(self, x_tr, y_tr, x_val, y_val, *, random_state: int = 42):
        try:
            import lightgbm as lgb  # type: ignore
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError("lightgbm is not installed in this environment") from e

        pre = self._build_preprocessor(x_tr)
        pre.fit(x_tr)
        X_tr = np.asarray(pre.transform(x_tr), dtype=np.float64)
        X_val = np.asarray(pre.transform(x_val), dtype=np.float64)
        y_tr_f = np.asarray(y_tr, dtype=float)
        y_val_f = np.asarray(y_val, dtype=float)

        reg = lgb.LGBMRegressor(
            n_estimators=2000,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=random_state,
            objective="regression",
            verbose=-1,
            force_col_wise=True,
            min_child_samples=5,
        )
        reg.fit(
            X_tr,
            y_tr_f,
            eval_set=[(X_val, y_val_f)],
            callbacks=[lgb.early_stopping(stopping_rounds=80, verbose=False)],
        )

        return LightGBMFitted(pre=pre, reg=reg), {"model_name": "LightGBM"}

    def fit_full(self, x_all, y_all, *, random_state: int = 42):
        try:
            import lightgbm as lgb  # type: ignore
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError("lightgbm is not installed in this environment") from e

        pre = self._build_preprocessor(x_all)
        X_all = np.asarray(pre.fit_transform(x_all), dtype=np.float64)
        y_all_f = np.asarray(y_all, dtype=float)

        reg = lgb.LGBMRegressor(
            n_estimators=1000,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=random_state,
            objective="regression",
            verbose=-1,
            force_col_wise=True,
            min_child_samples=5,
        )
        reg.fit(X_all, y_all_f)
        return LightGBMFitted(pre=pre, reg=reg)

    def load(self, path: Path) -> LightGBMFitted:
        return joblib.load(path)
