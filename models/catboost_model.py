from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from models.xgb_model import _add_features, CAT_COLS


@dataclass
class CatBoostFitted:
    pipeline: Pipeline
    model: object  # catboost reg

    def predict_mean(self, x: pd.DataFrame) -> np.ndarray:
        # We one-hot encode inside the pipeline so CatBoost sees numeric features.
        x_enc = self.pipeline.transform(x)
        pred_log = np.asarray(self.model.predict(x_enc), dtype=float)
        return np.clip(np.expm1(pred_log), 0.0, None)

    def save(self, path: Path) -> None:
        joblib.dump(self, path)


class CatBoostLog1PModel:
    """CatBoost on log1p(sales). (Skipped automatically if catboost is not installed.)"""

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

    def _build_encoder(self, x: pd.DataFrame) -> ColumnTransformer:
        cat_cols = [c for c in CAT_COLS if c in x.columns]
        num_cols = [c for c in x.columns if c not in set(cat_cols)]
        return ColumnTransformer(
            transformers=[
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
                ("num", "passthrough", num_cols),
            ],
            remainder="drop",
        )

    def fit_with_early_stopping(self, x_tr, y_tr, x_val, y_val, *, random_state: int = 42):
        try:
            from catboost import CatBoostRegressor  # type: ignore
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError("catboost is not installed in this environment") from e

        y_tr_log = np.asarray(y_tr, dtype=float)
        y_val_log = np.asarray(y_val, dtype=float)

        enc = self._build_encoder(x_tr)
        x_tr_enc = enc.fit_transform(x_tr)
        x_val_enc = enc.transform(x_val)

        model = CatBoostRegressor(
            iterations=3000,
            learning_rate=0.05,
            depth=6,
            loss_function="RMSE",
            random_seed=random_state,
            verbose=False,
            od_type="Iter",
            od_wait=50,
        )
        model.fit(
            x_tr_enc,
            y_tr_log,
            eval_set=(x_val_enc, y_val_log),
            use_best_model=True,
        )

        fitted = CatBoostFitted(pipeline=Pipeline([("enc", enc)]), model=model)
        self.best_iteration = getattr(model, "best_iteration_", None)
        return fitted, {"model_name": "CatBoost"}

    def fit_full(self, x_all, y_all, *, random_state: int = 42):
        try:
            from catboost import CatBoostRegressor  # type: ignore
        except ModuleNotFoundError as e:
            raise ModuleNotFoundError("catboost is not installed in this environment") from e

        enc = self._build_encoder(x_all)
        x_all_enc = enc.fit_transform(x_all)
        model = CatBoostRegressor(
            iterations=2000,
            learning_rate=0.05,
            depth=6,
            loss_function="RMSE",
            random_seed=random_state,
            verbose=False,
        )
        model.fit(x_all_enc, np.asarray(y_all, dtype=float))
        fitted = CatBoostFitted(pipeline=Pipeline([("enc", enc)]), model=model)
        return fitted

    def load(self, path: Path) -> CatBoostFitted:
        return joblib.load(path)

