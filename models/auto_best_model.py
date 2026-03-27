from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from models.xgb_model import XGBFitted, XGBLog1PModel
from models.linear_models import RidgeLog1PModel, ElasticNetLog1PModel
from models.lightgbm_model import LightGBMLog1PModel
from models.catboost_model import CatBoostLog1PModel
from utils.metrics import mse


class AutoBestModel:
    """Train several baselines on a holdout split and keep the best one.

    Selection criterion: validation MSE on the ORIGINAL `sales` scale.
    """

    def __init__(self):
        self._delegate = XGBLog1PModel()
        self._chosen_model = None
        self.chosen_name = None

    def prepare_xy(self, train_df: pd.DataFrame):
        return self._delegate.prepare_xy(train_df)

    def prepare_x(self, test_df: pd.DataFrame) -> pd.DataFrame:
        return self._delegate.prepare_x(test_df)

    def fit_with_early_stopping(self, x_tr, y_tr, x_val, y_val, *, random_state: int = 42):
        y_val_log = np.asarray(y_val, dtype=float)
        y_val_raw = np.expm1(y_val_log)

        candidates: list[tuple[str, object]] = [
            ("XGBLog1P", XGBLog1PModel()),
            ("Ridge", RidgeLog1PModel()),
            ("ElasticNet", ElasticNetLog1PModel()),
            ("LightGBM", LightGBMLog1PModel()),
            ("CatBoost", CatBoostLog1PModel()),
        ]

        scores: dict[str, float] = {}
        errors: dict[str, str] = {}
        best_name = None
        best_score = float("inf")
        best_fitted = None
        best_model_instance = None

        for name, model in candidates:
            try:
                fitted_val, _diag = model.fit_with_early_stopping(
                    x_tr,
                    y_tr,
                    x_val,
                    y_val,
                    random_state=random_state,
                )
                pred_raw = fitted_val.predict_mean(x_val)
                score = float(mse(y_val_raw, pred_raw))
                scores[name] = score
                if score < best_score:
                    best_score = score
                    best_name = name
                    best_fitted = fitted_val
                    best_model_instance = model
            except ModuleNotFoundError as e:
                errors[name] = str(e)
            except Exception as e:
                errors[name] = f"{type(e).__name__}: {e}"

        if best_fitted is None or best_model_instance is None:
            # Should never happen because at least XGB/Ridge/ElasticNet exist.
            raise RuntimeError(f"No candidate model could be trained. errors={errors}")

        self._chosen_model = best_model_instance
        self.chosen_name = best_name

        diag = {
            "model_name": "AutoBest",
            "chosen_model": best_name,
            "val_mse_scores": scores,
            "skipped_or_failed": errors,
        }
        return best_fitted, diag

    def fit_full(self, x_all: pd.DataFrame, y_all, *, random_state: int = 42):
        if self._chosen_model is None:
            raise RuntimeError("fit_full called before fit_with_early_stopping")
        return self._chosen_model.fit_full(x_all, y_all, random_state=random_state)

    def load(self, path: Path):
        # Try XGBoost first.
        try:
            import xgboost as xgb  # type: ignore

            reg = xgb.XGBRegressor()
            reg.load_model(str(path))
            return XGBFitted(reg)
        except Exception:
            pass

        # Then fallback to joblib for linear / tree models saved via joblib.
        obj = joblib.load(path)
        if not hasattr(obj, "predict_mean"):
            raise TypeError(f"Loaded object does not provide predict_mean. type={type(obj)}")
        return obj

