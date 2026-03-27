from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.metrics import mae, mse, r2, rmse
from utils.tools import ensure_dir


class Exp_Sales_Inventory(Exp_Basic):
    """IE4211 tabular sales prediction + newsvendor inventory decision."""

    def _build_model(self):
        from models import model_dict

        if self.args.model not in model_dict:
            raise ValueError(f"Unknown model name: {self.args.model}")
        return model_dict[self.args.model]()

    def _get_data(self, flag: str):
        return data_provider(self.args, flag)

    def _artifact_dir(self) -> Path:
        root = Path(self.args.checkpoints)
        return root / self.args.setting

    def _result_model_dir(self) -> Path:
        root = Path(getattr(self.args, "result_dir", "result"))
        model_name = str(self.args.model)
        setting_name = str(self.args.setting)
        return root / model_name / setting_name

    def _save_train_diagnostics_plot(self, y_true: np.ndarray, y_pred: np.ndarray, out_dir: Path) -> str:
        out_path = out_dir / "train_val_diagnostics.png"
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].scatter(y_true, y_pred, s=8, alpha=0.4)
        low = float(min(np.min(y_true), np.min(y_pred)))
        high = float(max(np.max(y_true), np.max(y_pred)))
        axes[0].plot([low, high], [low, high], "r--", linewidth=1)
        axes[0].set_xlabel("Actual sales")
        axes[0].set_ylabel("Predicted sales")
        axes[0].set_title("Validation: Actual vs Predicted")

        residual = y_true - y_pred
        axes[1].hist(residual, bins=40, alpha=0.8)
        axes[1].set_xlabel("Residual (actual - predicted)")
        axes[1].set_ylabel("Count")
        axes[1].set_title("Validation Residual Distribution")

        fig.tight_layout()
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
        return str(out_path)

    def _save_predict_plot(self, mu: np.ndarray, inv: np.ndarray, out_dir: Path) -> str:
        out_path = out_dir / "predict_distribution.png"
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        axes[0].hist(mu, bins=40, alpha=0.8)
        axes[0].set_xlabel("Predicted sales mean")
        axes[0].set_ylabel("Count")
        axes[0].set_title("Predicted Sales Distribution")

        axes[1].hist(inv, bins=40, alpha=0.8)
        axes[1].set_xlabel("Inventory decision")
        axes[1].set_ylabel("Count")
        axes[1].set_title("Inventory Distribution")

        fig.tight_layout()
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
        return str(out_path)

    def train(self):
        train_df, _ = self._get_data("train")
        x_train, y_train, meta = self.model.prepare_xy(train_df)

        n = len(train_df)
        cut = int(n * (1 - float(self.args.val_fraction)))
        x_tr, x_val = x_train.iloc[:cut], x_train.iloc[cut:]
        y_tr, y_val = y_train.iloc[:cut], y_train.iloc[cut:]

        fitted_val, diag = self.model.fit_with_early_stopping(
            x_tr,
            y_tr,
            x_val,
            y_val,
            random_state=int(self.args.random_state),
        )

        pred_val = fitted_val.predict_mean(x_val)
        y_val_raw = np.asarray(meta["y_raw"].iloc[cut:])
        val_mse = float(mse(y_val_raw, pred_val))
        val_rmse = float(rmse(y_val_raw, pred_val))
        val_mae = float(mae(y_val_raw, pred_val))
        val_r2 = float(r2(y_val_raw, pred_val))

        sigma = float(np.std(y_val_raw - pred_val))
        diag.update(
            {
                "val_mse": val_mse,
                "val_rmse": val_rmse,
                "val_mae": val_mae,
                "val_r2": val_r2,
                "sigma": sigma,
                "val_fraction": float(self.args.val_fraction),
            }
        )

        art = self._artifact_dir()
        ensure_dir(art)
        result_dir = self._result_model_dir()
        ensure_dir(result_dir)

        diag["model"] = str(self.args.model)
        diag["setting"] = str(self.args.setting)
        if int(getattr(self.args, "visualize", 0)) == 1:
            diag["train_plot"] = self._save_train_diagnostics_plot(y_val_raw, pred_val, result_dir)
            if int(getattr(self.args, "report_plots", 1)) == 1:
                from utils.report_plots import save_report_figures

                ridge_alpha = None
                if str(self.args.model) == "RidgeLog1P":
                    ridge_alpha = diag.get("alpha")
                report_paths = save_report_figures(
                    train_df=train_df,
                    x_tr=x_tr,
                    x_val=x_val,
                    y_tr=y_tr,
                    y_val=y_val,
                    y_val_raw=y_val_raw,
                    pred_val=pred_val,
                    model_name=str(self.args.model),
                    out_dir=result_dir,
                    random_state=int(self.args.random_state),
                    ridge_best_alpha=ridge_alpha,
                    x_train_full=x_train,
                    y_train_full=y_train,
                )
                diag["report_plots"] = report_paths

        # Use full training data to fit the final model we will serve for prediction.
        fitted_full = fitted_val
        if hasattr(self.model, "fit_full"):
            fitted_full = self.model.fit_full(x_train, y_train, random_state=int(self.args.random_state))

        fitted_full.save(art / "model.json")
        (art / "diag.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
        (result_dir / "diag.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
        if int(getattr(self.args, "save_model_result", 1)) == 1:
            model_result = {
                "mode": "train",
                "model": str(self.args.model),
                "setting": str(self.args.setting),
                "val_mse": val_mse,
                "val_rmse": val_rmse,
                "val_mae": val_mae,
                "val_r2": val_r2,
                "sigma": sigma,
                "checkpoint_model": str(art / "model.json"),
            }
            (result_dir / "train_result.json").write_text(json.dumps(model_result, indent=2), encoding="utf-8")
            (result_dir / "model_info.json").write_text(
                json.dumps(
                    {
                        "model": str(self.args.model),
                        "setting": str(self.args.setting),
                        "group_id": str(self.args.group_id).zfill(2),
                        "checkpoints_dir": str(art),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        return diag

    def test(self):
        art = self._artifact_dir()
        model_path = art / "model.json"
        if not model_path.exists():
            return self.train()

        train_df, _ = self._get_data("train")
        x_all, y_all, meta = self.model.prepare_xy(train_df)

        fitted = self.model.load(model_path)

        n = len(train_df)
        cut = int(n * (1 - float(self.args.val_fraction)))
        x_val = x_all.iloc[cut:]
        y_val_raw = np.asarray(meta["y_raw"].iloc[cut:])
        pred_val = fitted.predict_mean(x_val)
        return {
            "val_mse": float(mse(y_val_raw, pred_val)),
            "val_rmse": float(rmse(y_val_raw, pred_val)),
            "val_mae": float(mae(y_val_raw, pred_val)),
            "val_r2": float(r2(y_val_raw, pred_val)),
        }

    def predict(self):
        art = self._artifact_dir()
        model_path = art / "model.json"
        diag_path = art / "diag.json"
        if not model_path.exists():
            self.train()

        diag = {}
        if diag_path.exists():
            diag = json.loads(diag_path.read_text(encoding="utf-8"))

        _, test_df = self._get_data("test")
        fitted = self.model.load(model_path)
        x_test = self.model.prepare_x(test_df)
        mu = fitted.predict_mean(x_test)

        from utils.tools import inventory_newsvendor_normal

        sigma = float(diag.get("sigma", 1.0))
        inv = inventory_newsvendor_normal(mu, sigma=sigma)

        sales_out = np.maximum(0, np.round(mu)).astype(int)

        out = test_df.copy()
        out["sales"] = sales_out
        out["inventory"] = inv

        group_id = str(self.args.group_id).zfill(2)
        out_path = Path.cwd() / f"group{group_id}.csv"
        out.to_csv(out_path)

        art = self._artifact_dir()
        ensure_dir(art)
        result_dir = self._result_model_dir()
        ensure_dir(result_dir)
        predict_plot_path = None
        if int(getattr(self.args, "visualize", 0)) == 1:
            predict_plot_path = self._save_predict_plot(mu, inv, result_dir)

        model_result_path = None
        if int(getattr(self.args, "save_model_result", 1)) == 1:
            model_out = out.copy()
            model_out["sales_hat_float"] = np.asarray(mu, dtype=float)
            model_result_path = result_dir / f"model_result_group{group_id}.csv"
            model_out.to_csv(model_result_path)

            predict_result = {
                "mode": "predict",
                "model": str(self.args.model),
                "setting": str(self.args.setting),
                "submission": str(out_path),
                "model_result_csv": str(model_result_path),
                "predict_plot": predict_plot_path,
                "val_mse": diag.get("val_mse"),
                "val_rmse": diag.get("val_rmse"),
                "val_mae": diag.get("val_mae"),
                "val_r2": diag.get("val_r2"),
                "sigma": diag.get("sigma"),
            }
            (result_dir / "predict_result.json").write_text(json.dumps(predict_result, indent=2), encoding="utf-8")

        return {
            "submission": str(out_path),
            "diag": diag,
            "predict_plot": predict_plot_path,
            "model_result_csv": str(model_result_path) if model_result_path else None,
        }

