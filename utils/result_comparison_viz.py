"""Scan `result/<model>/<setting>/diag.json` and build model-comparison charts + CSV summary."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class RunRecord:
    model: str
    setting: str
    label: str
    path: Path
    diag: dict[str, Any]


def collect_diag_runs(
    result_root: Path | str,
    *,
    setting_filter: str | None = None,
) -> list[RunRecord]:
    """Walk result/<model>/<setting>/diag.json and return records (newest file wins if duplicated)."""
    root = Path(result_root)
    if not root.is_dir():
        return []

    records: dict[tuple[str, str], RunRecord] = {}
    for model_dir in sorted(root.iterdir()):
        if not model_dir.is_dir():
            continue
        if model_dir.name.startswith("."):
            continue
        for setting_dir in sorted(model_dir.iterdir()):
            if not setting_dir.is_dir():
                continue
            setting_name = setting_dir.name
            if setting_filter is not None and setting_name != setting_filter:
                continue
            diag_path = setting_dir / "diag.json"
            if not diag_path.is_file():
                continue
            model_name = model_dir.name
            key = (model_name, setting_name)
            try:
                diag = json.loads(diag_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            label = f"{model_name}\n({setting_name})"
            rec = RunRecord(
                model=model_name,
                setting=setting_name,
                label=label,
                path=diag_path,
                diag=diag,
            )
            prev = records.get(key)
            if prev is None or diag_path.stat().st_mtime > prev.path.stat().st_mtime:
                records[key] = rec

    return sorted(records.values(), key=lambda r: (r.model, r.setting))


def runs_to_dataframe(runs: list[RunRecord]) -> pd.DataFrame:
    rows = []
    for r in runs:
        d = r.diag
        rows.append(
            {
                "model": r.model,
                "setting": r.setting,
                "label": r.label.replace("\n", " / "),
                "chosen_model": d.get("chosen_model") or "",
                "val_mse": d.get("val_mse"),
                "val_rmse": d.get("val_rmse"),
                "val_mae": d.get("val_mae"),
                "val_r2": d.get("val_r2"),
                "sigma": d.get("sigma"),
                "diag_path": str(r.path),
            }
        )
    return pd.DataFrame(rows)


def plot_model_comparison(
    runs: list[RunRecord],
    out_path: Path | str,
    *,
    title_suffix: str = "",
) -> str:
    """Bar charts: MSE, RMSE, MAE (lower better), R² (higher better), σ."""
    if not runs:
        raise ValueError("No runs to plot — check result/ and diag.json files.")

    df = runs_to_dataframe(runs)
    df_plot = df.sort_values("val_mse", ascending=True).reset_index(drop=True)
    labels = df_plot["label"].tolist()
    x = np.arange(len(labels))
    w = 0.35

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f"Model comparison (validation metrics){title_suffix}", fontsize=13, fontweight="bold")

    # MSE / RMSE / MAE — lower is better
    for ax, col, cname in zip(
        axes.flat[:3],
        ["val_mse", "val_rmse", "val_mae"],
        ["Validation MSE ↓", "Validation RMSE ↓", "Validation MAE ↓"],
    ):
        vals = df_plot[col].astype(float)
        ax.barh(x, vals, color="steelblue", alpha=0.85)
        ax.set_yticks(x)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel(cname.split()[1])
        ax.set_title(cname)
        ax.grid(True, axis="x", alpha=0.3)

    # R² — higher is better
    ax = axes.flat[3]
    vals = df_plot["val_r2"].astype(float)
    ax.barh(x, vals, color="seagreen", alpha=0.85)
    ax.set_yticks(x)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("R²")
    ax.set_title("Validation R² ↑")
    ax.set_xlim(0, 1.05)
    ax.grid(True, axis="x", alpha=0.3)

    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def plot_sigma_and_mse(
    runs: list[RunRecord],
    out_path: Path | str,
    *,
    title_suffix: str = "",
) -> str:
    """Scatter: σ vs MSE (inventory / error tradeoff narrative)."""
    if not runs:
        raise ValueError("No runs to plot.")

    df = runs_to_dataframe(runs)
    fig, ax = plt.subplots(figsize=(8, 6))
    for _, row in df.iterrows():
        ax.scatter(
            float(row["val_mse"]),
            float(row["sigma"]),
            s=80,
            alpha=0.75,
            edgecolors="black",
            linewidths=0.5,
        )
        ax.annotate(
            row["label"].replace(" / ", "\n"),
            (float(row["val_mse"]), float(row["sigma"])),
            fontsize=7,
            xytext=(5, 5),
            textcoords="offset points",
        )
    ax.set_xlabel("Validation MSE (lower better)")
    ax.set_ylabel(r"Residual $\sigma$ (holdout, for newsvendor)")
    ax.set_title(f"MSE vs $\\sigma$ {title_suffix}".strip())
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return str(out_path)


def export_summary_csv(df: pd.DataFrame, out_path: Path | str) -> str:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8")
    return str(out_path)


def run_comparison_pipeline(
    result_root: Path | str = "result",
    *,
    setting_filter: str | None = None,
    out_dir: Path | str | None = None,
) -> dict[str, str]:
    """Collect runs, save CSV + two PNGs under result/ (or out_dir). Returns paths."""
    root = Path(result_root)
    out = Path(out_dir) if out_dir is not None else root
    runs = collect_diag_runs(root, setting_filter=setting_filter)
    if not runs:
        raise FileNotFoundError(
            f"No diag.json found under {root.resolve()} (setting_filter={setting_filter!r})."
        )

    df = runs_to_dataframe(runs)
    suffix = f" — setting={setting_filter}" if setting_filter else ""
    paths = {
        "summary_csv": export_summary_csv(df, out / "model_comparison_summary.csv"),
        "metrics_figure": plot_model_comparison(runs, out / "model_comparison_metrics.png", title_suffix=suffix),
        "mse_sigma_figure": plot_sigma_and_mse(runs, out / "model_comparison_mse_vs_sigma.png", title_suffix=suffix),
    }
    return paths


def _cli() -> None:
    p = argparse.ArgumentParser(description="Compare all models under result/ using diag.json metrics.")
    p.add_argument("--result_dir", type=str, default="result", help="Path to result folder (project root relative ok).")
    p.add_argument("--setting", type=str, default=None, help="Only include this setting subfolder (e.g. compare_real).")
    p.add_argument("--out_dir", type=str, default=None, help="Where to write figures/CSV (default: same as result_dir).")
    args = p.parse_args()

    paths = run_comparison_pipeline(
        result_root=args.result_dir,
        setting_filter=args.setting,
        out_dir=args.out_dir,
    )
    for k, v in paths.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    _cli()
