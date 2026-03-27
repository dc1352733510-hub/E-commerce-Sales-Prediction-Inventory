"""Backward-compatible wrapper around the new exp/ structure.

Keep this file at the project root so existing notebooks/scripts keep working.
New recommended entry point: `run.py`.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from argparse import Namespace


def run(
    *,
    group_id: str = "04",
    model: str = "RidgeLog1P",
    setting: str = "default",
    val_fraction: float = 0.2,
    random_state: int = 42,
    visualize: int = 1,
    report_plots: int = 1,
    save_model_result: int = 1,
    result_dir: str = "result",
    checkpoints: str = "checkpoints",
) -> tuple[Path, dict]:
    args = Namespace(
        task_name="SalesInventory",
        is_training=2,
        group_id=group_id,
        data_dir="dataset",
        val_fraction=val_fraction,
        random_state=random_state,
        model=model,
        checkpoints=checkpoints,
        setting=setting,
        visualize=visualize,
        report_plots=report_plots,
        save_model_result=save_model_result,
        result_dir=result_dir,
    )

    from exp.exp_sales_inventory import Exp_Sales_Inventory

    exp = Exp_Sales_Inventory(args)
    out = exp.predict()
    return Path(out["submission"]), out.get("diag", {})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--group", default="04", help="Two-digit group id, e.g. 03")
    p.add_argument("--model", default="RidgeLog1P", help="Model name, e.g. RidgeLog1P")
    p.add_argument("--setting", default="default", help="Setting name under checkpoints/")
    p.add_argument("--val_fraction", type=float, default=0.2)
    p.add_argument("--random_state", type=int, default=42)
    p.add_argument("--visualize", type=int, default=1, choices=[0, 1])
    p.add_argument("--report_plots", type=int, default=1, choices=[0, 1])
    p.add_argument("--save_model_result", type=int, default=1, choices=[0, 1])
    p.add_argument("--result_dir", default="result")
    p.add_argument("--checkpoints", default="checkpoints")
    args = p.parse_args()
    gid = str(args.group).zfill(2)
    path, diag = run(
        group_id=gid,
        model=str(args.model),
        setting=str(args.setting),
        val_fraction=float(args.val_fraction),
        random_state=int(args.random_state),
        visualize=int(args.visualize),
        report_plots=int(args.report_plots),
        save_model_result=int(args.save_model_result),
        result_dir=str(args.result_dir),
        checkpoints=str(args.checkpoints),
    )
    print(f"Wrote {path}", diag)


if __name__ == "__main__":
    main()
