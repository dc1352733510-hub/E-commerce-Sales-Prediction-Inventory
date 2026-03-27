from __future__ import annotations

import argparse


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="IE4211 project runner (router only).")
    p.add_argument(
        "--task_name",
        type=str,
        default="SalesInventory",
        help="Experiment task name (e.g. SalesInventory).",
    )
    p.add_argument(
        "--is_training",
        type=int,
        default=1,
        choices=[0, 1, 2],
        help="1=train, 0=test, 2=predict",
    )

    p.add_argument("--group_id", type=str, default="04", help="Two-digit group id, e.g. 03.")
    p.add_argument("--data_dir", type=str, default="dataset", help="Relative path to dataset dir.")
    p.add_argument("--val_fraction", type=float, default=0.2, help="Holdout fraction for early stopping.")
    p.add_argument("--random_state", type=int, default=42)
    p.add_argument(
        "--model",
        type=str,
        default="XGBLog1P",
        help="Model name (string key in models.model_dict).",
    )
    p.add_argument(
        "--checkpoints",
        type=str,
        default="checkpoints",
        help="Directory to save/load trained artifacts.",
    )
    p.add_argument(
        "--setting",
        type=str,
        default="default",
        help="Experiment setting name under checkpoints/.",
    )
    p.add_argument(
        "--result_dir",
        type=str,
        default="result",
        help="Directory to save model-wise results and diagnostics.",
    )
    p.add_argument(
        "--visualize",
        type=int,
        default=0,
        choices=[0, 1],
        help="1 to save optional diagnostic plots, 0 otherwise.",
    )
    p.add_argument(
        "--save_model_result",
        type=int,
        default=1,
        choices=[0, 1],
        help="1 to save model result files (json/csv), 0 otherwise.",
    )
    p.add_argument(
        "--report_plots",
        type=int,
        default=1,
        choices=[0, 1],
        help="1 to save report figures (heatmap, Q-Q, Ridge curves when applicable). Requires --visualize 1.",
    )
    return p


def main() -> None:
    args = _build_parser().parse_args()

    if args.task_name.lower() in {"salesinventory", "sales_inventory", "ie4211"}:
        from exp.exp_sales_inventory import Exp_Sales_Inventory

        exp = Exp_Sales_Inventory(args)
    else:
        raise ValueError(f"Unknown --task_name: {args.task_name}")

    if args.is_training == 1:
        exp.train()
    elif args.is_training == 0:
        exp.test()
    else:
        exp.predict()


if __name__ == "__main__":
    main()

