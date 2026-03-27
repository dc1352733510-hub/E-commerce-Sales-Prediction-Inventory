from __future__ import annotations

from pathlib import Path

from data_provider.data_loader import TabularCSVs


def data_provider(args, flag: str):
    """Factory that returns (train_df, test_df) depending on flag.

    For this IE4211 project, we keep it simple:
    - flag == 'train' -> (train_df, None)
    - flag == 'test'  -> (None, test_df)
    """

    data_dir = Path.cwd() / str(args.data_dir)
    loader = TabularCSVs(data_dir=data_dir)

    if flag == "train":
        return loader.load_train(), None
    if flag == "test":
        return None, loader.load_test()

    raise ValueError(f"Unknown flag: {flag}")

