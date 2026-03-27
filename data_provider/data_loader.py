from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class TabularCSVs:
    data_dir: Path

    def load_train(self) -> pd.DataFrame:
        return pd.read_csv(self.data_dir / "Data-train.csv", index_col=0).sort_index()

    def load_test(self) -> pd.DataFrame:
        # preserve row order for submission
        return pd.read_csv(self.data_dir / "Data-test.csv", index_col=0)

