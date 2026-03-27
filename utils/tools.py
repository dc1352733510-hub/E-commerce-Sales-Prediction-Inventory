from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import stats


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def inventory_newsvendor_normal(mu, *, sigma: float, tau: float = 2 / 3) -> np.ndarray:
    mu = np.asarray(mu, dtype=float)
    scale = max(float(sigma), 1e-6)
    q = stats.norm.ppf(tau, loc=np.clip(mu, 0.0, None), scale=scale)
    return np.maximum(0, np.ceil(q)).astype(int)

