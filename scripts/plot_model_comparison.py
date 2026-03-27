#!/usr/bin/env python3
"""CLI wrapper: compare all models under result/ (run from Project root)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.result_comparison_viz import _cli  # noqa: E402

if __name__ == "__main__":
    _cli()
