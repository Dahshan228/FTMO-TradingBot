from __future__ import annotations

"""Backtest signal baseline — persistent reference for live drift detection.

The live trading loop logs every signal score to `signal_log`. To detect drift,
`TradeMetrics.backtest_divergence()` z-scores live mean/std against a baseline
computed from the training signal distribution. This module computes, persists,
and loads that baseline so it survives restarts and can be regenerated whenever
the model is retrained.
"""

import json
import logging
import statistics
from datetime import datetime
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)


def compute_baseline(
    scores: Iterable[float],
    model_path: str,
    train_end_year: int | None = None,
) -> dict:
    """Compute mean/std/n over a set of signal scores.

    Args:
        scores: Signal scores from the model over training data only.
        model_path: Path to the model file used to generate the scores.
        train_end_year: Last calendar year (inclusive) of data used. Stored in
            the JSON so future runs can verify the cutoff is consistent and warn
            if the baseline was computed with a different OOS split.
    """
    s = list(scores)
    if not s:
        raise ValueError("compute_baseline requires at least one score")
    return {
        "n": len(s),
        "mean": statistics.fmean(s),
        "std": statistics.pstdev(s) if len(s) > 1 else 0.0,
        "min": min(s),
        "max": max(s),
        "model_path": model_path,
        "train_end_year": train_end_year,
        "computed_at": datetime.now().isoformat(),
    }


def save_baseline(path: str | Path, baseline: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        json.dump(baseline, f, indent=2)


def load_baseline(path: str | Path) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    try:
        with p.open("r") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning(f"Failed to load baseline from {p}: {e}")
        return None
