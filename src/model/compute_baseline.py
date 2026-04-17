from __future__ import annotations

"""CLI: compute and persist the signal baseline from the latest model + features.

    python -m src.model.compute_baseline [--model models/fold_7.lgb] \
                                          [--out config/signal_baseline.json] \
                                          [--config config/settings.yaml]

Reads bars from the SQLite database, builds the multi-ticker feature frame,
scores every complete row through the configured model, then writes mean/std/n
to the output path. Re-run after each retraining.
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.data.database import Database
from src.features.engine import compute_features
from src.model.baseline import compute_baseline, save_baseline
from src.model.predict import predict_signal


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log = logging.getLogger(__name__)

    parser = argparse.ArgumentParser(description="Compute backtest signal baseline")
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--model", default=None, help="Path to LightGBM model (default: model.path in config)")
    parser.add_argument("--out", default="config/signal_baseline.json")
    args = parser.parse_args()

    config = load_config(args.config)
    model_path = args.model or config.get("model", {}).get("path")
    if not model_path or not Path(model_path).exists():
        log.error(f"Model not found: {model_path}")
        return 1

    db = Database(config["data"]["db_path"])
    tickers = config["data"].get("tickers", [])
    bars: dict[str, pd.DataFrame] = {}
    for t in tickers:
        df = db.get_bars(t)
        if df.empty:
            log.warning(f"No bars for {t}, skipping")
            continue
        bars[t] = df
    if not bars:
        log.error("No bar data found in database — run backfill first")
        return 2

    features = compute_features(bars)
    feature_cols = config.get("model", {}).get("features", [])
    cols = feature_cols or [c for c in features.columns if c != "timestamp"]
    complete = features.dropna(subset=cols)
    if complete.empty:
        log.error("No complete feature rows available")
        return 3

    log.info(f"Scoring {len(complete)} rows through {model_path}")
    scores = [predict_signal(model_path, complete[cols].iloc[i]) for i in range(len(complete))]

    baseline = compute_baseline(scores, model_path=model_path)
    save_baseline(args.out, baseline)
    log.info(f"Baseline saved → {args.out}: n={baseline['n']} mean={baseline['mean']:+.4f} "
             f"std={baseline['std']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
