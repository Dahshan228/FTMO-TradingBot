"""One-shot diagnostic — label distribution and signal score histogram.

Run after a failed training to see whether the issue is:
  (a) labels overwhelmingly FLAT (need tighter flat_zone or different horizon)
  (b) signals too small for threshold (need lower signal_threshold or --tune)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import load_config
from src.data.database import Database
from src.data.fetcher import fetch_ex_dividend_dates
from src.features.engine import compute_features
from src.features.labels import generate_labels
from src.model.predict import signal_score_from_proba
from src.model.train import train_fold, walk_forward_splits


def main() -> None:
    config = load_config()
    db = Database(config["data"]["db_path"])
    bars = {t: db.get_bars(t) for t in config["data"]["tickers"]}
    db.close()

    features_df = compute_features(bars)
    spy_bars = bars["SPY"]
    ex_div = fetch_ex_dividend_dates("SPY")
    labels = generate_labels(
        spy_bars,
        lookahead=config["model"]["lookahead_bars"],
        flat_zone_bps=config["model"]["flat_zone_bps"],
        ex_dividend_dates=ex_div,
    )

    n = min(len(features_df), len(labels))
    features_df = features_df.iloc[:n].reset_index(drop=True)
    labels = labels.iloc[:n].reset_index(drop=True)

    valid = features_df.drop(columns=["timestamp"]).notna().all(axis=1) & labels.notna()
    features_df = features_df.loc[valid].reset_index(drop=True)
    labels = labels.loc[valid].reset_index(drop=True)

    print(f"Total rows: {len(labels)}")
    print(f"\nLabel distribution:")
    counts = labels.value_counts()
    for k, v in counts.items():
        print(f"  {k}: {v} ({v / len(labels) * 100:.1f}%)")

    folds = walk_forward_splits(features_df, labels)
    print(f"\nFolds: {len(folds)}")
    for fold in folds[-3:]:
        print(f"  train_end={fold['train_end_year']}  test={fold['test_year']}  "
              f"n_train={len(fold['X_train'])}  n_test={len(fold['X_test'])}")

    # Train on the most recent fold and inspect signal magnitudes.
    fold = folds[-1]
    print(f"\nTraining latest fold (train <= {fold['train_end_year']} -> test {fold['test_year']})")
    model, proba = train_fold(fold["X_train"], fold["y_train"], fold["X_test"])
    signals = np.array([signal_score_from_proba(p) for p in proba])

    print(f"\nProba columns mean: down={proba[:, 0].mean():.3f}  "
          f"flat={proba[:, 1].mean():.3f}  up={proba[:, 2].mean():.3f}")
    print(f"Proba columns max:  down={proba[:, 0].max():.3f}  "
          f"flat={proba[:, 1].max():.3f}  up={proba[:, 2].max():.3f}")

    print(f"\nSignal score statistics (n={len(signals)}):")
    print(f"  mean: {signals.mean():+.4f}")
    print(f"  std:  {signals.std():.4f}")
    print(f"  min:  {signals.min():+.4f}")
    print(f"  max:  {signals.max():+.4f}")
    print(f"  abs max:  {np.abs(signals).max():.4f}")

    print(f"\nFraction |signal| above thresholds:")
    for thr in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
        frac = (np.abs(signals) >= thr).mean()
        print(f"  >= {thr:.2f}: {frac * 100:5.1f}%  ({int(frac * len(signals))} bars)")


if __name__ == "__main__":
    main()
