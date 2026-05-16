"""Optuna tuning for the 22+4 news-sentiment enhanced model.

Phase 4b of the news-sentiment NLP track. Runs an independent Optuna search
on the 26-feature schema so the subsequent CPCV comparison is fair (each
model uses ITS OWN best hyperparams rather than the 22-feat-tuned set).

Search space matches `src/model/train.py:tune_hyperparameters`. Objective:
median walk-forward Sharpe across folds, minus 0.5×std (variance penalty)
minus sparse-fold penalty. Same scoring function as production's tuner.

Output: `models_gspc_full_kelly/enhanced_best_params.json` — used by
`scripts/cpcv_validation.py --params-file <path>` for the comparison run.

Run: python -m scripts.tune_enhanced_optuna [--n-trials 50]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import optuna

from src.data.database import Database
from src.features.engine import compute_features
from src.features.labels import generate_labels
from src.features.news_sentiment import (
    compute_sentiment_features, load_sentiment_cache,
)
from src.model.predict import signal_score_from_proba
from src.model.train import run_walk_forward

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)
logging.getLogger("src.features.regime").setLevel(logging.ERROR)
logging.getLogger("src.model.train").setLevel(logging.WARNING)

HISTORICAL_DB = "data/trading_demo_1600126449_2026-05-08.db"
SENTIMENT_CACHE = "data/gdelt_sentiment_daily.csv"
OUTPUT_PARAMS = Path("models_gspc_full_kelly/enhanced_best_params.json")
PRIMARY_SYMBOL = "^GSPC"

REQUIRED_TICKERS = [
    "^GSPC", "^VIX", "^VIX9D", "^VIX3M", "TLT", "HYG", "LQD", "DXY=F",
    "^VVIX", "^SKEW",
]


def load_enhanced_data():
    """Return (features_df, labels, prices) aligned and dropna-cleaned."""
    db = Database(HISTORICAL_DB)
    bars = {t: db.get_bars(t) for t in REQUIRED_TICKERS}
    db.close()
    bars["SPY"] = bars[PRIMARY_SYMBOL]
    base_feat = compute_features(bars)

    sent = load_sentiment_cache(SENTIMENT_CACHE)
    sent_feats = compute_sentiment_features(
        sent, pd.DatetimeIndex(base_feat["timestamp"]),
    )
    enhanced = base_feat.copy()
    for col in sent_feats.columns:
        enhanced[col] = sent_feats[col].values

    spy_bars = bars[PRIMARY_SYMBOL]
    labels = generate_labels(spy_bars, lookahead=4, ex_dividend_dates=[])
    prices = spy_bars["close"]

    enhanced_clean = enhanced.dropna().reset_index(drop=True)
    ts = pd.to_datetime(enhanced_clean["timestamp"])
    spy_ts = pd.to_datetime(spy_bars["timestamp"])
    mask = spy_ts.isin(ts.values)
    labels_sub = labels[mask].reset_index(drop=True)
    prices_sub = prices[mask].reset_index(drop=True)
    valid = labels_sub.notna()
    return (
        enhanced_clean[valid.values].reset_index(drop=True),
        labels_sub[valid].reset_index(drop=True),
        prices_sub[valid].reset_index(drop=True),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--out", default=str(OUTPUT_PARAMS))
    args = parser.parse_args()

    logger.info("Loading enhanced 22+4 feature data...")
    X, y, prices = load_enhanced_data()
    logger.info("Dataset: %d rows, %d feature cols (incl 4 news sentiment)",
                len(X), X.shape[1] - 1)

    MIN_TRADES_PER_FOLD = 5

    def objective(trial: optuna.Trial) -> float:
        signal_threshold = trial.suggest_float("signal_threshold", 0.05, 0.5)
        params = {
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        }
        result = run_walk_forward(
            X, y, prices, params=params,
            signal_threshold=signal_threshold,
        )
        folds = result["fold_metrics"]
        if len(folds) >= 3:
            tune_folds = folds[:-2]
        else:
            tune_folds = folds
        sharpes = [m["sharpe"] for m in tune_folds]
        if not sharpes:
            return -10.0
        score = float(np.median(sharpes) - 0.5 * np.std(sharpes))
        sparse = sum(1 for m in tune_folds if m.get("num_trades", 0) < MIN_TRADES_PER_FOLD)
        score -= 0.2 * sparse
        return score

    logger.info("Starting Optuna with %d trials...", args.n_trials)
    study = optuna.create_study(direction="maximize",
                                 sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=args.n_trials,
                    show_progress_bar=False)

    best_params = study.best_params
    best_value = study.best_value
    logger.info("Best Optuna score: %.4f", best_value)
    logger.info("Best params: %s", best_params)

    # Separate signal_threshold from LGB params so cpcv_validation can use them.
    lgb_keys = {"num_leaves", "learning_rate", "min_child_samples",
                "n_estimators", "reg_alpha", "reg_lambda",
                "subsample", "colsample_bytree"}
    lgb_params = {k: v for k, v in best_params.items() if k in lgb_keys}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(lgb_params, f, indent=2)
    logger.info("Saved LGB params to %s", out_path)

    # Also save the full params (incl signal_threshold) for reference.
    full_path = out_path.with_suffix(".full.json")
    with full_path.open("w") as f:
        json.dump({
            "lgb_params": lgb_params,
            "signal_threshold": best_params.get("signal_threshold"),
            "best_score": best_value,
            "n_trials": args.n_trials,
        }, f, indent=2)
    logger.info("Saved full tuning result to %s", full_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
