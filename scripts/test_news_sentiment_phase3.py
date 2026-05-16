"""News-sentiment Phase 3 — train + compare 22-feat baseline vs 22+4 enhanced.

Runs the existing walk-forward training on:
  A) The 22-feature production schema (current production model parity)
  B) The 22-feature schema + 4 sentiment features (news_tone, news_tone_5d,
     news_tone_zscore_60d, news_volume_zscore)

Both runs use the same DEFAULT_PARAMS (no Optuna here — fast). If A and B are
close in walk-forward Sharpe, sentiment features carry no marginal signal at
the daily cadence and we don't proceed to Optuna or CPCV. If B is materially
stronger (>=+0.05 median Sharpe), it justifies the full retrain + CPCV
validation pass.

Uses the larger historical DB `data/trading_demo_1600126449_2026-05-08.db`
which carries ~5100 ^GSPC daily bars (2006-2026); the current production DB
has been emptied since the new demo started.

NOTE on synthetic data: when the GDELT cache is synthetic (per Phase 1
fallback), this script flags the output as research-only. A real model
promotion requires the real GDELT cache.

Run: python -m scripts.test_news_sentiment_phase3
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.database import Database
from src.features.engine import compute_features
from src.features.labels import generate_labels
from src.features.news_sentiment import (
    compute_sentiment_features,
    is_synthetic_cache,
    load_sentiment_cache,
)
from src.model.train import DEFAULT_PARAMS, run_walk_forward

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)
logging.getLogger("src.features.regime").setLevel(logging.ERROR)
logging.getLogger("src.model.train").setLevel(logging.WARNING)

# Source DB with full historical bar data (production DB has been emptied).
HISTORICAL_DB = "data/trading_demo_1600126449_2026-05-08.db"
SENTIMENT_CACHE = "data/gdelt_sentiment_daily.csv"
PRIMARY_SYMBOL = "^GSPC"

# Tickers the feature engine needs. Match what production training uses.
REQUIRED_TICKERS = [
    "^GSPC", "^VIX", "^VIX9D", "^VIX3M", "TLT", "HYG", "LQD", "DXY=F",
    "^VVIX", "^SKEW",
]


def load_market_data() -> dict[str, pd.DataFrame]:
    logger.info("Loading market bars from %s", HISTORICAL_DB)
    db = Database(HISTORICAL_DB)
    bars = {t: db.get_bars(t) for t in REQUIRED_TICKERS}
    db.close()
    # Engine expects "SPY" key for the primary instrument; alias ^GSPC into it.
    bars["SPY"] = bars[PRIMARY_SYMBOL]
    logger.info("Loaded %d tickers, primary %s has %d bars",
                len(bars), PRIMARY_SYMBOL, len(bars[PRIMARY_SYMBOL]))
    return bars


def build_baseline_features(bars: dict[str, pd.DataFrame]) -> pd.DataFrame:
    logger.info("Computing 22-feature baseline (engine.compute_features)")
    return compute_features(bars)


def attach_sentiment_features(baseline: pd.DataFrame,
                              cache_path: str) -> tuple[pd.DataFrame, bool]:
    """Return (enhanced_df, is_synthetic)."""
    sent = load_sentiment_cache(cache_path)
    synthetic = is_synthetic_cache(sent)
    if synthetic:
        logger.warning("Sentiment cache is SYNTHETIC — Phase 3 results are "
                       "research-only; do NOT promote any model trained on it.")
    target_index = pd.DatetimeIndex(baseline["timestamp"])
    sent_feats = compute_sentiment_features(sent, target_index)
    enhanced = baseline.copy()
    for col in sent_feats.columns:
        enhanced[col] = sent_feats[col].values
    return enhanced, synthetic


def summarize_folds(fold_metrics: list[dict], label: str) -> dict:
    sharpes = [m["sharpe"] for m in fold_metrics]
    returns = [m["net_return"] for m in fold_metrics]
    profitable = sum(1 for m in fold_metrics if m["net_return"] > 0 or m.get("num_trades", 1) == 0)
    return {
        "label": label,
        "n_folds": len(fold_metrics),
        "profitable_folds": profitable,
        "median_sharpe": float(np.median(sharpes)),
        "mean_sharpe": float(np.mean(sharpes)),
        "median_net_return": float(np.median(returns)),
        "per_fold_sharpes": sharpes,
    }


def main():
    bars = load_market_data()
    baseline_features = build_baseline_features(bars)
    logger.info("Baseline shape: %s (cols=%d)", baseline_features.shape,
                baseline_features.shape[1] - 1)  # minus the timestamp col

    enhanced_features, synthetic = attach_sentiment_features(
        baseline_features, SENTIMENT_CACHE,
    )
    logger.info("Enhanced shape: %s (cols=%d)", enhanced_features.shape,
                enhanced_features.shape[1] - 1)

    # Generate labels using the same method as production (fixed_horizon by default).
    spy_bars = bars[PRIMARY_SYMBOL]
    labels = generate_labels(
        spy_bars,
        lookahead=4,
        ex_dividend_dates=[],
    )
    logger.info("Labels generated: %d total, %d valid",
                len(labels), int(labels.notna().sum()))

    # Align labels and features.
    prices = spy_bars["close"]

    # Drop rows where either set has NaN so both runs use the same population
    # for a fair comparison.
    def _prepare(features: pd.DataFrame, label: str):
        feat = features.copy().reset_index(drop=True)
        feat_clean = feat.dropna().reset_index(drop=True)
        # Align labels and prices to the cleaned features by timestamp.
        ts = pd.to_datetime(feat_clean["timestamp"])
        spy_ts = pd.to_datetime(spy_bars["timestamp"])
        idx_map = spy_ts.isin(ts.values)
        labels_sub = labels[idx_map].reset_index(drop=True)
        prices_sub = prices[idx_map].reset_index(drop=True)
        # Re-trim feat_clean to where labels are valid.
        valid_mask = labels_sub.notna()
        feat_final = feat_clean[valid_mask.values].reset_index(drop=True)
        labels_final = labels_sub[valid_mask].reset_index(drop=True)
        prices_final = prices_sub[valid_mask].reset_index(drop=True)
        logger.info("[%s] After dropna+label-align: %d rows, %d feature cols",
                    label, len(feat_final), feat_final.shape[1] - 1)
        return feat_final, labels_final, prices_final

    base_X, base_y, base_p = _prepare(baseline_features, "baseline")
    enh_X, enh_y, enh_p = _prepare(enhanced_features, "enhanced")

    logger.info("Running baseline walk-forward (22 features)...")
    base_result = run_walk_forward(
        base_X, base_y, base_p, params=DEFAULT_PARAMS,
        save_dir=None, signal_threshold=0.3,
    )
    base_summary = summarize_folds(base_result["fold_metrics"], "baseline (22)")

    logger.info("Running enhanced walk-forward (22 + 4 sentiment features)...")
    enh_result = run_walk_forward(
        enh_X, enh_y, enh_p, params=DEFAULT_PARAMS,
        save_dir=None, signal_threshold=0.3,
    )
    enh_summary = summarize_folds(enh_result["fold_metrics"], "enhanced (26)")

    print("\n" + "=" * 80)
    print("NEWS-SENTIMENT PHASE 3 COMPARISON")
    print("=" * 80)
    if synthetic:
        print("WARNING: sentiment cache is SYNTHETIC. Treat results as pipeline ")
        print("         validation only — DO NOT promote any model trained on synthetic data.")
    print()
    for s in [base_summary, enh_summary]:
        print(f"  {s['label']}:")
        print(f"    folds={s['n_folds']}  profitable={s['profitable_folds']}")
        print(f"    median Sharpe = {s['median_sharpe']:+.3f}")
        print(f"    mean Sharpe   = {s['mean_sharpe']:+.3f}")
        print(f"    median net    = {s['median_net_return']:+.4f}")
        print(f"    per-fold      = {[round(v, 2) for v in s['per_fold_sharpes']]}")
        print()

    # Apples-to-apples comparison: trim baseline to the same OOS years as
    # enhanced (which is limited by the GDELT data start). The naive median
    # comparison above is biased when the two runs cover different windows.
    enh_years = {m["test_year"] for m in enh_result["fold_metrics"]}
    base_aligned = [m for m in base_result["fold_metrics"] if m["test_year"] in enh_years]
    if base_aligned:
        aligned_sharpes_base = [m["sharpe"] for m in base_aligned]
        aligned_sharpes_enh = [m["sharpe"] for m in enh_result["fold_metrics"]
                                if m["test_year"] in enh_years]
        n_aligned = len(base_aligned)
        mean_base_aligned = float(np.mean(aligned_sharpes_base))
        mean_enh_aligned = float(np.mean(aligned_sharpes_enh))
        median_base_aligned = float(np.median(aligned_sharpes_base))
        median_enh_aligned = float(np.median(aligned_sharpes_enh))
        nonzero_base = [s for s in aligned_sharpes_base if abs(s) > 1e-9]
        nonzero_enh = [s for s in aligned_sharpes_enh if abs(s) > 1e-9]

        print("  APPLES-TO-APPLES (same OOS years, n=%d):" % n_aligned)
        print(f"    Baseline mean Sharpe   = {mean_base_aligned:+.3f}")
        print(f"    Enhanced mean Sharpe   = {mean_enh_aligned:+.3f}")
        print(f"    DELTA mean             = {mean_enh_aligned - mean_base_aligned:+.3f}")
        print(f"    Baseline median Sharpe = {median_base_aligned:+.3f}")
        print(f"    Enhanced median Sharpe = {median_enh_aligned:+.3f}")
        print(f"    DELTA median           = {median_enh_aligned - median_base_aligned:+.3f}")
        print(f"    Trading folds: baseline={len(nonzero_base)} enhanced={len(nonzero_enh)}")
        if nonzero_base and nonzero_enh:
            print(f"    Non-zero mean: baseline={np.mean(nonzero_base):+.3f}  "
                  f"enhanced={np.mean(nonzero_enh):+.3f}")
        print()

    delta_mean_naive = enh_summary["mean_sharpe"] - base_summary["mean_sharpe"]
    print(f"  Naive (unaligned) DELTA mean Sharpe: {delta_mean_naive:+.3f}")
    print()
    if synthetic:
        print("  Pipeline validated — proceed to Phase 4 (CPCV) only AFTER swapping")
        print("  in real GDELT cache via scripts/fetch_gdelt_sentiment.py.")
    else:
        # Use the aligned mean delta as the verdict signal — fair comparison.
        if base_aligned:
            aligned_delta = mean_enh_aligned - mean_base_aligned
        else:
            aligned_delta = delta_mean_naive
        if aligned_delta >= 0.10:
            print(f"  Sentiment features carry signal (aligned mean delta {aligned_delta:+.3f}).")
            print(f"  PROCEED to Phase 4 (Optuna + CPCV).")
        elif aligned_delta >= 0.05:
            print(f"  Marginal signal (aligned mean delta {aligned_delta:+.3f}).")
            print(f"  Phase 4 worth running but expect a coin-flip result.")
        else:
            print(f"  No material lift (aligned mean delta {aligned_delta:+.3f}).")
            print("  Confirms the 2026-05-11 pattern (alt-data features lose to baseline).")
    print("=" * 80)
    return 0


if __name__ == "__main__":
    sys.exit(main())
