"""Refresh fold_metrics.json and sizing_stats with the regime gate enabled.

Background: the equity bot's walk-forward backtest previously did not pass
a per-bar regime series into ``run_backtest``, so the engine's crisis-block
gate was inactive during walk-forward. Live trading already applies the
gate, which materially flips the 2020 (COVID) and 2022 fold outcomes. Test
#5 (scripts/test_regime_sizing.py) confirmed that simply enabling the
crisis gate during walk-forward changes:

  Aggregate CAGR  : 1.93%  -> 2.55%  (+32% live income)
  Worst single DD : 4.42%  -> 3.83%
  2020 fold       : -3.60% -> +5.13%  (50 crisis-blocked bars)
  2022 fold       : -3.48% -> -0.72%

This script reuses the existing per-fold boosters in
``models_gspc_full_kelly/`` so we don't have to retrain. It re-runs only
the backtest portion with the regime series, then atomically promotes the
new fold_metrics, sizing_stats, and promotion.json.

Run: ``python -m scripts.refresh_metrics_with_regime``
"""
from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import load_config
from src.data.database import Database
from src.execution.backtest import run_backtest
from src.features.engine import compute_features
from src.features.labels import generate_labels
from src.features.regime import classify
from src.model.predict import signal_score_from_proba
from src.model.train import (
    _exec_backtest_to_fold_metrics,
    aggregate_sizing_stats,
    walk_forward_splits,
)
from src.model.run_training import _clone_config_for_backtest, _simple_atr
from src.model.validate import run_promotion_gate
from src.risk.swap_rates import EQUITY_SWAP_PCT_PER_DAY

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)
logging.getLogger("src.features.regime").setLevel(logging.ERROR)

PRODUCTION_DIR = Path("models_gspc_full_kelly")


def _load_inputs(config: dict, primary_symbol: str = "^GSPC"):
    db = Database(config["data"]["db_path"])
    tickers = list(config["data"]["tickers"])
    if primary_symbol not in tickers:
        tickers.insert(0, primary_symbol)
    bars = {t: db.get_bars(t) for t in tickers}
    db.close()

    features_bars = dict(bars)
    if primary_symbol != "SPY":
        features_bars["SPY"] = bars[primary_symbol]
    features_df = compute_features(features_bars)
    spy_bars = bars[primary_symbol]
    labels = generate_labels(
        spy_bars,
        lookahead=config["model"]["lookahead_bars"],
        flat_zone_bps=config["model"]["flat_zone_bps"],
        ex_dividend_dates=[],
    )

    ohlc_df = spy_bars.reset_index(drop=True)[
        ["timestamp", "open", "high", "low", "close", "volume"]
    ]
    atr = _simple_atr(spy_bars, window=14).reset_index(drop=True)

    vix_df = bars["^VIX"][["timestamp", "close"]].rename(columns={"close": "vix_close"})
    ohlc_df = ohlc_df.merge(vix_df, on="timestamp", how="left")
    ohlc_df["vix_close"] = ohlc_df["vix_close"].ffill()

    n = min(len(features_df), len(labels), len(ohlc_df), len(atr))
    features_df = features_df.iloc[:n].reset_index(drop=True)
    labels = labels.iloc[:n].reset_index(drop=True)
    ohlc_df = ohlc_df.iloc[:n].reset_index(drop=True)
    atr = atr.iloc[:n].reset_index(drop=True)

    valid = (
        features_df.drop(columns=["timestamp"]).notna().all(axis=1)
        & labels.notna()
        & atr.notna()
    )
    features_df = features_df.loc[valid].reset_index(drop=True)
    labels = labels.loc[valid].reset_index(drop=True)
    ohlc_df = ohlc_df.loc[valid].reset_index(drop=True)
    atr = atr.loc[valid].reset_index(drop=True)
    return features_df, labels, ohlc_df, atr


def _build_regime_series(ohlc_df: pd.DataFrame) -> pd.Series:
    close = ohlc_df["close"].astype(float).to_numpy()
    vix_close = ohlc_df["vix_close"].astype(float).to_numpy()
    sma200 = pd.Series(close).rolling(200, min_periods=200).mean().to_numpy()
    n = len(close)
    out = np.empty(n, dtype=object)
    for i in range(n):
        v = vix_close[i] if not np.isnan(vix_close[i]) else 0.0
        s = sma200[i] if not np.isnan(sma200[i]) else 0.0
        out[i] = classify(vix=float(v), close=float(close[i]), sma200=float(s)).regime
    return pd.Series(out)


def _backtest_config(config: dict) -> dict:
    bt_cfg = _clone_config_for_backtest(config)

    exec_path = PRODUCTION_DIR / "production_execution.json"
    if exec_path.exists():
        with open(exec_path) as f:
            tuned_exec = json.load(f)
        live_bar_min = max(1, int(config.get("live", {}).get("bar_interval_minutes", 15)))
        live_bars_per_day = 390 // live_bar_min
        daily_exec = dict(tuned_exec)
        if "time_stop_bars" in daily_exec:
            daily_exec["time_stop_bars"] = max(
                1, int(round(int(daily_exec["time_stop_bars"]) / max(1, live_bars_per_day)))
            )
        bt_cfg.setdefault("execution", {}).update(daily_exec)

    thr_path = PRODUCTION_DIR / "production_signal_threshold.json"
    if thr_path.exists():
        with open(thr_path) as f:
            bt_cfg.setdefault("model", {})["signal_threshold"] = float(
                json.load(f)["signal_threshold"]
            )

    return bt_cfg


def _atomic_write_json(path: Path, payload) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    os.replace(tmp, path)


def _promote_sizing_stats(save_dir: Path) -> Path:
    src_sz = save_dir / "sizing_stats.json"
    dst_sz = save_dir / "production_sizing_stats.json"
    tmp_sz = save_dir / "production_sizing_stats.json.tmp"
    shutil.copy2(src_sz, tmp_sz)
    os.replace(tmp_sz, dst_sz)
    return dst_sz


def main() -> None:
    config = load_config()
    bt_cfg = _backtest_config(config)
    kelly_path = PRODUCTION_DIR / "production_sizing_stats.json"
    with open(kelly_path) as f:
        kelly_stats = json.load(f)

    logger.info("Loading data and computing features...")
    features_df, labels, ohlc_df, atr = _load_inputs(config)

    logger.info("Building per-bar regime series (VIX + SMA200)...")
    regime_series_full = _build_regime_series(ohlc_df)

    stride = int(config.get("model", {}).get("walk_forward_stride", 1))
    folds = walk_forward_splits(features_df, labels, stride=stride)
    logger.info(f"Built {len(folds)} walk-forward folds (stride={stride}).")

    feature_cols = [c for c in features_df.columns if c != "timestamp"]
    ts = pd.to_datetime(features_df["timestamp"])
    valid_labels = labels.notna()

    logger.info("Running per-fold backtest with regime series...")
    fold_metrics: list[dict] = []
    bt_section = bt_cfg.get("backtest", {}) or {}

    for i, fold in enumerate(folds):
        booster_path = PRODUCTION_DIR / f"fold_{i+1}.lgb"
        booster = lgb.Booster(model_file=str(booster_path))
        proba = booster.predict(fold["X_test"][feature_cols])
        signals = np.array([signal_score_from_proba(row) for row in proba])

        test_mask = (ts.dt.year == fold["test_year"]) & valid_labels
        test_ohlc = ohlc_df.loc[test_mask].reset_index(drop=True)
        test_atr = atr.loc[test_mask].reset_index(drop=True)
        test_regimes = regime_series_full.loc[test_mask].reset_index(drop=True)

        n_rows = min(len(test_ohlc), len(signals))
        signal_series = pd.Series(signals[:n_rows]).shift(1).fillna(0.0)

        result = run_backtest(
            prices=test_ohlc.iloc[:n_rows].reset_index(drop=True),
            signals=signal_series,
            atr=test_atr.iloc[:n_rows].reset_index(drop=True),
            config=bt_cfg,
            initial_equity=100_000.0,
            win_rate=kelly_stats["win_rate"],
            avg_win=kelly_stats["avg_win"],
            avg_loss=kelly_stats["avg_loss"],
            daily_bar_mode=True,
            cost_bps=float(bt_section.get("cost_bps", 10.0)),
            slippage_bps=float(bt_section.get("slippage_bps", 2.0)),
            slippage_atr_scale=float(bt_section.get("slippage_atr_scale", 1.0)),
            slippage_atr_ref_pct=float(bt_section.get("slippage_atr_ref_pct", 0.01)),
            slippage_max_multiplier=float(bt_section.get("slippage_max_multiplier", 5.0)),
            regimes=test_regimes.iloc[:n_rows].reset_index(drop=True),
            swap_pct_per_day=EQUITY_SWAP_PCT_PER_DAY,
        )
        m = _exec_backtest_to_fold_metrics(result)
        m["test_year"] = int(fold["test_year"])
        fold_metrics.append(m)
        logger.info(
            f"  Fold {i+1} ({fold['test_year']}): {m['num_trades']} trades, "
            f"Sharpe={m['sharpe']:+.2f}, net_return={m['net_return']:+.4f}, "
            f"DD={m['max_drawdown']:.2%}"
        )

    logger.info("Aggregating sizing stats from regime-gated fold metrics...")
    new_sizing = aggregate_sizing_stats(fold_metrics)
    logger.info(
        f"Sizing stats: win_rate={new_sizing['win_rate']:.4f}, "
        f"avg_win={new_sizing['avg_win']:.4f}, "
        f"avg_loss={new_sizing['avg_loss']:.4f}, "
        f"n={new_sizing['num_trades']}"
    )

    logger.info("Loading existing SHAP report (boosters unchanged) and re-running gate...")
    shap_path = PRODUCTION_DIR / "shap_report.json"
    with open(shap_path) as f:
        shap_rpt = json.load(f)
    gate = run_promotion_gate(fold_metrics, shap_rpt)

    print("\n" + "=" * 72)
    print("REFRESHED WALK-FORWARD METRICS (regime gate ON)")
    print("=" * 72)
    for m in fold_metrics:
        status = "PROFIT" if m["net_return"] > 0 else "LOSS"
        print(
            f"  {m['test_year']}: {status:6s} | "
            f"Sharpe={m['sharpe']:+.2f} | "
            f"Return={m['net_return']:+.4f} | "
            f"DD={m['max_drawdown']:.2%} | "
            f"Trades={m['num_trades']}"
        )
    print("-" * 72)
    d = gate["details"]
    print(f"  Profitable folds:  {d['folds_profitable_count']}/{len(fold_metrics)}")
    print(f"  Median Sharpe:     {d['median_sharpe']:.2f}")
    print(f"  Worst drawdown:    {d['worst_drawdown']:.2%}")
    print(f"  EV per trade:      {d['expected_value_per_trade']*1e4:+.0f} bps")
    print(f"  WR / payoff:       {d['aggregate_win_rate']:.3f} / {d['aggregate_payoff_ratio']:.2f}")
    print(f"  Profit factor:     {d['median_profit_factor']:.2f}")
    print("=" * 72)
    print(f"  GATE: {'PASSED' if gate['passed'] else 'FAILED'}")
    print("=" * 72)

    if not gate["passed"]:
        logger.error(
            "Refresh produced fold_metrics that fail the promotion gate. "
            "Refusing to overwrite production artifacts. Investigate why "
            "the regime-gated metrics regressed."
        )
        return

    fold_metrics_path = PRODUCTION_DIR / "fold_metrics.json"
    sizing_path = PRODUCTION_DIR / "sizing_stats.json"
    promotion_path = PRODUCTION_DIR / "promotion.json"

    _atomic_write_json(fold_metrics_path, fold_metrics)
    logger.info(f"Wrote {fold_metrics_path}")

    _atomic_write_json(sizing_path, new_sizing)
    logger.info(f"Wrote {sizing_path}")

    _atomic_write_json(promotion_path, gate)
    logger.info(f"Wrote {promotion_path}")

    promoted_sz = _promote_sizing_stats(PRODUCTION_DIR)
    logger.info(f"Promoted {promoted_sz} (live bot picks up on next reload_model)")

    print("\nDONE. Live bot will pick up new sizing on next reload_model.")
    print("Note: production.lgb / fold_*.lgb boosters are UNCHANGED — only")
    print("the metrics that were computed against them have been refreshed.")


if __name__ == "__main__":
    main()
