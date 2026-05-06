"""One-off: analyze short trades from the equity bot's walk-forward backtest.

Loads each fold's model, generates signals on its test year, runs the simple
signal backtester, and reports short-trade statistics.

Run: python -m scripts.analyze_shorts
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm as lgb

from src.config import load_config
from src.features.engine import compute_features
from src.model.predict import signal_score_from_proba
from src.model.backtest import backtest_signals


def main() -> None:
    cfg = load_config()
    fold_dir = Path("models_gspc_full_kelly")
    _t = json.loads((fold_dir / "production_signal_threshold.json").read_text())
    threshold = float(_t.get("signal_threshold", _t.get("threshold", 0.3)))
    print(f"Using signal threshold: {threshold:.4f}")
    print()

    # Load 13 years of GSPC + cross-asset history (mirror training's tickers)
    print("Fetching historical data (^GSPC + cross-assets)...")
    # DXY=F is delisted on yfinance; substitute DX-Y.NYB (ICE dollar index spot)
    # which compute_features will accept under the same DXY=F slot.
    needed = ["^GSPC", "^VIX", "^VIX9D", "^VIX3M", "TLT", "HYG", "LQD", "^VVIX", "^SKEW"]
    data = {}
    import yfinance as yf
    for t in needed:
        df = yf.Ticker(t).history(start="2010-01-01", interval="1d", auto_adjust=False)
        df = df.reset_index()
        df.columns = [str(c).lower() for c in df.columns]
        if "date" in df.columns:
            df = df.rename(columns={"date": "timestamp"})
        df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
        # compute_features expects 'volume' column; some indices return 0
        if "volume" not in df.columns:
            df["volume"] = 0
        data[t] = df[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    # Pull DXY data under the alternate symbol then alias to the expected key
    dxy = yf.Ticker("DX-Y.NYB").history(start="2010-01-01", interval="1d", auto_adjust=False)
    dxy = dxy.reset_index()
    dxy.columns = [str(c).lower() for c in dxy.columns]
    if "date" in dxy.columns:
        dxy = dxy.rename(columns={"date": "timestamp"})
    dxy["timestamp"] = pd.to_datetime(dxy["timestamp"]).dt.tz_localize(None)
    if "volume" not in dxy.columns:
        dxy["volume"] = 0
    data["DXY=F"] = dxy[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    print(f"Loaded {len(data)} tickers, {len(data['^GSPC'])} bars on ^GSPC, "
          f"{len(data['DXY=F'])} on DXY")

    # Mirror run_training.py: route ^GSPC into 'SPY' slot expected by compute_features
    features_bars = dict(data)
    features_bars["SPY"] = features_bars["^GSPC"]
    features_df = compute_features(features_bars).reset_index()
    features_df = features_df.dropna().reset_index(drop=True)
    feature_cols = cfg["model"]["features"]
    # Attach close prices from ^GSPC for the backtest
    gspc = data["^GSPC"][["timestamp", "close"]].rename(columns={"close": "_gspc_close"})
    features_df = features_df.merge(gspc, on="timestamp", how="left")
    print(f"Feature rows: {len(features_df)} (dropped warmup rows)")

    # For each fold, predict on its test year using fold_N.lgb
    fold_metrics = json.loads((fold_dir / "fold_metrics.json").read_text())
    all_trades = []
    print()
    print(f"{'Year':>4} | {'Model':>12} | {'Trades':>6} | {'L/S':>5} | {'Long PnL':>9} | {'Short PnL':>10}")
    print("-" * 70)

    for i, fm in enumerate(fold_metrics, start=1):
        year = int(fm["test_year"])
        model_path = fold_dir / f"fold_{i}.lgb"
        if not model_path.exists():
            continue
        booster = lgb.Booster(model_file=str(model_path))

        # Slice features to test year
        year_mask = features_df["timestamp"].dt.year == year
        year_df = features_df[year_mask].reset_index(drop=True)
        if len(year_df) < 2:
            continue

        # Predict probabilities and convert to signal scores
        X = year_df[feature_cols].values
        proba = booster.predict(X)
        if proba.ndim == 1:
            # Binary case, skip
            continue
        signals = pd.Series(
            [signal_score_from_proba(row) for row in proba],
            index=year_df["timestamp"],
        )
        prices = pd.Series(year_df["_gspc_close"].values, index=year_df["timestamp"])

        # Run simple signal backtester
        trades = backtest_signals(
            prices=prices, signals=signals, threshold=threshold,
            cost_bps=2.0, time_stop=4,
        )
        for t in trades:
            t["year"] = year
        all_trades.extend(trades)

        n = len(trades)
        n_long = sum(1 for t in trades if t["side"] == "LONG")
        n_short = sum(1 for t in trades if t["side"] == "SHORT")
        long_pnl = sum(t["pnl"] for t in trades if t["side"] == "LONG") * 100
        short_pnl = sum(t["pnl"] for t in trades if t["side"] == "SHORT") * 100
        print(f"{year:>4} | fold_{i:<7} | {n:>6} | {n_long}/{n_short:<3} | "
              f"{long_pnl:+8.2f}% | {short_pnl:+9.2f}%")

    print()
    print("=" * 70)
    print("AGGREGATE")
    print("=" * 70)
    longs = [t for t in all_trades if t["side"] == "LONG"]
    shorts = [t for t in all_trades if t["side"] == "SHORT"]
    print(f"Total trades: {len(all_trades)}  ({len(longs)} long, {len(shorts)} short)")
    print(f"Short share:  {len(shorts) / len(all_trades) * 100:.1f}%")
    print()
    if shorts:
        wins_s = [t for t in shorts if t["pnl"] > 0]
        losses_s = [t for t in shorts if t["pnl"] <= 0]
        win_rate = len(wins_s) / len(shorts)
        avg_win = sum(t["pnl"] for t in wins_s) / max(len(wins_s), 1) * 100
        avg_loss = sum(t["pnl"] for t in losses_s) / max(len(losses_s), 1) * 100
        total_short_pnl = sum(t["pnl"] for t in shorts) * 100
        print(f"Short trades:")
        print(f"  Count:      {len(shorts)}")
        print(f"  Win rate:   {win_rate*100:.1f}%  ({len(wins_s)}W / {len(losses_s)}L)")
        print(f"  Avg win:    {avg_win:+.3f}%")
        print(f"  Avg loss:   {avg_loss:+.3f}%")
        print(f"  Total PnL:  {total_short_pnl:+.2f}% (sum of per-trade returns)")
        print()
        print(f"Top 5 winning shorts:")
        for t in sorted(shorts, key=lambda x: x["pnl"], reverse=True)[:5]:
            print(f"  {t['year']} | bars {t['entry_bar']}->{t['exit_bar']} | "
                  f"{t['entry_price']:.2f} -> {t['exit_price']:.2f} | {t['pnl']*100:+.3f}%")
        print()
        print(f"Top 5 losing shorts:")
        for t in sorted(shorts, key=lambda x: x["pnl"])[:5]:
            print(f"  {t['year']} | bars {t['entry_bar']}->{t['exit_bar']} | "
                  f"{t['entry_price']:.2f} -> {t['exit_price']:.2f} | {t['pnl']*100:+.3f}%")

    if longs:
        wins_l = [t for t in longs if t["pnl"] > 0]
        total_long_pnl = sum(t["pnl"] for t in longs) * 100
        print()
        print(f"Long trades (for comparison):")
        print(f"  Count:      {len(longs)}")
        print(f"  Win rate:   {len(wins_l)/len(longs)*100:.1f}%")
        print(f"  Total PnL:  {total_long_pnl:+.2f}%")


if __name__ == "__main__":
    main()
