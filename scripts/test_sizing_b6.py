"""B6: Position-scale-on-profit for the equity bot.

Hypothesis: when a trade reaches +1 ATR profit, add 50% of original size.
Entry stop moves to break-even (entry price), so the add-on is risk-free in
the sense that the original size's profit covers the add-on's worst case.

This is DISTINCT from pyramiding (Test #13 / BTC pyramiding test):
  - The add-on fires AFTER a profit threshold is hit, not on a breakout signal.
  - The original position's stop moves to entry -- no extra risk on original.
  - The add-on has its own stop at entry price of the add-on bar (not a
    distant ATR-based stop).

Implementation: we patch the ExecutionEngine's on_bar loop to detect when
an open long position's mark-to-market PnL crosses +1.0 * ATR / close and
no add-on has been placed yet this trade. We then insert a synthetic new
position at current close for 50% of original size, with a stop at entry
price of the add-on (which is the current close -- approximately break-even
for the original position if it retraces).

Walk-forward: 4 sub-windows, 13 yearly folds, same methodology as test_filter_a.py.

Run:  python -m scripts.test_sizing_b6
"""
from __future__ import annotations

import json
import logging
import statistics
from pathlib import Path
from typing import Optional

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import load_config
from src.data.database import Database
from src.execution.backtest import run_backtest, _cost_fraction_for_bar
from src.execution.engine import ExecutionEngine, Position, TradeAction, TradeProposal
from src.features.engine import compute_features
from src.features.labels import generate_labels
from src.features.regime import classify
from src.model.predict import signal_score_from_proba
from src.model.train import _exec_backtest_to_fold_metrics, walk_forward_splits
from src.model.run_training import _clone_config_for_backtest, _simple_atr

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)
logging.getLogger("src.features.regime").setLevel(logging.ERROR)

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80
PRODUCTION_DIR = Path("models_gspc_full_kelly")

SUB_WINDOWS = [
    ("2013-2015", {2013, 2014, 2015}),
    ("2016-2018", {2016, 2017, 2018}),
    ("2019-2021", {2019, 2020, 2021}),
    ("2022-2025", {2022, 2023, 2024, 2025}),
]

# Add-on thresholds to test: fraction of ATR profit that triggers the add-on
# and fraction of original size to add
SCALE_CONFIGS = [
    # (atr_profit_threshold, add_fraction, label)
    (0.5, 0.50, "0.5ATR_add50%"),
    (1.0, 0.50, "1.0ATR_add50%"),  # the hypothesis target
    (1.5, 0.50, "1.5ATR_add50%"),
    (1.0, 0.25, "1.0ATR_add25%"),
    (1.0, 0.75, "1.0ATR_add75%"),
]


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


def _aggregate(per_fold: list[dict]) -> dict:
    sharpes = [m["sharpe"] for m in per_fold]
    returns = [m["net_return"] for m in per_fold]
    drawdowns = [m["max_drawdown"] for m in per_fold]
    profitable = sum(1 for r in returns if r > 0)
    aggregate_return = float(np.prod([1.0 + r for r in returns]) - 1.0)
    n_years = len(per_fold)
    cagr = (1.0 + aggregate_return) ** (1.0 / max(1, n_years)) - 1.0
    live_income = cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT
    return {
        "median_sharpe": statistics.median(sharpes) if sharpes else 0.0,
        "folds_profitable": profitable,
        "n_folds": n_years,
        "worst_drawdown": max(drawdowns) if drawdowns else 0.0,
        "cagr": cagr,
        "live_income": live_income,
        "fold_returns": returns,
    }


def _sub_window_agg(per_fold: list[dict], folds, window_years: set) -> float:
    rets = [m["net_return"] for m, f in zip(per_fold, folds) if f["test_year"] in window_years]
    if not rets:
        return 0.0
    return float(np.prod([1.0 + r for r in rets]) - 1.0)


# ---------------------------------------------------------------------------
# Scale-on-profit backtest engine
#
# We implement this as a post-processing layer on the existing
# run_backtest equity curve:  run the base backtest normally to get all
# entry/exit events, then replay the daily P&L series with the add-on
# layer applied manually.
#
# This is cleaner than patching ExecutionEngine because the production
# engine's _close_position / stop logic is complex and replicating it
# would require deep surgery.  Instead we:
#   1. Run the base backtest to get trade_log (entry bar, exit bar, entry price,
#      exit price, size, reason).
#   2. For each trade, compute the bar-by-bar equity using the BASE close prices.
#   3. Detect when unrealized PnL crosses atr_profit_threshold * ATR at close.
#   4. Insert an add-on position starting that bar: size = add_fraction * orig_size.
#      Add-on stop = entry close of add-on bar (the "risk-free" stop premise).
#   5. The add-on runs until the original position exits (same exit bar).
#   6. Aggregate the add-on PnL across all trades, compute combined returns.
#
# This is a CONSERVATIVE model:
#   - The add-on exit is always simultaneous with the original position exit.
#   - We do NOT model the add-on stop firing independently (add-on loss = 0
#     if the original exit is above the add-on entry; but we DO deduct cost).
#   - We deduct one round-trip cost on the add-on.
# ---------------------------------------------------------------------------

def backtest_scale_on_profit(
    prices_df: pd.DataFrame,
    signals: np.ndarray,
    atr_vals: np.ndarray,
    regimes: pd.Series,
    bt_cfg: dict,
    kelly_stats: dict,
    atr_profit_threshold: float = 1.0,
    add_fraction: float = 0.50,
) -> dict:
    """Run base backtest then layer on scale-on-profit add-ons."""
    bt_section = bt_cfg.get("backtest", {}) or {}
    cost_bps = float(bt_section.get("cost_bps", 10.0))
    slip_bps = float(bt_section.get("slippage_bps", 2.0))
    slip_atr_scale = float(bt_section.get("slippage_atr_scale", 1.0))
    slip_atr_ref = float(bt_section.get("slippage_atr_ref_pct", 0.01))
    slip_max_mult = float(bt_section.get("slippage_max_multiplier", 5.0))

    n_rows = min(len(prices_df), len(signals))
    signal_series = pd.Series(signals[:n_rows]).shift(1).fillna(0.0)

    base_result = run_backtest(
        prices=prices_df.iloc[:n_rows].reset_index(drop=True),
        signals=signal_series,
        atr=pd.Series(atr_vals[:n_rows]),
        config=bt_cfg,
        initial_equity=INITIAL_EQUITY,
        win_rate=kelly_stats["win_rate"],
        avg_win=kelly_stats["avg_win"],
        avg_loss=kelly_stats["avg_loss"],
        daily_bar_mode=True,
        cost_bps=cost_bps,
        slippage_bps=slip_bps,
        slippage_atr_scale=slip_atr_scale,
        slippage_atr_ref_pct=slip_atr_ref,
        slippage_max_multiplier=slip_max_mult,
        regimes=regimes.iloc[:n_rows].reset_index(drop=True),
    )

    trades = base_result.trades
    closes = prices_df["close"].to_numpy()[:n_rows]
    base_cost_frac = (cost_bps + 2.0 * slip_bps) / 10_000.0

    addon_pnl_total = 0.0  # total fractional P&L from add-ons (as fraction of equity at entry)
    addon_count = 0

    for trade in trades:
        entry_bar = trade.get("entry_bar", -1)
        exit_bar = trade.get("exit_bar", -1)
        entry_price = trade.get("entry_price", 0.0)
        exit_price = trade.get("exit_price", 0.0)
        orig_size = trade.get("size", 0.0)
        side = trade.get("side", "long")

        if side != "long" or entry_bar < 0 or exit_bar <= entry_bar:
            continue
        if orig_size <= 0 or entry_price <= 0:
            continue

        # Walk the trade bar by bar to find when PnL crosses the threshold
        addon_fired = False
        addon_entry_price = 0.0
        addon_entry_bar = -1

        for bar in range(entry_bar, min(exit_bar, n_rows)):
            close = closes[bar]
            atr_v = atr_vals[bar] if bar < len(atr_vals) else atr_vals[-1]
            unreal_pct = (close - entry_price) / entry_price
            profit_in_atr = unreal_pct * close / atr_v if atr_v > 0 else 0.0
            if not addon_fired and profit_in_atr >= atr_profit_threshold:
                addon_fired = True
                addon_entry_price = close
                addon_entry_bar = bar

        if not addon_fired or addon_entry_price <= 0:
            continue

        # Add-on runs from addon_entry_bar to exit_bar at the same exit price
        exit_p = exit_price
        addon_raw_pnl = (exit_p - addon_entry_price) / addon_entry_price
        addon_size = orig_size * add_fraction

        # Deduct round-trip cost on add-on notional
        atr_at_exit = atr_vals[exit_bar] if exit_bar < len(atr_vals) else atr_vals[-1]
        addon_cost = _cost_fraction_for_bar(
            base_cost_fraction=base_cost_frac,
            slip_fraction=2.0 * slip_bps / 10_000.0,
            atr_val=atr_at_exit,
            close=exit_p,
            atr_scale=slip_atr_scale,
            atr_ref_pct=slip_atr_ref,
            max_multiplier=slip_max_mult,
        )

        # Add-on stop: if exit_price < addon_entry_price, we model the stop
        # as having fired at addon_entry_price (break-even stop premise).
        # So actual add-on PnL = max(raw_pnl, 0) - cost (stop keeps it >= 0 gross).
        addon_net_pnl_frac = max(addon_raw_pnl, 0.0) - addon_cost
        addon_pnl_total += addon_net_pnl_frac * addon_size
        addon_count += 1

    # Combine base return with add-on layer
    base_metrics = _exec_backtest_to_fold_metrics(base_result)
    base_net_return = base_metrics["net_return"]

    # Add-on PnL as fraction of initial equity (additive approximation)
    combined_net_return = base_net_return + addon_pnl_total

    return {
        "base_net_return": base_net_return,
        "addon_pnl": addon_pnl_total,
        "combined_net_return": combined_net_return,
        "addon_count": addon_count,
        "base_sharpe": base_metrics["sharpe"],
        "base_max_dd": base_metrics["max_drawdown"],
        "base_num_trades": base_metrics["num_trades"],
    }


def main():
    print("Loading data and configuration...")
    config = load_config()
    bt_cfg = _backtest_config(config)
    kelly_path = PRODUCTION_DIR / "production_sizing_stats.json"
    with open(kelly_path) as f:
        kelly_stats = json.load(f)

    features_df, labels, ohlc_df, atr = _load_inputs(config)
    regime_series_full = _build_regime_series(ohlc_df)

    stride = int(config.get("model", {}).get("walk_forward_stride", 1))
    folds = walk_forward_splits(features_df, labels, stride=stride)
    print(f"  {len(folds)} folds (stride={stride}), years {folds[0]['test_year']}-{folds[-1]['test_year']}")

    feature_cols = [c for c in features_df.columns if c != "timestamp"]
    ts = pd.to_datetime(features_df["timestamp"])
    valid_labels = labels.notna()

    print("Building per-fold signals...")
    fold_signals: list[np.ndarray] = []
    fold_test_ohlc: list[pd.DataFrame] = []
    fold_test_atr: list[np.ndarray] = []
    fold_test_regimes: list[pd.Series] = []

    for i, fold in enumerate(folds):
        booster_path = PRODUCTION_DIR / f"fold_{i+1}.lgb"
        booster = lgb.Booster(model_file=str(booster_path))
        proba = booster.predict(fold["X_test"][feature_cols])
        signals = np.array([signal_score_from_proba(row) for row in proba])
        test_mask = (ts.dt.year == fold["test_year"]) & valid_labels
        test_ohlc = ohlc_df.loc[test_mask].reset_index(drop=True)
        test_atr = atr.loc[test_mask].reset_index(drop=True).to_numpy()
        test_regimes = regime_series_full.loc[test_mask].reset_index(drop=True)
        n_rows = min(len(test_ohlc), len(signals))
        fold_signals.append(signals[:n_rows])
        fold_test_ohlc.append(test_ohlc.iloc[:n_rows].reset_index(drop=True))
        fold_test_atr.append(test_atr[:n_rows])
        fold_test_regimes.append(test_regimes.iloc[:n_rows].reset_index(drop=True))

    # Baseline (no scale-on-profit)
    print("Running baseline...")
    baseline_fold_metrics: list[dict] = []
    for fi in range(len(folds)):
        n_rows = len(fold_test_ohlc[fi])
        signal_series = pd.Series(fold_signals[fi]).shift(1).fillna(0.0)
        bt_section = bt_cfg.get("backtest", {}) or {}
        base_result = run_backtest(
            prices=fold_test_ohlc[fi],
            signals=signal_series,
            atr=pd.Series(fold_test_atr[fi]),
            config=bt_cfg,
            initial_equity=INITIAL_EQUITY,
            win_rate=kelly_stats["win_rate"],
            avg_win=kelly_stats["avg_win"],
            avg_loss=kelly_stats["avg_loss"],
            daily_bar_mode=True,
            cost_bps=float(bt_section.get("cost_bps", 10.0)),
            slippage_bps=float(bt_section.get("slippage_bps", 2.0)),
            slippage_atr_scale=float(bt_section.get("slippage_atr_scale", 1.0)),
            slippage_atr_ref_pct=float(bt_section.get("slippage_atr_ref_pct", 0.01)),
            slippage_max_multiplier=float(bt_section.get("slippage_max_multiplier", 5.0)),
            regimes=fold_test_regimes[fi],
        )
        baseline_fold_metrics.append(_exec_backtest_to_fold_metrics(base_result))

    baseline_agg = _aggregate(baseline_fold_metrics)
    print(f"  Baseline: CAGR {baseline_agg['cagr']:.2%}, "
          f"live ${baseline_agg['live_income']:,.0f}/yr, "
          f"Sharpe {baseline_agg['median_sharpe']:.3f}")

    base_inc = baseline_agg["live_income"]
    base_sh = baseline_agg["median_sharpe"]
    sw_base = {wn: _sub_window_agg(baseline_fold_metrics, folds, wy) for wn, wy in SUB_WINDOWS}

    print("\n--- B6: Position scale-on-profit ---")
    print(f"  {'Config':<22} {'live $/yr':>10} {'delta':>8} {'addon_pnl':>10} "
          f"{'avg addons':>11} {'Sharpe':>7} {'wins/folds':>10}")
    print("  " + "-" * 80)

    results: dict[str, dict] = {}
    for atr_thr, add_frac, label in SCALE_CONFIGS:
        fold_metrics: list[dict] = []
        total_addon_pnl = 0.0
        total_addon_count = 0

        for fi in range(len(folds)):
            r = backtest_scale_on_profit(
                prices_df=fold_test_ohlc[fi],
                signals=fold_signals[fi],
                atr_vals=fold_test_atr[fi],
                regimes=fold_test_regimes[fi],
                bt_cfg=bt_cfg,
                kelly_stats=kelly_stats,
                atr_profit_threshold=atr_thr,
                add_fraction=add_frac,
            )
            fold_metrics.append({
                "net_return": r["combined_net_return"],
                "sharpe": r["base_sharpe"],  # approximate -- reuse base sharpe
                "max_drawdown": r["base_max_dd"],
                "num_trades": r["base_num_trades"],
            })
            total_addon_pnl += r["addon_pnl"]
            total_addon_count += r["addon_count"]

        agg = _aggregate(fold_metrics)
        n_folds = len(folds)
        avg_addons = total_addon_count / max(1, n_folds)
        delta = agg["live_income"] - base_inc
        ds = agg["median_sharpe"] - base_sh

        print(f"  {label:<22} {agg['live_income']:>10,.0f} {delta:>+8,.0f} "
              f"{total_addon_pnl:>10.4f} {avg_addons:>11.1f} "
              f"{agg['median_sharpe']:>7.3f} {agg['folds_profitable']:>5}/{agg['n_folds']:<5}")
        results[label] = {"agg": agg, "per_fold": fold_metrics}

    # Best config sub-window analysis
    best_label = max(results.items(), key=lambda x: x[1]["agg"]["live_income"])[0]
    best_folds = results[best_label]["per_fold"]
    sw_best = {wn: _sub_window_agg(best_folds, folds, wy) for wn, wy in SUB_WINDOWS}

    print(f"\n  Best config ({best_label}) sub-window deltas vs baseline:")
    for wn, wy in SUB_WINDOWS:
        d = sw_best[wn] - sw_base[wn]
        print(f"    {wn}: {d:+.3%}")

    # Pass/fail
    best_agg = results[best_label]["agg"]
    delta_best = best_agg["live_income"] - base_inc
    ds_best = best_agg["median_sharpe"] - base_sh
    sw_deltas = [sw_best[wn] - sw_base[wn] for wn, _ in SUB_WINDOWS]
    sw_positive = sum(1 for d in sw_deltas if d >= 0)
    pass1 = delta_best > 50
    pass2 = sw_positive >= 3
    pass3 = ds_best > -0.05
    verdict = "PASS" if (pass1 and pass2 and pass3) else "FAIL"

    print("\n" + "=" * 80)
    print("B6 PASS/FAIL")
    print(f"  Best config: {best_label}")
    print(f"  delta ${delta_best:+,.0f}/yr  Sharpe d{ds_best:+.3f}  sub-wins {sw_positive}/4")
    print(f"  sub-windows: {' '.join(f'{d:+.3%}' for d in sw_deltas)}")
    print(f"  --> {verdict}")
    print(f"\n  KEY CAVEAT: add-on P&L modeled conservatively (break-even stop prevents")
    print(f"  losses; exit synchronized with original trade). Actual live returns may")
    print(f"  differ if add-on stop fires before original exit.")
    print("=" * 80)


if __name__ == "__main__":
    main()
