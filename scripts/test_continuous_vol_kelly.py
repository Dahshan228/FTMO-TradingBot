"""Continuous vol-conditional Kelly sizing — walk-forward comparison.

Test #5 (scripts/test_regime_sizing.py) tested four DISCRETE Kelly multipliers
keyed off the regime classifier's 4 buckets — none beat the regime-gated
baseline. This script tests CONTINUOUS multipliers driven by a real-valued
vol signal (VIX or realized ATR%): the hypothesis is that smooth scaling
captures the regime gradient (e.g. ramping size down from VIX=20 to VIX=30)
better than 4 categorical buckets.

Modes (all keep the crisis block — VIX>=35 or fail-closed regime):
  baseline_regime_gated : production behaviour, constant Kelly elsewhere.
  vix_inverse           : size *= clamp(15 / max(vix, 12), 0.3, 1.5).
  atr_inverse           : size *= clamp(0.01 / max(atr/close, 0.003), 0.3, 1.5).
  smooth_regime         : size *= trend_up_strength * vix_calm where
                            trend_up_strength = clamp((sma_ratio-0.98)/0.04, 0, 1)
                            vix_calm          = clamp((25 - vix) / 10, 0, 1).

All modes apply max_position_pct (=0.30) AFTER the multiplier, matching the
production cap. ``crisis`` regime entries are blocked in every variant.

Run: ``python -m scripts.test_continuous_vol_kelly``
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
from src.execution.backtest import run_backtest
from src.execution.engine import (
    ExecutionEngine,
    Position,
    TradeAction,
    TradeProposal,
)
from src.features.engine import compute_features
from src.features.labels import generate_labels
from src.features.regime import classify
from src.model.predict import signal_score_from_proba
from src.model.train import _exec_backtest_to_fold_metrics, walk_forward_splits
from src.model.run_training import _clone_config_for_backtest, _simple_atr

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)
# Pre-OOS bars trip the regime classifier's fail-closed warn loop; silence it.
logging.getLogger("src.features.regime").setLevel(logging.ERROR)

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80

PRODUCTION_DIR = Path("models_gspc_full_kelly")

FOCUS_YEARS = (2018, 2020, 2022)

MODES: tuple[str, ...] = (
    "baseline_regime_gated",
    "vix_inverse",
    "atr_inverse",
    "smooth_regime",
)


def _vix_inverse_mult(vix: float) -> float:
    """Lower VIX -> more aggressive (cap 1.5x). Crisis (>=35) blocked elsewhere."""
    if vix <= 0 or not np.isfinite(vix):
        return 1.0
    raw = 15.0 / max(vix, 12.0)
    return float(np.clip(raw, 0.3, 1.5))


def _atr_inverse_mult(atr_pct: float) -> float:
    """Lower realized vol -> more aggressive. atr_ref = 1% daily ATR."""
    if atr_pct <= 0 or not np.isfinite(atr_pct):
        return 1.0
    raw = 0.01 / max(atr_pct, 0.003)
    return float(np.clip(raw, 0.3, 1.5))


def _smooth_regime_mult(sma_ratio: float, vix: float) -> float:
    """Continuous interpolation across regime features. Crisis blocked elsewhere."""
    if not np.isfinite(sma_ratio) or not np.isfinite(vix):
        return 1.0
    trend_up_strength = float(np.clip((sma_ratio - 0.98) / 0.04, 0.0, 1.0))
    vix_calm = float(np.clip((25.0 - vix) / 10.0, 0.0, 1.0))
    return trend_up_strength * vix_calm


# Globals updated per-fold so the wrapped engine can read vix/sma context for
# the bar it's processing. Cleaner than threading state through ExecutionEngine
# kwargs which is constructed inside run_backtest.
_VIX_VALS: np.ndarray | None = None
_SMA_VALS: np.ndarray | None = None
_CURRENT_MODE: str = "baseline_regime_gated"


class VolKellyEngine(ExecutionEngine):
    """ExecutionEngine that scales the Kelly size by a per-bar continuous mult.

    Reads VIX and SMA-ratio from module-level arrays keyed on bar_idx (set by
    ``_run_one_mode`` before each fold). The base class still computes Kelly,
    enforces signal/cooldown/risk gates and the regime block; we only rescale
    ``prop.action.size`` (and the new_position size) using the mode's
    multiplier.
    """

    def _decide_entry(
        self, bar_idx, timestamp, close, signal, atr,
        *, last_trade_bar, last_trade_time, regime=None,
    ) -> Optional[TradeProposal]:
        prop = super()._decide_entry(
            bar_idx, timestamp, close, signal, atr,
            last_trade_bar=last_trade_bar, last_trade_time=last_trade_time,
            regime=regime,
        )
        if prop is None or _CURRENT_MODE == "baseline_regime_gated":
            return prop

        vix = float(_VIX_VALS[bar_idx]) if _VIX_VALS is not None else float("nan")
        sma_ratio = float(_SMA_VALS[bar_idx]) if _SMA_VALS is not None else float("nan")
        atr_pct = atr / close if close > 0 else 0.0

        if _CURRENT_MODE == "vix_inverse":
            mult = _vix_inverse_mult(vix)
        elif _CURRENT_MODE == "atr_inverse":
            mult = _atr_inverse_mult(atr_pct)
        elif _CURRENT_MODE == "smooth_regime":
            mult = _smooth_regime_mult(sma_ratio, vix)
        else:
            mult = 1.0

        if mult == 1.0:
            return prop

        new_size = prop.action.size * mult
        new_size = max(0.0, min(new_size, self._max_position_pct))
        if new_size <= 0:
            return None

        prop.action = TradeAction(
            action=prop.action.action,
            size=new_size,
            reason=prop.action.reason,
            price=prop.action.price,
        )
        if prop.new_position is not None:
            prop.new_position = Position(
                side=prop.new_position.side,
                entry_price=prop.new_position.entry_price,
                entry_bar=prop.new_position.entry_bar,
                entry_time=prop.new_position.entry_time,
                size=new_size,
                stop_state=prop.new_position.stop_state,
                qty=prop.new_position.qty,
                broker_ref=prop.new_position.broker_ref,
            )
        return prop


def _patched_run_backtest(**kwargs):
    """run_backtest variant that swaps ExecutionEngine -> VolKellyEngine."""
    import src.execution.backtest as bt_mod

    original_engine_cls = bt_mod.ExecutionEngine
    bt_mod.ExecutionEngine = VolKellyEngine
    try:
        return run_backtest(**kwargs)
    finally:
        bt_mod.ExecutionEngine = original_engine_cls


def _load_inputs(config: dict, primary_symbol: str = "^GSPC"):
    """Load bars, build features/labels, return aligned (features, labels, ohlc, atr).

    ohlc_df carries the per-bar VIX close and SMA-200 ratio so the wrapped
    engine can read them by bar_idx without re-merging on the hot path.
    """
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
    sma200 = ohlc_df["close"].rolling(200, min_periods=200).mean()
    # Forward-fill into the early bars (pre-OOS) so smooth_regime doesn't NaN
    # them; downstream sma_ratio will resolve to 1.0 (neutral) once close is
    # known.
    ohlc_df["sma200"] = sma200
    ohlc_df["sma_ratio"] = (ohlc_df["close"] / sma200).fillna(1.0)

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
    sma200 = ohlc_df["sma200"].astype(float).to_numpy()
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


def _run_one_mode(
    *, mode: str, fold_signals, fold_test_ohlc, fold_test_atr, fold_test_regimes,
    bt_cfg: dict, kelly_stats: dict,
) -> list[dict]:
    """Run all 13 folds for one mode, mutating module-level vix/sma globals per fold."""
    global _VIX_VALS, _SMA_VALS, _CURRENT_MODE
    _CURRENT_MODE = mode

    bt_section = bt_cfg.get("backtest", {}) or {}
    fold_metrics: list[dict] = []
    for signals, test_ohlc, test_atr, test_regimes in zip(
        fold_signals, fold_test_ohlc, fold_test_atr, fold_test_regimes,
    ):
        n_rows = min(len(test_ohlc), len(signals))
        signal_series = pd.Series(signals[:n_rows]).shift(1).fillna(0.0)

        # Per-fold per-bar context arrays for VolKellyEngine.
        # ``smooth_regime`` reads sma_ratio from the test slice; vix_close from
        # the same slice. atr_inverse reads atr/close inline from engine args.
        _VIX_VALS = test_ohlc["vix_close"].to_numpy()[:n_rows]
        _SMA_VALS = test_ohlc["sma_ratio"].to_numpy()[:n_rows]

        result = _patched_run_backtest(
            prices=test_ohlc.iloc[:n_rows].reset_index(drop=True),
            signals=signal_series,
            atr=test_atr.iloc[:n_rows].reset_index(drop=True),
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
            regimes=test_regimes.iloc[:n_rows].reset_index(drop=True),
        )
        m = _exec_backtest_to_fold_metrics(result)
        fold_metrics.append(m)
    return fold_metrics


def _aggregate(per_fold: list[dict]) -> dict:
    sharpes = [m["sharpe"] for m in per_fold]
    returns = [m["net_return"] for m in per_fold]
    drawdowns = [m["max_drawdown"] for m in per_fold]
    trades = sum(m["num_trades"] for m in per_fold)
    profitable = sum(1 for r in returns if r > 0)
    median_sharpe = statistics.median(sharpes)
    aggregate_return = float(np.prod([1.0 + r for r in returns]) - 1.0)
    n_years = len(per_fold)
    cagr = (1.0 + aggregate_return) ** (1.0 / max(1, n_years)) - 1.0
    live_income = cagr * INITIAL_EQUITY * LIVE_DEGRADATION * TRADER_SPLIT
    return {
        "median_sharpe": median_sharpe,
        "folds_profitable": profitable,
        "n_folds": n_years,
        "worst_drawdown": max(drawdowns) if drawdowns else 0.0,
        "aggregate_trades": trades,
        "aggregate_net_return": aggregate_return,
        "cagr": cagr,
        "live_income": live_income,
        "fold_returns": returns,
        "fold_sharpes": sharpes,
        "fold_drawdowns": drawdowns,
        "fold_trades": [m["num_trades"] for m in per_fold],
    }


def main():
    config = load_config()
    bt_cfg = _backtest_config(config)
    kelly_path = PRODUCTION_DIR / "production_sizing_stats.json"
    with open(kelly_path) as f:
        kelly_stats = json.load(f)

    print("Loading data and computing features...")
    features_df, labels, ohlc_df, atr = _load_inputs(config)

    print("Building per-bar regime labels (VIX + SPY + SMA200)...")
    regime_series_full = _build_regime_series(ohlc_df)

    stride = int(config.get("model", {}).get("walk_forward_stride", 1))
    folds = walk_forward_splits(features_df, labels, stride=stride)
    print(f"Built {len(folds)} folds (stride={stride}).")

    feature_cols = [c for c in features_df.columns if c != "timestamp"]
    ts = pd.to_datetime(features_df["timestamp"])
    valid_labels = labels.notna()

    print("Predicting fold signals via the per-fold production boosters...")
    fold_signals: list[np.ndarray] = []
    fold_test_ohlc: list[pd.DataFrame] = []
    fold_test_atr: list[pd.Series] = []
    fold_test_regimes: list[pd.Series] = []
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
        fold_signals.append(signals)
        fold_test_ohlc.append(test_ohlc.iloc[:n_rows].reset_index(drop=True))
        fold_test_atr.append(test_atr.iloc[:n_rows].reset_index(drop=True))
        fold_test_regimes.append(test_regimes.iloc[:n_rows].reset_index(drop=True))

    print("Running each sizing mode through the same execution path...")
    per_mode_folds: dict[str, list[dict]] = {}
    aggregates: dict[str, dict] = {}
    for mode in MODES:
        print(f"  mode={mode}...")
        per_fold = _run_one_mode(
            mode=mode,
            fold_signals=fold_signals,
            fold_test_ohlc=fold_test_ohlc,
            fold_test_atr=fold_test_atr,
            fold_test_regimes=fold_test_regimes,
            bt_cfg=bt_cfg,
            kelly_stats=kelly_stats,
        )
        per_mode_folds[mode] = per_fold
        aggregates[mode] = _aggregate(per_fold)

    # ---- Per-fold table for each metric ----
    for table_kind in ("net_return", "sharpe", "max_drawdown", "num_trades"):
        print()
        print(f"Per-fold {table_kind} by mode:")
        print(
            f"{'year':<6} "
            + " ".join(f"{m:>22}" for m in MODES)
        )
        for fi, fold in enumerate(folds):
            row = f"{fold['test_year']:<6} "
            cells = []
            for m in MODES:
                v = per_mode_folds[m][fi][table_kind]
                if table_kind == "num_trades":
                    cells.append(f"{int(v):>22d}")
                elif table_kind == "sharpe":
                    cells.append(f"{v:>22.3f}")
                else:
                    cells.append(f"{v:>22.2%}")
            row += " ".join(cells)
            print(row)

    # ---- Aggregate comparison ----
    print()
    print("=" * 110)
    print("MODE COMPARISON  (^GSPC walk-forward, 13 yearly folds, 2013-2025)")
    print("=" * 110)
    header = (
        f"{'mode':<24} {'med Sharpe':>11} {'profitable':>11} "
        f"{'worst DD':>9} {'trades':>7} {'agg ret':>9} "
        f"{'CAGR':>8} {'live $/yr':>11}"
    )
    print(header)
    print("-" * 110)
    for mode in MODES:
        r = aggregates[mode]
        print(
            f"{mode:<24} "
            f"{r['median_sharpe']:>11.3f} "
            f"{r['folds_profitable']:>5}/{r['n_folds']:<5} "
            f"{r['worst_drawdown']:>8.2%} "
            f"{r['aggregate_trades']:>7} "
            f"{r['aggregate_net_return']:>8.2%} "
            f"{r['cagr']:>7.2%} "
            f"{r['live_income']:>10.0f}"
        )
    print("=" * 110)

    # ---- Focus on 2018, 2020, 2022 ----
    print()
    print("=" * 110)
    print(f"FOCUS YEARS {FOCUS_YEARS}: per-fold net_return, max_DD, trades")
    print("=" * 110)
    print(f"{'year':<6} {'mode':<24} {'net_return':>12} {'max_DD':>10} {'trades':>8}")
    print("-" * 110)
    for fi, fold in enumerate(folds):
        if fold["test_year"] not in FOCUS_YEARS:
            continue
        for mode in MODES:
            m = per_mode_folds[mode][fi]
            print(
                f"{fold['test_year']:<6} {mode:<24} "
                f"{m['net_return']:>11.2%} "
                f"{m['max_drawdown']:>9.2%} "
                f"{m['num_trades']:>8d}"
            )
        print()

    # ---- Verdict ----
    base = aggregates["baseline_regime_gated"]
    base_income = base["live_income"]
    base_sharpe = base["median_sharpe"]
    base_worst_dd = base["worst_drawdown"]
    print("=" * 110)
    print("VERDICT — beats baseline_regime_gated by >5% live $/yr")
    print(f"          AND keeps median Sharpe within 0.05 of baseline ({base_sharpe:.3f})")
    print(f"          AND keeps worst-fold DD <= baseline ({base_worst_dd:.2%})")
    print("=" * 110)
    print(f"{'mode':<24} {'d income $':>11} {'d income %':>11} {'d Sharpe':>10} {'d worst DD':>11} {'meets':>7}")
    print("-" * 110)
    for mode in MODES:
        if mode == "baseline_regime_gated":
            continue
        a = aggregates[mode]
        d_income = a["live_income"] - base_income
        d_income_pct = d_income / base_income if base_income != 0 else float("nan")
        d_sharpe = a["median_sharpe"] - base_sharpe
        d_worst_dd = a["worst_drawdown"] - base_worst_dd

        meets_income = d_income_pct > 0.05
        meets_sharpe = abs(d_sharpe) <= 0.05
        meets_dd = d_worst_dd <= 0.0
        meets_all = meets_income and meets_sharpe and meets_dd

        print(
            f"{mode:<24} "
            f"{d_income:>+10.0f} "
            f"{d_income_pct:>+10.1%} "
            f"{d_sharpe:>+9.3f} "
            f"{d_worst_dd:>+10.2%} "
            f"{'YES' if meets_all else 'no':>7}"
        )

    print()
    print("Path: scripts/test_continuous_vol_kelly.py")


if __name__ == "__main__":
    main()
