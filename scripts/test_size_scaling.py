"""Compare equity-bot Kelly sizing modes via walk-forward backtest.

Runs the same 13-fold ^GSPC walk-forward used for the production model with
three sizing variants: the current constant-Kelly baseline, a linear scaling
that ramps from 0 at the entry threshold to full Kelly at |score|=1, and a
cap-at-0.3 score-proportional rule. All three reuse the production model
artefacts (booster + signal_threshold + execution params + Kelly stats) so
ONLY the sizing rule varies between runs.

Run: python -m scripts.test_size_scaling
"""
from __future__ import annotations

import copy
import json
import logging
import statistics
from datetime import datetime
from pathlib import Path
from typing import Optional

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import load_config
from src.data.database import Database
from src.execution.backtest import run_backtest
from src.execution.engine import ExecutionEngine, Position, TradeAction, TradeProposal
from src.execution.sizing import kelly_size
from src.execution.stops import StopState
from src.features.engine import compute_features
from src.features.labels import generate_labels
from src.model.predict import signal_score_from_proba
from src.model.train import _exec_backtest_to_fold_metrics, walk_forward_splits
from src.model.run_training import _clone_config_for_backtest, _simple_atr

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80

PRODUCTION_DIR = Path("models_gspc_full_kelly")


class ScoreScaledEngine(ExecutionEngine):
    """ExecutionEngine variant that scales Kelly size by |signal score|.

    Two modes are supported via ``size_mode``:
      * ``linear``: size = kelly * (|score| - threshold) / (1 - threshold)
      * ``score_prop``: size = kelly * min(1.0, |score| / 0.3)
      * ``baseline``: equivalent to vanilla ExecutionEngine (no scaling)

    The size is clamped to [0, max_position_pct] in all modes.
    """

    def __init__(
        self, config: dict, win_rate: float, avg_win: float, avg_loss: float,
        *, daily_bar_mode: bool = False, size_mode: str = "baseline",
    ) -> None:
        super().__init__(
            config, win_rate=win_rate, avg_win=avg_win, avg_loss=avg_loss,
            daily_bar_mode=daily_bar_mode,
        )
        if size_mode not in ("baseline", "linear", "score_prop"):
            raise ValueError(f"unknown size_mode: {size_mode}")
        self._size_mode = size_mode

    def _scaled_size(self, raw_kelly: float, signal: float, close: float, atr: float) -> float:
        if self._size_mode == "baseline":
            return raw_kelly
        s = abs(float(signal))
        thr = self._effective_signal_threshold(close, atr)
        if self._size_mode == "linear":
            denom = 1.0 - thr
            if denom <= 0:
                return 0.0
            mult = max(0.0, min(1.0, (s - thr) / denom))
        else:  # score_prop
            mult = min(1.0, s / 0.3)
        scaled = raw_kelly * mult
        return min(max(scaled, 0.0), self._max_position_pct)

    def _decide_entry(
        self, bar_idx, timestamp, close, signal, atr,
        *, last_trade_bar, last_trade_time, regime=None,
    ) -> Optional[TradeProposal]:
        prop = super()._decide_entry(
            bar_idx, timestamp, close, signal, atr,
            last_trade_bar=last_trade_bar, last_trade_time=last_trade_time,
            regime=regime,
        )
        if prop is None or self._size_mode == "baseline":
            return prop
        raw_size = prop.action.size
        new_size = self._scaled_size(raw_size, signal, close, atr)
        if new_size <= 0:
            return None
        prop.action = TradeAction(
            action=prop.action.action, size=new_size,
            reason=prop.action.reason, price=prop.action.price,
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


def _patched_run_backtest(*, size_mode: str, **kwargs):
    """run_backtest variant that swaps in ScoreScaledEngine."""
    import src.execution.backtest as bt_mod

    original_engine_cls = bt_mod.ExecutionEngine

    class _Wrapped(ScoreScaledEngine):
        def __init__(self, *a, **kw):
            super().__init__(*a, size_mode=size_mode, **kw)

    bt_mod.ExecutionEngine = _Wrapped
    try:
        return run_backtest(**kwargs)
    finally:
        bt_mod.ExecutionEngine = original_engine_cls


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

    ohlc_df = spy_bars.reset_index(drop=True)[["timestamp", "open", "high", "low", "close", "volume"]]
    atr = _simple_atr(spy_bars, window=14).reset_index(drop=True)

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


def _backtest_config(config: dict) -> dict:
    """Apply production_*.json overrides on top of the daily-bar-cloned config."""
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
    *, mode: str, fold_models, fold_signals, fold_test_ohlc, fold_test_atr,
    bt_cfg: dict, kelly_stats: dict,
) -> list[dict]:
    """Reuse precomputed signals/models — just rerun the execution backtests."""
    bt_section = bt_cfg.get("backtest", {}) or {}
    fold_metrics: list[dict] = []
    for i, (signals, test_ohlc, test_atr) in enumerate(
        zip(fold_signals, fold_test_ohlc, fold_test_atr)
    ):
        n_rows = min(len(test_ohlc), len(signals))
        signal_series = pd.Series(signals[:n_rows]).shift(1).fillna(0.0)
        result = _patched_run_backtest(
            size_mode=mode,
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
    }


def main():
    config = load_config()
    bt_cfg = _backtest_config(config)
    kelly_path = PRODUCTION_DIR / "production_sizing_stats.json"
    with open(kelly_path) as f:
        kelly_stats = json.load(f)

    print("Loading data and computing features...")
    features_df, labels, ohlc_df, atr = _load_inputs(config)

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
    for i, fold in enumerate(folds):
        booster_path = PRODUCTION_DIR / f"fold_{i+1}.lgb"
        booster = lgb.Booster(model_file=str(booster_path))
        proba = booster.predict(fold["X_test"][feature_cols])
        signals = np.array([signal_score_from_proba(row) for row in proba])
        test_mask = (ts.dt.year == fold["test_year"]) & valid_labels
        test_ohlc = ohlc_df.loc[test_mask].reset_index(drop=True)
        test_atr = atr.loc[test_mask].reset_index(drop=True)
        n_rows = min(len(test_ohlc), len(signals))
        fold_signals.append(signals)
        fold_test_ohlc.append(test_ohlc.iloc[:n_rows].reset_index(drop=True))
        fold_test_atr.append(test_atr.iloc[:n_rows].reset_index(drop=True))

    print("Running each sizing mode through the same execution path...")
    results: dict[str, dict] = {}
    per_mode_folds: dict[str, list[dict]] = {}
    for mode in ("baseline", "linear", "score_prop"):
        per_fold = _run_one_mode(
            mode=mode,
            fold_models=None,
            fold_signals=fold_signals,
            fold_test_ohlc=fold_test_ohlc,
            fold_test_atr=fold_test_atr,
            bt_cfg=bt_cfg,
            kelly_stats=kelly_stats,
        )
        per_mode_folds[mode] = per_fold
        results[mode] = _aggregate(per_fold)

    print()
    print("=" * 96)
    print("SIZING MODE COMPARISON  (^GSPC walk-forward, 13 yearly folds, 2013-2025)")
    print("=" * 96)
    header = (
        f"{'mode':<12} {'med Sharpe':>11} {'profitable':>11} "
        f"{'worst DD':>9} {'trades':>7} {'agg ret':>9} "
        f"{'CAGR':>8} {'live $/yr':>11}"
    )
    print(header)
    print("-" * 96)
    for mode in ("baseline", "linear", "score_prop"):
        r = results[mode]
        print(
            f"{mode:<12} "
            f"{r['median_sharpe']:>11.3f} "
            f"{r['folds_profitable']:>5}/{r['n_folds']:<5} "
            f"{r['worst_drawdown']:>8.2%} "
            f"{r['aggregate_trades']:>7} "
            f"{r['aggregate_net_return']:>8.2%} "
            f"{r['cagr']:>7.2%} "
            f"{r['live_income']:>10.0f}"
        )
    print("=" * 96)

    print()
    print("Per-fold Sharpe by mode:")
    print(
        f"{'year':<6} "
        + " ".join(f"{m:>14}" for m in ("baseline", "linear", "score_prop"))
    )
    for fi, fold in enumerate(folds):
        row = f"{fold['test_year']:<6} "
        row += " ".join(
            f"{per_mode_folds[m][fi]['sharpe']:>14.3f}"
            for m in ("baseline", "linear", "score_prop")
        )
        print(row)

    print()
    print("Per-fold trades by mode:")
    print(
        f"{'year':<6} "
        + " ".join(f"{m:>14}" for m in ("baseline", "linear", "score_prop"))
    )
    for fi, fold in enumerate(folds):
        row = f"{fold['test_year']:<6} "
        row += " ".join(
            f"{per_mode_folds[m][fi]['num_trades']:>14d}"
            for m in ("baseline", "linear", "score_prop")
        )
        print(row)

    print()
    base_inc = results["baseline"]["live_income"]
    base_sharpe = results["baseline"]["median_sharpe"]
    for mode in ("linear", "score_prop"):
        d_inc = results[mode]["live_income"] - base_inc
        d_sharpe = results[mode]["median_sharpe"] - base_sharpe
        d_inc_pct = (d_inc / base_inc * 100.0) if base_inc != 0 else float("nan")
        print(
            f"{mode:>12} vs baseline: dSharpe={d_sharpe:+.3f}, "
            f"dLive=${d_inc:+,.0f}/yr ({d_inc_pct:+.1f}%)"
        )


if __name__ == "__main__":
    main()
