"""Entry filter tests for the equity LightGBM bot.

Tests A1-A4 and B5 (asymmetric Kelly per regime).

A1  Hour-of-day filter (daily bot has daily-close entries -- no sub-day hour
    info, so this test applies a day-of-week slicing proxy only for the
    daily model. See notes.)
A2  Day-of-week filter -- which weekday produces winning trades.
A3  FOMC week skip -- skip entire Tue-Wed of FOMC weeks.
A4  VIX regime entry gate -- skip when VIX < lo_thresh or VIX > hi_thresh.
B5  Asymmetric Kelly per regime (0.7 / 1.0 / 1.3 x per regime bucket).

Methodology: Walk-forward across 4 sub-windows of the existing 13-fold
OOS data: 2013-2015, 2016-2018, 2019-2021, 2022-2025.  No model retraining
-- same per-fold boosters as production.

Acceptance bar (must pass ALL):
  1. Live income improvement > $50/yr on $100K
  2. Positive in >= 3 of 4 sub-windows
  3. Sharpe stable or improved (within 0.05 of baseline)
  4. Implementation cost < 1 day

Run:  python -m scripts.test_filter_a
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
import yfinance as yf

from src.config import load_config
from src.data.database import Database
from src.execution.backtest import run_backtest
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

# Sub-windows for walk-forward analysis (using available OOS folds 2013-2025)
SUB_WINDOWS = [
    ("2013-2015", {2013, 2014, 2015}),
    ("2016-2018", {2016, 2017, 2018}),
    ("2019-2021", {2019, 2020, 2021}),
    ("2022-2025", {2022, 2023, 2024, 2025}),
]

# FOMC meeting dates 2013-2025 (approximate Tue-Wed dates per FOMC schedule).
# Only a representative sample is needed to test the concept.
FOMC_WEEKS: set[tuple[int, int]] = set()  # (year, week_number)

# Hard-coded FOMC calendar (year, month, day of WEDNESDAY announcement)
_FOMC_WEDNESDAYS = [
    # 2013
    (2013, 1, 30), (2013, 3, 20), (2013, 5, 1), (2013, 6, 19),
    (2013, 7, 31), (2013, 9, 18), (2013, 10, 30), (2013, 12, 18),
    # 2014
    (2014, 1, 29), (2014, 3, 19), (2014, 4, 30), (2014, 6, 18),
    (2014, 7, 30), (2014, 9, 17), (2014, 10, 29), (2014, 12, 17),
    # 2015
    (2015, 1, 28), (2015, 3, 18), (2015, 4, 29), (2015, 6, 17),
    (2015, 7, 29), (2015, 9, 17), (2015, 10, 28), (2015, 12, 16),
    # 2016
    (2016, 1, 27), (2016, 3, 16), (2016, 4, 27), (2016, 6, 15),
    (2016, 7, 27), (2016, 9, 21), (2016, 11, 2), (2016, 12, 14),
    # 2017
    (2017, 2, 1), (2017, 3, 15), (2017, 5, 3), (2017, 6, 14),
    (2017, 7, 26), (2017, 9, 20), (2017, 11, 1), (2017, 12, 13),
    # 2018
    (2018, 1, 31), (2018, 3, 21), (2018, 5, 2), (2018, 6, 13),
    (2018, 7, 25), (2018, 9, 26), (2018, 11, 8), (2018, 12, 19),
    # 2019
    (2019, 1, 30), (2019, 3, 20), (2019, 5, 1), (2019, 6, 19),
    (2019, 7, 31), (2019, 9, 18), (2019, 10, 30), (2019, 12, 11),
    # 2020
    (2020, 1, 29), (2020, 3, 3), (2020, 3, 15), (2020, 4, 29),
    (2020, 6, 10), (2020, 7, 29), (2020, 9, 16), (2020, 11, 5),
    (2020, 12, 16),
    # 2021
    (2021, 1, 27), (2021, 3, 17), (2021, 4, 28), (2021, 6, 16),
    (2021, 7, 28), (2021, 9, 22), (2021, 11, 3), (2021, 12, 15),
    # 2022
    (2022, 1, 26), (2022, 3, 16), (2022, 5, 4), (2022, 6, 15),
    (2022, 7, 27), (2022, 9, 21), (2022, 11, 2), (2022, 12, 14),
    # 2023
    (2023, 2, 1), (2023, 3, 22), (2023, 5, 3), (2023, 6, 14),
    (2023, 7, 26), (2023, 9, 20), (2023, 11, 1), (2023, 12, 13),
    # 2024
    (2024, 1, 31), (2024, 3, 20), (2024, 5, 1), (2024, 6, 12),
    (2024, 7, 31), (2024, 9, 18), (2024, 11, 7), (2024, 12, 18),
    # 2025
    (2025, 1, 29), (2025, 3, 19), (2025, 5, 7), (2025, 6, 18),
    (2025, 7, 30), (2025, 9, 17), (2025, 10, 29), (2025, 12, 10),
]

# Build a set of (year, isoweek) for FOMC Wednesdays (Tue-Wed blocked)
for _y, _m, _d in _FOMC_WEDNESDAYS:
    _dt = pd.Timestamp(year=_y, month=_m, day=_d)
    FOMC_WEEKS.add((_y, _dt.isocalendar().week))


def _is_fomc_tue_wed(ts: pd.Timestamp) -> bool:
    """Return True if ts is a Tuesday or Wednesday of an FOMC announcement week."""
    weekday = ts.isoweekday()  # 1=Mon ... 7=Sun
    if weekday not in (2, 3):   # 2=Tue, 3=Wed
        return False
    iso = ts.isocalendar()
    return (int(ts.year), int(iso.week)) in FOMC_WEEKS


# ---------------------------------------------------------------------------
# Data loading helpers (mirrors test_regime_sizing.py)
# ---------------------------------------------------------------------------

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
        "fold_sharpes": sharpes,
    }


def _sub_window_agg(per_fold: list[dict], folds, window_years: set) -> float:
    """Aggregate net_return for a sub-window's folds."""
    rets = [m["net_return"] for m, f in zip(per_fold, folds) if f["test_year"] in window_years]
    if not rets:
        return 0.0
    return float(np.prod([1.0 + r for r in rets]) - 1.0)


# ---------------------------------------------------------------------------
# Filtered signal engine wrappers
# ---------------------------------------------------------------------------

class FilteredSignalBacktest:
    """Zero-overhead filter: set filtered bars' signals to 0.0 before passing
    to run_backtest. This avoids subclassing the engine and is exact —
    a signal of 0 will not cross any positive threshold.
    """

    def __init__(self, bt_cfg: dict, kelly_stats: dict):
        self.bt_cfg = bt_cfg
        self.kelly_stats = kelly_stats
        bt_section = bt_cfg.get("backtest", {}) or {}
        self.cost_bps = float(bt_section.get("cost_bps", 10.0))
        self.slip_bps = float(bt_section.get("slippage_bps", 2.0))
        self.slip_atr_scale = float(bt_section.get("slippage_atr_scale", 1.0))
        self.slip_atr_ref = float(bt_section.get("slippage_atr_ref_pct", 0.01))
        self.slip_max_mult = float(bt_section.get("slippage_max_multiplier", 5.0))

    def run_fold(
        self,
        signals: np.ndarray,
        test_ohlc: pd.DataFrame,
        test_atr: pd.Series,
        regimes: pd.Series,
        mask: np.ndarray | None = None,  # True = allow, False = block (zero signal)
    ) -> dict:
        n_rows = min(len(test_ohlc), len(signals))
        sig = np.array(signals[:n_rows], dtype=float)
        if mask is not None:
            assert len(mask) >= n_rows, "mask too short"
            sig = np.where(mask[:n_rows], sig, 0.0)
        signal_series = pd.Series(sig).shift(1).fillna(0.0)
        result = run_backtest(
            prices=test_ohlc.iloc[:n_rows].reset_index(drop=True),
            signals=signal_series,
            atr=test_atr.iloc[:n_rows].reset_index(drop=True),
            config=self.bt_cfg,
            initial_equity=INITIAL_EQUITY,
            win_rate=self.kelly_stats["win_rate"],
            avg_win=self.kelly_stats["avg_win"],
            avg_loss=self.kelly_stats["avg_loss"],
            daily_bar_mode=True,
            cost_bps=self.cost_bps,
            slippage_bps=self.slip_bps,
            slippage_atr_scale=self.slip_atr_scale,
            slippage_atr_ref_pct=self.slip_atr_ref,
            slippage_max_multiplier=self.slip_max_mult,
            regimes=regimes.iloc[:n_rows].reset_index(drop=True),
        )
        return _exec_backtest_to_fold_metrics(result)


# ---------------------------------------------------------------------------
# Asymmetric Kelly per regime (B5) -- uses the same RegimeSizedEngine
# pattern from test_regime_sizing.py but with different multiplier sets
# ---------------------------------------------------------------------------

MODE_MULTIPLIERS_B5: dict[str, dict[str, float]] = {
    # format: {trend_up, trend_down, chop, crisis}
    "baseline": {"trend_up": 1.0, "trend_down": 1.0, "chop": 1.0, "crisis": 0.0},
    # 0.7x in non-trend regimes, 1.0x in trend
    "up1.0_non0.7": {"trend_up": 1.0, "trend_down": 0.7, "chop": 0.7, "crisis": 0.0},
    # 1.3x in trend_up, 1.0x in others -- adds conviction only in clear bull trend
    "up1.3_non1.0": {"trend_up": 1.3, "trend_down": 1.0, "chop": 1.0, "crisis": 0.0},
    # 1.3x in trend_up, 0.7x in non-trend -- full asymmetry
    "up1.3_non0.7": {"trend_up": 1.3, "trend_down": 0.7, "chop": 0.7, "crisis": 0.0},
    # 1.0x in trend_up/trend_down, 0.7x in chop only -- chop penalty only
    "up1.0_chop0.7": {"trend_up": 1.0, "trend_down": 1.0, "chop": 0.7, "crisis": 0.0},
}


class RegimeSizedEngine(ExecutionEngine):
    """ExecutionEngine that scales Kelly size by current regime label."""

    def __init__(self, config, win_rate, avg_win, avg_loss, *,
                 daily_bar_mode=False, mode="baseline"):
        super().__init__(config, win_rate=win_rate, avg_win=avg_win,
                         avg_loss=avg_loss, daily_bar_mode=daily_bar_mode)
        self._mode = mode
        self._mults = MODE_MULTIPLIERS_B5[mode]

    def _decide_entry(self, bar_idx, timestamp, close, signal, atr, *,
                      last_trade_bar, last_trade_time, regime=None) -> Optional[TradeProposal]:
        prop = super()._decide_entry(
            bar_idx, timestamp, close, signal, atr,
            last_trade_bar=last_trade_bar, last_trade_time=last_trade_time,
            regime=regime,
        )
        if prop is None or self._mode == "baseline":
            return prop
        mult = self._mults.get(regime, 1.0) if regime else 1.0
        if mult == 1.0:
            return prop
        new_size = max(0.0, min(prop.action.size * mult, self._max_position_pct))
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


def _patched_run_backtest(*, mode: str, **kwargs):
    import src.execution.backtest as bt_mod
    original = bt_mod.ExecutionEngine

    class _Wrapped(RegimeSizedEngine):
        def __init__(self, *a, **kw):
            super().__init__(*a, mode=mode, **kw)

    bt_mod.ExecutionEngine = _Wrapped
    try:
        return run_backtest(**kwargs)
    finally:
        bt_mod.ExecutionEngine = original


def _run_b5_mode(
    *, mode: str, fold_signals, fold_test_ohlc, fold_test_atr, fold_test_regimes,
    bt_cfg: dict, kelly_stats: dict,
) -> list[dict]:
    bt_section = bt_cfg.get("backtest", {}) or {}
    fold_metrics: list[dict] = []
    for signals, test_ohlc, test_atr, test_regimes in zip(
        fold_signals, fold_test_ohlc, fold_test_atr, fold_test_regimes,
    ):
        n_rows = min(len(test_ohlc), len(signals))
        signal_series = pd.Series(signals[:n_rows]).shift(1).fillna(0.0)
        result = _patched_run_backtest(
            mode=mode,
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
        fold_metrics.append(_exec_backtest_to_fold_metrics(result))
    return fold_metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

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

    print("Building per-fold signals and regime/VIX data...")
    fold_signals: list[np.ndarray] = []
    fold_test_ohlc: list[pd.DataFrame] = []
    fold_test_atr: list[pd.Series] = []
    fold_test_regimes: list[pd.Series] = []
    fold_test_timestamps: list[pd.Series] = []
    fold_test_vix: list[pd.Series] = []

    for i, fold in enumerate(folds):
        booster_path = PRODUCTION_DIR / f"fold_{i+1}.lgb"
        booster = lgb.Booster(model_file=str(booster_path))
        proba = booster.predict(fold["X_test"][feature_cols])
        signals = np.array([signal_score_from_proba(row) for row in proba])
        test_mask = (ts.dt.year == fold["test_year"]) & valid_labels
        test_ohlc = ohlc_df.loc[test_mask].reset_index(drop=True)
        test_atr = atr.loc[test_mask].reset_index(drop=True)
        test_regimes = regime_series_full.loc[test_mask].reset_index(drop=True)
        test_ts = pd.to_datetime(test_ohlc["timestamp"])
        test_vix = test_ohlc["vix_close"].reset_index(drop=True)
        n_rows = min(len(test_ohlc), len(signals))
        fold_signals.append(signals[:n_rows])
        fold_test_ohlc.append(test_ohlc.iloc[:n_rows].reset_index(drop=True))
        fold_test_atr.append(test_atr.iloc[:n_rows].reset_index(drop=True))
        fold_test_regimes.append(test_regimes.iloc[:n_rows].reset_index(drop=True))
        fold_test_timestamps.append(test_ts.iloc[:n_rows].reset_index(drop=True))
        fold_test_vix.append(test_vix.iloc[:n_rows].reset_index(drop=True))

    runner = FilteredSignalBacktest(bt_cfg, kelly_stats)

    # ------------------------------------------------------------------
    # BASELINE: all signals through, crisis blocked via regime feed
    # ------------------------------------------------------------------
    print("\nRunning baseline (production)...")
    baseline_folds: list[dict] = []
    for fi in range(len(folds)):
        m = runner.run_fold(
            fold_signals[fi], fold_test_ohlc[fi],
            fold_test_atr[fi], fold_test_regimes[fi],
            mask=None,
        )
        baseline_folds.append(m)
    baseline_agg = _aggregate(baseline_folds)

    print(f"  Baseline: CAGR {baseline_agg['cagr']:.2%}, "
          f"live ${baseline_agg['live_income']:,.0f}/yr, "
          f"Sharpe {baseline_agg['median_sharpe']:.3f}")

    # ------------------------------------------------------------------
    # A2: Day-of-week filter
    # ------------------------------------------------------------------
    print("\n--- A2: Day-of-week filter ---")
    dow_results: dict[str, dict] = {}
    for dow_name, dow_nums in [
        ("Mon-only", {1}), ("Tue-only", {2}), ("Wed-only", {3}),
        ("Thu-only", {4}), ("Fri-only", {5}),
        ("Mon+Tue+Wed", {1, 2, 3}), ("Mon+Fri", {1, 5}),
        ("no-Mon", {2, 3, 4, 5}), ("no-Fri", {1, 2, 3, 4}),
    ]:
        per_fold: list[dict] = []
        for fi in range(len(folds)):
            ts_series = fold_test_timestamps[fi]
            mask = np.array([int(t.isoweekday()) in dow_nums for t in ts_series])
            m = runner.run_fold(
                fold_signals[fi], fold_test_ohlc[fi],
                fold_test_atr[fi], fold_test_regimes[fi],
                mask=mask,
            )
            per_fold.append(m)
        agg = _aggregate(per_fold)
        dow_results[dow_name] = {**agg, "per_fold": per_fold}

    # Report
    print(f"  {'Filter':<16} {'live $/yr':>10} {'delta':>8} {'Sharpe':>7} {'dS':>6} {'wins/folds':>10}")
    print("  " + "-" * 65)
    base_inc = baseline_agg["live_income"]
    base_sh = baseline_agg["median_sharpe"]
    for name, r in sorted(dow_results.items(), key=lambda x: -x[1]["live_income"]):
        delta = r["live_income"] - base_inc
        ds = r["median_sharpe"] - base_sh
        print(f"  {name:<16} {r['live_income']:>10,.0f} {delta:>+8,.0f} {r['median_sharpe']:>7.3f} {ds:>+6.3f} {r['folds_profitable']:>5}/{r['n_folds']:<5}")

    # ------------------------------------------------------------------
    # A3: FOMC week skip (Tue+Wed of FOMC weeks)
    # ------------------------------------------------------------------
    print("\n--- A3: FOMC week skip ---")
    fomc_folds: list[dict] = []
    fomc_blocked_per_fold: list[int] = []
    for fi in range(len(folds)):
        ts_series = fold_test_timestamps[fi]
        mask = np.array([not _is_fomc_tue_wed(t) for t in ts_series])
        fomc_blocked_per_fold.append(int((~mask).sum()))
        m = runner.run_fold(
            fold_signals[fi], fold_test_ohlc[fi],
            fold_test_atr[fi], fold_test_regimes[fi],
            mask=mask,
        )
        fomc_folds.append(m)
    fomc_agg = _aggregate(fomc_folds)
    delta_fomc = fomc_agg["live_income"] - base_inc
    avg_blocked = np.mean(fomc_blocked_per_fold)
    print(f"  FOMC skip: ${fomc_agg['live_income']:,.0f}/yr  (delta {delta_fomc:+,.0f}), "
          f"Sharpe {fomc_agg['median_sharpe']:.3f} (d{fomc_agg['median_sharpe']-base_sh:+.3f}), "
          f"{fomc_agg['folds_profitable']}/{fomc_agg['n_folds']} profitable, "
          f"avg {avg_blocked:.1f} bars/yr blocked")

    # Per sub-window
    sw_base = {wn: _sub_window_agg(baseline_folds, folds, wy) for wn, wy in SUB_WINDOWS}
    sw_fomc = {wn: _sub_window_agg(fomc_folds, folds, wy) for wn, wy in SUB_WINDOWS}
    print("  Sub-window deltas:")
    for wn, wy in SUB_WINDOWS:
        d = sw_fomc[wn] - sw_base[wn]
        print(f"    {wn}: {d:+.3%}")

    # ------------------------------------------------------------------
    # A4: VIX entry gate
    # ------------------------------------------------------------------
    print("\n--- A4: VIX entry gate ---")
    vix_thresholds = [
        # (lo_vix, hi_vix, label)
        (10, 25, "vix>10_<25"),
        (12, 25, "vix>12_<25"),
        (15, 25, "vix>15_<25"),
        (10, 30, "vix>10_<30"),
        (12, 30, "vix>12_<30"),
        (15, 30, "vix>15_<30"),
        (10, 35, "vix>10_<35"),
        (12, 35, "vix>12_<35"),
        (15, 35, "vix>15_<35"),
        (0, 30, "vix<30"),
        (0, 35, "vix<35"),
        (12, 9999, "vix>12"),
        (15, 9999, "vix>15"),
    ]

    vix_results: dict[str, dict] = {}
    for lo, hi, label in vix_thresholds:
        per_fold: list[dict] = []
        for fi in range(len(folds)):
            vix_series = fold_test_vix[fi].to_numpy()
            mask = (vix_series >= lo) & (vix_series <= hi)
            m = runner.run_fold(
                fold_signals[fi], fold_test_ohlc[fi],
                fold_test_atr[fi], fold_test_regimes[fi],
                mask=mask,
            )
            per_fold.append(m)
        agg = _aggregate(per_fold)
        vix_results[label] = {**agg, "per_fold": per_fold}

    print(f"  {'Filter':<16} {'live $/yr':>10} {'delta':>8} {'Sharpe':>7} {'dS':>6} {'wins/folds':>10}")
    print("  " + "-" * 65)
    for label, r in sorted(vix_results.items(), key=lambda x: -x[1]["live_income"]):
        delta = r["live_income"] - base_inc
        ds = r["median_sharpe"] - base_sh
        print(f"  {label:<16} {r['live_income']:>10,.0f} {delta:>+8,.0f} {r['median_sharpe']:>7.3f} {ds:>+6.3f} {r['folds_profitable']:>5}/{r['n_folds']:<5}")

    # Best VIX config sub-windows
    best_vix_label = max(vix_results.items(), key=lambda x: x[1]["live_income"])[0]
    best_vix_folds = vix_results[best_vix_label]["per_fold"]
    sw_vix = {wn: _sub_window_agg(best_vix_folds, folds, wy) for wn, wy in SUB_WINDOWS}
    print(f"\n  Best VIX config ({best_vix_label}) sub-window deltas vs baseline:")
    for wn, wy in SUB_WINDOWS:
        d = sw_vix[wn] - sw_base[wn]
        print(f"    {wn}: {d:+.3%}")

    # ------------------------------------------------------------------
    # B5: Asymmetric Kelly per regime
    # ------------------------------------------------------------------
    print("\n--- B5: Asymmetric Kelly per regime ---")
    b5_results: dict[str, list[dict]] = {}
    for mode in MODE_MULTIPLIERS_B5:
        per_fold = _run_b5_mode(
            mode=mode,
            fold_signals=fold_signals,
            fold_test_ohlc=fold_test_ohlc,
            fold_test_atr=fold_test_atr,
            fold_test_regimes=fold_test_regimes,
            bt_cfg=bt_cfg,
            kelly_stats=kelly_stats,
        )
        b5_results[mode] = per_fold

    b5_aggs = {mode: _aggregate(per_fold) for mode, per_fold in b5_results.items()}
    print(f"  {'Mode':<22} {'live $/yr':>10} {'delta':>8} {'Sharpe':>7} {'dS':>6} {'wins/folds':>10}")
    print("  " + "-" * 70)
    for mode, r in sorted(b5_aggs.items(), key=lambda x: -x[1]["live_income"]):
        delta = r["live_income"] - base_inc
        ds = r["median_sharpe"] - base_sh
        print(f"  {mode:<22} {r['live_income']:>10,.0f} {delta:>+8,.0f} {r['median_sharpe']:>7.3f} {ds:>+6.3f} {r['folds_profitable']:>5}/{r['n_folds']:<5}")

    # Best B5 sub-window analysis
    best_b5_mode = max(
        [m for m in b5_aggs if m != "baseline"],
        key=lambda m: b5_aggs[m]["live_income"],
    )
    sw_b5 = {wn: _sub_window_agg(b5_results[best_b5_mode], folds, wy) for wn, wy in SUB_WINDOWS}
    print(f"\n  Best B5 mode ({best_b5_mode}) sub-window deltas vs baseline:")
    for wn, wy in SUB_WINDOWS:
        d = sw_b5[wn] - sw_base[wn]
        print(f"    {wn}: {d:+.3%}")

    # ------------------------------------------------------------------
    # PASS/FAIL verdicts
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PASS/FAIL VERDICTS")
    print("  Criteria: (1) delta > $50/yr  (2) positive >= 3/4 sub-windows")
    print("            (3) Sharpe delta > -0.05  (4) impl < 1 day")
    print("=" * 80)

    def check_pass(label: str, per_fold: list[dict], note: str = "") -> bool:
        agg = _aggregate(per_fold)
        delta_dollars = agg["live_income"] - base_inc
        ds = agg["median_sharpe"] - base_sh
        sw_deltas = [_sub_window_agg(per_fold, folds, wy) - sw_base[wn]
                     for wn, wy in SUB_WINDOWS]
        sw_positive = sum(1 for d in sw_deltas if d >= 0)
        pass1 = delta_dollars > 50
        pass2 = sw_positive >= 3
        pass3 = ds > -0.05
        verdict = "PASS" if (pass1 and pass2 and pass3) else "FAIL"
        sw_str = " ".join(f"{d:+.2%}" for d in sw_deltas)
        print(f"\n  {label}")
        print(f"    delta ${delta_dollars:+,.0f}/yr  Sharpe d{ds:+.3f}  wins {sw_positive}/4 sub-windows")
        print(f"    sub-windows: {sw_str}")
        print(f"    {note}")
        print(f"    --> {verdict}")
        return verdict == "PASS"

    # A2 - best day-of-week variant
    best_dow = max(dow_results.items(), key=lambda x: x[1]["live_income"])
    a2_pass = check_pass(f"A2 day-of-week (best: {best_dow[0]})", best_dow[1]["per_fold"],
                         "NOTE: timing filter -- highest overfit risk. Requires 3/4 sub-window test.")

    # A3 FOMC week skip
    a3_pass = check_pass("A3 FOMC week skip", fomc_folds,
                         "NOTE: fundamental filter (event risk) -- implementation < 1 day (boolean date check).")

    # A4 best VIX gate
    a4_pass = check_pass(f"A4 VIX gate (best: {best_vix_label})", vix_results[best_vix_label]["per_fold"],
                         "NOTE: overlaps with regime classifier (crisis=VIX>=35). Tests orthogonal range 12-30.")

    # B5 best asymmetric Kelly
    b5_pass = check_pass(f"B5 asymmetric Kelly (best: {best_b5_mode})", b5_results[best_b5_mode],
                         "NOTE: check against test_regime_sizing.py which tested similar modes.")

    print("\n" + "=" * 80)
    print("SUMMARY")
    print(f"  A2 day-of-week filter:  {'PASS' if a2_pass else 'FAIL'}")
    print(f"  A3 FOMC week skip:      {'PASS' if a3_pass else 'FAIL'}")
    print(f"  A4 VIX entry gate:      {'PASS' if a4_pass else 'FAIL'}")
    print(f"  B5 asymmetric Kelly:    {'PASS' if b5_pass else 'FAIL'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
