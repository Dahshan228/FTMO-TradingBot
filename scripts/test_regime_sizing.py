"""Compare equity-bot Kelly sizing modes conditioned on market regime.

Runs the same 13-fold ^GSPC walk-forward used for the production model with
four regime-conditional sizing variants. The hypothesis: scaling Kelly DOWN
in non-trend_up regimes (chop and trend_down) might cut the 2020 COVID and
2022 bear losses without sacrificing trend_up year income — because the
2020/2022 losses were driven by systemic conviction failures (model bullish
all year while the market mean-reverted), not by random underperformance.

Modes:
    baseline             : full Kelly in all non-crisis regimes (status quo)
    half_in_nontrend     : 1.0x Kelly in trend_up, 0.5x in chop+trend_down
    quarter_in_nontrend  : 1.0x Kelly in trend_up, 0.25x in chop+trend_down
    block_nontrend       : 1.0x Kelly in trend_up, 0.0x in chop+trend_down
                           (the most aggressive defensive variant)

In all modes ``crisis`` regime continues to block entries entirely, matching
production. Only the trend_down/chop multipliers vary across modes.

Run: ``python -m scripts.test_regime_sizing``
"""
from __future__ import annotations

import json
import logging
import statistics
from collections import Counter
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
# The first 200 daily bars have no SMA200 reference, so the regime classifier
# fires its fail-closed warning for each of them. Those bars are decades before
# the earliest OOS fold (2013), so silencing the spam keeps the actual report
# legible.
logging.getLogger("src.features.regime").setLevel(logging.ERROR)

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80

PRODUCTION_DIR = Path("models_gspc_full_kelly")

GOOD_YEARS = (2014, 2019, 2021, 2023, 2024, 2025)
BAD_YEARS = (2020, 2022)

MODES: tuple[str, ...] = (
    "no_regime_gate",
    "baseline",
    "half_in_nontrend",
    "quarter_in_nontrend",
    "block_nontrend",
)

# Multiplier on Kelly size per regime per mode. trend_up always 1.0; crisis
# always 0.0 in scaled modes (entries already blocked by the engine's
# regime_blocks gate, but we keep this here so the contract is explicit).
# ``no_regime_gate`` corresponds to running with regimes=None — the engine's
# crisis gate is bypassed entirely, reproducing the production fold_metrics.json
# numbers so we can attribute changes to (a) crisis gating vs (b) non-trend
# scaling separately.
MODE_MULTIPLIERS: dict[str, dict[str, float]] = {
    "no_regime_gate":      {"trend_up": 1.0, "trend_down": 1.0,  "chop": 1.0,  "crisis": 1.0},
    "baseline":            {"trend_up": 1.0, "trend_down": 1.0,  "chop": 1.0,  "crisis": 0.0},
    "half_in_nontrend":    {"trend_up": 1.0, "trend_down": 0.5,  "chop": 0.5,  "crisis": 0.0},
    "quarter_in_nontrend": {"trend_up": 1.0, "trend_down": 0.25, "chop": 0.25, "crisis": 0.0},
    "block_nontrend":      {"trend_up": 1.0, "trend_down": 0.0,  "chop": 0.0,  "crisis": 0.0},
}


class RegimeSizedEngine(ExecutionEngine):
    """ExecutionEngine that scales Kelly size by current regime label.

    The base ``_decide_entry`` already accepts a ``regime`` argument and runs
    Kelly sizing internally. We call it, then rescale ``prop.action.size``
    (and the new_position size) by the per-regime multiplier for this mode.
    Crisis is still blocked by the engine's existing regime_blocks gate.
    """

    def __init__(
        self,
        config: dict,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        *,
        daily_bar_mode: bool = False,
        mode: str = "baseline",
    ) -> None:
        super().__init__(
            config, win_rate=win_rate, avg_win=avg_win, avg_loss=avg_loss,
            daily_bar_mode=daily_bar_mode,
        )
        if mode not in MODE_MULTIPLIERS:
            raise ValueError(f"unknown mode: {mode}")
        self._mode = mode
        self._mults = MODE_MULTIPLIERS[mode]

    def _decide_entry(
        self, bar_idx, timestamp, close, signal, atr,
        *, last_trade_bar, last_trade_time, regime=None,
    ) -> Optional[TradeProposal]:
        prop = super()._decide_entry(
            bar_idx, timestamp, close, signal, atr,
            last_trade_bar=last_trade_bar, last_trade_time=last_trade_time,
            regime=regime,
        )
        if prop is None or self._mode == "baseline":
            return prop

        # Default to 1.0 if the regime label is missing or unrecognized so
        # that data outages fall back to baseline behaviour rather than
        # silently zeroing entries.
        mult = self._mults.get(regime, 1.0) if regime else 1.0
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


def _patched_run_backtest(*, mode: str, **kwargs):
    """run_backtest variant that swaps in RegimeSizedEngine for the current mode."""
    import src.execution.backtest as bt_mod

    original_engine_cls = bt_mod.ExecutionEngine

    class _Wrapped(RegimeSizedEngine):
        def __init__(self, *a, **kw):
            super().__init__(*a, mode=mode, **kw)

    bt_mod.ExecutionEngine = _Wrapped
    try:
        return run_backtest(**kwargs)
    finally:
        bt_mod.ExecutionEngine = original_engine_cls


def _load_inputs(config: dict, primary_symbol: str = "^GSPC"):
    """Load bars, build features/labels, return aligned (features, labels, ohlc, atr, vix_close).

    The vix_close series is row-aligned with ohlc_df so the regime classifier
    has a same-bar VIX read for each ^GSPC bar.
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

    # Align VIX close to GSPC bar timestamps. Forward-fill protects against
    # VIX holiday gaps (a GSPC bar with no same-day VIX would otherwise drop
    # to NaN and force the classifier into its fail-closed crisis fallback).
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
    """Per-bar regime label for a daily OHLC slice. Uses 200-day SMA on close.

    The first 199 bars have no SMA200 reference, so the classifier hits its
    fail-closed branch and labels them "crisis" — but those bars are also
    pre-OOS in every fold (the earliest fold tests 2013, by which time
    decades of GSPC history have produced a stable SMA), so they don't
    affect the per-fold output.
    """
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
    *, mode: str, fold_signals, fold_test_ohlc, fold_test_atr, fold_test_regimes,
    bt_cfg: dict, kelly_stats: dict,
) -> list[dict]:
    bt_section = bt_cfg.get("backtest", {}) or {}
    fold_metrics: list[dict] = []
    # ``no_regime_gate`` reproduces the production fold_metrics.json baseline:
    # regimes=None disables the engine's crisis gate AND the size-scaling has
    # no effect (multipliers are all 1.0). Useful for attributing changes
    # between "crisis gate alone" and "crisis gate + non-trend scaling".
    pass_regimes = mode != "no_regime_gate"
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
            regimes=test_regimes.iloc[:n_rows].reset_index(drop=True) if pass_regimes else None,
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


def _years_subset(per_fold: list[dict], folds, year_set) -> dict:
    """Aggregate stats restricted to a subset of OOS years."""
    rets = [m["net_return"] for m, f in zip(per_fold, folds) if f["test_year"] in year_set]
    if not rets:
        return {"compounded": 0.0, "sum": 0.0}
    return {
        "compounded": float(np.prod([1.0 + r for r in rets]) - 1.0),
        "sum": float(sum(rets)),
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
    fold_regime_dist: list[Counter] = []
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
        fold_regime_dist.append(Counter(test_regimes.iloc[:n_rows].tolist()))

    print("Running each sizing mode through the same execution path...")
    per_mode_folds: dict[str, list[dict]] = {}
    aggregates: dict[str, dict] = {}
    for mode in MODES:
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

    # ---- Regime distribution per year ----
    print()
    print("=" * 96)
    print("REGIME DISTRIBUTION PER OOS YEAR (bars per regime)")
    print("=" * 96)
    print(f"{'year':<6} {'bars':>5} {'trend_up':>10} {'chop':>10} {'trend_down':>12} {'crisis':>9}")
    print("-" * 96)
    for fold, dist in zip(folds, fold_regime_dist):
        total = sum(dist.values())
        tu = dist.get("trend_up", 0)
        ch = dist.get("chop", 0)
        td = dist.get("trend_down", 0)
        cr = dist.get("crisis", 0)
        print(
            f"{fold['test_year']:<6} {total:>5} "
            f"{tu:>5} ({tu/max(1,total):>4.0%}) "
            f"{ch:>5} ({ch/max(1,total):>4.0%}) "
            f"{td:>5} ({td/max(1,total):>5.0%}) "
            f"{cr:>4} ({cr/max(1,total):>4.0%})"
        )

    # ---- Aggregate comparison ----
    print()
    print("=" * 96)
    print("MODE COMPARISON  (^GSPC walk-forward, 13 yearly folds, 2013-2025)")
    print("=" * 96)
    header = (
        f"{'mode':<22} {'med Sharpe':>11} {'profitable':>11} "
        f"{'worst DD':>9} {'trades':>7} {'agg ret':>9} "
        f"{'CAGR':>8} {'live $/yr':>11}"
    )
    print(header)
    print("-" * 96)
    for mode in MODES:
        r = aggregates[mode]
        print(
            f"{mode:<22} "
            f"{r['median_sharpe']:>11.3f} "
            f"{r['folds_profitable']:>5}/{r['n_folds']:<5} "
            f"{r['worst_drawdown']:>8.2%} "
            f"{r['aggregate_trades']:>7} "
            f"{r['aggregate_net_return']:>8.2%} "
            f"{r['cagr']:>7.2%} "
            f"{r['live_income']:>10.0f}"
        )
    print("=" * 96)

    # ---- Per-fold table for each mode ----
    for table_kind in ("net_return", "sharpe", "num_trades"):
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

    # ---- Good/bad year cumulative impact ----
    print()
    print("=" * 96)
    print("GOOD vs BAD YEAR IMPACT (compounded net_return, additive sums)")
    print(f"  good = {GOOD_YEARS}")
    print(f"  bad  = {BAD_YEARS}")
    print("=" * 96)
    print(
        f"{'mode':<22} "
        f"{'good cmpd':>11} {'good sum':>11} "
        f"{'bad cmpd':>11} {'bad sum':>11}"
    )
    print("-" * 96)
    for mode in MODES:
        good = _years_subset(per_mode_folds[mode], folds, set(GOOD_YEARS))
        bad = _years_subset(per_mode_folds[mode], folds, set(BAD_YEARS))
        print(
            f"{mode:<22} "
            f"{good['compounded']:>10.2%} "
            f"{good['sum']:>10.2%} "
            f"{bad['compounded']:>10.2%} "
            f"{bad['sum']:>10.2%}"
        )

    # ---- Verdict (criteria from the task) ----
    # Two baselines are evaluated:
    #   * ``no_regime_gate`` matches production fold_metrics.json (no per-bar
    #     regime feed, so engine never blocks on crisis). This is the baseline
    #     the task hypothesis was framed against (2020 -3.48%, 2022 -3.36%).
    #   * ``baseline`` matches live behavior (crisis blocked) and is what
    #     comparison modes also share. We score scaling modes against it.
    print()
    print("=" * 96)
    print("VERDICT — criteria")
    print("  A. reduces 2020+2022 combined LOSSES by >25%")
    print("  B. preserves >85% of GOOD-year compounded income")
    print("  C. improves median Sharpe OR keeps it within 0.05 of baseline")
    print("=" * 96)

    for ref in ("no_regime_gate", "baseline"):
        base = aggregates[ref]
        base_bad = _years_subset(per_mode_folds[ref], folds, set(BAD_YEARS))
        base_good = _years_subset(per_mode_folds[ref], folds, set(GOOD_YEARS))
        base_bad_loss = abs(min(base_bad["compounded"], 0.0))
        base_good_inc = max(base_good["compounded"], 0.0)
        base_sharpe = base["median_sharpe"]

        print()
        print(
            f"vs {ref}: bad cmpd = {base_bad['compounded']:>+.2%} "
            f"(loss={base_bad_loss:.2%}), good cmpd = {base_good['compounded']:.2%}, "
            f"med Sharpe = {base_sharpe:.3f}"
        )
        print(
            f"{'mode':<22} {'A reduce loss':>16} {'B keep good':>14} {'C dSharpe':>14} {'meets all':>11}"
        )
        print("-" * 96)
        for mode in MODES:
            if mode == ref:
                continue
            bad = _years_subset(per_mode_folds[mode], folds, set(BAD_YEARS))
            good = _years_subset(per_mode_folds[mode], folds, set(GOOD_YEARS))
            bad_loss = abs(min(bad["compounded"], 0.0))
            sharpe = aggregates[mode]["median_sharpe"]

            if base_bad_loss > 0:
                loss_red = (base_bad_loss - bad_loss) / base_bad_loss
            else:
                loss_red = float("nan")
            meets_a = (loss_red == loss_red) and loss_red > 0.25

            if base_good_inc > 0:
                keep_good = good["compounded"] / base_good["compounded"]
            else:
                keep_good = 1.0
            meets_b = keep_good > 0.85

            d_sharpe = sharpe - base_sharpe
            meets_c = (d_sharpe >= 0.0) or (abs(d_sharpe) <= 0.05)

            meets_all = meets_a and meets_b and meets_c

            loss_str = f"{loss_red:>+12.1%}" if loss_red == loss_red else f"{'n/a':>13}"
            print(
                f"{mode:<22} "
                f"{loss_str} {'OK' if meets_a else 'no':>3} "
                f"{keep_good:>10.1%} {'OK' if meets_b else 'no':>3} "
                f"{d_sharpe:>+11.3f} {'OK' if meets_c else 'no':>3} "
                f"{'YES' if meets_all else 'no':>11}"
            )

    print()
    print("Path: scripts/test_regime_sizing.py")


if __name__ == "__main__":
    main()
