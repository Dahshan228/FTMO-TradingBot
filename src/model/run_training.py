"""Full training pipeline — run from project root.

Usage:
    python -m src.model.run_training
    python -m src.model.run_training --tune --n-trials 50
"""
from __future__ import annotations

import argparse
import datetime
import json
import logging
import math
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.data.database import Database
from src.data.fetcher import fetch_ex_dividend_dates
from src.features.engine import compute_features
from src.features.labels import generate_labels, triple_barrier_labels
from src.model.train import (
    NoWalkForwardTradesError,
    aggregate_sizing_stats,
    run_walk_forward,
    run_walk_forward_exec_engine,
    save_sizing_stats,
    tune_hyperparameters,
    walk_forward_splits,
)
from src.model.shap_audit import compute_fold_shap, stability_report
from src.model.validate import run_promotion_gate, save_promotion_result

logger = logging.getLogger(__name__)


def promote_to_production(
    save_dir: str,
    fold_number: int,
    fold_models: list,
) -> dict[str, Path]:
    """Atomically copy the latest fold's artefacts to stable production paths.

    Promotion order (last replace flips the active config):
      1. production.lgb.tmp      → production.lgb
      2. production_sizing_stats.json.tmp → production_sizing_stats.json
      3. production_signal_threshold.json.tmp → production_signal_threshold.json  (if present)
      4. production_best_params.json.tmp → production_best_params.json            (if present)

    The live loop's reload-model command reads ``production.lgb`` last, so a
    partial promotion (power loss between steps 1-3) leaves the bot on the old
    model until the final replace completes. Never touch production files
    directly; always write a ``.tmp`` sibling and os.replace atomically.

    Args:
        save_dir: Directory containing per-fold artefacts (e.g. ``models/``).
        fold_number: 1-based index of the latest/best fold to promote.
        fold_models: List of trained LightGBM Boosters (indexed 0-based).

    Returns:
        Dict mapping artefact name to the Path that was promoted.
    """
    path = Path(save_dir)
    promoted: dict[str, Path] = {}
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. Model file — must exist (fold was just trained and saved).
    src_lgb = path / f"fold_{fold_number}.lgb"
    dst_lgb = path / "production.lgb"
    tmp_lgb = path / "production.lgb.tmp"
    shutil.copy2(src_lgb, tmp_lgb)
    os.replace(tmp_lgb, dst_lgb)
    promoted["model"] = dst_lgb

    # 2. Sizing stats — required for Kelly; save_sizing_stats writes this.
    src_sz = path / "sizing_stats.json"
    if src_sz.exists():
        dst_sz = path / "production_sizing_stats.json"
        tmp_sz = path / "production_sizing_stats.json.tmp"
        shutil.copy2(src_sz, tmp_sz)
        os.replace(tmp_sz, dst_sz)
        promoted["sizing_stats"] = dst_sz

    # 3. Signal threshold — optional (written by tuning step).
    src_thr = path / "signal_threshold.json"
    if src_thr.exists():
        dst_thr = path / "production_signal_threshold.json"
        tmp_thr = path / "production_signal_threshold.json.tmp"
        shutil.copy2(src_thr, tmp_thr)
        os.replace(tmp_thr, dst_thr)
        promoted["signal_threshold"] = dst_thr

    # 4. Best hyperparams — optional (written by --tune step).
    src_bp = path / "best_params.json"
    if src_bp.exists():
        dst_bp = path / "production_best_params.json"
        tmp_bp = path / "production_best_params.json.tmp"
        shutil.copy2(src_bp, tmp_bp)
        os.replace(tmp_bp, dst_bp)
        promoted["best_params"] = dst_bp

    # 5. Execution params — optional (written by --tune step). Live-unit
    # values, ready for main.py to merge into config["execution"] at startup.
    # Without this, the live engine keeps using settings.yaml defaults even
    # when training found materially better stop/profit-taking params.
    src_exec = path / "execution.json"
    if src_exec.exists():
        dst_exec = path / "production_execution.json"
        tmp_exec = path / "production_execution.json.tmp"
        shutil.copy2(src_exec, tmp_exec)
        os.replace(tmp_exec, dst_exec)
        promoted["execution"] = dst_exec

    logger.info(
        f"PROMOTED fold_{fold_number}.lgb → production.lgb at {ts} "
        f"(artefacts: {list(promoted.keys())})"
    )
    return promoted


def _clone_config_for_backtest(config: dict) -> dict:
    """Produce a config variant suited to daily-bar walk-forward backtests.

    settings.yaml carries ``time_stop_bars`` and ``cooldown_bars`` in the live
    15-min bar scale. On daily bars one bar == one trading day, so the same
    integers translate into very different real-time horizons. Without
    rescaling, the promotion gate's Kelly stats / hit rate are calibrated to a
    much slower system than what actually trades:

      * ``time_stop_bars=104`` (4 trading days live) → ~5 months daily.
      * ``cooldown_bars=8`` (2 hours live) → 8 trading days daily.
      * ``cooldown_minutes=120`` is sub-bar granularity and irrelevant on
        daily bars (gap between bars is already 1 day).

    Cooldown uses ceil() rather than round() so any non-zero live cooldown
    survives the cadence translation as at least 1 daily bar. Rounding a
    sub-day cooldown to zero removed the lockout entirely in walk-forward,
    which inflated trade count / Sharpe / Kelly inputs vs live behaviour.
    """
    import copy

    cloned = copy.deepcopy(config)
    exec_cfg = cloned.setdefault("execution", {})
    live_cfg = cloned.get("live", {}) or {}
    live_bar_min = max(1, int(live_cfg.get("bar_interval_minutes", 15)))
    live_bars_per_day = 390 // live_bar_min

    # time_stop: keep at least 1 daily bar so the time stop stays active.
    live_bars = int(exec_cfg.get("time_stop_bars", 104))
    exec_cfg["time_stop_bars"] = max(1, round(live_bars / max(1, live_bars_per_day)))

    # cooldown_bars: ceil so any non-zero live cooldown keeps a ≥1-day
    # post-exit lockout. Zero stays zero.
    if "cooldown_bars" in exec_cfg:
        live_cooldown = int(exec_cfg["cooldown_bars"])
        if live_cooldown <= 0:
            exec_cfg["cooldown_bars"] = 0
        else:
            exec_cfg["cooldown_bars"] = max(
                1, math.ceil(live_cooldown / max(1, live_bars_per_day))
            )

    # cooldown_minutes: zero out — daily bars have no minute granularity.
    if "cooldown_minutes" in exec_cfg:
        exec_cfg["cooldown_minutes"] = 0

    return cloned


def _simple_atr(bars: pd.DataFrame, window: int = 14) -> pd.Series:
    """14-bar simple ATR from OHLC bars. Returns NaN for the first `window` rows."""
    high = bars["high"]
    low = bars["low"]
    close = bars["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=window, min_periods=window).mean()


def _build_regime_series(ohlc_df: pd.DataFrame) -> pd.Series:
    """Per-bar regime labels (trend_up / trend_down / chop / crisis) for an
    OHLC slice that already carries a ``vix_close`` column.

    Mirrors what the live engine does on every tick: feed VIX + SPY close +
    SMA200 ratio into ``classify``. Without this the walk-forward backtest's
    regime gate is silently disabled and saved fold_metrics diverge from
    live behaviour.
    """
    from src.features.regime import classify

    close = ohlc_df["close"].astype(float).to_numpy()
    vix_close = ohlc_df["vix_close"].astype(float).to_numpy()
    sma200 = pd.Series(close).rolling(200, min_periods=200).mean().to_numpy()
    n = len(close)
    out = np.empty(n, dtype=object)
    for i in range(n):
        v = vix_close[i] if not math.isnan(vix_close[i]) else 0.0
        s = sma200[i] if not math.isnan(sma200[i]) else 0.0
        out[i] = classify(vix=float(v), close=float(close[i]), sma200=float(s)).regime
    return pd.Series(out)


def _build_regime_series_with_mask(
    ohlc_df: pd.DataFrame, valid_mask: pd.Series
) -> pd.Series:
    """Compute regime labels on the FULL ohlc_df, then slice by ``valid_mask``.

    Necessary because the SMA200 input to ``classify`` is path-dependent.
    Filtering ohlc_df first and then computing regime restarts the SMA200
    rolling window from row 0 of the filtered data — so the first 200 kept
    rows return NaN-SMA classify defaults, disagreeing with the live engine's
    regime labels at the same calendar dates. Compute first, slice second.
    """
    full = _build_regime_series(ohlc_df)
    return full.loc[valid_mask].reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Train LightGBM walk-forward pipeline")
    parser.add_argument("--tune", action="store_true", help="Run Optuna hyperparameter tuning first")
    parser.add_argument("--n-trials", type=int, default=100, help="Optuna trials (default 100)")
    parser.add_argument("--save-dir", type=str, default="models", help="Output directory")
    parser.add_argument(
        "--primary", default=None,
        help="Override primary instrument (default: SPY). Shorthand 'GSPC' becomes '^GSPC'. "
             "Use ^GSPC when training for the MT5/FTMO US500 path.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")

    config = load_config()
    save_dir = args.save_dir

    # Resolve primary instrument. Default = SPY (legacy Alpaca path).
    # --primary GSPC selects ^GSPC (S&P 500 cash index) for the MT5/FTMO path.
    # Symbols containing '=' (futures like GC=F) or already starting with '^'
    # are passed through verbatim. Bare tokens get the '^' prefix for index
    # convenience (NDX -> ^NDX, GSPC -> ^GSPC).
    primary_symbol = "SPY"
    if args.primary:
        p = args.primary
        if p.startswith("^") or "=" in p or "." in p:
            primary_symbol = p
        else:
            primary_symbol = f"^{p}"
    logger.info(f"Primary instrument: {primary_symbol}")

    # 1. Load data
    logger.info("Loading data from database...")
    db = Database(config["data"]["db_path"])
    tickers = list(config["data"]["tickers"])
    if primary_symbol not in tickers:
        # Promote the primary symbol to be loaded alongside macros.
        tickers.insert(0, primary_symbol)
    bars = {ticker: db.get_bars(ticker) for ticker in tickers}
    db.close()

    # 2. Compute features + labels
    # The feature engine reads bars["SPY"] for the primary instrument's OHLC.
    # When training on ^GSPC, alias it under the "SPY" key so the engine
    # computes features on ^GSPC data without needing modification. Macros
    # (TLT, HYG, LQD, etc.) stay under their real keys.
    logger.info("Computing features...")
    features_bars = dict(bars)
    if primary_symbol != "SPY":
        features_bars["SPY"] = bars[primary_symbol]
    features_df = compute_features(features_bars)
    spy_bars = bars[primary_symbol]
    # SPY ex-dividend days produce fake DOWN labels on raw (unadjusted) closes.
    # Pull the ex-date list and let generate_labels null the tainted windows.
    # ^GSPC is a cash index — no dividends — so skip the fetch when the primary
    # is not an ETF that distributes.
    if primary_symbol == "SPY":
        ex_div_dates = fetch_ex_dividend_dates("SPY")
        if ex_div_dates:
            logger.info(f"Excluding {len(ex_div_dates)} SPY ex-dividend dates from labels")
    else:
        ex_div_dates = []
        logger.info(f"{primary_symbol} is not an ETF — no ex-dividend filtering")

    label_method = config["model"].get("label_method", "fixed_horizon")
    if label_method == "triple_barrier":
        tp_mult = float(config["model"].get("triple_barrier_tp_atr_mult", 3.0))
        sl_mult = float(config["model"].get("triple_barrier_sl_atr_mult", 1.5))
        max_hold = int(config["model"].get("triple_barrier_max_holding_bars", 4))
        logger.info(
            f"Generating triple-barrier labels: TP={tp_mult}*ATR, "
            f"SL={sl_mult}*ATR, max_hold={max_hold} bars"
        )
        labels = triple_barrier_labels(
            spy_bars,
            tp_atr_mult=tp_mult,
            sl_atr_mult=sl_mult,
            max_holding_bars=max_hold,
            ex_dividend_dates=ex_div_dates,
        )
    else:
        labels = generate_labels(
            spy_bars,
            lookahead=config["model"]["lookahead_bars"],
            flat_zone_bps=config["model"]["flat_zone_bps"],
            ex_dividend_dates=ex_div_dates,
        )
    label_dist = labels.value_counts(dropna=False).to_dict()
    logger.info(f"Label distribution ({label_method}): {label_dist}")
    prices = spy_bars["close"].reset_index(drop=True)

    # OHLC view used by the execution-engine-based promotion backtest. Merge
    # in same-day VIX close so the regime classifier has a per-bar VIX feed
    # — without it the engine's crisis gate is silently disabled during
    # walk-forward and the saved fold_metrics diverge from live behaviour.
    ohlc_df = spy_bars.reset_index(drop=True)[["timestamp", "open", "high", "low", "close", "volume"]]
    if "^VIX" in bars:
        vix_df = bars["^VIX"][["timestamp", "close"]].rename(columns={"close": "vix_close"})
        ohlc_df = ohlc_df.merge(vix_df, on="timestamp", how="left")
        ohlc_df["vix_close"] = ohlc_df["vix_close"].ffill()
    else:
        ohlc_df["vix_close"] = float("nan")
    atr = _simple_atr(spy_bars, window=14).reset_index(drop=True)

    # Align lengths
    n = min(len(features_df), len(labels), len(prices), len(ohlc_df), len(atr))
    features_df = features_df.iloc[:n].reset_index(drop=True)
    labels = labels.iloc[:n].reset_index(drop=True)
    prices = prices.iloc[:n].reset_index(drop=True)
    ohlc_df = ohlc_df.iloc[:n].reset_index(drop=True)
    atr = atr.iloc[:n].reset_index(drop=True)

    # Drop NaN rows
    valid = (
        features_df.drop(columns=["timestamp"]).notna().all(axis=1)
        & labels.notna()
        & atr.notna()
    )

    # Per-bar regime labels (VIX + SMA200) — matches live engine behaviour.
    # MUST be computed on the FULL ohlc_df before the dropna filter, otherwise
    # the rolling SMA200 restarts from row 0 of the filtered data and the
    # first 200 kept rows disagree with the live engine for the same dates.
    regime_series = _build_regime_series_with_mask(ohlc_df, valid)

    features_df = features_df.loc[valid].reset_index(drop=True)
    labels = labels.loc[valid].reset_index(drop=True)
    prices = prices.loc[valid].reset_index(drop=True)
    ohlc_df = ohlc_df.loc[valid].reset_index(drop=True)
    atr = atr.loc[valid].reset_index(drop=True)

    logger.info(f"Dataset: {len(features_df)} rows, {features_df.shape[1]-1} features")

    # Training/backtest runs on daily bars but settings.yaml carries the live
    # 15-min bar count for time_stop_bars. Override to a daily-bar horizon so
    # the promotion gate reflects a realistic swing-trade hold window.
    backtest_config = _clone_config_for_backtest(config)

    # 3. Optional: tune hyperparameters — uses the real ExecutionEngine so the
    #    tuned params optimize the same strategy the promotion gate evaluates.
    params = None
    if args.tune:
        logger.info(f"Tuning hyperparameters ({args.n_trials} trials)...")
        best = tune_hyperparameters(
            features_df=features_df,
            labels=labels,
            ohlc_df=ohlc_df,
            atr=atr,
            config=backtest_config,
            n_trials=args.n_trials,
            regimes=regime_series,
        )
        # Optuna search includes LGB params, signal_threshold, and execution
        # rule params (trailing/partial/time-stop, ATR mults). Split each group
        # so the booster only gets LGB params and the engine gets exec params.
        # Mutate both config objects so the walk-forward AND live deployment
        # use the tuned values.
        signal_threshold = best.pop("signal_threshold", None)
        exec_keys = (
            "atr_stop_loss_mult",
            "atr_take_profit_mult",
            "trailing_stop_pct",
            "partial_profit_threshold",
            "partial_profit_pct",
            "time_stop_bars",
        )
        tuned_exec_daily: dict[str, float | int] = {
            k: best.pop(k) for k in exec_keys if k in best
        }
        params = best  # remaining keys are LGB params

        if signal_threshold is not None:
            backtest_config.setdefault("model", {})["signal_threshold"] = signal_threshold
            config.setdefault("model", {})["signal_threshold"] = signal_threshold
            logger.info(f"Tuned signal_threshold: {signal_threshold:.3f}")

        if tuned_exec_daily:
            # backtest_config uses tuned values directly (already daily-bar units).
            backtest_config.setdefault("execution", {}).update(tuned_exec_daily)
            # Live config uses 15-min bars; convert time_stop_bars before storing.
            live_bar_min = max(1, int(config.get("live", {}).get("bar_interval_minutes", 15)))
            live_bars_per_day = 390 // live_bar_min
            live_exec = dict(tuned_exec_daily)
            if "time_stop_bars" in live_exec:
                live_exec["time_stop_bars"] = int(live_exec["time_stop_bars"]) * live_bars_per_day
            config.setdefault("execution", {}).update(live_exec)
            logger.info(
                "Tuned execution params (live units): "
                + ", ".join(f"{k}={v}" for k, v in live_exec.items())
            )

        logger.info(f"Best LGB params: {params}")
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        with open(Path(save_dir) / "best_params.json", "w") as f:
            json.dump(params, f, indent=2)
        if signal_threshold is not None:
            with open(Path(save_dir) / "signal_threshold.json", "w") as f:
                json.dump({"signal_threshold": float(signal_threshold)}, f, indent=2)
        if tuned_exec_daily:
            with open(Path(save_dir) / "execution.json", "w") as f:
                # Persist live-unit values so main.py can apply them as-is.
                json.dump(live_exec, f, indent=2)

    # 4. Run walk-forward using the real ExecutionEngine so the promotion gate
    #    reflects live stops / cooldown / sizing, not the simplified signal
    #    backtester.
    wf_stride = int(config.get("model", {}).get("walk_forward_stride", 1))
    logger.info(
        f"Running walk-forward CV (execution engine, stride={wf_stride})..."
    )
    result = run_walk_forward_exec_engine(
        features_df=features_df,
        labels=labels,
        ohlc_df=ohlc_df,
        atr=atr,
        config=backtest_config,
        params=params,
        save_dir=save_dir,
        stride=wf_stride,
        regimes=regime_series,
    )

    # 5. SHAP audit
    logger.info("Running SHAP stability audit...")
    feature_cols = [c for c in features_df.columns if c != "timestamp"]
    folds = walk_forward_splits(features_df, labels, stride=wf_stride)
    per_fold_shap = []
    for i, (model, fold) in enumerate(zip(result["fold_models"], folds)):
        X_test = fold["X_test"][feature_cols]
        shap_vals = compute_fold_shap(model, X_test)
        per_fold_shap.append(shap_vals)
        logger.info(f"  Fold {i+1} SHAP computed")

    shap_rpt = stability_report(per_fold_shap)

    # Save SHAP report
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(save_dir) / "shap_report.json", "w") as f:
        json.dump(shap_rpt, f, indent=2, default=str)

    unstable = [k for k, v in shap_rpt.items()
                if k != "_all_stable" and isinstance(v, dict) and not v.get("stable", True)]
    if unstable:
        logger.warning(f"UNSTABLE features: {unstable}")
    else:
        logger.info("All features SHAP-stable")

    # 6. Promotion gate
    logger.info("Running promotion gate...")
    gate = run_promotion_gate(result["fold_metrics"], shap_rpt)
    save_promotion_result(gate, save_dir)

    # 6b. Sizing stats — aggregated win_rate/avg_win/avg_loss for live Kelly.
    # A failed aggregation means zero trades across all folds — force the gate
    # to fail so we don't promote a model whose Kelly inputs are pure defaults.
    try:
        sizing_stats = aggregate_sizing_stats(result["fold_metrics"])
        save_sizing_stats(sizing_stats, save_dir)
        logger.info(
            f"Sizing stats: win_rate={sizing_stats['win_rate']:.3f}, "
            f"avg_win={sizing_stats['avg_win']:.4f}, "
            f"avg_loss={sizing_stats['avg_loss']:.4f}, "
            f"n={sizing_stats['num_trades']}"
        )
    except NoWalkForwardTradesError as exc:
        logger.error(f"Sizing stats unavailable: {exc}")
        gate["passed"] = False
        gate["criteria"]["sizing_stats_available"] = False

    if gate["passed"]:
        logger.info("=== PROMOTION GATE: PASSED ===")
        # Promote the latest fold to stable production paths.  The fold models
        # are 0-based; save_dir/fold_N.lgb uses 1-based N matching _save_results.
        latest_fold_number = len(result["fold_models"])
        promote_to_production(save_dir, latest_fold_number, result["fold_models"])
    else:
        failed = [k for k, v in gate["criteria"].items() if not v]
        logger.warning(f"=== PROMOTION GATE: FAILED === ({failed})")
        logger.warning(
            "Production model NOT updated — existing production.lgb (if any) "
            "remains active. Fix the failing criteria and retrain."
        )

    # Print summary
    total_folds = len(result["fold_metrics"])
    print("\n" + "=" * 60)
    print("WALK-FORWARD RESULTS")
    print("=" * 60)
    for m in result["fold_metrics"]:
        status = "PROFIT" if m["net_return"] > 0 else "LOSS"
        print(f"  {m['test_year']}: {status:6s} | "
              f"Sharpe={m['sharpe']:+.2f} | "
              f"Return={m['net_return']:+.4f} | "
              f"DD={m['max_drawdown']:.2%} | "
              f"Trades={m['num_trades']}")
    print("-" * 60)
    d = gate["details"]
    print(f"  Profitable folds: {d['folds_profitable_count']}/{total_folds}")
    print(f"  Median Sharpe:    {d['median_sharpe']:.2f}")
    print(f"  Worst drawdown:   {d['worst_drawdown']:.2%}")
    print(f"  EV per trade:     {d['expected_value_per_trade']*1e4:+.0f} bps")
    print(f"  WR / payoff:      {d['aggregate_win_rate']:.3f} / {d['aggregate_payoff_ratio']:.2f}")
    print(f"  Profit factor:    {d['median_profit_factor']:.2f}")
    stable_frac = shap_rpt.get("_stable_fraction", 0.0)
    print(f"  SHAP stable:      {'YES' if shap_rpt.get('_majority_stable', False) else 'NO'} ({stable_frac*100:.0f}% of features)")
    print("=" * 60)
    print(f"  GATE: {'PASSED' if gate['passed'] else 'FAILED'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
