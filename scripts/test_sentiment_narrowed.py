"""Narrowed sentiment retest with multi-seed averaging.

Background: ``scripts/test_sentiment_features.py`` added 13 features (7
sentiment + 6 calendar) and produced ambiguous results. SHAP audit showed:

    KEEP (real signal):  sent_vix_termstr, sent_fear_greed,
                         sent_aaii_bull, sent_aaii_bear
    DROP (deadweight):   cal_fomc_day, cal_fomc_window, cal_nfp_day,
                         cal_dow, cal_dom, cal_earnings_season  (~0 SHAP)
    DROP (unstable):     sent_fg_change_5d, sent_aaii_z8w,
                         sent_aaii_spread  (sign flips 6-7 / 13 folds)

This script narrows the feature set to those 4, drops the deadweight, and
runs each of (baseline 22, enriched 26) across 5 random seeds (13 folds
each) so booster-init noise can be separated from real signal.

Run: ``python -m scripts.test_sentiment_narrowed``
"""
from __future__ import annotations

import json
import logging
import math
import statistics
from pathlib import Path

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
    DEFAULT_PARAMS,
    _exec_backtest_to_fold_metrics,
    train_fold,
    walk_forward_splits,
)
from src.model.run_training import _clone_config_for_backtest, _simple_atr

logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)
logging.getLogger("src.features.regime").setLevel(logging.ERROR)

INITIAL_EQUITY = 100_000.0
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80

PRODUCTION_DIR = Path("models_gspc_full_kelly")
SENTIMENT_CACHE_DIR = Path("data/sentiment_cache")
SAVE_DIR = Path("models_sentiment_narrowed")

SEEDS = [42, 100, 200, 300, 400]

# The 4 features that survived the SHAP audit. Ordered for consistent column
# layout — booster outputs are seed-sensitive but column order is not.
NARROWED_SENT_COLS = [
    "sent_vix_termstr",
    "sent_fear_greed",
    "sent_aaii_bull",
    "sent_aaii_bear",
]


def _load_fear_greed() -> pd.DataFrame:
    """Daily CNN Fear and Greed Index from local cache (seeded by prior test)."""
    p = SENTIMENT_CACHE_DIR / "cnn_fear_greed.csv"
    if not p.exists():
        raise FileNotFoundError(
            f"{p} missing. Run scripts.test_sentiment_features once to populate "
            "the cache, or re-fetch CNN F&G manually."
        )
    df = pd.read_csv(p)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df[["date", "fear_greed"]].rename(columns={"fear_greed": "fg"})
    df["fg"] = df["fg"].astype(float)
    return df.sort_values("date").reset_index(drop=True)


def _load_aaii() -> pd.DataFrame:
    """Weekly AAII survey from local cache."""
    p = SENTIMENT_CACHE_DIR / "aaii_sentiment.xls"
    if not p.exists():
        raise FileNotFoundError(
            f"{p} missing. Run scripts.test_sentiment_features once to populate."
        )
    df = pd.read_excel(p, sheet_name="SENTIMENT", header=3, engine="xlrd")
    df = df.dropna(subset=["Date", "Bullish"])
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    out = pd.DataFrame({
        "date": df["Date"].dt.normalize(),
        "aaii_bull": df["Bullish"].astype(float),
        "aaii_bear": df["Bearish"].astype(float),
    })
    return out.sort_values("date").reset_index(drop=True)


def _build_narrowed_features(
    spy_index: pd.Series,
    fg_df: pd.DataFrame,
    aaii_df: pd.DataFrame,
    vix_close: pd.Series,
    vix3m_close: pd.Series,
) -> pd.DataFrame:
    """Build only the 4 surviving sentiment features."""
    target = pd.to_datetime(spy_index).dt.normalize().reset_index(drop=True)

    fg = fg_df.set_index("date")["fg"].reindex(target.values).ffill(limit=3)

    aaii = (
        aaii_df.set_index("date")
        .reindex(target.values, method="ffill")
        .ffill(limit=10)
    )
    bull = aaii["aaii_bull"].astype(float)
    bear = aaii["aaii_bear"].astype(float)

    vix_v = pd.Series(vix_close.values, index=pd.to_datetime(vix_close.index).normalize())
    vix3m_v = pd.Series(vix3m_close.values, index=pd.to_datetime(vix3m_close.index).normalize())
    vix_aligned = vix_v.reindex(target.values).ffill(limit=3)
    vix3m_aligned = vix3m_v.reindex(target.values).ffill(limit=3)
    vix_termstr_short = vix_aligned / vix3m_aligned.replace(0, np.nan)

    out = pd.DataFrame({
        "sent_vix_termstr": vix_termstr_short.values,
        "sent_fear_greed": fg.values,
        "sent_aaii_bull": bull.values,
        "sent_aaii_bear": bear.values,
    })
    return out.replace([np.inf, -np.inf], np.nan)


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

    fg_df = _load_fear_greed()
    aaii_df = _load_aaii()
    vix_close = bars["^VIX"].set_index("timestamp")["close"]
    vix3m_close = bars["^VIX3M"].set_index("timestamp")["close"]
    sent_df = _build_narrowed_features(
        features_df["timestamp"], fg_df, aaii_df, vix_close, vix3m_close
    )

    enriched = pd.concat([features_df.reset_index(drop=True),
                          sent_df.reset_index(drop=True)], axis=1)

    valid = (
        enriched.drop(columns=["timestamp"]).notna().all(axis=1)
        & labels.notna()
        & atr.notna()
    )
    enriched = enriched.loc[valid].reset_index(drop=True)
    labels = labels.loc[valid].reset_index(drop=True)
    ohlc_df = ohlc_df.loc[valid].reset_index(drop=True)
    atr = atr.loc[valid].reset_index(drop=True)

    # Match row-filter for baseline so the two configs test on identical samples
    baseline_cols = [c for c in enriched.columns if c not in NARROWED_SENT_COLS]
    baseline_df = enriched[baseline_cols].copy()

    return enriched, baseline_df, labels, ohlc_df, atr


def _build_regime_series(ohlc_df: pd.DataFrame) -> pd.Series:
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


def _walk_forward_with_features(
    features_df: pd.DataFrame,
    labels: pd.Series,
    ohlc_df: pd.DataFrame,
    atr: pd.Series,
    regimes: pd.Series,
    bt_cfg: dict,
    kelly_stats: dict,
    params: dict,
) -> list[dict]:
    folds = walk_forward_splits(features_df, labels, stride=1)
    ts = pd.to_datetime(features_df["timestamp"])
    valid_labels = labels.notna()
    bt_section = bt_cfg.get("backtest", {}) or {}

    fold_metrics: list[dict] = []
    for fold in folds:
        model, proba = train_fold(
            fold["X_train"], fold["y_train"], fold["X_test"], params
        )
        signals = np.array([signal_score_from_proba(row) for row in proba])

        test_mask = (ts.dt.year == fold["test_year"]) & valid_labels
        test_ohlc = ohlc_df.loc[test_mask].reset_index(drop=True)
        test_atr = atr.loc[test_mask].reset_index(drop=True)
        test_regimes = regimes.loc[test_mask].reset_index(drop=True)
        n_rows = min(len(test_ohlc), len(signals))
        signal_series = pd.Series(signals[:n_rows]).shift(1).fillna(0.0)

        result = run_backtest(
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
        m["test_year"] = int(fold["test_year"])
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


def _avg_per_fold(fold_runs: list[list[dict]]) -> list[dict]:
    """Average per-fold metrics across seed-runs.

    fold_runs is a list (one per seed) of lists (one per fold) of metric dicts.
    Output is a single list (one per fold) where each metric is mean across
    seeds — except test_year (constant) and num_trades (rounded mean).
    """
    n_folds = len(fold_runs[0])
    keys = [k for k in fold_runs[0][0].keys() if k != "test_year"]
    averaged: list[dict] = []
    for fi in range(n_folds):
        row = {"test_year": fold_runs[0][fi]["test_year"]}
        for k in keys:
            vals = [run[fi][k] for run in fold_runs]
            row[k] = float(np.mean(vals))
        # num_trades reads cleaner as int even though it's averaged.
        row["num_trades"] = int(round(row["num_trades"]))
        averaged.append(row)
    return averaged


def _per_fold_std(fold_runs: list[list[dict]]) -> list[dict]:
    """Per-fold std of net_return / sharpe across seeds."""
    n_folds = len(fold_runs[0])
    rows = []
    for fi in range(n_folds):
        rets = [run[fi]["net_return"] for run in fold_runs]
        shs = [run[fi]["sharpe"] for run in fold_runs]
        rows.append({
            "test_year": fold_runs[0][fi]["test_year"],
            "ret_std": float(np.std(rets)),
            "sharpe_std": float(np.std(shs)),
        })
    return rows


def main() -> None:
    config = load_config()
    bt_cfg = _backtest_config(config)
    kelly_path = PRODUCTION_DIR / "production_sizing_stats.json"
    with open(kelly_path) as f:
        kelly_stats = json.load(f)

    bp_path = PRODUCTION_DIR / "production_best_params.json"
    if bp_path.exists():
        with open(bp_path) as f:
            base_params = json.load(f)
    else:
        base_params = dict(DEFAULT_PARAMS)

    print("Loading data + computing features (existing 22 + 4 narrowed sentiment)...")
    enriched_df, baseline_df, labels, ohlc_df, atr = _load_inputs(config)
    n_total = len(enriched_df)
    n_existing = baseline_df.shape[1] - 1
    n_new = enriched_df.shape[1] - 1 - n_existing
    print(f"  Rows after dropna: {n_total} | existing features: {n_existing} | new: {n_new}")
    new_cols = [c for c in enriched_df.columns
                if c not in baseline_df.columns and c != "timestamp"]
    print(f"  New feature columns: {new_cols}")

    print("Building per-bar regime series (VIX + SMA200)...")
    regimes = _build_regime_series(ohlc_df)

    base_runs: list[list[dict]] = []
    enr_runs: list[list[dict]] = []
    base_aggs: list[dict] = []
    enr_aggs: list[dict] = []

    for seed in SEEDS:
        params = dict(base_params)
        params["seed"] = seed
        # bagging_seed and feature_fraction_seed flow from the master seed in
        # LightGBM 4.x but be explicit so older builds don't share a single rng.
        params["bagging_seed"] = seed
        params["feature_fraction_seed"] = seed

        print()
        print("=" * 72)
        print(f"SEED {seed} — BASELINE walk-forward (22 features)")
        print("=" * 72)
        base_metrics = _walk_forward_with_features(
            baseline_df, labels, ohlc_df, atr, regimes, bt_cfg, kelly_stats, params
        )
        base_agg = _aggregate(base_metrics)
        base_runs.append(base_metrics)
        base_aggs.append(base_agg)
        print(
            f"  median Sharpe={base_agg['median_sharpe']:+.3f}  "
            f"profitable={base_agg['folds_profitable']}/{base_agg['n_folds']}  "
            f"worst DD={base_agg['worst_drawdown']:.2%}  "
            f"live=${base_agg['live_income']:,.0f}/yr"
        )

        print()
        print(f"SEED {seed} — ENRICHED walk-forward (22 + 4 narrowed sentiment)")
        print("-" * 72)
        enr_metrics = _walk_forward_with_features(
            enriched_df, labels, ohlc_df, atr, regimes, bt_cfg, kelly_stats, params
        )
        enr_agg = _aggregate(enr_metrics)
        enr_runs.append(enr_metrics)
        enr_aggs.append(enr_agg)
        print(
            f"  median Sharpe={enr_agg['median_sharpe']:+.3f}  "
            f"profitable={enr_agg['folds_profitable']}/{enr_agg['n_folds']}  "
            f"worst DD={enr_agg['worst_drawdown']:.2%}  "
            f"live=${enr_agg['live_income']:,.0f}/yr"
        )

    print()
    print("=" * 100)
    print("PER-SEED COMPARISON  (each row = one seed, both configs)")
    print("=" * 100)
    header = (
        f"{'seed':>5} "
        f"{'base Sharpe':>12} {'enr Sharpe':>12} "
        f"{'base prof':>10} {'enr prof':>10} "
        f"{'base DD':>9} {'enr DD':>9} "
        f"{'base $/yr':>11} {'enr $/yr':>11} "
        f"{'d $/yr':>10} {'enr>base':>9}"
    )
    print(header)
    print("-" * 100)
    seeds_enr_wins = 0
    for seed, b, e in zip(SEEDS, base_aggs, enr_aggs):
        d_inc = e["live_income"] - b["live_income"]
        wins = e["live_income"] > b["live_income"]
        if wins:
            seeds_enr_wins += 1
        print(
            f"{seed:>5} "
            f"{b['median_sharpe']:>+12.3f} {e['median_sharpe']:>+12.3f} "
            f"{b['folds_profitable']:>5}/{b['n_folds']:<3} {e['folds_profitable']:>5}/{e['n_folds']:<3} "
            f"{b['worst_drawdown']:>9.2%} {e['worst_drawdown']:>9.2%} "
            f"{b['live_income']:>11,.0f} {e['live_income']:>11,.0f} "
            f"{d_inc:>+10,.0f} {('YES' if wins else 'no'):>9}"
        )
    print("-" * 100)
    print(f"  Seeds where enriched > baseline: {seeds_enr_wins}/{len(SEEDS)}")

    # Average per-fold across seeds, then re-aggregate so the headline number is
    # a single seed-averaged backtest rather than a mean-of-aggregates (which
    # would be slightly different due to compounding).
    base_avg_folds = _avg_per_fold(base_runs)
    enr_avg_folds = _avg_per_fold(enr_runs)
    base_avg_agg = _aggregate(base_avg_folds)
    enr_avg_agg = _aggregate(enr_avg_folds)

    print()
    print("=" * 100)
    print("PER-FOLD BREAKDOWN  (5-seed averaged, regime gate ON)")
    print("=" * 100)
    base_std = _per_fold_std(base_runs)
    enr_std = _per_fold_std(enr_runs)
    print(
        f"{'year':<6} "
        f"{'base Sharpe':>12} {'enr Sharpe':>12} "
        f"{'base ret':>10} {'enr ret':>10} "
        f"{'base DD':>9} {'enr DD':>9} "
        f"{'base trd':>9} {'enr trd':>9} "
        f"{'ret std b':>10} {'ret std e':>10}"
    )
    print("-" * 100)
    for b, e, bs, es in zip(base_avg_folds, enr_avg_folds, base_std, enr_std):
        print(
            f"{b['test_year']:<6} "
            f"{b['sharpe']:>+12.3f} {e['sharpe']:>+12.3f} "
            f"{b['net_return']:>+10.4f} {e['net_return']:>+10.4f} "
            f"{b['max_drawdown']:>9.2%} {e['max_drawdown']:>9.2%} "
            f"{b['num_trades']:>9d} {e['num_trades']:>9d} "
            f"{bs['ret_std']:>10.4f} {es['ret_std']:>10.4f}"
        )

    print()
    print("=" * 100)
    print("AGGREGATE COMPARISON  (5-seed averaged folds -> aggregate)")
    print("=" * 100)
    print(
        f"{'config':<15} {'med Sharpe':>11} {'profitable':>11} "
        f"{'worst DD':>9} {'trades':>7} {'agg ret':>9} "
        f"{'CAGR':>8} {'live $/yr':>11}"
    )
    print("-" * 100)
    for label, agg in (("baseline", base_avg_agg), ("enriched", enr_avg_agg)):
        print(
            f"{label:<15} "
            f"{agg['median_sharpe']:>11.3f} "
            f"{agg['folds_profitable']:>5}/{agg['n_folds']:<5} "
            f"{agg['worst_drawdown']:>8.2%} "
            f"{agg['aggregate_trades']:>7} "
            f"{agg['aggregate_net_return']:>8.2%} "
            f"{agg['cagr']:>7.2%} "
            f"{agg['live_income']:>10.0f}"
        )
    print("=" * 100)

    d_inc = enr_avg_agg["live_income"] - base_avg_agg["live_income"]
    d_inc_pct = (
        (d_inc / base_avg_agg["live_income"] * 100.0)
        if base_avg_agg["live_income"] else float("nan")
    )
    d_sharpe = enr_avg_agg["median_sharpe"] - base_avg_agg["median_sharpe"]
    d_dd = enr_avg_agg["worst_drawdown"] - base_avg_agg["worst_drawdown"]
    d_prof = enr_avg_agg["folds_profitable"] - base_avg_agg["folds_profitable"]
    print(
        f"  enriched - baseline: dSharpe={d_sharpe:+.3f}, "
        f"dLive=${d_inc:+,.0f}/yr ({d_inc_pct:+.1f}%), "
        f"dDD={d_dd:+.2%}, dProfitable={d_prof:+.0f}"
    )

    # Decision criteria (per spec).
    pass_income = d_inc_pct > 5.0
    pass_sharpe = d_sharpe >= 0.0
    pass_dd = d_dd <= 0.005  # 0.5pp slack
    pass_seeds = seeds_enr_wins >= 4
    all_pass = pass_income and pass_sharpe and pass_dd and pass_seeds

    print()
    print("=" * 72)
    print("DECISION GATES")
    print("=" * 72)
    print(f"  Income lift > 5%:          {'PASS' if pass_income else 'FAIL':4} "
          f"(observed {d_inc_pct:+.1f}%)")
    print(f"  Sharpe non-regression:     {'PASS' if pass_sharpe else 'FAIL':4} "
          f"(observed {d_sharpe:+.3f})")
    print(f"  DD slack <= +0.5pp:        {'PASS' if pass_dd else 'FAIL':4} "
          f"(observed {d_dd:+.2%})")
    print(f"  Seed consistency >= 4/5:   {'PASS' if pass_seeds else 'FAIL':4} "
          f"(observed {seeds_enr_wins}/{len(SEEDS)})")
    print("-" * 72)
    print(f"  VERDICT: {'DEPLOY' if all_pass else 'DO NOT DEPLOY'}")
    print("=" * 72)

    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "seeds": SEEDS,
        "narrowed_features": NARROWED_SENT_COLS,
        "per_seed_baseline_aggregate": base_aggs,
        "per_seed_enriched_aggregate": enr_aggs,
        "averaged_per_fold_baseline": base_avg_folds,
        "averaged_per_fold_enriched": enr_avg_folds,
        "per_fold_std_baseline": base_std,
        "per_fold_std_enriched": enr_std,
        "averaged_aggregate_baseline": base_avg_agg,
        "averaged_aggregate_enriched": enr_avg_agg,
        "delta": {
            "median_sharpe": d_sharpe,
            "live_income_dollars": d_inc,
            "live_income_pct": d_inc_pct,
            "worst_dd": d_dd,
            "profitable_folds": d_prof,
        },
        "seeds_enriched_beats_baseline": seeds_enr_wins,
        "decision": {
            "income_gate": pass_income,
            "sharpe_gate": pass_sharpe,
            "dd_gate": pass_dd,
            "seed_consistency_gate": pass_seeds,
            "deploy": all_pass,
        },
    }
    with open(SAVE_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"  Wrote artifacts to {SAVE_DIR}/")


if __name__ == "__main__":
    main()
