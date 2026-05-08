"""Multi-horizon label ensemble research.

Hypothesis: training a 3-class LightGBM at horizons {1, 5, 20} bars and
ensembling the per-horizon signals via average, weighted-average, or
agreement-filter could outperform the single-horizon (4-bar) baseline by
de-noising any one horizon's idiosyncratic miss while preserving directional
edge.

Pipeline mirrors scripts/refresh_metrics_with_regime.py exactly: same data
load, same feature engine, same regime-gated walk-forward harness, same 13
yearly folds (2013-2025). The ONLY thing varying is how labels are produced
and how OOS class probabilities are converted into a signal series.

Sidecar models are trained per (fold, horizon) using the production-tuned
LGB hyperparameters (production_best_params.json). No Optuna re-tuning, no
model promotion; this is pure label-research.

Run: ``python -m scripts.test_multihorizon_labels``
"""
from __future__ import annotations

import json
import logging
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
    LABEL_MAP,
    _exec_backtest_to_fold_metrics,
    train_fold,
    walk_forward_splits,
)
from src.model.run_training import _clone_config_for_backtest, _simple_atr

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
)
logger = logging.getLogger(__name__)
logging.getLogger("src.features.regime").setLevel(logging.ERROR)

PRODUCTION_DIR = Path("models_gspc_full_kelly")
HORIZONS = [1, 5, 20]
WEIGHTED_WEIGHTS = {1: 0.2, 5: 0.5, 20: 0.3}
AGREEMENT_MIN_MAGNITUDE = 0.05

# Live income transform: 60% degradation factor x 80% trader split on $100K.
# Backtest baseline aggregate net return = sum of fold net_returns. Convert to
# annualized live $/yr for parity with project_ftmo_multibot_status memory.
LIVE_DEGRADATION = 0.60
TRADER_SPLIT = 0.80
ACCOUNT_EQUITY = 100_000.0


def _load_inputs(config: dict, primary_symbol: str = "^GSPC"):
    """Mirror scripts/refresh_metrics_with_regime.py:_load_inputs.

    Returns features, ohlc_df, atr WITHOUT a label column — labels are
    regenerated per-horizon by the caller.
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

    ohlc_df = spy_bars.reset_index(drop=True)[
        ["timestamp", "open", "high", "low", "close", "volume"]
    ]
    atr = _simple_atr(spy_bars, window=14).reset_index(drop=True)

    vix_df = bars["^VIX"][["timestamp", "close"]].rename(columns={"close": "vix_close"})
    ohlc_df = ohlc_df.merge(vix_df, on="timestamp", how="left")
    ohlc_df["vix_close"] = ohlc_df["vix_close"].ffill()

    n = min(len(features_df), len(ohlc_df), len(atr))
    features_df = features_df.iloc[:n].reset_index(drop=True)
    ohlc_df = ohlc_df.iloc[:n].reset_index(drop=True)
    atr = atr.iloc[:n].reset_index(drop=True)

    valid = (
        features_df.drop(columns=["timestamp"]).notna().all(axis=1)
        & atr.notna()
    )
    features_df = features_df.loc[valid].reset_index(drop=True)
    ohlc_df = ohlc_df.loc[valid].reset_index(drop=True)
    atr = atr.loc[valid].reset_index(drop=True)
    return features_df, ohlc_df, atr, spy_bars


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
    """Production execution params + signal threshold. Matches refresh_metrics_with_regime."""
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


def _generate_labels_for_horizon(
    spy_bars: pd.DataFrame, horizon: int, flat_zone_bps: float
) -> pd.Series:
    """Fixed-horizon labels at a given lookahead, ATR-adaptive flat zone."""
    return generate_labels(
        spy_bars,
        lookahead=horizon,
        flat_zone_bps=flat_zone_bps,
        ex_dividend_dates=[],
    )


def _align_labels_to_features(features_df: pd.DataFrame, labels_full: pd.Series, spy_bars: pd.DataFrame) -> pd.Series:
    """Labels are computed on raw spy_bars (full length); features are filtered.

    Map labels back to the post-filter features frame via timestamp join. The
    NaN tail (last `horizon` rows) plus any rows dropped during feature
    cleaning come back as NaN in the output series.
    """
    feat_ts = pd.to_datetime(features_df["timestamp"]).values
    raw_ts = pd.to_datetime(spy_bars["timestamp"]).values
    # Map row-index in spy_bars to its label, then reindex by timestamp.
    label_by_ts = pd.Series(labels_full.values, index=raw_ts)
    aligned = label_by_ts.reindex(feat_ts)
    aligned.index = features_df.index
    aligned.name = "label"
    return aligned


def _train_horizon_per_fold(
    features_df: pd.DataFrame,
    labels: pd.Series,
    lgb_params: dict,
    horizon: int,
) -> list[dict]:
    """Train one LGB per fold for a given horizon. Returns per-fold OOS proba + masks.

    Each entry:
      {test_year, test_mask (boolean over features_df), proba (n_test x 3)}
    """
    folds = walk_forward_splits(features_df, labels, stride=1)
    ts = pd.to_datetime(features_df["timestamp"])
    valid_labels = labels.notna()

    out: list[dict] = []
    feature_cols = [c for c in features_df.columns if c != "timestamp"]
    for i, fold in enumerate(folds):
        # train_fold internally drops timestamp.
        _, proba = train_fold(
            fold["X_train"], fold["y_train"], fold["X_test"], lgb_params
        )
        test_mask = (ts.dt.year == fold["test_year"]) & valid_labels
        out.append(
            {
                "fold_idx": i,
                "test_year": int(fold["test_year"]),
                "test_mask": test_mask.values,
                "proba": proba,
            }
        )
        logger.info(
            f"  H={horizon} Fold {i+1} ({fold['test_year']}): trained on "
            f"{len(fold['X_train'])} rows, predicted {len(fold['X_test'])} OOS rows"
        )
    return out


def _signals_from_proba(proba: np.ndarray) -> np.ndarray:
    return np.array([signal_score_from_proba(row) for row in proba])


def _ensemble_signals(
    sig_h1: np.ndarray,
    sig_h5: np.ndarray,
    sig_h20: np.ndarray,
    mode: str,
) -> np.ndarray:
    """Combine per-horizon signal arrays into a single signal series.

    Modes:
      simple_avg: mean of the three signals
      weighted_avg: 0.2*h1 + 0.5*h5 + 0.3*h20
      agreement: zero unless all three agree on sign AND each |s| > 0.05;
                 otherwise emit the simple-average value.
    """
    n = min(len(sig_h1), len(sig_h5), len(sig_h20))
    s1 = sig_h1[:n]
    s5 = sig_h5[:n]
    s20 = sig_h20[:n]
    if mode == "simple_avg":
        return (s1 + s5 + s20) / 3.0
    if mode == "weighted_avg":
        return (
            WEIGHTED_WEIGHTS[1] * s1
            + WEIGHTED_WEIGHTS[5] * s5
            + WEIGHTED_WEIGHTS[20] * s20
        )
    if mode == "agreement":
        agree_pos = (s1 > AGREEMENT_MIN_MAGNITUDE) & (s5 > AGREEMENT_MIN_MAGNITUDE) & (s20 > AGREEMENT_MIN_MAGNITUDE)
        agree_neg = (s1 < -AGREEMENT_MIN_MAGNITUDE) & (s5 < -AGREEMENT_MIN_MAGNITUDE) & (s20 < -AGREEMENT_MIN_MAGNITUDE)
        out = np.zeros(n, dtype=float)
        avg = (s1 + s5 + s20) / 3.0
        out[agree_pos | agree_neg] = avg[agree_pos | agree_neg]
        return out
    raise ValueError(f"Unknown ensemble mode: {mode}")


def _backtest_fold(
    signals: np.ndarray,
    test_mask: np.ndarray,
    ohlc_df: pd.DataFrame,
    atr: pd.Series,
    regime_series: pd.Series,
    bt_cfg: dict,
    kelly_stats: dict,
) -> dict:
    test_ohlc = ohlc_df.loc[test_mask].reset_index(drop=True)
    test_atr = atr.loc[test_mask].reset_index(drop=True)
    test_regimes = regime_series.loc[test_mask].reset_index(drop=True)

    n_rows = min(len(test_ohlc), len(signals))
    signal_series = pd.Series(signals[:n_rows]).shift(1).fillna(0.0)

    bt_section = bt_cfg.get("backtest", {}) or {}
    result = run_backtest(
        prices=test_ohlc.iloc[:n_rows].reset_index(drop=True),
        signals=signal_series,
        atr=test_atr.iloc[:n_rows].reset_index(drop=True),
        config=bt_cfg,
        initial_equity=ACCOUNT_EQUITY,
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
    return _exec_backtest_to_fold_metrics(result)


def _summarize(label: str, fold_metrics: list[dict]) -> dict:
    if not fold_metrics:
        return {}
    sharpes = [m["sharpe"] for m in fold_metrics]
    rets = [m["net_return"] for m in fold_metrics]
    dds = [m["max_drawdown"] for m in fold_metrics]
    trades = [m["num_trades"] for m in fold_metrics]
    n_profit = sum(1 for r in rets if r > 0)
    aggregate_return = sum(rets)
    # Approximate annualized backtest return: aggregate / number-of-years.
    years = max(1, len(fold_metrics))
    cagr_proxy = aggregate_return / years
    live_income = cagr_proxy * LIVE_DEGRADATION * TRADER_SPLIT * ACCOUNT_EQUITY
    return {
        "label": label,
        "median_sharpe": float(np.median(sharpes)),
        "mean_sharpe": float(np.mean(sharpes)),
        "profitable_folds": f"{n_profit}/{len(fold_metrics)}",
        "worst_dd": float(max(dds)),
        "aggregate_trades": int(sum(trades)),
        "aggregate_net_return": float(aggregate_return),
        "live_income_per_year": float(live_income),
    }


def main() -> None:
    config = load_config()
    bt_cfg = _backtest_config(config)

    # Use production sizing stats so Kelly inputs match live behaviour.
    with open(PRODUCTION_DIR / "production_sizing_stats.json") as f:
        kelly_stats = json.load(f)

    # Use production-tuned LGB params; same hyperparams used for all 3 horizon models.
    with open(PRODUCTION_DIR / "production_best_params.json") as f:
        lgb_params = json.load(f)

    flat_zone_bps = float(config["model"]["flat_zone_bps"])

    logger.info("Loading data + computing features...")
    features_df, ohlc_df, atr, spy_bars = _load_inputs(config)
    logger.info(f"Dataset: {len(features_df)} rows, {features_df.shape[1]-1} features")

    logger.info("Building regime series (VIX + SMA200)...")
    regime_series = _build_regime_series(ohlc_df)

    # Train one model per horizon, capturing OOS proba per fold.
    horizon_results: dict[int, list[dict]] = {}
    for h in HORIZONS:
        logger.info(f"Generating horizon-{h} labels and training per-fold models...")
        labels_raw = _generate_labels_for_horizon(spy_bars, h, flat_zone_bps)
        labels = _align_labels_to_features(features_df, labels_raw, spy_bars)
        n_valid = labels.notna().sum()
        dist = labels.value_counts(dropna=False).to_dict()
        logger.info(f"  H={h} label dist: {dist}, valid={n_valid}")
        horizon_results[h] = _train_horizon_per_fold(features_df, labels, lgb_params, h)

    # Convert each fold's per-horizon proba into a signal array, then ensemble.
    # Each horizon has the SAME 13 folds (same features, same fold_defs), but the
    # number of OOS rows per fold can differ if any horizon's labels are NaN
    # exactly on edge bars. Trim each horizon's signal array to the shortest.
    n_folds = len(horizon_results[HORIZONS[0]])

    # Baseline (single-horizon, lookahead=4) — re-run inline to use the same
    # data prep / feature pipeline. Production fold_metrics.json already has
    # this but we recompute for apples-to-apples comparison.
    logger.info("Running baseline (single horizon=4) walk-forward...")
    labels_4 = _generate_labels_for_horizon(spy_bars, 4, flat_zone_bps)
    labels_4 = _align_labels_to_features(features_df, labels_4, spy_bars)
    baseline_runs = _train_horizon_per_fold(features_df, labels_4, lgb_params, 4)
    baseline_metrics: list[dict] = []
    for r in baseline_runs:
        sigs = _signals_from_proba(r["proba"])
        m = _backtest_fold(
            sigs, r["test_mask"], ohlc_df, atr, regime_series, bt_cfg, kelly_stats
        )
        m["test_year"] = r["test_year"]
        baseline_metrics.append(m)
        logger.info(
            f"  Baseline {r['test_year']}: trades={m['num_trades']}, "
            f"Sharpe={m['sharpe']:+.2f}, ret={m['net_return']:+.4f}, "
            f"DD={m['max_drawdown']:.2%}"
        )

    # Ensemble modes.
    mode_metrics: dict[str, list[dict]] = {
        "simple_avg": [],
        "weighted_avg": [],
        "agreement": [],
    }

    # Each horizon's per-fold OOS rows can differ slightly because the 20-day
    # horizon NaN-pads more rows at the dataset tail. We need to align the
    # OOS rows across horizons WITHIN a fold via the test_mask intersection.
    for fold_idx in range(n_folds):
        masks = [horizon_results[h][fold_idx]["test_mask"] for h in HORIZONS]
        # Intersection over the boolean masks. Required because per-horizon
        # masks reflect that horizon's NaN labels — labels.notna() differs
        # between h=1, h=5, h=20 and feeding mismatched proba rows into a
        # zip would mis-align signals to bars.
        common_mask = masks[0].copy()
        for m in masks[1:]:
            common_mask = common_mask & m
        # Project each horizon's full proba array (length = #True in that
        # horizon's mask) onto the common bars by selecting the rows whose
        # boolean indicator intersects. Because proba was produced in row
        # order from features_df.loc[test_mask], we need to map common-mask
        # positions back into per-horizon proba indexing.
        per_horizon_signals: dict[int, np.ndarray] = {}
        for h, mask_h in zip(HORIZONS, masks):
            # proba index i corresponds to the i-th True in mask_h. Build a
            # per-row index map for the horizon's mask.
            mask_h_idx = np.where(mask_h)[0]
            common_idx = np.where(common_mask)[0]
            # Position of each common-row inside this horizon's mask:
            pos_in_h = np.searchsorted(mask_h_idx, common_idx)
            # Sanity: every common_idx must already be in mask_h_idx because
            # common_mask is the AND.
            valid_pos = pos_in_h[mask_h_idx[pos_in_h] == common_idx]
            sig_full = _signals_from_proba(horizon_results[h][fold_idx]["proba"])
            per_horizon_signals[h] = sig_full[valid_pos]

        sig_h1 = per_horizon_signals[1]
        sig_h5 = per_horizon_signals[5]
        sig_h20 = per_horizon_signals[20]

        for mode in mode_metrics.keys():
            ens = _ensemble_signals(sig_h1, sig_h5, sig_h20, mode)
            m = _backtest_fold(
                ens, common_mask, ohlc_df, atr, regime_series, bt_cfg, kelly_stats
            )
            m["test_year"] = horizon_results[HORIZONS[0]][fold_idx]["test_year"]
            mode_metrics[mode].append(m)

    # Report.
    print("\n" + "=" * 80)
    print("MULTI-HORIZON LABEL ENSEMBLE — AGGREGATE COMPARISON")
    print("=" * 80)
    summaries = [
        _summarize("baseline (H=4, prod)", baseline_metrics),
        _summarize("simple_avg [1+5+20]/3", mode_metrics["simple_avg"]),
        _summarize("weighted_avg 0.2/0.5/0.3", mode_metrics["weighted_avg"]),
        _summarize("agreement (all-3 sign + |s|>0.05)", mode_metrics["agreement"]),
    ]
    header = f"{'Variant':40s} {'MedSh':>7s} {'MnSh':>6s} {'Profit':>8s} {'WrstDD':>7s} {'Trades':>7s} {'AggRet':>9s} {'Live $/yr':>11s}"
    print(header)
    print("-" * len(header))
    for s in summaries:
        if not s:
            continue
        print(
            f"{s['label']:40s} {s['median_sharpe']:>+7.2f} {s['mean_sharpe']:>+6.2f} "
            f"{s['profitable_folds']:>8s} {s['worst_dd']:>7.2%} {s['aggregate_trades']:>7d} "
            f"{s['aggregate_net_return']:>+9.4f} ${s['live_income_per_year']:>10,.0f}"
        )
    print("=" * 80)

    # Per-fold breakdown for the most-promising mode by aggregate net return.
    candidates = [
        ("simple_avg", mode_metrics["simple_avg"]),
        ("weighted_avg", mode_metrics["weighted_avg"]),
        ("agreement", mode_metrics["agreement"]),
    ]
    best_mode = max(candidates, key=lambda kv: sum(m["net_return"] for m in kv[1]))
    print(f"\nPER-FOLD BREAKDOWN — most-promising ensemble: {best_mode[0]}")
    print("=" * 80)
    print(f"{'Year':>6s} {'BaseRet':>9s} {'EnsRet':>9s} {'Delta':>9s} {'BaseDD':>7s} {'EnsDD':>7s} {'BaseTr':>7s} {'EnsTr':>7s}")
    for base_m, ens_m in zip(baseline_metrics, best_mode[1]):
        delta = ens_m["net_return"] - base_m["net_return"]
        marker = "  HELP" if delta > 0 else ("  HURT" if delta < 0 else "  ----")
        print(
            f"{base_m['test_year']:>6d} {base_m['net_return']:>+9.4f} "
            f"{ens_m['net_return']:>+9.4f} {delta:>+9.4f} "
            f"{base_m['max_drawdown']:>7.2%} {ens_m['max_drawdown']:>7.2%} "
            f"{base_m['num_trades']:>7d} {ens_m['num_trades']:>7d}"
            f"{marker}"
        )
    print("=" * 80)

    # Verdict.
    base_summary = summaries[0]
    base_income = base_summary["live_income_per_year"]
    base_dd = base_summary["worst_dd"]
    print("\nVERDICT")
    print("=" * 80)
    print(
        f"Baseline live income: ${base_income:,.0f}/yr  |  worst DD: {base_dd:.2%}"
    )
    bar_income = base_income * 1.05
    print(f"Bar to clear: live income > ${bar_income:,.0f}/yr AND worst DD <= {base_dd:.2%}")
    cleared: list[tuple[str, dict]] = []
    for s in summaries[1:]:
        if s["live_income_per_year"] > bar_income and s["worst_dd"] <= base_dd:
            cleared.append((s["label"], s))
    if cleared:
        print(f"\nCLEARED: {len(cleared)} variant(s) beat the bar.")
        for label, s in cleared:
            print(
                f"  {label}: ${s['live_income_per_year']:,.0f}/yr  "
                f"DD {s['worst_dd']:.2%}  Sharpe {s['median_sharpe']:+.2f}"
            )
    else:
        print("\nNO ensemble mode cleared the >5% income lift bar at <=baseline DD.")
        # Closest miss = highest income among those with DD<=base, else best income.
        dd_safe = [s for s in summaries[1:] if s["worst_dd"] <= base_dd]
        if dd_safe:
            closest = max(dd_safe, key=lambda x: x["live_income_per_year"])
            print(
                f"  Closest miss (DD-safe): {closest['label']}  "
                f"income ${closest['live_income_per_year']:,.0f}/yr "
                f"({(closest['live_income_per_year']/base_income - 1)*100:+.1f}% vs baseline)"
            )
        else:
            closest = max(summaries[1:], key=lambda x: x["live_income_per_year"])
            print(
                f"  Closest miss (DD overran baseline): {closest['label']}  "
                f"income ${closest['live_income_per_year']:,.0f}/yr "
                f"DD {closest['worst_dd']:.2%}"
            )
    print("=" * 80)


if __name__ == "__main__":
    main()
