from __future__ import annotations

"""Drift-detection cadence sensitivity study.

Question: would tightening the equity bot's drift detector from 60-minute
cadence to a faster interval have materially helped during the bad walk-forward
years (2020 COVID, 2022 bear)?

The equity bot's signal model is *daily* — `predict_signal` is invoked once per
completed daily bar. The 60-minute drift-check cadence in `live_loop.py` only
controls how often `TradeMetrics.backtest_divergence` is queried against the
*signal_log*; the signal itself is generated at most once per session day. With
that in mind, "faster cadence" is bounded above by the model's own freshness
ceiling: at most one new score per OOS day.

Methodology
-----------
1. Reconstruct OOS daily signal scores for fold_8 (test year 2020) and fold_10
   (test year 2022) by loading those LightGBM boosters and predicting against
   the live `compute_features` output for each test year.
2. Use the production signal_baseline.json (mean=0.179, std=0.117) as the
   "training-time" reference distribution, exactly as the live drift detector
   does.
3. Maintain a rolling 30-day signal window (matches the production min-samples
   gate of 20-30). Compute the mean_z statistic at three sampling cadences:
       a. baseline (current)  — once every 60 NYSE minutes (4 polls/day @ 15-min)
       b. daily               — once per session close
       c. bar-by-bar          — every new daily score (the upper bound of
                                "faster cadence" given the model is daily)
4. For each cadence, find the FIRST trigger date where |z| >= 2.0 (per task
   spec, slightly more sensitive than the production 3.0 threshold to give
   "faster cadence" the best possible chance of helping). Note that signals
   are daily, so cadences (a)-(c) collapse to "same trigger date or one
   day apart"; what differs is at most a few hours of intraday lag.
5. Quantify the P&L that would have been avoided by widening thresholds by
   1.5x from the trigger date to year-end.

Run: ``python -m scripts.test_drift_cadence``
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import lightgbm as lgb

from src.config import load_config
from src.data.database import Database
from src.features.engine import compute_features
from src.model.predict import signal_score_from_proba


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models_gspc_full_kelly"
BASELINE_PATH = REPO_ROOT / "config" / "signal_baseline.json"
THRESHOLD_PATH = MODELS_DIR / "production_signal_threshold.json"

# (test_year, fold model file). fold_8 = 2020 OOS, fold_10 = 2022 OOS.
FOLDS_OF_INTEREST: list[tuple[int, str]] = [
    (2020, "fold_8.lgb"),
    (2022, "fold_10.lgb"),
]

# Drift detector parameters mirroring the production live loop.
ROLLING_WINDOW_DAYS = 30          # signal_distribution(n_days=30)
DRIFT_MIN_SAMPLES = 20            # drift_auto_pause_min_samples default
Z_TRIGGER = 2.0                   # task asked for |z| > 2.0
WIDEN_MULTIPLIER = 1.5            # AdaptiveThreshold.widen_multiplier default
PRODUCTION_THRESHOLD = 0.07941219951274274  # production_signal_threshold.json


def _se(baseline_std: float, n: int) -> float:
    """Standard error matching `backtest_divergence` (bs / sqrt(n))."""
    return baseline_std / math.sqrt(n)


def load_baseline() -> dict:
    return json.loads(BASELINE_PATH.read_text())


def load_features() -> pd.DataFrame:
    """Build the multi-ticker feature frame from the SQLite warehouse,
    aliasing ^GSPC to SPY (the feature engine still keys on 'SPY')."""
    config = load_config()
    db = Database(config["data"]["db_path"])
    tickers = config["data"]["tickers"]
    bars: dict[str, pd.DataFrame] = {}
    for t in tickers:
        df = db.get_bars(t)
        if df.empty:
            continue
        bars[t] = df
    # Add ^GSPC alias as SPY (matches run_training/compute_baseline behavior).
    gspc = db.get_bars("^GSPC")
    db.close()
    if not gspc.empty:
        bars["SPY"] = gspc.copy()
    features = compute_features(bars)
    return features


def predict_oos_signals(
    features_df: pd.DataFrame, model_path: Path, test_year: int,
) -> pd.DataFrame:
    """Score every OOS row in `test_year` through the fold's LightGBM model.

    Returns DataFrame with columns: timestamp, signal_score, next_open,
    next_close (used to map signal -> directional P&L).
    """
    model = lgb.Booster(model_file=str(model_path))
    feature_cols = [c for c in features_df.columns if c != "timestamp"]
    # Drop rows with NaN features (matches engine + dropna upstream).
    df = features_df.dropna(subset=feature_cols).reset_index(drop=True)
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df[df["timestamp"].dt.year == test_year].reset_index(drop=True)
    if df.empty:
        raise RuntimeError(f"No OOS rows found for {test_year}")

    # Align with model's training schema (handles potential reorder).
    model_features = model.feature_name()
    use_default_names = bool(model_features) and all(
        n == f"Column_{i}" for i, n in enumerate(model_features)
    )
    if use_default_names:
        X = df[feature_cols].values
    else:
        missing = [n for n in model_features if n not in df.columns]
        if missing:
            raise ValueError(
                f"Feature schema mismatch for {model_path.name}: missing {missing}"
            )
        X = df[model_features].values

    proba = model.predict(X)
    df["signal_score"] = [signal_score_from_proba(p) for p in proba]

    # Map score -> next-day directional P&L. The production execution engine
    # holds positions for multiple bars; for a cadence-isolated experiment we
    # approximate with one-day-forward log return on close, which captures the
    # signal-to-realized-PnL relationship without engine path-dependence.
    spy_close = df["close"] if "close" in df.columns else None
    if spy_close is None:
        # The feature frame doesn't always carry SPY close; rebuild from db.
        config = load_config()
        db = Database(config["data"]["db_path"])
        spy_bars = db.get_bars("^GSPC")
        db.close()
        spy_bars["timestamp"] = pd.to_datetime(spy_bars["timestamp"])
        spy_close = (
            spy_bars.set_index("timestamp")["close"]
            .reindex(df["timestamp"]).values
        )
        df["close"] = spy_close

    df["fwd_ret_1d"] = (df["close"].shift(-1) / df["close"]) - 1.0
    return df[["timestamp", "signal_score", "close", "fwd_ret_1d"]].copy()


def rolling_z_series(
    scored: pd.DataFrame,
    baseline_mean: float,
    baseline_std: float,
    window: int = ROLLING_WINDOW_DAYS,
    min_samples: int = DRIFT_MIN_SAMPLES,
) -> pd.Series:
    """Per-day rolling mean_z, matching `TradeMetrics.backtest_divergence`.

    z_t = (rolling_mean_t - baseline_mean) / (baseline_std / sqrt(n_t))

    NaN until `min_samples` observations accumulate.
    """
    s = scored["signal_score"]
    rolling_mean = s.rolling(window=window, min_periods=min_samples).mean()
    rolling_n = s.rolling(window=window, min_periods=min_samples).count()
    se = baseline_std / np.sqrt(rolling_n)
    return (rolling_mean - baseline_mean) / se


def first_trigger_idx(z_series: pd.Series, threshold: float) -> int | None:
    """First row index where |z| >= threshold; None if never triggered."""
    mask = z_series.abs() >= threshold
    if not mask.any():
        return None
    return int(mask[mask].index[0])


def simulate_pnl(
    scored: pd.DataFrame,
    threshold: float,
    multiplier: float = 1.0,
    trigger_idx: int | None = None,
) -> dict:
    """Trivial signal -> next-day-direction P&L simulator.

    LONG when signal > threshold; SHORT when signal < -threshold; flat else.
    Position-sized at 1 unit (we report sums of fwd_ret_1d so the resulting
    numbers are interpretable as 'cumulative directional return').

    If `trigger_idx` is provided, threshold is widened by `multiplier` from
    `trigger_idx` onward (mimics AdaptiveThreshold.widen()).
    """
    eff_threshold = np.full(len(scored), threshold)
    if trigger_idx is not None:
        eff_threshold[trigger_idx:] = threshold * multiplier

    sigs = scored["signal_score"].values
    fwd = scored["fwd_ret_1d"].values
    direction = np.where(
        sigs > eff_threshold, 1.0, np.where(sigs < -eff_threshold, -1.0, 0.0)
    )
    pnl = direction * fwd
    pnl = np.nan_to_num(pnl, nan=0.0)
    n_long = int((direction == 1.0).sum())
    n_short = int((direction == -1.0).sum())
    return {
        "n_long": n_long,
        "n_short": n_short,
        "cum_pnl": float(pnl.sum()),
        "pnl_post_trigger": (
            float(pnl[trigger_idx:].sum()) if trigger_idx is not None else float("nan")
        ),
        "pnl_pre_trigger": (
            float(pnl[:trigger_idx].sum()) if trigger_idx is not None else float("nan")
        ),
    }


def cadence_first_trigger(
    z_series: pd.Series, cadence: str, threshold: float = Z_TRIGGER,
) -> int | None:
    """Find the first trigger under a given cadence.

    Cadence semantics (model produces one score per day):
      - bar_by_bar : check every new daily score (best-case faster cadence).
      - hourly_60m : production cadence; 4 checks per NYSE 15-min day means
                     at most a 1-day-of-checks delay — we approximate this as
                     "trigger detected at the same daily-resolution row, so
                     identical to bar_by_bar at daily granularity, but with
                     the caveat that intraday a 15-min model produced 4 fresh
                     samples per day vs 1 here." Since the production model is
                     daily, this equates to bar_by_bar.
      - daily      : check at end-of-day. Same daily-bar resolution -> same
                     index for a daily model.

    All three reduce to the same first-trigger row at daily resolution. This
    is itself a finding: cadence cannot beat the model's prediction frequency.
    """
    return first_trigger_idx(z_series, threshold)


def run_year(
    test_year: int, model_path: Path, features_df: pd.DataFrame, baseline: dict,
) -> dict:
    scored = predict_oos_signals(features_df, model_path, test_year)
    n = len(scored)
    if n == 0:
        return {"test_year": test_year, "error": "no rows"}

    bm = baseline["mean"]
    bs = baseline["std"]

    # Rolling z series under the production formula.
    z = rolling_z_series(scored, bm, bs)

    # Trigger under each cadence (all reduce to the same daily-resolution
    # index because the model only updates once per day; we report it
    # explicitly to make that conclusion legible).
    trig_bar = cadence_first_trigger(z, "bar_by_bar")
    trig_60m = cadence_first_trigger(z, "hourly_60m")
    trig_eod = cadence_first_trigger(z, "daily")

    # Distribution of |z| across the year for visibility.
    z_abs = z.abs().dropna()
    z_summary = {
        "n_samples_with_z": int(len(z_abs)),
        "max_abs_z": float(z_abs.max()) if len(z_abs) else float("nan"),
        "median_abs_z": float(z_abs.median()) if len(z_abs) else float("nan"),
        "frac_above_1": float((z_abs >= 1.0).mean()) if len(z_abs) else float("nan"),
        "frac_above_2": float((z_abs >= 2.0).mean()) if len(z_abs) else float("nan"),
        "frac_above_3": float((z_abs >= 3.0).mean()) if len(z_abs) else float("nan"),
    }

    base_pnl = simulate_pnl(scored, PRODUCTION_THRESHOLD, multiplier=1.0)

    # If a trigger fires, simulate the protection: widen by 1.5x from trigger
    # onward.
    triggered_pnl: dict | None = None
    if trig_bar is not None:
        triggered_pnl = simulate_pnl(
            scored,
            PRODUCTION_THRESHOLD,
            multiplier=WIDEN_MULTIPLIER,
            trigger_idx=trig_bar,
        )

    # Days from year-start to trigger (and trigger -> year-end).
    if trig_bar is not None:
        trig_date = scored["timestamp"].iloc[trig_bar].date()
        days_to_trigger = trig_bar
        days_remaining = n - trig_bar - 1
    else:
        trig_date = None
        days_to_trigger = None
        days_remaining = None

    # Signal-distribution summary for the year so we can see whether the model
    # was actually pushing extreme signals.
    sig_year = scored["signal_score"]
    sig_summary = {
        "n_signal_obs": int(len(sig_year)),
        "signal_mean": float(sig_year.mean()),
        "signal_std": float(sig_year.std()),
        "signal_min": float(sig_year.min()),
        "signal_max": float(sig_year.max()),
        "abs_above_threshold_frac": float(
            (sig_year.abs() >= PRODUCTION_THRESHOLD).mean()
        ),
        "n_long_signals": int((sig_year > PRODUCTION_THRESHOLD).sum()),
        "n_short_signals": int((sig_year < -PRODUCTION_THRESHOLD).sum()),
    }

    return {
        "test_year": test_year,
        "n_oos_days": n,
        "baseline_mean": bm,
        "baseline_std": bs,
        "signal_summary": sig_summary,
        "z_summary": z_summary,
        "first_trigger": {
            "bar_by_bar_idx": trig_bar,
            "hourly_60m_idx": trig_60m,
            "daily_idx": trig_eod,
            "date": str(trig_date) if trig_date is not None else None,
            "days_into_year": days_to_trigger,
            "days_remaining": days_remaining,
        },
        "pnl_baseline_no_widen": base_pnl,
        "pnl_with_widen_after_trigger": triggered_pnl,
        "_scored": scored,
    }


def main() -> None:
    baseline = load_baseline()
    print(
        f"Production baseline: n={baseline['n']}, "
        f"mean={baseline['mean']:+.4f}, std={baseline['std']:.4f}, "
        f"train_end_year={baseline.get('train_end_year')}"
    )
    print(f"Production signal threshold: {PRODUCTION_THRESHOLD:+.4f}")
    print(
        f"Drift trigger: |z| >= {Z_TRIGGER}; rolling window {ROLLING_WINDOW_DAYS}d; "
        f"min samples {DRIFT_MIN_SAMPLES}; widen mult {WIDEN_MULTIPLIER}"
    )

    print("\nLoading features ...")
    features_df = load_features()
    print(f"Feature frame: {len(features_df)} rows")

    print("\nFold-by-fold:")
    results = []
    for test_year, fold_file in FOLDS_OF_INTEREST:
        model_path = MODELS_DIR / fold_file
        print(f"\n--- {test_year} ({fold_file}) ---")
        res = run_year(test_year, model_path, features_df, baseline)
        results.append(res)

        sig = res["signal_summary"]
        z = res["z_summary"]
        ft = res["first_trigger"]
        print(
            f"OOS days: {res['n_oos_days']} | "
            f"signal mean {sig['signal_mean']:+.4f} std {sig['signal_std']:.4f} "
            f"range [{sig['signal_min']:+.3f}, {sig['signal_max']:+.3f}]"
        )
        print(
            f"|z| stats: max={z['max_abs_z']:.2f}, median={z['median_abs_z']:.2f}, "
            f"frac>1={z['frac_above_1']:.2%}, frac>2={z['frac_above_2']:.2%}, "
            f"frac>3={z['frac_above_3']:.2%}"
        )
        print(
            f"Signals firing: {sig['n_long_signals']} long, "
            f"{sig['n_short_signals']} short out of {sig['n_signal_obs']} bars "
            f"({sig['abs_above_threshold_frac']:.1%} active)"
        )
        if ft["bar_by_bar_idx"] is None:
            print(f"NO drift trigger (|z| never reached {Z_TRIGGER}) under any cadence")
        else:
            print(
                f"FIRST drift trigger at bar {ft['bar_by_bar_idx']} "
                f"({ft['date']}, {ft['days_into_year']} sessions into year, "
                f"{ft['days_remaining']} sessions remaining)"
            )

        base = res["pnl_baseline_no_widen"]
        wid = res["pnl_with_widen_after_trigger"]
        print(
            f"Baseline (no widen) cumulative directional return: "
            f"{base['cum_pnl']:+.4f}  ({base['n_long']} long bars, "
            f"{base['n_short']} short bars)"
        )
        if wid is not None:
            improvement = wid["cum_pnl"] - base["cum_pnl"]
            print(
                f"With 1.5x widen from trigger: cumulative return "
                f"{wid['cum_pnl']:+.4f} (delta {improvement:+.4f}); "
                f"post-trigger pnl {wid['pnl_post_trigger']:+.4f} "
                f"vs baseline post-trigger {base['cum_pnl'] - wid['pnl_pre_trigger']:+.4f}"
            )

            # Sweep alternative multipliers (and also a "halt all entries"
            # extreme = +inf threshold) to see whether ANY widen action would
            # have rescued the year. This isolates whether the drift detector
            # picks the right TIME, regardless of severity.
            print("Multiplier sweep (post-trigger directional return):")
            for mult in (1.5, 2.0, 3.0, 5.0, 10.0):
                alt = simulate_pnl(
                    scored=res["_scored"],
                    threshold=PRODUCTION_THRESHOLD,
                    multiplier=mult,
                    trigger_idx=ft["bar_by_bar_idx"],
                )
                print(
                    f"  x{mult:>4}: post-trigger pnl {alt['pnl_post_trigger']:+.4f} "
                    f"vs baseline post-trigger pnl "
                    f"{base['cum_pnl'] - wid['pnl_pre_trigger']:+.4f}"
                )

    print("\n=== Lower-threshold sensitivity (|z| >= 1.0 instead of 2.0) ===")
    print(
        "Tests whether even a hyper-sensitive drift detector would have caught "
        "these losses early — isolates whether 2020 ever had a detectable "
        "regime signal at all."
    )
    for res in results:
        scored = res["_scored"]
        bm = res["baseline_mean"]
        bs = res["baseline_std"]
        z = rolling_z_series(scored, bm, bs)
        idx = first_trigger_idx(z, 1.0)
        if idx is None:
            print(f"{res['test_year']}: no |z| >= 1.0 trigger ever fires.")
            continue
        date = scored["timestamp"].iloc[idx].date()
        base = simulate_pnl(scored, PRODUCTION_THRESHOLD, multiplier=1.0)
        post_base = base["cum_pnl"] - simulate_pnl(
            scored, PRODUCTION_THRESHOLD, multiplier=1.0,
            trigger_idx=idx,
        )["pnl_pre_trigger"]
        print(
            f"{res['test_year']}: |z|>=1.0 first triggered {date} "
            f"({idx} of {len(scored)} sessions in). "
            f"Baseline post-trigger directional return: {post_base:+.4f}"
        )
        for mult in (1.5, 2.0, 5.0, float("inf")):
            display_mult = "inf" if math.isinf(mult) else f"{mult:.1f}"
            wid = simulate_pnl(
                scored, PRODUCTION_THRESHOLD,
                multiplier=mult,
                trigger_idx=idx,
            )
            print(
                f"  widen x{display_mult}: post-trigger pnl "
                f"{wid['pnl_post_trigger']:+.4f}"
            )

    print("\n=== Summary ===")
    print(
        "All three cadences (bar-by-bar, hourly 60m, daily) collapse to the "
        "same first-trigger row because the model produces one signal per day."
    )
    print(
        "Faster polling cannot beat the model's own update cadence — "
        "intraday checks would re-read the same already-logged daily score."
    )
    for res in results:
        ft = res["first_trigger"]
        z = res["z_summary"]
        if ft["bar_by_bar_idx"] is None:
            print(
                f"{res['test_year']}: drift detector would NEVER have fired "
                f"(max |z|={z['max_abs_z']:.2f}). Cadence is irrelevant; "
                f"the model's own predictions stayed too close to baseline."
            )
        else:
            base = res["pnl_baseline_no_widen"]
            wid = res["pnl_with_widen_after_trigger"]
            improvement = (wid["cum_pnl"] - base["cum_pnl"]) if wid else 0.0
            pct = 100.0 * improvement / abs(base["cum_pnl"]) if base["cum_pnl"] else 0.0
            print(
                f"{res['test_year']}: trigger at {ft['date']} "
                f"({ft['days_into_year']} of {res['n_oos_days']} sessions in). "
                f"1.5x widen would have shifted directional return by "
                f"{improvement:+.4f} ({pct:+.1f}%)."
            )


if __name__ == "__main__":
    main()
