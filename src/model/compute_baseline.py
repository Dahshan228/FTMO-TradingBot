from __future__ import annotations

"""CLI: compute and persist the signal baseline from the latest model + features.

    python -m src.model.compute_baseline [--model models/fold_7.lgb] \
                                          [--out config/signal_baseline.json] \
                                          [--config config/settings.yaml]

Reads bars from the SQLite database, builds the multi-ticker feature frame,
scores every complete row through the configured model, then writes mean/std/n
to the output path. Re-run after each retraining.
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.data.database import Database
from src.features.engine import compute_features
from src.model.baseline import compute_baseline, save_baseline
from src.model.predict import predict_signal


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    log = logging.getLogger(__name__)

    parser = argparse.ArgumentParser(description="Compute backtest signal baseline")
    parser.add_argument("--config", default="config/settings.yaml")
    parser.add_argument("--model", default=None, help="Path to LightGBM model (default: model.path in config)")
    parser.add_argument("--out", default="config/signal_baseline.json")
    parser.add_argument(
        "--primary", default=None,
        help="Override primary instrument (default: SPY). Use ^GSPC for the MT5/FTMO US500 path. "
             "Shorthand 'GSPC' becomes '^GSPC'.",
    )
    parser.add_argument(
        "--train-end-year",
        type=int,
        default=None,
        help=(
            "Last year (inclusive) of training data to include in the baseline. "
            "Rows with date > Dec 31 of this year are excluded to prevent OOS leakage. "
            "If omitted, defaults to data_end_year - 1 (most recent complete train fold)."
        ),
    )
    args = parser.parse_args()

    config = load_config(args.config)
    model_path = args.model or config.get("model", {}).get("path")
    if not model_path or not Path(model_path).exists():
        log.error(f"Model not found: {model_path}")
        return 1

    primary_symbol = "SPY"
    if args.primary:
        # Pass through symbols that already carry yfinance / non-yfinance
        # markers: ``^`` (cash indices like ^GSPC, ^VIX), ``=`` (FX pairs
        # like DXY=F), ``.`` (FTMO MT5 symbols like US500.sim, BTCUSD.sim).
        # Otherwise prefix ``^`` for cash-index style. Previous code did
        # ``f"^{primary}"`` for any input not starting with ``^``, which
        # produced ``^US500.sim`` from ``US500.sim`` — yfinance can't
        # resolve that and the baseline was silently computed against
        # whatever fallback symbol was in the bars dict.
        p = args.primary
        if p.startswith("^") or "=" in p or "." in p:
            primary_symbol = p
        else:
            primary_symbol = f"^{p}"
    log.info(f"Primary instrument: {primary_symbol}")

    db = Database(config["data"]["db_path"])
    tickers = list(config["data"].get("tickers", []))
    if primary_symbol not in tickers:
        tickers.insert(0, primary_symbol)
    bars: dict[str, pd.DataFrame] = {}
    for t in tickers:
        df = db.get_bars(t)
        if df.empty:
            log.warning(f"No bars for {t}, skipping")
            continue
        bars[t] = df
    if not bars:
        log.error("No bar data found in database — run backfill first")
        return 2

    # Alias the primary as "SPY" for the feature engine (same pattern as run_training).
    if primary_symbol != "SPY" and primary_symbol in bars:
        bars["SPY"] = bars[primary_symbol]

    features = compute_features(bars)
    feature_cols = config.get("model", {}).get("features", [])
    cols = feature_cols or [c for c in features.columns if c != "timestamp"]
    complete = features.dropna(subset=cols)
    if complete.empty:
        log.error("No complete feature rows available")
        return 3

    # --- OOS leakage guard: restrict to training data only ---
    # Determine the train_end_year cutoff. The most recent walk-forward fold's
    # test year is typically the last year in the dataset; its train_end_year is
    # one less. Default: max(year in data) - 1, so the OOS test fold is excluded.
    timestamp_col = "timestamp" if "timestamp" in complete.columns else complete.index.name
    if timestamp_col and timestamp_col in complete.columns:
        years = pd.to_datetime(complete[timestamp_col]).dt.year
    else:
        # Index is datetime
        years = pd.to_datetime(complete.index).year

    data_end_year = int(years.max())
    train_end_year: int = args.train_end_year if args.train_end_year is not None else data_end_year - 1

    before_filter = len(complete)
    complete = complete[years <= train_end_year]
    after_filter = len(complete)
    log.info(
        f"OOS filter: train_end_year={train_end_year}, "
        f"kept {after_filter}/{before_filter} rows (dropped {before_filter - after_filter} OOS rows)"
    )

    if complete.empty:
        log.error(
            f"No rows remain after filtering to train_end_year={train_end_year}. "
            "Check that your data covers years before that cutoff, or adjust --train-end-year."
        )
        return 3

    log.info(f"Scoring {len(complete)} rows through {model_path}")
    scores = [predict_signal(model_path, complete[cols].iloc[i]) for i in range(len(complete))]

    baseline = compute_baseline(scores, model_path=model_path, train_end_year=train_end_year)
    save_baseline(args.out, baseline)
    log.info(f"Baseline saved → {args.out}: n={baseline['n']} mean={baseline['mean']:+.4f} "
             f"std={baseline['std']:.4f} train_end_year={baseline['train_end_year']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
