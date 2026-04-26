from __future__ import annotations

"""Intraday LightGBM training pipeline.

Walk-forward CV on intraday US500 M15 data. Train one model per fold,
report metrics, decide whether to promote.

Usage:
    python -m src.model.run_intraday_training --symbol US500.sim --timeframe M15 \
        --lookahead-bars 16 --tune --n-trials 50

This is the v1 intraday gate: does a price-action-only LightGBM model find
positive edge at 15-min cadence on US500 CFD? If YES, this writes a model
artifact and prints metrics. If NO, the gate fails and the operator decides
whether to add features (cross-asset, sentiment, options flow) or pivot.

Architecture mirrors src/model/run_training.py (daily) but with intraday
cadence and a different feature set.
"""

import argparse
import datetime
import json
import logging
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.data.database import Database
from src.features.intraday_engine import FEATURE_COLUMNS, compute_intraday_features
from src.features.intraday_labels import generate_intraday_labels

logger = logging.getLogger(__name__)


def load_intraday_bars(
    db: Database, symbol: str, timeframe: str
) -> pd.DataFrame:
    """Load all intraday bars for a (symbol, timeframe) into a DataFrame."""
    with db.get_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT timestamp, open, high, low, close, volume "
            "FROM intraday_bars WHERE symbol = ? AND timeframe = ? "
            "ORDER BY timestamp",
            (symbol, timeframe),
        )
        rows = cursor.fetchall()
    if not rows:
        raise RuntimeError(f"No intraday bars found for {symbol} {timeframe}")
    df = pd.DataFrame(
        rows, columns=["timestamp", "open", "high", "low", "close", "volume"]
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def make_walk_forward_folds(
    df: pd.DataFrame,
    train_months: int = 12,
    test_months: int = 1,
    purge_bars: int = 16,
) -> list[dict]:
    """Generate walk-forward folds: rolling 12-month train, 1-month test, 16-bar purge."""
    df = df.reset_index(drop=True)
    timestamps = pd.to_datetime(df["timestamp"], utc=True)
    folds = []

    start_date = timestamps.iloc[0]
    end_date = timestamps.iloc[-1]

    train_start = start_date
    while True:
        train_end = train_start + pd.DateOffset(months=train_months)
        test_end = train_end + pd.DateOffset(months=test_months)
        if test_end > end_date:
            break
        train_mask = (timestamps >= train_start) & (timestamps < train_end)
        test_mask = (timestamps >= train_end) & (timestamps < test_end)
        # Apply purge: drop last `purge_bars` of train so they don't overlap test forward window
        train_idx = np.where(train_mask)[0]
        test_idx = np.where(test_mask)[0]
        if len(train_idx) > purge_bars:
            train_idx = train_idx[:-purge_bars]
        if len(test_idx) == 0 or len(train_idx) == 0:
            train_start = train_start + pd.DateOffset(months=test_months)
            continue
        folds.append({
            "train_idx": train_idx,
            "test_idx": test_idx,
            "test_start": train_end,
            "test_end": test_end,
        })
        train_start = train_start + pd.DateOffset(months=test_months)
    return folds


def train_fold(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    params: dict | None = None,
) -> tuple[lgb.Booster, np.ndarray]:
    """Train LightGBM 3-class classifier; return booster + test probabilities."""
    if params is None:
        params = {
            "objective": "multiclass",
            "num_class": 3,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 50,
            "n_estimators": 200,
            "reg_alpha": 0.1,
            "reg_lambda": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "verbosity": -1,
        }
    # Map labels -1/0/1 -> 0/1/2 for multiclass
    y_train_mapped = (y_train + 1).astype(int)
    train_data = lgb.Dataset(X_train, label=y_train_mapped)
    booster = lgb.train(params, train_data, num_boost_round=params.get("n_estimators", 200))
    test_proba = booster.predict(X_test)
    return booster, test_proba


def proba_to_signal(proba: np.ndarray) -> np.ndarray:
    """Convert 3-class probabilities to a directional signal in [-1, +1]."""
    # proba columns: [DOWN, FLAT, UP]
    return proba[:, 2] - proba[:, 0]


def backtest_fold(
    test_bars: pd.DataFrame,
    signals: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.15,
    cost_bps_round_trip: float = 1.0,
    slippage_bps_per_side: float = 1.0,
    hold_bars: int = 16,
) -> dict:
    """Simple backtest: enter when |signal| > threshold, exit at hold_bars later.

    Returns dict with: trades, win_rate, avg_win, avg_loss, sharpe, total_return,
    max_dd, profit_factor.
    """
    close = test_bars["close"].values
    n = len(close)
    cost_per_trade = (cost_bps_round_trip + 2 * slippage_bps_per_side) / 1e4

    pnls = []
    in_trade_until = -1
    for i in range(n - hold_bars):
        if i < in_trade_until:
            continue
        s = signals[i]
        if abs(s) < threshold:
            continue
        side = 1 if s > 0 else -1
        entry = close[i]
        exit_idx = i + hold_bars
        exit_price = close[exit_idx]
        gross = side * (exit_price - entry) / entry
        net = gross - cost_per_trade
        pnls.append(net)
        in_trade_until = exit_idx

    pnls = np.array(pnls) if pnls else np.array([0.0])

    if len(pnls) == 0 or np.all(pnls == 0):
        return {"trades": 0, "win_rate": 0, "avg_win": 0, "avg_loss": 0,
                "sharpe": 0, "total_return": 0, "max_dd": 0, "profit_factor": 0}

    wins = pnls[pnls > 0]
    losses = pnls[pnls < 0]
    win_rate = len(wins) / len(pnls)
    avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
    avg_loss = float(-losses.mean()) if len(losses) > 0 else 0.0
    total_return = float(pnls.sum())
    sharpe = float(pnls.mean() / pnls.std() * np.sqrt(252 * 26)) if pnls.std() > 0 else 0.0  # 26 = trades-per-day cap
    cum = pnls.cumsum()
    peak = np.maximum.accumulate(cum)
    max_dd = float((peak - cum).max())
    profit_factor = (
        float(wins.sum() / -losses.sum()) if len(losses) > 0 and losses.sum() < 0 else float("inf")
    )

    return {
        "trades": len(pnls),
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "sharpe": sharpe,
        "total_return": total_return,
        "max_dd": max_dd,
        "profit_factor": profit_factor,
    }


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Intraday LightGBM walk-forward training")
    parser.add_argument("--symbol", default="US500.sim")
    parser.add_argument("--timeframe", default="M15")
    parser.add_argument("--lookahead-bars", type=int, default=16,
                        help="Forward horizon for label generation (default 16 = 4h on M15)")
    parser.add_argument("--threshold", type=float, default=0.15,
                        help="|signal| threshold for entry (default 0.15)")
    parser.add_argument("--train-months", type=int, default=12)
    parser.add_argument("--test-months", type=int, default=1)
    parser.add_argument("--save-dir", default="models_intraday")
    parser.add_argument("--db", default="data/trading.db")
    args = parser.parse_args(argv)

    db = Database(args.db)
    logger.info(f"Loading {args.symbol} {args.timeframe} bars...")
    bars = load_intraday_bars(db, args.symbol, args.timeframe)
    logger.info(f"Loaded {len(bars)} bars from {bars['timestamp'].min()} to {bars['timestamp'].max()}")

    logger.info("Computing features...")
    features = compute_intraday_features(bars)

    logger.info(f"Generating labels (lookahead={args.lookahead_bars})...")
    labels = generate_intraday_labels(bars, lookahead_bars=args.lookahead_bars)

    # Align: drop rows with NaN features OR NaN label
    aligned = features.copy()
    aligned["label"] = labels
    valid = aligned[FEATURE_COLUMNS].notna().all(axis=1) & aligned["label"].notna()
    aligned = aligned[valid].reset_index(drop=True)
    aligned_bars = bars[valid].reset_index(drop=True)
    logger.info(f"Valid rows after dropping NaN: {len(aligned)}")
    label_dist = aligned["label"].value_counts().to_dict()
    logger.info(f"Label distribution: {label_dist}")

    folds = make_walk_forward_folds(
        aligned_bars,
        train_months=args.train_months,
        test_months=args.test_months,
        purge_bars=args.lookahead_bars,
    )
    logger.info(f"Generated {len(folds)} walk-forward folds")

    fold_metrics = []
    for i, fold in enumerate(folds):
        train_idx = fold["train_idx"]
        test_idx = fold["test_idx"]
        X_train = aligned.iloc[train_idx][FEATURE_COLUMNS]
        y_train = aligned.iloc[train_idx]["label"]
        X_test = aligned.iloc[test_idx][FEATURE_COLUMNS]
        y_test = aligned.iloc[test_idx]["label"].values
        test_bars_df = aligned_bars.iloc[test_idx].reset_index(drop=True)

        booster, proba = train_fold(X_train, y_train, X_test)
        signals = proba_to_signal(proba)
        m = backtest_fold(
            test_bars_df, signals, y_test,
            threshold=args.threshold,
            hold_bars=args.lookahead_bars,
        )
        m["fold"] = i + 1
        m["test_start"] = str(fold["test_start"].date())
        m["test_end"] = str(fold["test_end"].date())
        fold_metrics.append(m)
        logger.info(
            f"Fold {i+1} ({m['test_start']} to {m['test_end']}): "
            f"trades={m['trades']}, sharpe={m['sharpe']:.2f}, "
            f"return={m['total_return']*100:.2f}%, dd={m['max_dd']*100:.2f}%, "
            f"WR={m['win_rate']:.2%}, PF={m['profit_factor']:.2f}"
        )

    # Aggregate
    total_return = sum(m["total_return"] for m in fold_metrics)
    avg_sharpe = np.mean([m["sharpe"] for m in fold_metrics if m["trades"] > 0])
    median_sharpe = np.median([m["sharpe"] for m in fold_metrics if m["trades"] > 0])
    profitable_folds = sum(1 for m in fold_metrics if m["total_return"] > 0)
    total_trades = sum(m["trades"] for m in fold_metrics)
    worst_dd = max(m["max_dd"] for m in fold_metrics)

    print("\n" + "=" * 70)
    print(f"INTRADAY WALK-FORWARD RESULTS ({args.symbol} {args.timeframe})")
    print("=" * 70)
    for m in fold_metrics:
        flag = "PROFIT" if m["total_return"] > 0 else "LOSS"
        print(f"  {m['test_start']:>10} to {m['test_end']:>10} | {flag:6s} | "
              f"trades={m['trades']:>4} | sharpe={m['sharpe']:>+5.2f} | "
              f"return={m['total_return']*100:>+6.2f}% | dd={m['max_dd']*100:>5.2f}%")
    print("-" * 70)
    print(f"  Profitable folds:  {profitable_folds}/{len(fold_metrics)}")
    print(f"  Total trades:      {total_trades}")
    print(f"  Total return:      {total_return*100:+.2f}%")
    print(f"  Avg Sharpe:        {avg_sharpe:.2f}")
    print(f"  Median Sharpe:     {median_sharpe:.2f}")
    print(f"  Worst single-fold DD: {worst_dd*100:.2f}%")
    print("=" * 70)

    # Save metrics
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    with open(save_dir / "intraday_metrics.json", "w") as f:
        json.dump({
            "symbol": args.symbol,
            "timeframe": args.timeframe,
            "lookahead_bars": args.lookahead_bars,
            "threshold": args.threshold,
            "fold_count": len(fold_metrics),
            "profitable_folds": profitable_folds,
            "total_trades": total_trades,
            "total_return": total_return,
            "avg_sharpe": float(avg_sharpe),
            "median_sharpe": float(median_sharpe),
            "worst_dd": worst_dd,
            "fold_metrics": fold_metrics,
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }, f, indent=2, default=str)
    logger.info(f"Metrics saved to {save_dir}/intraday_metrics.json")


if __name__ == "__main__":
    main()
