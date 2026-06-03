from __future__ import annotations

import json
import logging
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.execution.backtest import run_backtest
from src.model.backtest import backtest_signals, compute_metrics
from src.model.predict import signal_score_from_proba
from src.risk.swap_rates import EQUITY_SWAP_PCT_PER_DAY

logger = logging.getLogger(__name__)

# Walk-forward fold base: expanding-window scheme starting at FIRST_TEST_YEAR.
# Default stride is 1 so every year after first_test_year gets tested OOS.
# The prior stride-2 scheme left even years only in training sets, which could
# overstate robustness on promotion runs (half the historical regimes were
# never evaluated out-of-sample). Pass stride=2 to generate_fold_defs for
# legacy reproducibility.
FIRST_TEST_YEAR = 2013
DEFAULT_WALK_FORWARD_STRIDE = 1

# Historic fallback kept in case data is sparse; real fold list is derived
# from the data via generate_fold_defs() so newly ingested years (2026+) are
# always covered.
FOLD_DEFS = [
    (2012, 2013),
    (2013, 2014),
    (2014, 2015),
    (2015, 2016),
    (2016, 2017),
    (2017, 2018),
    (2018, 2019),
    (2019, 2020),
    (2020, 2021),
    (2021, 2022),
    (2022, 2023),
    (2023, 2024),
    (2024, 2025),
]

# Trading days between train and test. Must strictly exceed the label
# generation horizon: a label at t references future bars through
# t + horizon, so the last `horizon` training rows would otherwise overlap
# the test window and leak signal. 14 covers fixed-horizon lookahead=4 plus
# a margin AND triple-barrier max_holding up to 10 daily bars. If you bump
# max_holding higher than 12, also bump this — embargo must strictly exceed
# the max forward dependency or fold Sharpe inflates from look-ahead.
EMBARGO_DAYS = 14


def generate_fold_defs(
    data_end_year: int,
    first_test_year: int = FIRST_TEST_YEAR,
    stride: int = DEFAULT_WALK_FORWARD_STRIDE,
) -> list[tuple[int, int]]:
    """Build (train_end_year, test_year) pairs covering years from
    first_test_year up to data_end_year.

    stride=1 (default) produces consecutive-year folds so every historical
    year gets direct OOS evaluation. stride=2 reproduces the original
    every-other-year scheme for back-compat. Train always ends the year
    before the test year.
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    pairs: list[tuple[int, int]] = []
    test_year = first_test_year
    while test_year <= data_end_year:
        pairs.append((test_year - 1, test_year))
        test_year += stride
    return pairs

LABEL_MAP = {"DOWN": 0, "FLAT": 1, "UP": 2}

DEFAULT_PARAMS = {
    "objective": "multiclass",
    "num_class": 3,
    "metric": "multi_logloss",
    "verbosity": -1,
    "seed": 42,
    "n_jobs": -1,
    "num_leaves": 31,
    "learning_rate": 0.05,
    "min_child_samples": 50,
    "n_estimators": 500,
    "reg_alpha": 0.1,
    "reg_lambda": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    # ATR-adaptive labels can be FLAT-dominant; balance prevents predict-FLAT-always collapse.
    "class_weight": "balanced",
}


def walk_forward_splits(
    features_df: pd.DataFrame,
    labels: pd.Series,
    embargo_days: int = EMBARGO_DAYS,
    fold_defs: list[tuple[int, int]] | None = None,
    stride: int = DEFAULT_WALK_FORWARD_STRIDE,
    lookahead_bars: int | None = None,
    triple_barrier_max_holding_bars: int | None = None,
) -> list[dict]:
    """Generate purged walk-forward CV splits.

    Args:
        features_df: DataFrame with 'timestamp' column + 12 feature columns.
        labels: Series of "UP"/"FLAT"/"DOWN" labels, aligned with features_df.
        embargo_days: Trading days to skip between train and test.
        fold_defs: Explicit (train_end_year, test_year) list. When None,
            derived from the data so 2026+ data extends folds automatically.
        stride: Year step between consecutive test folds when fold_defs is
            auto-derived. Default 1 (every year OOS); pass 2 for the legacy
            every-other-year scheme.
        lookahead_bars: Fixed-horizon label lookahead (config key
            ``model.lookahead_bars``). When provided, asserted strictly less
            than ``embargo_days`` so label leakage is impossible. Pass None
            to skip the assertion (e.g. unit-test fixtures with no config).
        triple_barrier_max_holding_bars: Triple-barrier label maximum holding
            window (config key ``model.triple_barrier_max_holding_bars``).
            Same assertion semantics as ``lookahead_bars``. Whichever of the
            two horizons is larger drives the actual forward dependency.

    Returns:
        List of fold dicts, each with:
            X_train, y_train, X_test, y_test (DataFrames/arrays)
            train_end_year, test_year (ints for logging)

    Raises:
        ValueError: If ``embargo_days`` does NOT strictly exceed the max of
            the provided horizon parameters. The walk-forward embargo must
            cover the entire forward dependency window of the label
            generator; otherwise the last ``horizon`` training rows carry
            labels that peek into the test set and silently leak signal
            into the fold metrics that drive promotion.
    """
    # Runtime guard against silent label leakage. The default EMBARGO_DAYS=14
    # is calibrated for lookahead_bars=4 and triple_barrier_max_holding_bars=8
    # (both below 14). If a user bumps either config value past EMBARGO_DAYS
    # without updating the embargo, training rows close to the train/test
    # boundary would carry labels whose forward window overlaps the test set.
    # Fail loudly here so misconfigurations never reach a promotion decision.
    horizons = [h for h in (lookahead_bars, triple_barrier_max_holding_bars) if h is not None]
    if horizons:
        max_horizon = max(horizons)
        if embargo_days <= max_horizon:
            raise ValueError(
                f"walk_forward_splits: embargo_days={embargo_days} must "
                f"strictly exceed max label horizon ({max_horizon}: "
                f"lookahead_bars={lookahead_bars}, "
                f"triple_barrier_max_holding_bars={triple_barrier_max_holding_bars}). "
                f"Without this, the last {max_horizon} training rows carry "
                f"labels that overlap the test window and silently leak "
                f"forward signal into fold metrics. Either lower the label "
                f"horizon or raise EMBARGO_DAYS in src/model/train.py."
            )

    ts = pd.to_datetime(features_df["timestamp"])

    if fold_defs is None:
        # Use the last year with a full December of data as the upper bound —
        # partial years produce noisy metrics and shouldn't define the final
        # test fold. Fallback to max year when no December rows exist yet.
        years_with_dec = ts[ts.dt.month == 12].dt.year.unique()
        if len(years_with_dec) > 0:
            data_end_year = int(years_with_dec.max())
        elif len(ts) > 0:
            year_max = ts.dt.year.max()
            if pd.isna(year_max):
                # Empty/all-NaN timestamps — no folds derivable. Returning
                # [] here keeps integration tests with tiny synthetic datasets
                # from crashing the splitter; production callers always pass
                # real timestamps and never hit this branch.
                return []
            data_end_year = int(year_max)
        else:
            return []
        fold_defs = generate_fold_defs(data_end_year=data_end_year, stride=stride)

    folds = []
    for train_end_year, test_year in fold_defs:
        # Training: all data up to end of train_end_year
        train_mask = ts.dt.year <= train_end_year

        # Test: all data in test_year
        test_mask = ts.dt.year == test_year

        # Drop NaN labels first, then apply embargo to valid rows only
        valid_labels = labels.notna()
        train_mask = train_mask & valid_labels
        test_mask = test_mask & valid_labels

        # Apply embargo: remove last embargo_days valid rows from training
        train_timestamps = ts[train_mask]
        if len(train_timestamps) == 0:
            continue
        embargo_cutoff = train_timestamps.sort_values().iloc[-embargo_days:]
        embargo_mask = ts.isin(embargo_cutoff)
        train_mask = train_mask & ~embargo_mask

        X_train = features_df.loc[train_mask].reset_index(drop=True)
        y_train = labels.loc[train_mask].map(LABEL_MAP).values
        X_test = features_df.loc[test_mask].reset_index(drop=True)
        y_test = labels.loc[test_mask].map(LABEL_MAP).values

        folds.append({
            "X_train": X_train,
            "y_train": y_train,
            "X_test": X_test,
            "y_test": y_test,
            "train_end_year": train_end_year,
            "test_year": test_year,
        })

    return folds


def train_fold(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    params: dict | None = None,
    *,
    early_stopping_rounds: int = 50,
    val_fraction: float = 0.15,
    val_purge_bars: int = 8,
) -> tuple[lgb.Booster, np.ndarray]:
    """Train LightGBM on one fold and predict on test set.

    Uses the tail ``val_fraction`` of the (time-ordered) training window as an
    embargoed validation set and stops boosting when validation logloss fails
    to improve for ``early_stopping_rounds``. Without early stopping, 500
    trees on a noisy 12-feature multiclass target reliably overfit; every
    published fold Sharpe in the audit reflected that overfit model.

    The split is strictly time-ordered (last rows = validation) so we never
    validate on data the model has memorized from earlier in the same window.
    Validation ends at ``train_end_year`` boundary; the natural gap between
    that boundary and the next test year plus ``EMBARGO_DAYS`` is the train /
    test embargo.

    Args:
        X_train: Training features (no timestamp column).
        y_train: Training labels (0=DOWN, 1=FLAT, 2=UP).
        X_test: Test features (no timestamp column).
        params: LightGBM parameters. Defaults to DEFAULT_PARAMS.
        early_stopping_rounds: Boosting rounds with no val-loss improvement
            before training halts. Pass 0 to disable.
        val_fraction: Fraction of training data used for early-stopping
            validation. 0.15 = last 15% of (time-ordered) rows.

    Returns:
        (trained model, test probabilities array of shape (n_test, 3))
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    n_estimators = p.pop("n_estimators", 500)

    # Drop timestamp if present
    feature_cols = [c for c in X_train.columns if c != "timestamp"]
    X = X_train[feature_cols]
    n = len(X)
    use_early_stop = (
        early_stopping_rounds > 0
        and val_fraction > 0
        and n >= 200  # too few rows for a meaningful validation split
    )

    if use_early_stop:
        split = n - max(50, int(n * val_fraction))
        # Purge gap: labels at row t reference forward returns through
        # t + lookahead_bars (or t + triple_barrier_max_holding_bars for
        # triple-barrier). The last `val_purge_bars` rows of train_X carry
        # labels whose target windows overlap the first rows of val_X. Without
        # this purge, early-stopping picks a tree count biased on leaked val
        # signal, inflating the chosen booster size. Default 8 = max of fixed
        # 4-bar lookahead and 8-bar triple-barrier max_holding.
        purge = max(0, int(val_purge_bars))
        train_X = X.iloc[: max(1, split - purge)]
        train_y = y_train[: max(1, split - purge)]
        val_X = X.iloc[split:]
        val_y = y_train[split:]
        train_data = lgb.Dataset(train_X, label=train_y)
        val_data = lgb.Dataset(val_X, label=val_y, reference=train_data)
        callbacks = [
            lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False),
            lgb.log_evaluation(period=0),
        ]
        model = lgb.train(
            p, train_data,
            num_boost_round=n_estimators,
            valid_sets=[val_data],
            valid_names=["val"],
            callbacks=callbacks,
        )
    else:
        train_data = lgb.Dataset(X, label=y_train)
        model = lgb.train(p, train_data, num_boost_round=n_estimators)
    proba = model.predict(X_test[feature_cols])
    return model, proba


def run_walk_forward(
    features_df: pd.DataFrame,
    labels: pd.Series,
    prices: pd.Series,
    params: dict | None = None,
    save_dir: str | None = None,
    signal_threshold: float = 0.3,
    cost_bps: float = 10,
    stride: int = DEFAULT_WALK_FORWARD_STRIDE,
    lookahead_bars: int | None = None,
    triple_barrier_max_holding_bars: int | None = None,
) -> dict:
    """Run full walk-forward CV: train each fold, backtest, collect metrics.

    Args:
        features_df: DataFrame with 'timestamp' + 12 feature columns.
        labels: Series of "UP"/"FLAT"/"DOWN" labels.
        prices: SPY close prices, must share the same RangeIndex as features_df.
        params: LightGBM parameters (optional, defaults used otherwise).
        save_dir: Directory to save models and results (optional).
        signal_threshold: Entry/exit threshold for backtester.
        cost_bps: Round-trip cost in basis points.
        stride: Year step between consecutive test folds (default 1 for
            every-year OOS coverage; pass 2 for legacy stride-2 scheme).

    Returns:
        Dict with:
            fold_metrics: list of per-fold metric dicts
            fold_models: list of trained LightGBM Boosters
            fold_predictions: list of signal score arrays
    """
    prices = prices.reset_index(drop=True)
    folds = walk_forward_splits(
        features_df, labels, stride=stride,
        lookahead_bars=lookahead_bars,
        triple_barrier_max_holding_bars=triple_barrier_max_holding_bars,
    )
    ts = pd.to_datetime(features_df["timestamp"])

    fold_metrics = []
    fold_models = []
    fold_predictions = []

    for i, fold in enumerate(folds):
        logger.info(f"Fold {i+1}: train ≤{fold['train_end_year']} → test {fold['test_year']}")

        model, proba = train_fold(fold["X_train"], fold["y_train"], fold["X_test"], params)
        signals = np.array([signal_score_from_proba(row) for row in proba])

        # Get prices for test period
        test_mask = ts.dt.year == fold["test_year"]
        valid_labels = labels.notna()
        test_mask = test_mask & valid_labels
        test_prices = prices.loc[test_mask].reset_index(drop=True)

        # Shift signals by one bar: live trades day t using T-1 features. Without
        # this shift the backtest enters at close[i] using features derived from
        # close[i], which is lookahead and overstates Sharpe.
        signal_series = pd.Series(signals).shift(1).fillna(0.0)

        # Backtest
        trades = backtest_signals(test_prices, signal_series,
                                  threshold=signal_threshold, cost_bps=cost_bps)

        # Daily returns for Sharpe/drawdown — computed from the real bar-by-bar
        # price path during each trade's holding period so intra-trade drawdowns
        # show up in the risk stats. See _daily_returns_from_trades docstring.
        daily_returns = _daily_returns_from_trades(trades, test_prices, len(test_prices))

        metrics = compute_metrics(trades, daily_returns)
        metrics["test_year"] = fold["test_year"]
        fold_metrics.append(metrics)
        fold_models.append(model)
        fold_predictions.append(signals)

        logger.info(f"  Fold {i+1} result: {metrics['num_trades']} trades, "
                     f"Sharpe={metrics['sharpe']:.2f}, "
                     f"net_return={metrics['net_return']:.4f}")

    # Save if requested
    if save_dir:
        _save_results(save_dir, fold_models, fold_metrics)

    return {
        "fold_metrics": fold_metrics,
        "fold_models": fold_models,
        "fold_predictions": fold_predictions,
    }


def run_walk_forward_exec_engine(
    features_df: pd.DataFrame,
    labels: pd.Series,
    ohlc_df: pd.DataFrame,
    atr: pd.Series,
    config: dict,
    params: dict | None = None,
    save_dir: str | None = None,
    stride: int = DEFAULT_WALK_FORWARD_STRIDE,
    regimes: pd.Series | None = None,
    lookahead_bars: int | None = None,
    triple_barrier_max_holding_bars: int | None = None,
) -> dict:
    """Walk-forward CV using the real ExecutionEngine (stops, cooldown, sizing).

    Produces fold_metrics with the same keys expected by the promotion gate so
    callers can swap this in for run_walk_forward to evaluate promotion against
    realistic live-execution behaviour.

    Args:
        features_df: DataFrame with 'timestamp' column + feature columns.
        labels: Series of "UP"/"FLAT"/"DOWN" labels, aligned with features_df.
        ohlc_df: DataFrame with columns [timestamp, open, high, low, close, volume],
            aligned with features_df.
        atr: ATR values aligned with ohlc_df / features_df.
        config: Full trading config dict — used by ExecutionEngine.
        params: LightGBM parameters (optional).
        save_dir: Directory to save models + metrics (optional).
        stride: Year step between consecutive test folds (default 1 for
            every-year OOS coverage).
        regimes: Per-bar regime label series aligned with ohlc_df. When
            provided, the engine's regime_blocks gate (default ["crisis"])
            applies during walk-forward — matching live behaviour.  Without
            this the gate is silently disabled, materially understating the
            equity bot's expected performance because crisis bars (VIX>=35,
            e.g. COVID March 2020) get traded in walk-forward but blocked
            live.
    """
    ohlc_df = ohlc_df.reset_index(drop=True)
    atr = atr.reset_index(drop=True)
    if regimes is not None:
        regimes = regimes.reset_index(drop=True)
    folds = walk_forward_splits(
        features_df, labels, stride=stride,
        lookahead_bars=lookahead_bars,
        triple_barrier_max_holding_bars=triple_barrier_max_holding_bars,
    )
    ts = pd.to_datetime(features_df["timestamp"])
    valid_labels = labels.notna()

    fold_metrics: list[dict] = []
    fold_models: list[lgb.Booster] = []
    fold_predictions: list[np.ndarray] = []

    for i, fold in enumerate(folds):
        logger.info(
            f"Fold {i+1} (exec engine): train ≤{fold['train_end_year']} → test {fold['test_year']}"
        )

        model, proba = train_fold(fold["X_train"], fold["y_train"], fold["X_test"], params)
        signals = np.array([signal_score_from_proba(row) for row in proba])

        test_mask = (ts.dt.year == fold["test_year"]) & valid_labels
        test_ohlc = ohlc_df.loc[test_mask].reset_index(drop=True)
        test_atr = atr.loc[test_mask].reset_index(drop=True)
        test_regimes = (
            regimes.loc[test_mask].reset_index(drop=True)
            if regimes is not None else None
        )
        n_rows = min(len(test_ohlc), len(signals))
        test_ohlc = test_ohlc.iloc[:n_rows].reset_index(drop=True)
        test_atr = test_atr.iloc[:n_rows].reset_index(drop=True)
        if test_regimes is not None:
            test_regimes = test_regimes.iloc[:n_rows].reset_index(drop=True)
        # Shift to match live T-1 behaviour — see run_walk_forward for rationale.
        signal_series = pd.Series(signals[:n_rows]).shift(1).fillna(0.0)

        # Pull cost / slippage knobs from config.backtest so the promotion gate
        # evaluates the same cost model that settings.yaml prescribes. Defaults
        # approximate a liquid-SPY regime; vol-scaled slippage is ON so stressed
        # fold P&L reflects widening spreads rather than a constant-bps optimism.
        bt_cfg = config.get("backtest", {}) or {}
        result = run_backtest(
            prices=test_ohlc,
            signals=signal_series,
            atr=test_atr,
            config=config,
            # Walk-forward backtests run on daily bars; tighten trailing-stop
            # accounting so we don't credit same-bar activate+fire exits that
            # the live 15-min path may not actually hit.
            daily_bar_mode=True,
            cost_bps=float(bt_cfg.get("cost_bps", 10.0)),
            slippage_bps=float(bt_cfg.get("slippage_bps", 2.0)),
            slippage_atr_scale=float(bt_cfg.get("slippage_atr_scale", 1.0)),
            slippage_atr_ref_pct=float(bt_cfg.get("slippage_atr_ref_pct", 0.01)),
            slippage_max_multiplier=float(bt_cfg.get("slippage_max_multiplier", 5.0)),
            # Charge the US500 long swap so the promotion gate + fold_metrics
            # reflect honest economics (red-team 2026-06-02: this was uncounted,
            # ~$0.5K/yr optimism). Takes effect on the next retrain.
            swap_pct_per_day=float(bt_cfg.get("equity_swap_pct_per_day", EQUITY_SWAP_PCT_PER_DAY)),
            regimes=test_regimes,
        )

        metrics = _exec_backtest_to_fold_metrics(result)
        metrics["test_year"] = fold["test_year"]
        fold_metrics.append(metrics)
        fold_models.append(model)
        fold_predictions.append(signals)

        logger.info(
            f"  Fold {i+1} (exec engine) result: {metrics['num_trades']} trades, "
            f"Sharpe={metrics['sharpe']:.2f}, net_return={metrics['net_return']:.4f}"
        )

    if save_dir:
        _save_results(save_dir, fold_models, fold_metrics)

    return {
        "fold_metrics": fold_metrics,
        "fold_models": fold_models,
        "fold_predictions": fold_predictions,
    }


def _exec_backtest_to_fold_metrics(result) -> dict:
    """Convert execution backtest result → promotion-gate fold_metrics dict."""
    trades = result.trades
    num_trades = len(trades)
    summary = result.summary

    if num_trades == 0:
        return {
            "net_return": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "win_rate": 0.0,
            "payoff_ratio": 0.0,
            "profit_factor": 0.0,
            "num_trades": 0,
            "avg_win": 0.0,
            "avg_loss": 0.0,
        }

    pnls = [t["pnl"] for t in trades]
    winners = [p for p in pnls if p > 0]
    losers = [p for p in pnls if p <= 0]

    avg_win = float(np.mean(winners)) if winners else 0.0
    avg_loss = abs(float(np.mean(losers))) if losers else 0.0
    payoff_ratio = avg_win / avg_loss if avg_loss > 0 else float("inf")

    return {
        "net_return": float(summary["total_return"]),
        "sharpe": float(summary["sharpe"]),
        "max_drawdown": float(abs(summary["max_drawdown"])),
        "win_rate": float(summary["win_rate"]),
        "payoff_ratio": payoff_ratio,
        "profit_factor": float(summary["profit_factor"])
            if summary["profit_factor"] != float("inf") else float("inf"),
        "num_trades": num_trades,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
    }


def _daily_returns_from_trades(trades: list[dict], prices, n_days: int) -> pd.Series:
    """Convert trade list to a bar-level return series using the real price path.

    For each trade, we walk the close-to-close returns between entry and exit
    (signed by trade side), then stamp the round-trip cost on the exit bar.
    This preserves intra-trade volatility and drawdowns so the Sharpe/max-dd
    used by the promotion gate reflect the realized equity path, not a smoothed
    approximation. A spread-evenly approach (previous behaviour) understates
    volatility and overstates Sharpe, which would leak into sizing/promotion.
    """
    daily = np.zeros(n_days)
    if isinstance(prices, pd.DataFrame):
        close = prices["close"].to_numpy(dtype=float)
    else:
        close = np.asarray(prices, dtype=float)

    for t in trades:
        entry = int(t["entry_bar"])
        exit_ = min(int(t["exit_bar"]), n_days - 1)
        if exit_ == entry:
            # Same-bar trade: no holding period to walk, dump net PnL on entry.
            daily[entry] += float(t["pnl"])
            continue
        side_mult = 1.0 if t["side"] == "LONG" else -1.0
        bar_sum = 0.0
        for d in range(entry + 1, exit_ + 1):
            if close[d - 1] == 0:
                # Zero close shouldn't happen on real data; if it does the
                # synthesized daily series gets a phantom cliff via the
                # cost_adj path below. Better to fail loudly than to feed
                # a corrupt return series into Sharpe / drawdown.
                raise ValueError(
                    f"_daily_returns_from_trades: close[{d-1}]=0 — corrupt "
                    f"price data in fold (trade entry={entry} exit={exit_})"
                )
            bar_ret = (close[d] / close[d - 1] - 1.0) * side_mult
            daily[d] += bar_ret
            bar_sum += bar_ret
        # Bar-level simple returns sum to ≈ raw_pnl (gross). The difference
        # between this and t["pnl"] is the round-trip cost — charge it on the
        # exit bar so the daily series includes frictions the same way the
        # live equity curve does.
        cost_adj = bar_sum - float(t["pnl"])
        if cost_adj != 0.0:
            daily[exit_] -= cost_adj
    return pd.Series(daily)


def _save_results(save_dir: str, models: list, metrics: list[dict]):
    """Save models and metrics to disk."""
    path = Path(save_dir)
    path.mkdir(parents=True, exist_ok=True)

    for i, model in enumerate(models):
        model.save_model(str(path / f"fold_{i+1}.lgb"))

    with open(path / "fold_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)


class NoWalkForwardTradesError(RuntimeError):
    """Raised when walk-forward produced zero trades across all folds.

    A silent fallback to hardcoded defaults would let a completely untested
    (or broken) model sail through promotion. Treat this as a training failure.
    """


def aggregate_sizing_stats(fold_metrics: list[dict]) -> dict:
    """Trade-weighted aggregation of win_rate / avg_win / avg_loss across folds.

    Feeds the Kelly sizer in the live ExecutionEngine so position sizing is
    calibrated to the model's actual walk-forward performance, not hardcoded
    constants. Folds with zero trades or missing avg_win/avg_loss are skipped.

    Raises ``NoWalkForwardTradesError`` when every fold has zero trades —
    promoting a model that never traded in walk-forward would apply Kelly
    sizing to stats that don't exist. The caller must treat this as a failed
    training run, not a permission to fall back to hardcoded defaults.
    """
    usable = [m for m in fold_metrics
              if m.get("num_trades", 0) > 0
              and "avg_win" in m and "avg_loss" in m]
    if not usable:
        raise NoWalkForwardTradesError(
            "aggregate_sizing_stats: every walk-forward fold produced 0 trades; "
            "refusing to return hardcoded fallback stats. Investigate signal "
            "threshold, feature pipeline, or promotion config."
        )

    total_trades = sum(m["num_trades"] for m in usable)
    win_rate = sum(m["win_rate"] * m["num_trades"] for m in usable) / total_trades
    # Weight avg_win by WINNER count (num_trades * win_rate), not total
    # num_trades. Using total trades here lets a fold with many losers but
    # few big winners drag the aggregate toward folds that simply traded a
    # lot, regardless of edge composition.
    win_weight_total = sum(
        m["num_trades"] * m["win_rate"] for m in usable if m["avg_win"] > 0
    )
    loss_weight_total = sum(
        m["num_trades"] * (1.0 - m["win_rate"]) for m in usable if m["avg_loss"] > 0
    )
    avg_win = (
        sum(m["avg_win"] * m["num_trades"] * m["win_rate"]
            for m in usable if m["avg_win"] > 0)
        / max(1e-9, win_weight_total)
    )
    avg_loss = (
        sum(m["avg_loss"] * m["num_trades"] * (1.0 - m["win_rate"])
            for m in usable if m["avg_loss"] > 0)
        / max(1e-9, loss_weight_total)
    )
    if avg_win <= 0 or avg_loss <= 0:
        # Degenerate stats — refuse rather than return hardcoded defaults.
        # NoWalkForwardTradesError contract guarantees the caller sees a
        # loud failure instead of unknowingly running with 2% / 1.5%
        # placeholder Kelly inputs.
        raise NoWalkForwardTradesError(
            f"aggregate_sizing_stats: degenerate aggregate "
            f"(avg_win={avg_win:.6f} avg_loss={avg_loss:.6f}) — refusing to "
            "return hardcoded defaults; investigate fold-level metrics."
        )
    return {
        "win_rate": float(win_rate),
        "avg_win": float(avg_win),
        "avg_loss": float(avg_loss),
        "num_trades": int(total_trades),
    }


def save_sizing_stats(stats: dict, save_dir: str) -> Path:
    path = Path(save_dir)
    path.mkdir(parents=True, exist_ok=True)
    out = path / "sizing_stats.json"
    with open(out, "w") as f:
        json.dump(stats, f, indent=2)
    return out


def load_sizing_stats(path: str | Path) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    with open(p) as f:
        return json.load(f)


def tune_hyperparameters(
    features_df: pd.DataFrame,
    labels: pd.Series,
    ohlc_df: pd.DataFrame,
    atr: pd.Series,
    config: dict,
    n_trials: int = 100,
    regimes: pd.Series | None = None,
    lookahead_bars: int | None = None,
    triple_barrier_max_holding_bars: int | None = None,
) -> dict:
    """Find best LightGBM hyperparameters via Optuna.

    Evaluates each trial against the real ExecutionEngine (stops, cooldown,
    sizing) — the same path the promotion gate uses. Optimizing against the
    simplified signal backtester had the bot tuning for a strategy it doesn't
    actually run.

    Objective: median walk-forward Sharpe across all folds.

    Args:
        features_df: DataFrame with 'timestamp' + feature columns.
        labels: Series of "UP"/"FLAT"/"DOWN" labels.
        ohlc_df: DataFrame with [timestamp, open, high, low, close, volume]
            aligned with features_df.
        atr: ATR values aligned with features_df / ohlc_df.
        config: Full trading config (used by ExecutionEngine during backtest).
        n_trials: Number of Optuna trials.
        regimes: Per-bar regime label series aligned with ohlc_df. Forwarded
            to run_walk_forward_exec_engine so Optuna optimizes against the
            same regime-gated path the promotion gate evaluates and the live
            bot runs.

    Returns:
        Dict of best LightGBM parameters.
    """
    import copy as _copy

    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        # Joint search over LGB params, signal_threshold, and execution params.
        # Walk-forward backtest realized payoff ratio of 1.06 vs theoretical 2.0
        # (from default 1.5/3.0 ATR SL/TP) showed trailing/partial/time-stop
        # were eating signal — tuning them alongside the model lets Optuna find
        # the rule set that converts the same signal into more PnL. Time-stop
        # is in DAILY bars here because the walk-forward backtest runs on daily
        # bars; live config converts to 15-min bars at write-time.
        signal_threshold = trial.suggest_float("signal_threshold", 0.05, 0.5)
        params = {
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 20, 200),
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        }
        exec_params = {
            "atr_stop_loss_mult": trial.suggest_float("atr_stop_loss_mult", 1.0, 3.0),
            "atr_take_profit_mult": trial.suggest_float("atr_take_profit_mult", 2.0, 6.0),
            "trailing_stop_pct": trial.suggest_float("trailing_stop_pct", 0.005, 0.05),
            "partial_profit_threshold": trial.suggest_float("partial_profit_threshold", 0.02, 0.10),
            "partial_profit_pct": trial.suggest_float("partial_profit_pct", 0.0, 0.7),
            # Daily-bar time stop: 2-10 trading days (current ≈4 days from
            # 104 15-min bars after _clone_config_for_backtest rescaling).
            "time_stop_bars": trial.suggest_int("time_stop_bars", 2, 10),
        }

        trial_config = _copy.deepcopy(config)
        trial_config.setdefault("model", {})["signal_threshold"] = signal_threshold
        trial_config.setdefault("execution", {}).update(exec_params)
        result = run_walk_forward_exec_engine(
            features_df=features_df,
            labels=labels,
            ohlc_df=ohlc_df,
            atr=atr,
            config=trial_config,
            params=params,
            regimes=regimes,
            lookahead_bars=lookahead_bars,
            triple_barrier_max_holding_bars=triple_barrier_max_holding_bars,
        )

        all_fold_metrics = result["fold_metrics"]
        # Hold out the last 2 folds from the Optuna objective so the gate's
        # promotion check has fold metrics Optuna never saw. Without this,
        # the same fold metrics drive both hyperparameter selection and the
        # gate's "median Sharpe ≥ 0.4" decision — degrees-of-freedom
        # inflation makes the gate near-trivial for borderline-edge models.
        # Need ≥3 folds for the holdout to leave any tuning signal.
        if len(all_fold_metrics) >= 3:
            tune_metrics = all_fold_metrics[:-2]
        else:
            tune_metrics = all_fold_metrics
        sharpes = [m["sharpe"] for m in tune_metrics]
        if not sharpes:
            return -10.0
        # Penalize cross-fold variance so Optuna favors regime-robust models.
        # Median alone rewards a great-in-calm / bad-in-stress model; min is
        # too pessimistic with a single outlier fold. median − 0.5·std strikes
        # a balance: robust models beat lucky-median ones.
        score = float(np.median(sharpes) - 0.5 * np.std(sharpes))

        # Trade-count penalty. Without this, Optuna can converge to extreme
        # configs that produce 0-1 trades per fold and win on a lucky outlier
        # — a single trade with positive return gives Sharpe → ∞ on a 1-trade
        # denominator and dominates a robust 30-trade strategy. Penalize folds
        # with fewer than MIN_TRADES_PER_FOLD heavily so the optimizer prefers
        # configs that actually trade.
        MIN_TRADES_PER_FOLD = 5
        # Apply the sparsity penalty against the same TUNING set, not the
        # held-out folds — otherwise the optimizer would react to fold
        # outcomes it didn't actually search against.
        sparse_folds = sum(
            1 for m in tune_metrics
            if m.get("num_trades", 0) < MIN_TRADES_PER_FOLD
        )
        # 0.2 per sparse fold: with 13 folds, 6+ sparse folds wipes out a
        # reasonable Sharpe and forces the optimizer toward broader configs.
        score -= 0.2 * sparse_folds
        return score

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    return study.best_params
