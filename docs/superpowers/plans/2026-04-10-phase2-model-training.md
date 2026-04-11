# Phase 2: Model Training & Validation — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train a LightGBM classifier on 12 daily features, validate via purged walk-forward CV, and gate deployment behind hard promotion criteria.

**Architecture:** 5 focused modules under `src/model/` — train (walk-forward + Optuna), predict (signal scoring), backtest (minimal signal evaluator), shap_audit (feature stability), validate (promotion gate). Each module has independent tests. The backtest is intentionally minimal — it measures signal quality, not execution quality.

**Tech Stack:** LightGBM, scikit-learn, SHAP, Optuna, pandas, numpy, pytest (all already in requirements.txt)

---

## File Structure

```
src/model/
    __init__.py          # Empty
    train.py             # Walk-forward CV splits + LightGBM training + Optuna tuning
    predict.py           # Load model, compute P(UP)-P(DOWN) signal score
    backtest.py          # Minimal backtester — entry/exit on signal thresholds
    shap_audit.py        # Per-fold SHAP values, sign stability check
    validate.py          # Promotion gate — checks all 6 criteria
tests/
    test_backtest.py     # Backtest entry/exit logic, costs, metrics
    test_train.py        # Walk-forward splits, embargo, training
    test_predict.py      # Signal score computation
    test_shap_audit.py   # Stability detection, sign flips
    test_validate.py     # Gate pass/fail logic
```

---

### Task 1: Minimal backtester — entry/exit logic + metrics

**Files:**
- Create: `src/model/__init__.py`
- Create: `src/model/backtest.py`
- Create: `tests/test_backtest.py`

The backtester is built first because `train.py` and `validate.py` both depend on it to score each walk-forward fold.

- [ ] **Step 1: Write failing tests for backtest**

Create `tests/test_backtest.py`:

```python
import numpy as np
import pandas as pd
import pytest

from src.model.backtest import backtest_signals, compute_metrics


class TestBacktestSignals:
    """Test the minimal backtester entry/exit logic."""

    def test_long_entry_above_threshold(self):
        """Signal > 0.3 should trigger LONG entry."""
        prices = pd.Series([100.0, 101.0, 102.0, 103.0, 104.0])
        signals = pd.Series([0.0, 0.5, 0.5, 0.5, 0.0])
        trades = backtest_signals(prices, signals, threshold=0.3, cost_bps=0)
        assert len(trades) >= 1
        assert trades[0]["side"] == "LONG"

    def test_short_entry_below_neg_threshold(self):
        """Signal < -0.3 should trigger SHORT entry."""
        prices = pd.Series([100.0, 99.0, 98.0, 97.0, 96.0])
        signals = pd.Series([0.0, -0.5, -0.5, -0.5, 0.0])
        trades = backtest_signals(prices, signals, threshold=0.3, cost_bps=0)
        assert len(trades) >= 1
        assert trades[0]["side"] == "SHORT"

    def test_no_entry_in_dead_zone(self):
        """Signal between -0.3 and +0.3 should not enter."""
        prices = pd.Series([100.0, 100.5, 101.0, 100.5, 100.0])
        signals = pd.Series([0.1, -0.1, 0.2, -0.2, 0.0])
        trades = backtest_signals(prices, signals, threshold=0.3, cost_bps=0)
        assert len(trades) == 0

    def test_exit_on_signal_reversal(self):
        """LONG exits when signal drops below -0.3."""
        prices = pd.Series([100.0, 101.0, 102.0, 101.0, 100.0])
        signals = pd.Series([0.5, 0.5, 0.5, -0.5, -0.5])
        trades = backtest_signals(prices, signals, threshold=0.3, cost_bps=0)
        assert len(trades) >= 1
        assert trades[0]["exit_bar"] is not None

    def test_time_stop_after_5_bars(self):
        """Position closes after 5 bars if no other exit."""
        prices = pd.Series([100.0] * 10)
        signals = pd.Series([0.5] * 10)
        trades = backtest_signals(prices, signals, threshold=0.3, cost_bps=0, time_stop=5)
        assert len(trades) >= 1
        held_bars = trades[0]["exit_bar"] - trades[0]["entry_bar"]
        assert held_bars == 5

    def test_transaction_costs_applied(self):
        """10bps round-trip cost should reduce PnL."""
        prices = pd.Series([100.0, 101.0, 102.0, 103.0, 102.0])
        signals = pd.Series([0.5, 0.5, 0.5, 0.0, 0.0])
        trades_no_cost = backtest_signals(prices, signals, threshold=0.3, cost_bps=0)
        trades_with_cost = backtest_signals(prices, signals, threshold=0.3, cost_bps=10)
        assert trades_with_cost[0]["pnl"] < trades_no_cost[0]["pnl"]

    def test_max_one_position(self):
        """Should never have overlapping positions."""
        prices = pd.Series([100.0 + i for i in range(20)])
        signals = pd.Series([0.5] * 20)
        trades = backtest_signals(prices, signals, threshold=0.3, cost_bps=0, time_stop=5)
        for i in range(len(trades) - 1):
            assert trades[i]["exit_bar"] <= trades[i + 1]["entry_bar"]


class TestComputeMetrics:
    """Test metric computation from trade list."""

    def test_metrics_keys(self):
        """compute_metrics returns all required fields."""
        trades = [
            {"pnl": 0.02, "entry_bar": 0, "exit_bar": 3},
            {"pnl": -0.01, "entry_bar": 5, "exit_bar": 8},
            {"pnl": 0.015, "entry_bar": 10, "exit_bar": 13},
        ]
        daily_returns = pd.Series([0.001, -0.002, 0.003, 0.001, -0.001] * 10)
        m = compute_metrics(trades, daily_returns)
        required = {"net_return", "sharpe", "max_drawdown", "win_rate",
                     "payoff_ratio", "profit_factor", "num_trades"}
        assert required.issubset(set(m.keys()))

    def test_no_trades_returns_zeros(self):
        """Empty trade list should return zero metrics without error."""
        daily_returns = pd.Series([0.0] * 10)
        m = compute_metrics([], daily_returns)
        assert m["num_trades"] == 0
        assert m["sharpe"] == 0.0

    def test_all_winners(self):
        """All winning trades: win_rate=1.0, profit_factor=inf or large."""
        trades = [{"pnl": 0.01, "entry_bar": 0, "exit_bar": 3},
                  {"pnl": 0.02, "entry_bar": 5, "exit_bar": 8}]
        daily_returns = pd.Series([0.001] * 20)
        m = compute_metrics(trades, daily_returns)
        assert m["win_rate"] == 1.0
        assert m["profit_factor"] == float("inf")

    def test_sharpe_annualized(self):
        """Sharpe should be annualized (multiplied by sqrt(252))."""
        daily_returns = pd.Series(np.random.randn(252) * 0.01 + 0.0005)
        trades = [{"pnl": 0.05, "entry_bar": 0, "exit_bar": 252}]
        m = compute_metrics(trades, daily_returns)
        # Annualized Sharpe for positive mean should be positive
        assert m["sharpe"] > 0
```

- [ ] **Step 2: Create empty module and run tests to verify they fail**

Create `src/model/__init__.py` (empty file).

Run: `pytest tests/test_backtest.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.model.backtest'`

- [ ] **Step 3: Implement backtest_signals**

Create `src/model/backtest.py`:

```python
from __future__ import annotations

import numpy as np
import pandas as pd


def backtest_signals(
    prices: pd.Series,
    signals: pd.Series,
    threshold: float = 0.3,
    cost_bps: float = 10,
    time_stop: int = 5,
) -> list[dict]:
    """Minimal backtester — evaluate signal quality.

    Entry: LONG when signal > threshold, SHORT when signal < -threshold.
    Exit: signal crosses opposite threshold, or time_stop bars elapsed.
    Cost: cost_bps applied as round-trip (half on entry, half on exit).

    Args:
        prices: Close prices, same index as signals.
        signals: Signal scores in [-1, +1].
        threshold: Entry/exit threshold (default 0.3).
        cost_bps: Round-trip transaction cost in basis points.
        time_stop: Max bars to hold before forced exit.

    Returns:
        List of trade dicts with keys:
            side, entry_bar, exit_bar, entry_price, exit_price, pnl
    """
    trades = []
    n = len(prices)
    i = 0

    while i < n:
        sig = signals.iloc[i]

        # Check for entry
        if sig > threshold:
            side = "LONG"
        elif sig < -threshold:
            side = "SHORT"
        else:
            i += 1
            continue

        entry_bar = i
        entry_price = prices.iloc[i]

        # Scan for exit
        j = i + 1
        while j < n:
            bars_held = j - entry_bar
            sig_j = signals.iloc[j]

            # Time stop
            if bars_held >= time_stop:
                break

            # Signal reversal exit
            if side == "LONG" and sig_j < -threshold:
                break
            if side == "SHORT" and sig_j > threshold:
                break

            j += 1

        # If we ran past the end, exit at last bar
        exit_bar = min(j, n - 1)
        exit_price = prices.iloc[exit_bar]

        # PnL calculation
        if side == "LONG":
            raw_pnl = (exit_price - entry_price) / entry_price
        else:
            raw_pnl = (entry_price - exit_price) / entry_price

        cost = cost_bps / 10_000
        pnl = raw_pnl - cost

        trades.append({
            "side": side,
            "entry_bar": entry_bar,
            "exit_bar": exit_bar,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "pnl": pnl,
        })

        # Resume after exit
        i = exit_bar + 1

    return trades


def compute_metrics(trades: list[dict], daily_returns: pd.Series) -> dict:
    """Compute backtest metrics from trade list and daily return series.

    Args:
        trades: List of trade dicts from backtest_signals.
        daily_returns: Daily portfolio returns series.

    Returns:
        Dict with: net_return, sharpe, max_drawdown, win_rate,
                   payoff_ratio, profit_factor, num_trades
    """
    if not trades:
        return {
            "net_return": 0.0,
            "sharpe": 0.0,
            "max_drawdown": 0.0,
            "win_rate": 0.0,
            "payoff_ratio": 0.0,
            "profit_factor": 0.0,
            "num_trades": 0,
        }

    pnls = [t["pnl"] for t in trades]
    winners = [p for p in pnls if p > 0]
    losers = [p for p in pnls if p <= 0]

    net_return = sum(pnls)
    win_rate = len(winners) / len(pnls) if pnls else 0.0
    avg_win = np.mean(winners) if winners else 0.0
    avg_loss = abs(np.mean(losers)) if losers else 0.0
    payoff_ratio = avg_win / avg_loss if avg_loss > 0 else float("inf")

    gross_profit = sum(winners)
    gross_loss = abs(sum(losers))
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    # Sharpe from daily returns
    if len(daily_returns) > 1 and daily_returns.std() > 0:
        sharpe = (daily_returns.mean() / daily_returns.std()) * np.sqrt(252)
    else:
        sharpe = 0.0

    # Max drawdown from daily returns
    cumulative = (1 + daily_returns).cumprod()
    rolling_max = cumulative.cummax()
    drawdowns = (cumulative - rolling_max) / rolling_max
    max_drawdown = abs(drawdowns.min()) if len(drawdowns) > 0 else 0.0

    return {
        "net_return": net_return,
        "sharpe": sharpe,
        "max_drawdown": max_drawdown,
        "win_rate": win_rate,
        "payoff_ratio": payoff_ratio,
        "profit_factor": profit_factor,
        "num_trades": len(trades),
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_backtest.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/model/__init__.py src/model/backtest.py tests/test_backtest.py
git commit -m "feat: minimal backtester — signal entry/exit + metrics"
```

---

### Task 2: Signal prediction — `predict.py`

**Files:**
- Create: `src/model/predict.py`
- Create: `tests/test_predict.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_predict.py`:

```python
import numpy as np
import pandas as pd
import pytest

from src.model.predict import signal_score_from_proba, predict_signal


class TestSignalScore:
    """Test signal score computation from class probabilities."""

    def test_strong_up_signal(self):
        """High P(UP) should give score near +1."""
        proba = np.array([0.05, 0.05, 0.90])  # [DOWN, FLAT, UP]
        score = signal_score_from_proba(proba)
        assert score > 0.8

    def test_strong_down_signal(self):
        """High P(DOWN) should give score near -1."""
        proba = np.array([0.90, 0.05, 0.05])
        score = signal_score_from_proba(proba)
        assert score < -0.8

    def test_uncertain_signal_near_zero(self):
        """Equal probabilities should give score near 0."""
        proba = np.array([0.33, 0.34, 0.33])
        score = signal_score_from_proba(proba)
        assert abs(score) < 0.1

    def test_score_range(self):
        """Score must always be in [-1, +1]."""
        for _ in range(100):
            proba = np.random.dirichlet([1, 1, 1])
            score = signal_score_from_proba(proba)
            assert -1.0 <= score <= 1.0


class TestPredictSignal:
    """Test end-to-end prediction with a trained model."""

    def test_predict_returns_float(self, tmp_path):
        """predict_signal should return a float score."""
        import lightgbm as lgb

        # Train a tiny model for testing
        X = np.random.randn(100, 12)
        y = np.random.choice([0, 1, 2], size=100)
        train_data = lgb.Dataset(X, label=y)
        params = {"objective": "multiclass", "num_class": 3,
                  "verbosity": -1, "num_leaves": 4, "n_estimators": 10}
        model = lgb.train(params, train_data, num_boost_round=10)

        model_path = str(tmp_path / "test_model.lgb")
        model.save_model(model_path)

        features = pd.Series(np.random.randn(12),
                             index=[f"f{i}" for i in range(12)])
        score = predict_signal(model_path, features)
        assert isinstance(score, float)
        assert -1.0 <= score <= 1.0

    def test_predict_batch(self, tmp_path):
        """predict_batch should return scores for multiple rows."""
        import lightgbm as lgb

        X = np.random.randn(100, 12)
        y = np.random.choice([0, 1, 2], size=100)
        train_data = lgb.Dataset(X, label=y)
        params = {"objective": "multiclass", "num_class": 3,
                  "verbosity": -1, "num_leaves": 4, "n_estimators": 10}
        model = lgb.train(params, train_data, num_boost_round=10)

        model_path = str(tmp_path / "test_model.lgb")
        model.save_model(model_path)

        features_df = pd.DataFrame(np.random.randn(20, 12),
                                    columns=[f"f{i}" for i in range(12)])
        from src.model.predict import predict_batch
        scores = predict_batch(model_path, features_df)
        assert len(scores) == 20
        assert all(-1.0 <= s <= 1.0 for s in scores)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_predict.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement predict.py**

Create `src/model/predict.py`:

```python
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb


def signal_score_from_proba(proba: np.ndarray) -> float:
    """Convert 3-class probabilities to signal score.

    Args:
        proba: Array of [P(DOWN), P(FLAT), P(UP)] — class order 0,1,2.

    Returns:
        Signal score in [-1, +1]: P(UP) - P(DOWN).
    """
    return float(proba[2] - proba[0])


def predict_signal(model_path: str, features: pd.Series) -> float:
    """Predict signal score for a single row of features.

    Args:
        model_path: Path to saved LightGBM model file.
        features: Series with 12 feature values.

    Returns:
        Signal score in [-1, +1].
    """
    model = lgb.Booster(model_file=model_path)
    X = features.values.reshape(1, -1)
    proba = model.predict(X)[0]
    return signal_score_from_proba(proba)


def predict_batch(model_path: str, features_df: pd.DataFrame) -> list[float]:
    """Predict signal scores for multiple rows.

    Args:
        model_path: Path to saved LightGBM model file.
        features_df: DataFrame with 12 feature columns.

    Returns:
        List of signal scores in [-1, +1].
    """
    model = lgb.Booster(model_file=model_path)
    proba_matrix = model.predict(features_df.values)
    return [signal_score_from_proba(row) for row in proba_matrix]
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_predict.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/model/predict.py tests/test_predict.py
git commit -m "feat: signal prediction — P(UP)-P(DOWN) score from LightGBM"
```

---

### Task 3: Walk-forward CV splits + LightGBM training

**Files:**
- Create: `src/model/train.py`
- Create: `tests/test_train.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_train.py`:

```python
import numpy as np
import pandas as pd
import pytest

from src.model.train import (
    walk_forward_splits,
    train_fold,
    run_walk_forward,
)


class TestWalkForwardSplits:
    """Test purged walk-forward CV split generation."""

    def _make_features(self, start="2006-01-03", end="2025-12-31"):
        """Helper to create feature DataFrame spanning a date range."""
        dates = pd.bdate_range(start, end)
        n = len(dates)
        df = pd.DataFrame({
            "timestamp": dates,
            **{f"f{i}": np.random.randn(n) for i in range(12)},
        })
        labels = pd.Series(
            np.random.choice(["UP", "FLAT", "DOWN"], n),
            name="label",
        )
        return df, labels

    def test_returns_7_folds(self):
        """Should generate exactly 7 folds."""
        df, labels = self._make_features()
        folds = walk_forward_splits(df, labels)
        assert len(folds) == 7

    def test_embargo_gap(self):
        """5 trading-day gap between train end and test start."""
        df, labels = self._make_features()
        folds = walk_forward_splits(df, labels)
        for fold in folds:
            train_end = fold["X_train"]["timestamp"].max()
            test_start = fold["X_test"]["timestamp"].min()
            gap = pd.bdate_range(train_end, test_start)
            # gap includes both endpoints, so length should be >= 6 (5 gap + 1 endpoint)
            assert len(gap) >= 6, f"Embargo too small: {len(gap)-1} days"

    def test_no_data_leakage(self):
        """Train timestamps must all be before test timestamps."""
        df, labels = self._make_features()
        folds = walk_forward_splits(df, labels)
        for fold in folds:
            assert fold["X_train"]["timestamp"].max() < fold["X_test"]["timestamp"].min()

    def test_expanding_window(self):
        """Each fold's training set should be larger than the previous."""
        df, labels = self._make_features()
        folds = walk_forward_splits(df, labels)
        sizes = [len(fold["X_train"]) for fold in folds]
        for i in range(1, len(sizes)):
            assert sizes[i] > sizes[i - 1]

    def test_labels_aligned(self):
        """y_train/y_test must have same length as X_train/X_test."""
        df, labels = self._make_features()
        folds = walk_forward_splits(df, labels)
        for fold in folds:
            assert len(fold["X_train"]) == len(fold["y_train"])
            assert len(fold["X_test"]) == len(fold["y_test"])


class TestTrainFold:
    """Test single-fold LightGBM training."""

    def test_returns_model_and_proba(self):
        """train_fold should return a model and test predictions."""
        X_train = pd.DataFrame(np.random.randn(200, 12), columns=[f"f{i}" for i in range(12)])
        y_train = np.random.choice([0, 1, 2], 200)
        X_test = pd.DataFrame(np.random.randn(50, 12), columns=[f"f{i}" for i in range(12)])

        model, proba = train_fold(X_train, y_train, X_test)
        assert proba.shape == (50, 3)
        assert model is not None

    def test_proba_sums_to_one(self):
        """Predicted probabilities should sum to ~1 per row."""
        X_train = pd.DataFrame(np.random.randn(200, 12), columns=[f"f{i}" for i in range(12)])
        y_train = np.random.choice([0, 1, 2], 200)
        X_test = pd.DataFrame(np.random.randn(50, 12), columns=[f"f{i}" for i in range(12)])

        _, proba = train_fold(X_train, y_train, X_test)
        row_sums = proba.sum(axis=1)
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-6)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_train.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement train.py**

Create `src/model/train.py`:

```python
from __future__ import annotations

import json
import logging
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.model.backtest import backtest_signals, compute_metrics
from src.model.predict import signal_score_from_proba

logger = logging.getLogger(__name__)

# Walk-forward fold definitions: (train_end_year, test_year)
FOLD_DEFS = [
    (2012, 2013),
    (2014, 2015),
    (2016, 2017),
    (2018, 2019),
    (2020, 2021),
    (2022, 2023),
    (2024, 2025),
]

EMBARGO_DAYS = 5  # trading days between train and test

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
}


def walk_forward_splits(
    features_df: pd.DataFrame,
    labels: pd.Series,
    embargo_days: int = EMBARGO_DAYS,
) -> list[dict]:
    """Generate purged walk-forward CV splits.

    Args:
        features_df: DataFrame with 'timestamp' column + 12 feature columns.
        labels: Series of "UP"/"FLAT"/"DOWN" labels, aligned with features_df.
        embargo_days: Trading days to skip between train and test.

    Returns:
        List of fold dicts, each with:
            X_train, y_train, X_test, y_test (DataFrames/arrays)
            train_end_year, test_year (ints for logging)
    """
    ts = pd.to_datetime(features_df["timestamp"])
    feature_cols = [c for c in features_df.columns if c != "timestamp"]

    folds = []
    for train_end_year, test_year in FOLD_DEFS:
        # Training: all data up to end of train_end_year
        train_mask = ts.dt.year <= train_end_year

        # Test: all data in test_year
        test_mask = ts.dt.year == test_year

        # Apply embargo: remove last embargo_days from training
        train_timestamps = ts[train_mask]
        if len(train_timestamps) == 0:
            continue
        embargo_cutoff = train_timestamps.sort_values().iloc[-(embargo_days):]
        embargo_mask = ts.isin(embargo_cutoff)
        train_mask = train_mask & ~embargo_mask

        # Drop NaN labels
        valid_labels = labels.notna()
        train_mask = train_mask & valid_labels
        test_mask = test_mask & valid_labels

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
) -> tuple[lgb.Booster, np.ndarray]:
    """Train LightGBM on one fold and predict on test set.

    Args:
        X_train: Training features (no timestamp column).
        y_train: Training labels (0=DOWN, 1=FLAT, 2=UP).
        X_test: Test features (no timestamp column).
        params: LightGBM parameters. Defaults to DEFAULT_PARAMS.

    Returns:
        (trained model, test probabilities array of shape (n_test, 3))
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    n_estimators = p.pop("n_estimators", 500)

    # Drop timestamp if present
    feature_cols = [c for c in X_train.columns if c != "timestamp"]
    train_data = lgb.Dataset(X_train[feature_cols], label=y_train)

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
) -> dict:
    """Run full walk-forward CV: train each fold, backtest, collect metrics.

    Args:
        features_df: DataFrame with 'timestamp' + 12 feature columns.
        labels: Series of "UP"/"FLAT"/"DOWN" labels.
        prices: SPY close prices aligned with features_df.
        params: LightGBM parameters (optional, defaults used otherwise).
        save_dir: Directory to save models and results (optional).
        signal_threshold: Entry/exit threshold for backtester.
        cost_bps: Round-trip cost in basis points.

    Returns:
        Dict with:
            fold_metrics: list of per-fold metric dicts
            fold_models: list of trained LightGBM Boosters
            fold_predictions: list of signal score arrays
    """
    folds = walk_forward_splits(features_df, labels)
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

        signal_series = pd.Series(signals)

        # Backtest
        trades = backtest_signals(test_prices, signal_series,
                                  threshold=signal_threshold, cost_bps=cost_bps)

        # Daily returns for Sharpe/drawdown
        daily_returns = _daily_returns_from_trades(trades, len(test_prices))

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


def _daily_returns_from_trades(trades: list[dict], n_days: int) -> pd.Series:
    """Convert trade list to daily return series.

    Simple approach: spread each trade's PnL evenly across its holding period.
    Days with no position get 0 return.
    """
    daily = np.zeros(n_days)
    for t in trades:
        entry = t["entry_bar"]
        exit_ = t["exit_bar"]
        if exit_ > entry:
            daily_pnl = t["pnl"] / (exit_ - entry)
            daily[entry:exit_] = daily_pnl
    return pd.Series(daily)


def _save_results(save_dir: str, models: list, metrics: list[dict]):
    """Save models and metrics to disk."""
    path = Path(save_dir)
    path.mkdir(parents=True, exist_ok=True)

    for i, model in enumerate(models):
        model.save_model(str(path / f"fold_{i+1}.lgb"))

    with open(path / "fold_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_train.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/model/train.py tests/test_train.py
git commit -m "feat: walk-forward CV splits + LightGBM training pipeline"
```

---

### Task 4: SHAP stability audit

**Files:**
- Create: `src/model/shap_audit.py`
- Create: `tests/test_shap_audit.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_shap_audit.py`:

```python
import numpy as np
import pandas as pd
import lightgbm as lgb
import pytest

from src.model.shap_audit import compute_fold_shap, stability_report


class TestComputeFoldShap:
    """Test SHAP value computation for a single fold."""

    def test_returns_mean_shap_per_feature(self):
        """Should return one signed mean SHAP value per feature."""
        X_train = pd.DataFrame(np.random.randn(200, 3), columns=["a", "b", "c"])
        y_train = np.random.choice([0, 1, 2], 200)
        train_data = lgb.Dataset(X_train, label=y_train)
        params = {"objective": "multiclass", "num_class": 3,
                  "verbosity": -1, "num_leaves": 4}
        model = lgb.train(params, train_data, num_boost_round=10)

        X_test = pd.DataFrame(np.random.randn(50, 3), columns=["a", "b", "c"])
        shap_values = compute_fold_shap(model, X_test)

        assert isinstance(shap_values, dict)
        assert set(shap_values.keys()) == {"a", "b", "c"}
        for v in shap_values.values():
            assert isinstance(v, float)


class TestStabilityReport:
    """Test cross-fold stability analysis."""

    def test_stable_features(self):
        """Features with consistent sign across folds are stable."""
        per_fold = [
            {"a": 0.5, "b": -0.3, "c": 0.1},
            {"a": 0.4, "b": -0.2, "c": 0.2},
            {"a": 0.6, "b": -0.4, "c": 0.15},
        ]
        report = stability_report(per_fold)
        assert report["a"]["stable"] is True
        assert report["b"]["stable"] is True
        assert report["a"]["sign_flips"] == 0

    def test_unstable_feature_detected(self):
        """Feature flipping sign in >1 fold is flagged unstable."""
        per_fold = [
            {"a": 0.5, "b": -0.3},
            {"a": -0.4, "b": -0.2},
            {"a": -0.6, "b": -0.4},
            {"a": 0.3, "b": -0.1},
        ]
        report = stability_report(per_fold)
        assert report["a"]["stable"] is False
        assert report["a"]["sign_flips"] >= 2

    def test_report_has_mean_importance(self):
        """Report should include mean absolute SHAP importance."""
        per_fold = [
            {"a": 0.5, "b": -0.3},
            {"a": 0.4, "b": -0.2},
        ]
        report = stability_report(per_fold)
        assert report["a"]["mean_importance"] == pytest.approx(0.45, abs=0.01)
        assert report["b"]["mean_importance"] == pytest.approx(0.25, abs=0.01)

    def test_all_stable_flag(self):
        """Report should include an all_stable boolean."""
        per_fold = [
            {"a": 0.5, "b": -0.3},
            {"a": 0.4, "b": -0.2},
        ]
        report = stability_report(per_fold)
        assert report["_all_stable"] is True
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_shap_audit.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement shap_audit.py**

Create `src/model/shap_audit.py`:

```python
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
import lightgbm as lgb


def compute_fold_shap(model: lgb.Booster, X_test: pd.DataFrame) -> dict[str, float]:
    """Compute mean signed SHAP values for one fold.

    Uses the UP class (class 2) SHAP values — positive SHAP means
    the feature pushes the prediction toward UP.

    Args:
        model: Trained LightGBM Booster.
        X_test: Test features DataFrame.

    Returns:
        Dict mapping feature name -> mean signed SHAP value.
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # shap_values is a list of 3 arrays (one per class) for multiclass
    # Use class 2 (UP) — positive means "pushes toward UP"
    up_shap = shap_values[2]

    return {
        col: float(np.mean(up_shap[:, i]))
        for i, col in enumerate(X_test.columns)
    }


def stability_report(per_fold_shap: list[dict[str, float]]) -> dict:
    """Analyze SHAP sign stability across folds.

    Args:
        per_fold_shap: List of dicts from compute_fold_shap, one per fold.

    Returns:
        Dict with per-feature stability info + "_all_stable" flag.
        Each feature has: mean_importance, sign_flips, stable, per_fold_shap.
    """
    features = list(per_fold_shap[0].keys())
    n_folds = len(per_fold_shap)

    report = {}
    all_stable = True

    for feat in features:
        values = [fold[feat] for fold in per_fold_shap]
        signs = [1 if v >= 0 else -1 for v in values]

        # Count sign changes between consecutive folds
        sign_flips = sum(1 for i in range(1, len(signs)) if signs[i] != signs[i - 1])

        mean_importance = float(np.mean([abs(v) for v in values]))
        stable = sign_flips <= 1

        if not stable:
            all_stable = False

        report[feat] = {
            "mean_importance": mean_importance,
            "sign_flips": sign_flips,
            "stable": stable,
            "per_fold_shap": values,
        }

    report["_all_stable"] = all_stable
    return report
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_shap_audit.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/model/shap_audit.py tests/test_shap_audit.py
git commit -m "feat: SHAP stability audit — sign-flip detection across folds"
```

---

### Task 5: Promotion gate — `validate.py`

**Files:**
- Create: `src/model/validate.py`
- Create: `tests/test_validate.py`

- [ ] **Step 1: Write failing tests**

Create `tests/test_validate.py`:

```python
import pytest

from src.model.validate import run_promotion_gate


class TestPromotionGate:
    """Test all 6 promotion criteria."""

    def _passing_metrics(self):
        """Fold metrics that should pass the gate."""
        return [
            {"net_return": 0.05, "sharpe": 0.6, "max_drawdown": 0.08,
             "win_rate": 0.55, "payoff_ratio": 2.0, "profit_factor": 1.5,
             "num_trades": 20, "test_year": 2013 + i * 2}
            for i in range(7)
        ]

    def _passing_shap(self):
        """SHAP report that should pass."""
        return {
            "f0": {"stable": True, "sign_flips": 0},
            "f1": {"stable": True, "sign_flips": 1},
            "_all_stable": True,
        }

    def test_all_pass(self):
        """All criteria met should pass."""
        result = run_promotion_gate(self._passing_metrics(), self._passing_shap())
        assert result["passed"] is True
        assert all(v for k, v in result["criteria"].items())

    def test_fail_insufficient_profitable_folds(self):
        """Fewer than 5 profitable folds should fail."""
        metrics = self._passing_metrics()
        for i in range(3):
            metrics[i]["net_return"] = -0.01
        result = run_promotion_gate(metrics, self._passing_shap())
        assert result["passed"] is False
        assert result["criteria"]["folds_profitable"] is False

    def test_fail_low_sharpe(self):
        """Median Sharpe below 0.4 should fail."""
        metrics = self._passing_metrics()
        for m in metrics:
            m["sharpe"] = 0.2
        result = run_promotion_gate(metrics, self._passing_shap())
        assert result["passed"] is False
        assert result["criteria"]["sharpe_adequate"] is False

    def test_fail_high_drawdown(self):
        """Max drawdown above 15% should fail."""
        metrics = self._passing_metrics()
        metrics[3]["max_drawdown"] = 0.20
        result = run_promotion_gate(metrics, self._passing_shap())
        assert result["passed"] is False
        assert result["criteria"]["drawdown_acceptable"] is False

    def test_fail_negative_edge(self):
        """Win rate x payoff ratio <= 1.0 should fail."""
        metrics = self._passing_metrics()
        for m in metrics:
            m["win_rate"] = 0.4
            m["payoff_ratio"] = 1.0  # 0.4 * 1.0 = 0.4 < 1.0
        result = run_promotion_gate(metrics, self._passing_shap())
        assert result["passed"] is False
        assert result["criteria"]["positive_edge"] is False

    def test_fail_low_profit_factor(self):
        """Profit factor below 1.2 should fail."""
        metrics = self._passing_metrics()
        for m in metrics:
            m["profit_factor"] = 1.1
        result = run_promotion_gate(metrics, self._passing_shap())
        assert result["passed"] is False
        assert result["criteria"]["profit_factor_adequate"] is False

    def test_fail_unstable_shap(self):
        """Unstable SHAP features should fail."""
        shap = self._passing_shap()
        shap["_all_stable"] = False
        shap["f0"]["stable"] = False
        shap["f0"]["sign_flips"] = 3
        result = run_promotion_gate(self._passing_metrics(), shap)
        assert result["passed"] is False
        assert result["criteria"]["shap_stable"] is False

    def test_result_includes_details(self):
        """Result should include metric details for diagnostics."""
        result = run_promotion_gate(self._passing_metrics(), self._passing_shap())
        assert "details" in result
        assert "median_sharpe" in result["details"]
        assert "folds_profitable_count" in result["details"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_validate.py -v`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: Implement validate.py**

Create `src/model/validate.py`:

```python
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# Promotion gate thresholds
MIN_PROFITABLE_FOLDS = 5
MIN_SHARPE = 0.4
MAX_DRAWDOWN = 0.15
MIN_EDGE = 1.0  # win_rate * payoff_ratio
MIN_PROFIT_FACTOR = 1.2


def run_promotion_gate(
    fold_metrics: list[dict],
    shap_report: dict,
) -> dict:
    """Check all promotion criteria against walk-forward results.

    Args:
        fold_metrics: List of per-fold metric dicts from run_walk_forward.
        shap_report: Stability report dict from stability_report.

    Returns:
        Dict with:
            passed: bool — True if ALL criteria pass
            criteria: dict of criterion_name -> bool
            details: dict of computed values for diagnostics
    """
    # 1. Folds profitable (>= 5 of 7)
    profitable_count = sum(1 for m in fold_metrics if m["net_return"] > 0)
    folds_profitable = profitable_count >= MIN_PROFITABLE_FOLDS

    # 2. Median Sharpe >= 0.4
    sharpes = [m["sharpe"] for m in fold_metrics]
    median_sharpe = float(np.median(sharpes))
    sharpe_adequate = median_sharpe >= MIN_SHARPE

    # 3. Max drawdown <= 15% (worst single fold)
    worst_drawdown = max(m["max_drawdown"] for m in fold_metrics)
    drawdown_acceptable = worst_drawdown <= MAX_DRAWDOWN

    # 4. Win rate x payoff ratio > 1.0 (aggregate)
    all_win_rates = [m["win_rate"] for m in fold_metrics if m["num_trades"] > 0]
    all_payoffs = [m["payoff_ratio"] for m in fold_metrics if m["num_trades"] > 0]
    if all_win_rates and all_payoffs:
        agg_win_rate = float(np.mean(all_win_rates))
        agg_payoff = float(np.mean(all_payoffs))
        edge = agg_win_rate * agg_payoff
    else:
        edge = 0.0
        agg_win_rate = 0.0
        agg_payoff = 0.0
    positive_edge = edge > MIN_EDGE

    # 5. Profit factor >= 1.2 (aggregate)
    profit_factors = [m["profit_factor"] for m in fold_metrics
                      if m["num_trades"] > 0 and m["profit_factor"] != float("inf")]
    median_pf = float(np.median(profit_factors)) if profit_factors else 0.0
    profit_factor_adequate = median_pf >= MIN_PROFIT_FACTOR

    # 6. SHAP stability
    shap_stable = shap_report.get("_all_stable", False)

    criteria = {
        "folds_profitable": folds_profitable,
        "sharpe_adequate": sharpe_adequate,
        "drawdown_acceptable": drawdown_acceptable,
        "positive_edge": positive_edge,
        "profit_factor_adequate": profit_factor_adequate,
        "shap_stable": shap_stable,
    }

    passed = all(criteria.values())

    details = {
        "folds_profitable_count": profitable_count,
        "median_sharpe": median_sharpe,
        "worst_drawdown": worst_drawdown,
        "aggregate_win_rate": agg_win_rate,
        "aggregate_payoff_ratio": agg_payoff,
        "edge": edge,
        "median_profit_factor": median_pf,
        "per_fold_sharpes": sharpes,
    }

    if not passed:
        failed = [k for k, v in criteria.items() if not v]
        logger.warning(f"Promotion gate FAILED: {failed}")
        for k in failed:
            logger.warning(f"  {k}: {details.get(k, 'see details')}")
    else:
        logger.info("Promotion gate PASSED")

    return {"passed": passed, "criteria": criteria, "details": details}


def save_promotion_result(result: dict, save_dir: str):
    """Save promotion gate result to JSON."""
    path = Path(save_dir)
    path.mkdir(parents=True, exist_ok=True)
    with open(path / "promotion.json", "w") as f:
        json.dump(result, f, indent=2, default=str)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_validate.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/model/validate.py tests/test_validate.py
git commit -m "feat: promotion gate — 6 hard criteria for model deployment"
```

---

### Task 6: Optuna hyperparameter tuning

**Files:**
- Modify: `src/model/train.py`
- Create: `tests/test_tuning.py`

- [ ] **Step 1: Write failing test**

Create `tests/test_tuning.py`:

```python
import numpy as np
import pandas as pd
import pytest

from src.model.train import tune_hyperparameters


class TestHyperparameterTuning:
    """Test Optuna integration for walk-forward Sharpe optimization."""

    def _make_data(self):
        """Create small dataset for tuning tests."""
        n = 500
        dates = pd.bdate_range("2006-01-03", periods=n)
        features_df = pd.DataFrame({
            "timestamp": dates,
            **{f"f{i}": np.random.randn(n) for i in range(12)},
        })
        labels = pd.Series(np.random.choice(["UP", "FLAT", "DOWN"], n), name="label")
        prices = pd.Series(100 + np.cumsum(np.random.randn(n) * 0.5))
        return features_df, labels, prices

    def test_returns_best_params(self):
        """tune_hyperparameters should return a dict of LightGBM params."""
        features_df, labels, prices = self._make_data()
        best = tune_hyperparameters(features_df, labels, prices, n_trials=3)
        assert isinstance(best, dict)
        assert "num_leaves" in best
        assert "learning_rate" in best

    def test_params_in_valid_range(self):
        """Returned params should be within the search space."""
        features_df, labels, prices = self._make_data()
        best = tune_hyperparameters(features_df, labels, prices, n_trials=3)
        assert 15 <= best["num_leaves"] <= 63
        assert 0.01 <= best["learning_rate"] <= 0.3
        assert 20 <= best["min_child_samples"] <= 200
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_tuning.py -v`
Expected: FAIL — `ImportError: cannot import name 'tune_hyperparameters'`

- [ ] **Step 3: Add tune_hyperparameters to train.py**

Append to `src/model/train.py`:

```python
def tune_hyperparameters(
    features_df: pd.DataFrame,
    labels: pd.Series,
    prices: pd.Series,
    n_trials: int = 100,
    signal_threshold: float = 0.3,
    cost_bps: float = 10,
) -> dict:
    """Find best LightGBM hyperparameters via Optuna.

    Objective: median walk-forward Sharpe across all folds.

    Args:
        features_df: DataFrame with 'timestamp' + feature columns.
        labels: Series of "UP"/"FLAT"/"DOWN" labels.
        prices: SPY close prices aligned with features_df.
        n_trials: Number of Optuna trials.
        signal_threshold: Backtester entry/exit threshold.
        cost_bps: Round-trip cost in basis points.

    Returns:
        Dict of best LightGBM parameters.
    """
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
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

        result = run_walk_forward(
            features_df, labels, prices,
            params=params,
            signal_threshold=signal_threshold,
            cost_bps=cost_bps,
        )

        sharpes = [m["sharpe"] for m in result["fold_metrics"]]
        return float(np.median(sharpes))

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)

    return study.best_params
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_tuning.py -v`
Expected: all PASS

- [ ] **Step 5: Commit**

```bash
git add src/model/train.py tests/test_tuning.py
git commit -m "feat: Optuna hyperparameter tuning — median walk-forward Sharpe objective"
```

---

### Task 7: Integration — full training pipeline script

**Files:**
- Create: `src/model/run_training.py`
- Create: `tests/test_model_integration.py`

- [ ] **Step 1: Write failing integration test**

Create `tests/test_model_integration.py`:

```python
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.engine import compute_features
from src.features.labels import generate_labels
from src.model.train import run_walk_forward
from src.model.shap_audit import compute_fold_shap, stability_report
from src.model.validate import run_promotion_gate


class TestModelIntegration:
    """Test full pipeline: features → train → SHAP → gate."""

    def _make_multi_ticker_bars(self, n=2000):
        """Create synthetic multi-ticker bars spanning 2006-2025."""
        dates = pd.bdate_range("2006-01-03", periods=n)
        tickers = {
            "SPY": 150, "^VIX": 20, "^VIX9D": 18, "^VIX3M": 22,
            "TLT": 90, "HYG": 80, "LQD": 110, "DXY=F": 95,
        }
        bars = {}
        for ticker, base in tickers.items():
            close = base + np.cumsum(np.random.randn(n) * 0.5)
            close = np.maximum(close, 1.0)  # no negative prices
            bars[ticker] = pd.DataFrame({
                "timestamp": dates,
                "ticker": ticker,
                "open": close - np.random.rand(n) * 0.5,
                "high": close + np.random.rand(n),
                "low": close - np.random.rand(n),
                "close": close,
                "volume": np.random.randint(1_000_000, 100_000_000, n),
                "vwap": close,
            })
        return bars

    def test_full_pipeline_runs(self):
        """Features → labels → walk-forward → SHAP → gate — no crash."""
        bars = self._make_multi_ticker_bars(n=2000)
        features_df = compute_features(bars)
        spy_bars = bars["SPY"].set_index("timestamp").sort_index()

        # Align labels with features
        labels = generate_labels(
            spy_bars.reset_index().rename(columns={"index": "timestamp"}),
            lookahead=4, flat_zone_bps=10,
        )

        prices = spy_bars["close"].reset_index(drop=True)
        features_df = features_df.iloc[:len(prices)].reset_index(drop=True)
        labels = labels.iloc[:len(prices)].reset_index(drop=True)

        # Drop NaN rows from feature warmup
        valid = features_df.drop(columns=["timestamp"]).notna().all(axis=1) & labels.notna()
        features_df = features_df.loc[valid].reset_index(drop=True)
        labels = labels.loc[valid].reset_index(drop=True)
        prices = prices.loc[valid].reset_index(drop=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            result = run_walk_forward(
                features_df, labels, prices,
                save_dir=tmpdir,
                cost_bps=10,
            )

            assert len(result["fold_metrics"]) > 0
            assert len(result["fold_models"]) > 0

            # SHAP audit on first fold
            fold = result["fold_models"][0]
            feature_cols = [c for c in features_df.columns if c != "timestamp"]
            X_sample = features_df[feature_cols].iloc[:50]
            shap_vals = compute_fold_shap(fold, X_sample)
            assert len(shap_vals) == len(feature_cols)

            # Promotion gate (may pass or fail — we just check it runs)
            shap_rpt = stability_report([shap_vals])  # 1 fold for speed
            gate = run_promotion_gate(result["fold_metrics"], shap_rpt)
            assert "passed" in gate
            assert "criteria" in gate

            # Check saved files
            assert (Path(tmpdir) / "fold_1.lgb").exists()
            assert (Path(tmpdir) / "fold_metrics.json").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_model_integration.py -v`
Expected: FAIL (import may fail or test logic issues)

- [ ] **Step 3: Create the training pipeline script**

Create `src/model/run_training.py`:

```python
"""Full training pipeline — run from project root.

Usage:
    python -m src.model.run_training
    python -m src.model.run_training --tune --n-trials 50
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.data.database import Database
from src.features.engine import compute_features
from src.features.labels import generate_labels
from src.model.train import run_walk_forward, tune_hyperparameters
from src.model.shap_audit import compute_fold_shap, stability_report
from src.model.validate import run_promotion_gate, save_promotion_result

logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Train LightGBM walk-forward pipeline")
    parser.add_argument("--tune", action="store_true", help="Run Optuna hyperparameter tuning first")
    parser.add_argument("--n-trials", type=int, default=100, help="Optuna trials (default 100)")
    parser.add_argument("--save-dir", type=str, default="models", help="Output directory")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")

    config = load_config()
    save_dir = args.save_dir

    # 1. Load data
    logger.info("Loading data from database...")
    db = Database(config["data"]["db_path"])
    tickers = config["data"]["tickers"]
    bars = {ticker: db.get_bars(ticker) for ticker in tickers}
    db.close()

    # 2. Compute features + labels
    logger.info("Computing features...")
    features_df = compute_features(bars)
    spy_bars = bars["SPY"]
    labels = generate_labels(spy_bars, lookahead=config["model"]["lookahead_bars"],
                             flat_zone_bps=config["model"]["flat_zone_bps"])
    prices = spy_bars["close"].reset_index(drop=True)

    # Align lengths
    n = min(len(features_df), len(labels), len(prices))
    features_df = features_df.iloc[:n].reset_index(drop=True)
    labels = labels.iloc[:n].reset_index(drop=True)
    prices = prices.iloc[:n].reset_index(drop=True)

    # Drop NaN rows
    valid = features_df.drop(columns=["timestamp"]).notna().all(axis=1) & labels.notna()
    features_df = features_df.loc[valid].reset_index(drop=True)
    labels = labels.loc[valid].reset_index(drop=True)
    prices = prices.loc[valid].reset_index(drop=True)

    logger.info(f"Dataset: {len(features_df)} rows, {features_df.shape[1]-1} features")

    # 3. Optional: tune hyperparameters
    params = None
    if args.tune:
        logger.info(f"Tuning hyperparameters ({args.n_trials} trials)...")
        params = tune_hyperparameters(features_df, labels, prices, n_trials=args.n_trials)
        logger.info(f"Best params: {params}")
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        with open(Path(save_dir) / "best_params.json", "w") as f:
            json.dump(params, f, indent=2)

    # 4. Run walk-forward
    logger.info("Running walk-forward CV...")
    threshold = config["model"]["signal_threshold"]
    result = run_walk_forward(features_df, labels, prices,
                              params=params, save_dir=save_dir,
                              signal_threshold=threshold, cost_bps=10)

    # 5. SHAP audit
    logger.info("Running SHAP stability audit...")
    feature_cols = [c for c in features_df.columns if c != "timestamp"]
    from src.model.train import walk_forward_splits
    folds = walk_forward_splits(features_df, labels)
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

    if gate["passed"]:
        logger.info("=== PROMOTION GATE: PASSED ===")
    else:
        failed = [k for k, v in gate["criteria"].items() if not v]
        logger.warning(f"=== PROMOTION GATE: FAILED === ({failed})")

    # Print summary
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
    print(f"  Profitable folds: {d['folds_profitable_count']}/7")
    print(f"  Median Sharpe:    {d['median_sharpe']:.2f}")
    print(f"  Worst drawdown:   {d['worst_drawdown']:.2%}")
    print(f"  Edge (WR×PR):     {d['edge']:.2f}")
    print(f"  Profit factor:    {d['median_profit_factor']:.2f}")
    print(f"  SHAP stable:      {'YES' if shap_rpt['_all_stable'] else 'NO'}")
    print("=" * 60)
    print(f"  GATE: {'PASSED' if gate['passed'] else 'FAILED'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Fix any integration test issues and run**

Run: `pytest tests/test_model_integration.py -v`
Expected: PASS

- [ ] **Step 5: Run full test suite**

Run: `pytest tests/ -v`
Expected: all PASS

- [ ] **Step 6: Commit**

```bash
git add src/model/run_training.py tests/test_model_integration.py
git commit -m "feat: full training pipeline — tune → walk-forward → SHAP → gate"
```
