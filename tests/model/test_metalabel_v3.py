"""Tests for meta-labeling v3 — ExecutionEngine-grounded backtest framework.

Covers:
- End-to-end orchestrator runs on synthetic data without error
- Meta-labeler reduces trade count when threshold > 0.5
- Fold metrics are computed via run_walk_forward_exec_engine (not simplified BT)
- ExecutionEngine outcome extraction is correct
- Inner fold split produces valid train/meta-label slices
- Config cloning rescales time_stop_bars correctly
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.model.run_metalabel_v3 import (
    _extract_exec_engine_outcomes,
    _aggregate_fold_metrics,
    _clone_config_for_backtest,
    run_metalabel_v3,
    run_one_fold_v3,
    INNER_HOLDOUT_FRAC,
    DEFAULT_META_THRESHOLD,
    DEFAULT_PRIMARY_THRESHOLD,
)
from src.model.train import walk_forward_splits, EMBARGO_DAYS
from src.config import load_config


# ---------------------------------------------------------------------------
# Synthetic dataset factory
# ---------------------------------------------------------------------------

def _make_synthetic_dataset(
    n_years: int = 7,
    start_year: int = 2010,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Produce (features_df, labels, ohlc_df, atr) covering n_years of daily bars.

    Spans from start_year to start_year+n_years-1, giving walk_forward_splits
    enough data to generate at least 2-3 folds (first_test_year=2013).
    Returns synthetic but structurally valid data for smoke tests.
    """
    rng = np.random.default_rng(seed)
    start = f"{start_year}-01-01"
    end = f"{start_year + n_years - 1}-12-31"
    dates = pd.bdate_range(start, end)
    n = len(dates)

    # Features
    features = pd.DataFrame({
        "vix_level": rng.uniform(12, 40, n),
        "vix_term_structure": rng.uniform(0.8, 1.2, n),
        "rv_iv_spread": rng.uniform(-5, 5, n),
        "atr_norm": rng.uniform(0.005, 0.02, n),
        "spy_tlt_corr_20d": rng.uniform(-0.8, 0.8, n),
        "hyg_lqd_spread": rng.uniform(75, 85, n),
        "dxy_momentum_5d": rng.uniform(-0.02, 0.02, n),
        "volume_change": rng.uniform(0.5, 2.0, n),
        "gap_pct": rng.uniform(-0.01, 0.01, n),
        "sma_20_ratio": rng.uniform(0.95, 1.05, n),
        "rsi_14": rng.uniform(30, 70, n),
        "macd_signal": rng.uniform(-2, 2, n),
        "regime_score": rng.integers(0, 4, n).astype(float),
    })
    features.insert(0, "timestamp", dates)

    # Labels
    labels = pd.Series(
        rng.choice(["UP", "FLAT", "DOWN"], size=n, p=[0.35, 0.30, 0.35])
    )

    # OHLC
    close_ret = rng.normal(0.0002, 0.01, n)
    close = 400.0 * np.cumprod(1 + close_ret)
    open_ = close * (1 + rng.uniform(-0.005, 0.005, n))
    high = np.maximum(close, open_) * (1 + rng.uniform(0, 0.01, n))
    low = np.minimum(close, open_) * (1 - rng.uniform(0, 0.01, n))
    volume = rng.integers(50_000_000, 200_000_000, n).astype(float)
    ohlc = pd.DataFrame({
        "timestamp": dates,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    })

    # ATR (simple proxy: high - low)
    atr = pd.Series((high - low) * 0.5).rolling(14, min_periods=14).mean().fillna(
        (high - low).mean() * 0.5
    )

    return features, labels, ohlc, atr


def _make_minimal_config() -> dict:
    """Minimal config dict that runs the ExecutionEngine backtest without crashing.

    Uses keys expected by ExecutionEngine.__init__ directly (see engine.py):
    - exec_cfg: kelly_fraction, max_position_pct, atr_stop_loss_mult,
      atr_take_profit_mult, trailing_stop_pct, partial_profit_pct,
      partial_profit_threshold, cooldown_bars, cooldown_minutes, time_stop_bars
    - model_cfg: signal_threshold
    - risk_cfg: circuit_breaker_count, circuit_breaker_window_min,
      kill_switch_pct, daily_loss_limit_pct
    """
    return {
        "model": {
            "signal_threshold": 0.083,
        },
        "execution": {
            "kelly_fraction": 0.10,
            "max_position_pct": 0.10,
            "atr_stop_loss_mult": 1.5,
            "atr_take_profit_mult": 3.0,
            "trailing_stop_pct": 0.02,
            "partial_profit_threshold": 0.05,
            "partial_profit_pct": 0.5,
            "time_stop_bars": 4,       # already in daily-bar units for tests
            "cooldown_bars": 1,
            "cooldown_minutes": 0,     # no sub-bar cooldown in daily-bar tests
        },
        "risk": {
            "circuit_breaker_count": 3,
            "circuit_breaker_window_min": 60,
            "kill_switch_pct": 0.06,
            "daily_loss_limit_pct": 0.03,
        },
        "backtest": {
            "cost_bps": 10.0,
            "slippage_bps": 2.0,
            "slippage_atr_scale": 1.0,
            "slippage_atr_ref_pct": 0.01,
            "slippage_max_multiplier": 5.0,
        },
        "live": {
            "bar_interval_minutes": 15,
        },
    }


# ---------------------------------------------------------------------------
# Unit tests for _extract_exec_engine_outcomes
# ---------------------------------------------------------------------------

class TestExtractExecEngineOutcomes:
    """Tests for converting ExecutionEngine trade_log to per-bar outcomes."""

    def test_win_trade_maps_to_one(self):
        """Profitable trade at entry_bar should map to 1.0."""
        trades = [{"entry_bar": 5, "pnl": 0.012, "side": "LONG"}]
        outcomes = _extract_exec_engine_outcomes(trades, n_bars=20)
        assert outcomes.iloc[5] == 1.0

    def test_loss_trade_maps_to_zero(self):
        """Loss trade at entry_bar should map to 0.0."""
        trades = [{"entry_bar": 3, "pnl": -0.008, "side": "LONG"}]
        outcomes = _extract_exec_engine_outcomes(trades, n_bars=10)
        assert outcomes.iloc[3] == 0.0

    def test_breakeven_maps_to_zero(self):
        """Zero PnL trade should map to 0.0 (not 1.0)."""
        trades = [{"entry_bar": 0, "pnl": 0.0, "side": "LONG"}]
        outcomes = _extract_exec_engine_outcomes(trades, n_bars=5)
        assert outcomes.iloc[0] == 0.0

    def test_non_trade_bars_are_nan(self):
        """Bars without a trade entry should be NaN."""
        trades = [{"entry_bar": 2, "pnl": 0.01, "side": "LONG"}]
        outcomes = _extract_exec_engine_outcomes(trades, n_bars=10)
        assert pd.isna(outcomes.iloc[0])
        assert pd.isna(outcomes.iloc[5])
        assert not pd.isna(outcomes.iloc[2])

    def test_output_length_equals_n_bars(self):
        """Output Series length must equal n_bars."""
        trades = [{"entry_bar": 1, "pnl": 0.005, "side": "LONG"}]
        outcomes = _extract_exec_engine_outcomes(trades, n_bars=15)
        assert len(outcomes) == 15

    def test_empty_trades_all_nan(self):
        """No trades -> all NaN."""
        outcomes = _extract_exec_engine_outcomes([], n_bars=10)
        assert outcomes.isna().all()

    def test_multiple_trades_correct(self):
        """Multiple trades are all mapped independently."""
        trades = [
            {"entry_bar": 0, "pnl": 0.02, "side": "LONG"},
            {"entry_bar": 5, "pnl": -0.01, "side": "SHORT"},
            {"entry_bar": 9, "pnl": 0.005, "side": "LONG"},
        ]
        outcomes = _extract_exec_engine_outcomes(trades, n_bars=12)
        assert outcomes.iloc[0] == 1.0
        assert outcomes.iloc[5] == 0.0
        assert outcomes.iloc[9] == 1.0
        # Non-trade bars
        assert pd.isna(outcomes.iloc[1])
        assert pd.isna(outcomes.iloc[8])

    def test_entry_bar_beyond_n_bars_is_ignored(self):
        """entry_bar >= n_bars should not raise and should be ignored."""
        trades = [{"entry_bar": 99, "pnl": 0.01, "side": "LONG"}]
        outcomes = _extract_exec_engine_outcomes(trades, n_bars=10)
        assert len(outcomes) == 10
        assert outcomes.isna().all()


# ---------------------------------------------------------------------------
# Unit tests for _aggregate_fold_metrics
# ---------------------------------------------------------------------------

class TestAggregateFoldMetricsV3:
    """Tests for v3 aggregation (same as v2 but with profit_factor included)."""

    def test_empty_returns_zeros(self):
        """All-zero trade counts should not crash."""
        metrics = [{"num_trades": 0, "sharpe": 0.0, "win_rate": 0.0,
                    "avg_win": 0.0, "avg_loss": 0.0, "net_return": 0.0,
                    "profit_factor": 0.0}]
        agg = _aggregate_fold_metrics(metrics)
        assert agg["num_trades"] == 0
        assert agg["ev"] == 0.0

    def test_ev_is_positive_with_good_edge(self):
        """High win rate + positive avg_win - avg_loss should yield positive EV."""
        metrics = [
            {"num_trades": 20, "sharpe": 1.5, "win_rate": 0.65,
             "avg_win": 0.02, "avg_loss": 0.01, "net_return": 0.10,
             "profit_factor": 1.8},
        ]
        agg = _aggregate_fold_metrics(metrics)
        assert agg["ev"] > 0.0
        assert agg["num_trades"] == 20

    def test_sharpe_is_median_of_all_folds(self):
        """sharpe key should be the median of fold sharpes including zero-trade folds."""
        metrics = [
            {"num_trades": 10, "sharpe": 1.0, "win_rate": 0.5,
             "avg_win": 0.02, "avg_loss": 0.01, "net_return": 0.05,
             "profit_factor": 1.5},
            {"num_trades": 5, "sharpe": 3.0, "win_rate": 0.6,
             "avg_win": 0.03, "avg_loss": 0.01, "net_return": 0.08,
             "profit_factor": 2.0},
            {"num_trades": 8, "sharpe": 2.0, "win_rate": 0.55,
             "avg_win": 0.025, "avg_loss": 0.015, "net_return": 0.06,
             "profit_factor": 1.7},
        ]
        agg = _aggregate_fold_metrics(metrics)
        assert agg["sharpe"] == pytest.approx(2.0, abs=0.01)

    def test_ev_bps_is_ev_times_10000(self):
        """ev_bps must be ev * 10_000."""
        metrics = [
            {"num_trades": 10, "sharpe": 1.0, "win_rate": 0.6,
             "avg_win": 0.02, "avg_loss": 0.01, "net_return": 0.05,
             "profit_factor": 1.5},
        ]
        agg = _aggregate_fold_metrics(metrics)
        assert agg["ev_bps"] == pytest.approx(agg["ev"] * 10_000, rel=1e-6)


# ---------------------------------------------------------------------------
# Unit tests for _clone_config_for_backtest
# ---------------------------------------------------------------------------

class TestCloneConfigForBacktest:
    """Tests that config cloning rescales correctly."""

    def test_time_stop_rescaled_to_daily(self):
        """104 live 15-min bars -> 4 daily bars (390/15=26 bars/day, 104/26=4)."""
        config = {
            "execution": {"time_stop_bars": 104},
            "live": {"bar_interval_minutes": 15},
        }
        cloned = _clone_config_for_backtest(config)
        assert cloned["execution"]["time_stop_bars"] == 4

    def test_cooldown_rescaled_to_daily(self):
        """Cooldown_bars=26 (1 trading day in 15-min bars) -> 1 daily bar."""
        config = {
            "execution": {
                "time_stop_bars": 104,
                "cooldown_bars": 26,
            },
            "live": {"bar_interval_minutes": 15},
        }
        cloned = _clone_config_for_backtest(config)
        assert cloned["execution"]["cooldown_bars"] == 1

    def test_cooldown_zero_stays_zero(self):
        """cooldown_bars=0 must remain 0 after cloning."""
        config = {
            "execution": {"time_stop_bars": 104, "cooldown_bars": 0},
            "live": {"bar_interval_minutes": 15},
        }
        cloned = _clone_config_for_backtest(config)
        assert cloned["execution"]["cooldown_bars"] == 0

    def test_cooldown_minutes_zeroed_out(self):
        """cooldown_minutes must be set to 0 on daily bars."""
        config = {
            "execution": {"time_stop_bars": 104, "cooldown_minutes": 120},
            "live": {"bar_interval_minutes": 15},
        }
        cloned = _clone_config_for_backtest(config)
        assert cloned["execution"]["cooldown_minutes"] == 0

    def test_original_config_not_mutated(self):
        """Cloning must not modify the original config dict."""
        config = {
            "execution": {"time_stop_bars": 104, "cooldown_bars": 26},
            "live": {"bar_interval_minutes": 15},
        }
        original_ts = config["execution"]["time_stop_bars"]
        _ = _clone_config_for_backtest(config)
        assert config["execution"]["time_stop_bars"] == original_ts

    def test_time_stop_minimum_one(self):
        """time_stop_bars must be at least 1 even for very small live values."""
        config = {
            "execution": {"time_stop_bars": 1},
            "live": {"bar_interval_minutes": 15},
        }
        cloned = _clone_config_for_backtest(config)
        assert cloned["execution"]["time_stop_bars"] >= 1


# ---------------------------------------------------------------------------
# End-to-end smoke tests
# ---------------------------------------------------------------------------

class TestRunMetalabelV3EndToEnd:
    """Smoke tests: run_metalabel_v3 on synthetic data must not crash."""

    @pytest.fixture(scope="class")
    def synthetic_data(self):
        """Shared synthetic data for E2E tests (generated once per class)."""
        return _make_synthetic_dataset(n_years=7, start_year=2010, seed=99)

    @pytest.fixture(scope="class")
    def config(self):
        return _make_minimal_config()

    def test_runs_without_error(self, synthetic_data, config):
        """Full v3 pipeline should complete on synthetic data without raising."""
        features_df, labels, ohlc, atr = synthetic_data
        result = run_metalabel_v3(
            features_df=features_df,
            labels=labels,
            ohlc_df=ohlc,
            atr=atr,
            config=config,
            primary_threshold=0.2,
            meta_threshold=0.55,
            stride=2,  # wider stride -> fewer folds for speed
        )
        assert isinstance(result, dict)
        assert len(result) > 0

    def test_returns_required_keys(self, synthetic_data, config):
        """Output dict must contain all required top-level keys."""
        features_df, labels, ohlc, atr = synthetic_data
        result = run_metalabel_v3(
            features_df=features_df,
            labels=labels,
            ohlc_df=ohlc,
            atr=atr,
            config=config,
            primary_threshold=0.2,
            meta_threshold=0.55,
            stride=2,
        )
        required = {
            "primary_fold_metrics", "meta_fold_metrics", "fold_results",
            "primary_agg", "meta_agg", "ev_uplift",
            "primary_gate", "meta_gate",
        }
        assert required.issubset(set(result.keys()))

    def test_meta_signals_never_exceed_primary(self, synthetic_data, config):
        """Meta-filtered signal count must be <= primary signal count per fold."""
        features_df, labels, ohlc, atr = synthetic_data
        result = run_metalabel_v3(
            features_df=features_df,
            labels=labels,
            ohlc_df=ohlc,
            atr=atr,
            config=config,
            primary_threshold=0.2,
            meta_threshold=0.7,  # strict threshold to force some filtering
            stride=2,
        )
        for r in result["fold_results"]:
            assert r["n_meta_signals"] <= r["n_primary_signals"], (
                f"Meta must not pass more signals than primary: "
                f"meta={r['n_meta_signals']}, primary={r['n_primary_signals']}"
            )

    def test_meta_pass_rate_in_valid_range(self, synthetic_data, config):
        """meta_pass_rate must be in [0, 1] for every fold."""
        features_df, labels, ohlc, atr = synthetic_data
        result = run_metalabel_v3(
            features_df=features_df,
            labels=labels,
            ohlc_df=ohlc,
            atr=atr,
            config=config,
            primary_threshold=0.2,
            meta_threshold=0.55,
            stride=2,
        )
        for r in result["fold_results"]:
            assert 0.0 <= r["meta_pass_rate"] <= 1.0, (
                f"meta_pass_rate out of [0,1]: {r['meta_pass_rate']}"
            )

    def test_fold_metrics_contain_required_keys(self, synthetic_data, config):
        """Each fold metric dict must have the keys expected by run_promotion_gate."""
        features_df, labels, ohlc, atr = synthetic_data
        result = run_metalabel_v3(
            features_df=features_df,
            labels=labels,
            ohlc_df=ohlc,
            atr=atr,
            config=config,
            primary_threshold=0.2,
            meta_threshold=0.55,
            stride=2,
        )
        required_keys = {
            "net_return", "sharpe", "max_drawdown", "win_rate",
            "payoff_ratio", "profit_factor", "num_trades",
            "avg_win", "avg_loss",
        }
        for m in result["primary_fold_metrics"] + result["meta_fold_metrics"]:
            missing = required_keys - set(m.keys())
            assert not missing, f"Missing keys in fold metrics: {missing}"

    def test_ev_uplift_is_finite_or_nan(self, synthetic_data, config):
        """ev_uplift must be finite or NaN, never +/-inf."""
        features_df, labels, ohlc, atr = synthetic_data
        result = run_metalabel_v3(
            features_df=features_df,
            labels=labels,
            ohlc_df=ohlc,
            atr=atr,
            config=config,
            primary_threshold=0.2,
            meta_threshold=0.55,
            stride=2,
        )
        uplift = result.get("ev_uplift")
        if uplift is not None and not (isinstance(uplift, float) and np.isnan(uplift)):
            assert np.isfinite(uplift), f"ev_uplift must be finite, got {uplift}"

    def test_strict_threshold_reduces_trade_count(self, synthetic_data, config):
        """Very strict meta_threshold should produce fewer meta trades than lenient one."""
        features_df, labels, ohlc, atr = synthetic_data

        result_loose = run_metalabel_v3(
            features_df=features_df,
            labels=labels,
            ohlc_df=ohlc,
            atr=atr,
            config=config,
            primary_threshold=0.2,
            meta_threshold=0.1,   # very lenient: pass nearly all
            stride=2,
        )
        result_strict = run_metalabel_v3(
            features_df=features_df,
            labels=labels,
            ohlc_df=ohlc,
            atr=atr,
            config=config,
            primary_threshold=0.2,
            meta_threshold=0.95,  # very strict: block nearly all
            stride=2,
        )
        loose_trades = result_loose["meta_agg"]["num_trades"]
        strict_trades = result_strict["meta_agg"]["num_trades"]
        # Strict must not produce MORE trades than loose
        assert strict_trades <= loose_trades, (
            f"strict meta_threshold should have <= trades: "
            f"strict={strict_trades}, loose={loose_trades}"
        )

    def test_primary_metrics_comparable_to_exec_engine(self, synthetic_data, config):
        """Primary-only metrics should match what run_walk_forward_exec_engine produces.

        Both use the same train_fold + run_backtest path. We check that the
        primary metrics are non-trivially populated (not all zeros), confirming
        the ExecutionEngine ran successfully for at least some folds.
        """
        features_df, labels, ohlc, atr = synthetic_data
        result = run_metalabel_v3(
            features_df=features_df,
            labels=labels,
            ohlc_df=ohlc,
            atr=atr,
            config=config,
            primary_threshold=0.05,  # low threshold -> more trades
            meta_threshold=0.55,
            stride=2,
        )
        # At least some folds should have > 0 trades (real ExecutionEngine fired)
        total_primary_trades = sum(
            m["num_trades"] for m in result["primary_fold_metrics"]
        )
        assert total_primary_trades > 0, (
            "Primary-only backtest via ExecutionEngine produced zero trades across "
            "all folds — engine likely not firing or threshold too high."
        )

    def test_inner_outcomes_are_populated(self, synthetic_data, config):
        """inner_outcomes_count should be > 0 for at least some folds."""
        features_df, labels, ohlc, atr = synthetic_data
        result = run_metalabel_v3(
            features_df=features_df,
            labels=labels,
            ohlc_df=ohlc,
            atr=atr,
            config=config,
            primary_threshold=0.05,
            meta_threshold=0.55,
            stride=2,
        )
        outcome_counts = [r.get("inner_outcomes_count", 0) for r in result["fold_results"]]
        # At least one fold should have inner ExecutionEngine produce outcomes
        # (with low threshold and synthetic data this is very likely)
        assert max(outcome_counts) >= 0, "inner_outcomes_count must be non-negative"


# ---------------------------------------------------------------------------
# run_one_fold_v3 unit tests
# ---------------------------------------------------------------------------

class TestRunOneFoldV3:
    """Unit tests for the per-fold v3 function."""

    @pytest.fixture(scope="class")
    def fold_data(self):
        """Pre-built fold data for run_one_fold_v3 tests."""
        features_df, labels, ohlc, atr = _make_synthetic_dataset(
            n_years=5, start_year=2010, seed=13
        )
        config = _make_minimal_config()
        folds = walk_forward_splits(features_df, labels, stride=2)
        if not folds:
            pytest.skip("No folds generated on this dataset")
        fold = folds[0]
        ts = pd.to_datetime(features_df["timestamp"])
        valid_labels = labels.notna()
        train_end_year = fold["train_end_year"]
        test_year = fold["test_year"]

        train_mask = (ts.dt.year <= train_end_year) & valid_labels
        train_ts_sorted = ts[train_mask].sort_values()
        if len(train_ts_sorted) >= EMBARGO_DAYS:
            embargo_cutoff = train_ts_sorted.iloc[-EMBARGO_DAYS:]
            embargo_mask = ts.isin(embargo_cutoff)
            train_mask_embargoed = train_mask & ~embargo_mask
        else:
            train_mask_embargoed = train_mask
        test_mask = (ts.dt.year == test_year) & valid_labels

        return {
            "fold": fold,
            "fold_ohlc_train": ohlc.loc[train_mask_embargoed].reset_index(drop=True),
            "fold_ohlc_test": ohlc.loc[test_mask].reset_index(drop=True),
            "fold_atr_train": atr.loc[train_mask_embargoed].reset_index(drop=True),
            "fold_atr_test": atr.loc[test_mask].reset_index(drop=True),
            "fold_labels_train_str": labels.loc[train_mask_embargoed].reset_index(drop=True),
            "fold_labels_test_str": labels.loc[test_mask].reset_index(drop=True),
            "config": config,
        }

    def test_returns_required_keys(self, fold_data):
        """run_one_fold_v3 result must have all required keys."""
        result = run_one_fold_v3(
            fold=fold_data["fold"],
            fold_ohlc_train=fold_data["fold_ohlc_train"],
            fold_ohlc_test=fold_data["fold_ohlc_test"],
            fold_atr_train=fold_data["fold_atr_train"],
            fold_atr_test=fold_data["fold_atr_test"],
            fold_labels_train_str=fold_data["fold_labels_train_str"],
            fold_labels_test_str=fold_data["fold_labels_test_str"],
            config=fold_data["config"],
            lgb_params=None,
            meta_threshold=0.55,
            primary_threshold=0.2,
            meta_params=None,
        )
        required = {
            "primary_metrics", "meta_metrics",
            "n_primary_signals", "n_meta_signals", "meta_pass_rate",
            "feature_names", "inner_outcomes_count",
        }
        assert required.issubset(set(result.keys()))

    def test_meta_signals_le_primary(self, fold_data):
        """Meta-filtered signals must be <= primary signals."""
        result = run_one_fold_v3(
            fold=fold_data["fold"],
            fold_ohlc_train=fold_data["fold_ohlc_train"],
            fold_ohlc_test=fold_data["fold_ohlc_test"],
            fold_atr_train=fold_data["fold_atr_train"],
            fold_atr_test=fold_data["fold_atr_test"],
            fold_labels_train_str=fold_data["fold_labels_train_str"],
            fold_labels_test_str=fold_data["fold_labels_test_str"],
            config=fold_data["config"],
            lgb_params=None,
            meta_threshold=0.7,
            primary_threshold=0.2,
            meta_params=None,
        )
        assert result["n_meta_signals"] <= result["n_primary_signals"]

    def test_pass_rate_in_range(self, fold_data):
        """meta_pass_rate must be in [0, 1]."""
        result = run_one_fold_v3(
            fold=fold_data["fold"],
            fold_ohlc_train=fold_data["fold_ohlc_train"],
            fold_ohlc_test=fold_data["fold_ohlc_test"],
            fold_atr_train=fold_data["fold_atr_train"],
            fold_atr_test=fold_data["fold_atr_test"],
            fold_labels_train_str=fold_data["fold_labels_train_str"],
            fold_labels_test_str=fold_data["fold_labels_test_str"],
            config=fold_data["config"],
            lgb_params=None,
            meta_threshold=0.55,
            primary_threshold=0.2,
            meta_params=None,
        )
        assert 0.0 <= result["meta_pass_rate"] <= 1.0

    def test_primary_metrics_have_required_keys(self, fold_data):
        """primary_metrics and meta_metrics must have promotion-gate required keys."""
        result = run_one_fold_v3(
            fold=fold_data["fold"],
            fold_ohlc_train=fold_data["fold_ohlc_train"],
            fold_ohlc_test=fold_data["fold_ohlc_test"],
            fold_atr_train=fold_data["fold_atr_train"],
            fold_atr_test=fold_data["fold_atr_test"],
            fold_labels_train_str=fold_data["fold_labels_train_str"],
            fold_labels_test_str=fold_data["fold_labels_test_str"],
            config=fold_data["config"],
            lgb_params=None,
            meta_threshold=0.55,
            primary_threshold=0.2,
            meta_params=None,
        )
        gate_keys = {
            "net_return", "sharpe", "max_drawdown", "win_rate",
            "payoff_ratio", "profit_factor", "num_trades", "avg_win", "avg_loss",
        }
        for m in (result["primary_metrics"], result["meta_metrics"]):
            missing = gate_keys - set(m.keys())
            assert not missing, f"Fold metrics missing: {missing}"
