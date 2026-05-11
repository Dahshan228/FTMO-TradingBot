import numpy as np
import pandas as pd
import pytest

from src.model.run_training import _clone_config_for_backtest, promote_to_production
from src.model.train import (
    DEFAULT_PARAMS,
    aggregate_sizing_stats,
    generate_fold_defs,
    load_sizing_stats,
    save_sizing_stats,
    walk_forward_splits,
    train_fold,
    run_walk_forward,
)


class TestBacktestConfigClone:
    """Walk-forward backtest must translate live time_stop_bars to daily bars."""

    def test_converts_live_bars_to_daily_bars(self):
        config = {
            "execution": {"time_stop_bars": 104},
            "live": {"bar_interval_minutes": 15},
        }
        cloned = _clone_config_for_backtest(config)
        # 104 × 15min = 1560min = 4 trading days → 4 daily bars.
        assert cloned["execution"]["time_stop_bars"] == 4

    def test_does_not_mutate_original(self):
        config = {
            "execution": {"time_stop_bars": 104},
            "live": {"bar_interval_minutes": 15},
        }
        _clone_config_for_backtest(config)
        assert config["execution"]["time_stop_bars"] == 104

    def test_handles_missing_live_interval(self):
        config = {"execution": {"time_stop_bars": 104}}
        cloned = _clone_config_for_backtest(config)
        # Default 15min → 4 daily bars.
        assert cloned["execution"]["time_stop_bars"] == 4

    def test_clamps_to_at_least_one_day(self):
        config = {
            "execution": {"time_stop_bars": 2},
            "live": {"bar_interval_minutes": 15},
        }
        cloned = _clone_config_for_backtest(config)
        assert cloned["execution"]["time_stop_bars"] >= 1

    def test_cooldown_bars_rescaled_to_daily(self):
        """cooldown_bars=8 in 15-min live means a 2-hour lockout. On daily bars
        round-to-zero would remove the cooldown entirely, inflating trade
        count / Sharpe / Kelly vs live behaviour. Ceil to ≥1 daily bar so the
        post-exit lockout survives the cadence translation."""
        config = {
            "execution": {"time_stop_bars": 104, "cooldown_bars": 8, "cooldown_minutes": 120},
            "live": {"bar_interval_minutes": 15},
        }
        cloned = _clone_config_for_backtest(config)
        # Any non-zero live cooldown ceils to at least 1 daily bar.
        assert cloned["execution"]["cooldown_bars"] == 1

    def test_cooldown_bars_zero_stays_zero(self):
        """cooldown_bars=0 means no lockout — do not invent one."""
        config = {
            "execution": {"time_stop_bars": 104, "cooldown_bars": 0},
            "live": {"bar_interval_minutes": 15},
        }
        cloned = _clone_config_for_backtest(config)
        assert cloned["execution"]["cooldown_bars"] == 0

    def test_cooldown_bars_larger_than_day_rescales(self):
        """cooldown_bars=52 live = 1 trading day → 1 daily bar (ceil(52/26)=2)."""
        config = {
            "execution": {"time_stop_bars": 104, "cooldown_bars": 52},
            "live": {"bar_interval_minutes": 15},
        }
        cloned = _clone_config_for_backtest(config)
        # 52 × 15min = 780 min = 2 trading days → ceil(2) = 2 daily bars.
        assert cloned["execution"]["cooldown_bars"] == 2

    def test_cooldown_minutes_zeroed_for_daily(self):
        """cooldown_minutes is sub-bar granularity in live (15-min) but on
        daily bars the inter-bar gap is already 1 day = 1440 min, so any live
        minute cooldown is dwarfed and meaningless. Zero it to avoid confusion."""
        config = {
            "execution": {"time_stop_bars": 104, "cooldown_bars": 8, "cooldown_minutes": 120},
            "live": {"bar_interval_minutes": 15},
        }
        cloned = _clone_config_for_backtest(config)
        assert cloned["execution"]["cooldown_minutes"] == 0

    def test_cooldown_rescale_does_not_mutate_original(self):
        config = {
            "execution": {"time_stop_bars": 104, "cooldown_bars": 8, "cooldown_minutes": 120},
            "live": {"bar_interval_minutes": 15},
        }
        _clone_config_for_backtest(config)
        assert config["execution"]["cooldown_bars"] == 8
        assert config["execution"]["cooldown_minutes"] == 120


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

    def test_default_stride_one_covers_every_year(self):
        """stride=1 default produces a fold for every year 2013..2025
        (13 folds for 2006..2025 data), so every historical year is OOS."""
        df, labels = self._make_features()
        folds = walk_forward_splits(df, labels)
        assert len(folds) == 13
        test_years = [f["test_year"] for f in folds]
        assert test_years == list(range(2013, 2026))

    def test_stride_two_preserves_legacy_count(self):
        """Legacy callers can opt into the stride=2 every-other-year scheme."""
        df, labels = self._make_features()
        folds = walk_forward_splits(df, labels, stride=2)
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

    def test_extends_dynamically_when_data_spans_new_years(self):
        """Adding 2027 data (full December) should add new folds for 2026
        and 2027 under the stride=1 default."""
        df, labels = self._make_features(start="2006-01-03", end="2027-12-31")
        folds = walk_forward_splits(df, labels)
        # stride=1: 2013..2027 inclusive = 15 folds.
        assert len(folds) == 15
        assert folds[-1]["test_year"] == 2027
        assert folds[-1]["train_end_year"] == 2026
        assert folds[-2]["test_year"] == 2026

    def test_partial_current_year_excluded(self):
        """A partial year without December data must not become a test fold."""
        # Data through mid-2027 — no December 2027 rows.
        df, labels = self._make_features(start="2006-01-03", end="2027-06-30")
        folds = walk_forward_splits(df, labels)
        assert all(f["test_year"] != 2027 for f in folds)

    def test_explicit_fold_defs_override(self):
        """Callers can still pass explicit fold_defs for reproducibility."""
        df, labels = self._make_features(start="2012-01-03", end="2025-12-31")
        folds = walk_forward_splits(df, labels, fold_defs=[(2022, 2023)])
        assert len(folds) == 1
        assert folds[0]["test_year"] == 2023

    def test_raises_when_lookahead_exceeds_embargo(self):
        """If a user bumps lookahead_bars to 20 in config but EMBARGO_DAYS stays
        at 14, the last 14 training rows still carry labels that reference
        forward returns 20 bars ahead — silent label leakage. Assert the
        embargo strictly exceeds the max forward dependency."""
        df, labels = self._make_features()
        with pytest.raises(ValueError, match="embargo"):
            walk_forward_splits(df, labels, embargo_days=14, lookahead_bars=20)

    def test_raises_when_triple_barrier_max_holding_exceeds_embargo(self):
        """Same guard applies to triple-barrier labels' max_holding_bars —
        the label can take up to max_holding bars to resolve, so embargo
        must strictly exceed it too."""
        df, labels = self._make_features()
        with pytest.raises(ValueError, match="embargo"):
            walk_forward_splits(
                df, labels, embargo_days=14,
                triple_barrier_max_holding_bars=20,
            )

    def test_passes_when_embargo_strictly_exceeds_horizon(self):
        """embargo=14 with lookahead=4 and triple_barrier_max=8 is safe
        (14 > max(4, 8) = 8). Must not raise."""
        df, labels = self._make_features()
        folds = walk_forward_splits(
            df, labels, embargo_days=14,
            lookahead_bars=4,
            triple_barrier_max_holding_bars=8,
        )
        assert len(folds) > 0

    def test_raises_when_embargo_equals_horizon(self):
        """embargo must STRICTLY exceed horizon — equal is not enough because
        a training row at t with label horizon=embargo references the first
        test bar exactly."""
        df, labels = self._make_features()
        with pytest.raises(ValueError, match="embargo"):
            walk_forward_splits(df, labels, embargo_days=8, lookahead_bars=8)


class TestGenerateFoldDefs:
    def test_default_stride_one_covers_every_year_through_2025(self):
        # stride=1 (default) produces consecutive-year folds so every historical
        # year gets direct OOS evaluation. The prior stride=2 scheme left
        # even years only in training sets.
        assert generate_fold_defs(data_end_year=2025) == [
            (2012, 2013), (2013, 2014), (2014, 2015), (2015, 2016),
            (2016, 2017), (2017, 2018), (2018, 2019), (2019, 2020),
            (2020, 2021), (2021, 2022), (2022, 2023), (2023, 2024),
            (2024, 2025),
        ]

    def test_extends_to_2027(self):
        defs = generate_fold_defs(data_end_year=2027)
        # Both 2026 and 2027 must be present under stride=1.
        assert (2025, 2026) in defs
        assert (2026, 2027) in defs

    def test_caps_at_data_end_year(self):
        defs = generate_fold_defs(data_end_year=2026)
        assert defs[-1] == (2025, 2026)

    def test_stride_two_preserves_legacy_scheme(self):
        # Back-compat: stride=2 reproduces the original every-other-year folds
        # so anyone wanting to reproduce prior training runs can opt in.
        assert generate_fold_defs(data_end_year=2025, stride=2) == [
            (2012, 2013), (2014, 2015), (2016, 2017), (2018, 2019),
            (2020, 2021), (2022, 2023), (2024, 2025),
        ]

    def test_rejects_stride_zero(self):
        with pytest.raises(ValueError):
            generate_fold_defs(data_end_year=2025, stride=0)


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


class TestSizingStats:
    """Trade-weighted aggregation of fold metrics to Kelly inputs."""

    def test_raises_when_no_trades(self):
        """No trades in any fold must raise, not silently return hardcoded
        defaults — otherwise a broken model gets Kelly-sized with fake stats.
        """
        import pytest as _pytest
        from src.model.train import NoWalkForwardTradesError

        with _pytest.raises(NoWalkForwardTradesError):
            aggregate_sizing_stats([{"num_trades": 0, "win_rate": 0.0,
                                     "avg_win": 0.0, "avg_loss": 0.0}])

    def test_trade_weighted_across_folds(self):
        folds = [
            {"num_trades": 10, "win_rate": 0.60, "avg_win": 0.03, "avg_loss": 0.02},
            {"num_trades": 30, "win_rate": 0.50, "avg_win": 0.02, "avg_loss": 0.015},
        ]
        stats = aggregate_sizing_stats(folds)
        # Weighted win_rate = (0.60*10 + 0.50*30) / 40 = 21/40 = 0.525
        assert abs(stats["win_rate"] - 0.525) < 1e-9
        assert stats["num_trades"] == 40
        assert stats["avg_win"] > 0
        assert stats["avg_loss"] > 0

    def test_save_and_load_roundtrip(self, tmp_path):
        stats = {"win_rate": 0.52, "avg_win": 0.018, "avg_loss": 0.012, "num_trades": 47}
        save_sizing_stats(stats, str(tmp_path))
        loaded = load_sizing_stats(tmp_path / "sizing_stats.json")
        assert loaded == stats

    def test_load_returns_none_when_missing(self, tmp_path):
        assert load_sizing_stats(tmp_path / "nope.json") is None


class TestSignalShiftLookahead:
    """Backtests must consume T-1 signals to match live behaviour."""

    def _make_panel(self):
        dates = pd.bdate_range("2006-01-03", "2025-12-31")
        n = len(dates)
        rng = np.random.default_rng(0)
        df = pd.DataFrame({
            "timestamp": dates,
            **{f"f{i}": rng.standard_normal(n) for i in range(12)},
        })
        labels = pd.Series(rng.choice(["UP", "FLAT", "DOWN"], size=n))
        prices = pd.Series(100 + np.cumsum(rng.standard_normal(n) * 0.1))
        return df, labels, prices

    def test_run_walk_forward_shifts_signals(self, monkeypatch):
        from src.model import train as train_mod

        df, labels, prices = self._make_panel()
        captured: list[pd.Series] = []

        def fake_backtest(test_prices, signals, **kwargs):
            captured.append(signals.reset_index(drop=True).copy())
            return []

        monkeypatch.setattr(train_mod, "backtest_signals", fake_backtest)
        train_mod.run_walk_forward(df, labels, prices)

        assert captured, "backtest_signals should have been called"
        for sig in captured:
            assert sig.iloc[0] == 0.0, "first bar must have no signal (T-1 of nothing)"

    def test_run_walk_forward_exec_engine_shifts_signals(self, monkeypatch):
        from src.execution.backtest import BacktestResult
        from src.model import train as train_mod

        df, labels, prices = self._make_panel()
        ohlc = pd.DataFrame({
            "timestamp": df["timestamp"],
            "open": prices, "high": prices + 0.5, "low": prices - 0.5,
            "close": prices, "volume": [1_000_000] * len(df),
        })
        atr_series = pd.Series([1.0] * len(df))
        config = {
            "execution": {
                "kelly_fraction": 0.10, "max_position_pct": 0.10,
                "atr_stop_loss_mult": 1.5, "atr_take_profit_mult": 3.0,
                "trailing_stop_pct": 0.015, "partial_profit_pct": 0.50,
                "partial_profit_threshold": 0.04, "cooldown_bars": 8,
                "cooldown_minutes": 120, "time_stop_bars": 20,
            },
            "model": {"signal_threshold": 0.3},
            "risk": {
                "circuit_breaker_count": 3, "circuit_breaker_window_min": 60,
                "kill_switch_pct": 0.06, "daily_loss_limit_pct": 0.03,
            },
        }

        captured: list[pd.Series] = []

        def fake_run_backtest(*, prices, signals, atr, config, **kwargs):
            captured.append(signals.reset_index(drop=True).copy())
            return BacktestResult(equity_curve=pd.Series([100_000.0]), trades=[], summary={
                "total_return": 0.0, "sharpe": 0.0, "max_drawdown": 0.0,
                "win_rate": 0.0, "profit_factor": 0.0, "num_trades": 0,
            })

        monkeypatch.setattr(train_mod, "run_backtest", fake_run_backtest)
        train_mod.run_walk_forward_exec_engine(df, labels, ohlc, atr_series, config)

        assert captured, "run_backtest should have been called"
        for sig in captured:
            assert sig.iloc[0] == 0.0, "first bar must have no signal (T-1 of nothing)"


class TestDefaultParamsClassWeight:
    """DEFAULT_PARAMS must include class_weight=balanced to prevent FLAT-collapse."""

    def test_class_weight_balanced_in_default_params(self):
        assert "class_weight" in DEFAULT_PARAMS, (
            "class_weight missing from DEFAULT_PARAMS — ATR-adaptive labels can be "
            "FLAT-dominant, causing LightGBM to predict FLAT everywhere and the bot "
            "to never trade."
        )
        assert DEFAULT_PARAMS["class_weight"] == "balanced", (
            f"Expected 'balanced', got {DEFAULT_PARAMS['class_weight']!r}"
        )

    def test_train_fold_accepts_class_weight(self):
        """train_fold must not crash when class_weight=balanced is in DEFAULT_PARAMS.

        This test verifies that the parameter is accepted by LightGBM without
        error.  Asserting a specific distributional outcome on random noise data
        is not reliable — class_weight correctness is validated by the unit test
        above that checks the key exists in DEFAULT_PARAMS.
        """
        X_train = pd.DataFrame(
            np.random.randn(200, 4), columns=[f"f{i}" for i in range(4)]
        )
        # Imbalanced labels: 80% FLAT (class 1) to mimic ATR-adaptive regime.
        y_train = np.array([1] * 160 + [0] * 20 + [2] * 20)
        X_test = pd.DataFrame(
            np.random.randn(50, 4), columns=[f"f{i}" for i in range(4)]
        )
        # Must not raise even with heavily imbalanced labels.
        model, proba = train_fold(X_train, y_train, X_test)
        assert proba.shape == (50, 3)
        # Probabilities must still be a valid distribution.
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-6)


class TestPromoteToProduction:
    """promote_to_production must copy the latest fold to stable production paths."""

    def _make_fake_fold(self, save_dir: "Path", fold_number: int) -> "Path":
        """Write a minimal binary file that stands in for a real .lgb model."""
        lgb_path = save_dir / f"fold_{fold_number}.lgb"
        lgb_path.write_bytes(b"FAKE_LGB_MODEL_BYTES_FOLD_%d" % fold_number)
        return lgb_path

    def test_production_lgb_created(self, tmp_path):
        fold_number = 3
        src = self._make_fake_fold(tmp_path, fold_number)
        promote_to_production(str(tmp_path), fold_number, [])
        dst = tmp_path / "production.lgb"
        assert dst.exists(), "production.lgb must exist after promotion"

    def test_production_lgb_matches_source_bytes(self, tmp_path):
        fold_number = 5
        src = self._make_fake_fold(tmp_path, fold_number)
        promote_to_production(str(tmp_path), fold_number, [])
        dst = tmp_path / "production.lgb"
        assert dst.read_bytes() == src.read_bytes(), (
            "production.lgb content must be byte-for-byte identical to the source fold"
        )

    def test_sizing_stats_promoted(self, tmp_path):
        fold_number = 2
        self._make_fake_fold(tmp_path, fold_number)
        (tmp_path / "sizing_stats.json").write_text('{"win_rate": 0.55}')
        promote_to_production(str(tmp_path), fold_number, [])
        dst = tmp_path / "production_sizing_stats.json"
        assert dst.exists()
        assert dst.read_text() == '{"win_rate": 0.55}'

    def test_signal_threshold_promoted_when_present(self, tmp_path):
        fold_number = 1
        self._make_fake_fold(tmp_path, fold_number)
        (tmp_path / "signal_threshold.json").write_text('{"signal_threshold": 0.28}')
        promote_to_production(str(tmp_path), fold_number, [])
        dst = tmp_path / "production_signal_threshold.json"
        assert dst.exists()
        assert dst.read_text() == '{"signal_threshold": 0.28}'

    def test_signal_threshold_skipped_when_absent(self, tmp_path):
        fold_number = 1
        self._make_fake_fold(tmp_path, fold_number)
        promote_to_production(str(tmp_path), fold_number, [])
        assert not (tmp_path / "production_signal_threshold.json").exists()

    def test_best_params_promoted_when_present(self, tmp_path):
        fold_number = 4
        self._make_fake_fold(tmp_path, fold_number)
        (tmp_path / "best_params.json").write_text('{"num_leaves": 31}')
        promote_to_production(str(tmp_path), fold_number, [])
        dst = tmp_path / "production_best_params.json"
        assert dst.exists()
        assert dst.read_text() == '{"num_leaves": 31}'

    def test_no_tmp_files_left_behind(self, tmp_path):
        fold_number = 2
        self._make_fake_fold(tmp_path, fold_number)
        (tmp_path / "sizing_stats.json").write_text("{}")
        promote_to_production(str(tmp_path), fold_number, [])
        tmp_files = list(tmp_path.glob("*.tmp"))
        assert tmp_files == [], f"Stale .tmp files left behind: {tmp_files}"

    def test_latest_fold_promoted_not_earlier_fold(self, tmp_path):
        """Only the designated fold_number is promoted, not fold_1."""
        self._make_fake_fold(tmp_path, 1)
        self._make_fake_fold(tmp_path, 13)
        promote_to_production(str(tmp_path), 13, [])
        dst = tmp_path / "production.lgb"
        assert dst.read_bytes() == (tmp_path / "fold_13.lgb").read_bytes()
        assert dst.read_bytes() != (tmp_path / "fold_1.lgb").read_bytes()
