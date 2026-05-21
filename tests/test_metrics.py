from __future__ import annotations

"""Tests for src/broker/metrics.py — live trading performance monitoring."""

import tempfile
from datetime import date, datetime, timedelta

import pytest

from src.broker.metrics import TradeMetrics
from src.data.database import Database


def _make_db() -> Database:
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    db = Database(tmp.name)
    db.create_tables()
    return db


class TestSchema:
    def test_creates_execution_events_table(self):
        db = _make_db()
        TradeMetrics(db)
        row = db.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='execution_events'"
        ).fetchone()
        assert row is not None

    def test_creates_signal_log_table(self):
        db = _make_db()
        TradeMetrics(db)
        row = db.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='signal_log'"
        ).fetchone()
        assert row is not None


class TestFractionalQty:
    """qty must preserve fractional lots — MT5 sizes in 0.01-lot increments."""

    def test_record_entry_preserves_fractional_qty(self):
        db = _make_db()
        metrics = TradeMetrics(db)
        metrics.record_entry(
            timestamp=datetime(2026, 5, 12, 9, 30),
            symbol="US500.sim", side="buy",
            expected_price=7400.0, fill_price=7400.0,
            qty=6.3, signal_score=0.09, reason="signal_long",
        )
        row = db.conn.execute("SELECT qty FROM execution_events").fetchone()
        assert row[0] == pytest.approx(6.3), (
            f"qty truncated: expected 6.3, got {row[0]}"
        )

    def test_record_exit_preserves_fractional_qty(self):
        db = _make_db()
        metrics = TradeMetrics(db)
        metrics.record_exit(
            timestamp=datetime(2026, 5, 21, 9, 30),
            symbol="US500.sim", side="sell",
            expected_price=7407.7, fill_price=7406.3,
            qty=6.3, exit_reason="signal_reversal", pnl_pct=0.0013,
        )
        row = db.conn.execute("SELECT qty FROM execution_events").fetchone()
        assert row[0] == pytest.approx(6.3)

    def test_schema_declares_qty_as_real(self):
        """A fresh DB should declare qty REAL, not INTEGER. Old DBs are still
        readable via SQLite's loose typing, but new ones should be clean."""
        db = _make_db()
        TradeMetrics(db)
        rows = db.conn.execute(
            "PRAGMA table_info(execution_events)"
        ).fetchall()
        qty_col = next(r for r in rows if r[1] == "qty")
        # PRAGMA columns: (cid, name, type, notnull, dflt_value, pk)
        assert qty_col[2].upper() == "REAL"


class TestRecordEntry:
    def test_persists_entry_with_slippage(self):
        db = _make_db()
        metrics = TradeMetrics(db)
        metrics.record_entry(
            timestamp=datetime(2026, 4, 16, 10, 30),
            symbol="SPY",
            side="buy",
            expected_price=500.00,
            fill_price=500.25,
            qty=10,
            signal_score=0.45,
            reason="long_signal",
        )
        rows = db.conn.execute(
            "SELECT symbol, side, event_type, expected_price, fill_price, qty, signal_score, slippage_bps, reason "
            "FROM execution_events"
        ).fetchall()
        assert len(rows) == 1
        symbol, side, etype, exp, fill, qty, score, slip, reason = rows[0]
        assert symbol == "SPY"
        assert side == "buy"
        assert etype == "entry"
        assert exp == pytest.approx(500.00)
        assert fill == pytest.approx(500.25)
        assert qty == 10
        assert score == pytest.approx(0.45)
        # (500.25 - 500) / 500 * 10000 = 5 bps, positive = paid more than expected on buy
        assert slip == pytest.approx(5.0)
        assert reason == "long_signal"

    def test_slippage_signed_correctly_for_sell(self):
        db = _make_db()
        metrics = TradeMetrics(db)
        # Short entry: got filled at 499.50 vs expected 500 — adverse (received less)
        metrics.record_entry(
            timestamp=datetime(2026, 4, 16, 10, 30),
            symbol="SPY",
            side="sell",
            expected_price=500.00,
            fill_price=499.50,
            qty=10,
            signal_score=-0.30,
            reason="short_signal",
        )
        row = db.conn.execute("SELECT slippage_bps FROM execution_events").fetchone()
        # For sell, adverse slippage is when we get less than expected: (expected - fill)/expected
        # (500 - 499.50) / 500 * 10000 = 10 bps adverse
        assert row[0] == pytest.approx(10.0)


class TestRecordExit:
    def test_persists_exit_with_pnl(self):
        db = _make_db()
        metrics = TradeMetrics(db)
        metrics.record_exit(
            timestamp=datetime(2026, 4, 17, 10, 30),
            symbol="SPY",
            side="sell",  # closing a long = sell
            expected_price=510.00,
            fill_price=509.75,
            qty=10,
            exit_reason="take_profit",
            pnl_pct=0.0195,
        )
        rows = db.conn.execute(
            "SELECT event_type, slippage_bps, reason, pnl_pct FROM execution_events"
        ).fetchall()
        assert len(rows) == 1
        etype, slip, reason, pnl = rows[0]
        assert etype == "exit"
        # Exit sell at 509.75 vs expected 510: received less = adverse 4.9 bps
        assert slip == pytest.approx((510.00 - 509.75) / 510.00 * 10000)
        assert reason == "take_profit"
        assert pnl == pytest.approx(0.0195)


class TestRecordSignal:
    def test_persists_signal_score(self):
        db = _make_db()
        metrics = TradeMetrics(db)
        metrics.record_signal(
            timestamp=datetime(2026, 4, 16, 10, 30),
            score=0.37,
        )
        rows = db.conn.execute("SELECT timestamp, score FROM signal_log").fetchall()
        assert len(rows) == 1
        assert rows[0][1] == pytest.approx(0.37)


class TestDailySummary:
    def test_summary_computes_slippage_stats(self):
        db = _make_db()
        metrics = TradeMetrics(db)
        today = datetime(2026, 4, 16, 10, 0)
        # 3 entries on same day
        metrics.record_entry(today, "SPY", "buy", 500.0, 500.10, 10, 0.4, "signal")
        metrics.record_entry(today.replace(hour=11), "SPY", "buy", 501.0, 501.30, 10, 0.4, "signal")
        metrics.record_entry(today.replace(hour=12), "SPY", "buy", 502.0, 502.60, 10, 0.4, "signal")
        # One exit
        metrics.record_exit(today.replace(hour=14), "SPY", "sell", 505.0, 504.90, 10, "take_profit", 0.01)

        summary = metrics.daily_summary(day=today.date())
        assert summary["num_entries"] == 3
        assert summary["num_exits"] == 1
        # Entry slippages in bps: ~2, ~6, ~12 — mean ≈ 6.66
        assert summary["mean_entry_slippage_bps"] == pytest.approx((2.0 + 5.988 + 11.952) / 3, rel=1e-2)
        assert summary["max_entry_slippage_bps"] >= summary["mean_entry_slippage_bps"]
        assert summary["total_realized_pnl_pct"] == pytest.approx(0.01)

    def test_summary_empty_day_returns_zeros(self):
        db = _make_db()
        metrics = TradeMetrics(db)
        summary = metrics.daily_summary(day=date(2026, 4, 16))
        assert summary["num_entries"] == 0
        assert summary["num_exits"] == 0
        assert summary["mean_entry_slippage_bps"] == 0.0


class TestWeeklySummary:
    def test_aggregates_trailing_7_days(self):
        db = _make_db()
        metrics = TradeMetrics(db)
        end = datetime(2026, 4, 24, 16, 15)  # Friday
        # Entries spread across the past week (within window)
        metrics.record_entry(end - timedelta(days=6, hours=2), "SPY", "buy",
                             500.0, 500.10, 10, 0.4, "signal")
        metrics.record_entry(end - timedelta(days=3), "SPY", "buy",
                             501.0, 501.30, 10, 0.4, "signal")
        metrics.record_entry(end - timedelta(hours=1), "SPY", "buy",
                             502.0, 502.60, 10, 0.4, "signal")
        # Exit within window
        metrics.record_exit(end - timedelta(days=1), "SPY", "sell",
                            505.0, 504.90, 10, "take_profit", 0.01)

        summary = metrics.weekly_summary(end_day=end.date())
        assert summary["num_entries"] == 3
        assert summary["num_exits"] == 1
        assert summary["total_realized_pnl_pct"] == pytest.approx(0.01)
        assert summary["week_start"] == (end.date() - timedelta(days=6)).isoformat()
        assert summary["week_end"] == end.date().isoformat()

    def test_excludes_events_older_than_7_days(self):
        db = _make_db()
        metrics = TradeMetrics(db)
        end = datetime(2026, 4, 24, 16, 15)
        # 10 days ago — outside window
        metrics.record_entry(end - timedelta(days=10), "SPY", "buy",
                             500.0, 500.50, 10, 0.4, "signal")
        # 3 days ago — inside
        metrics.record_entry(end - timedelta(days=3), "SPY", "buy",
                             500.0, 500.10, 10, 0.4, "signal")

        summary = metrics.weekly_summary(end_day=end.date())
        assert summary["num_entries"] == 1

    def test_empty_week_returns_zeros(self):
        db = _make_db()
        metrics = TradeMetrics(db)
        summary = metrics.weekly_summary(end_day=date(2026, 4, 24))
        assert summary["num_entries"] == 0
        assert summary["num_exits"] == 0
        assert summary["mean_entry_slippage_bps"] == 0.0
        assert summary["total_realized_pnl_pct"] == 0.0


class TestSignalDistribution:
    def test_distribution_over_recent_window(self):
        db = _make_db()
        metrics = TradeMetrics(db)
        base = datetime.now() - timedelta(days=10)
        # 5 signals across 5 days
        for i, s in enumerate([0.1, 0.3, -0.2, 0.5, -0.4]):
            metrics.record_signal(base + timedelta(days=i), score=s)

        dist = metrics.signal_distribution(n_days=30)
        assert dist["n"] == 5
        assert dist["mean"] == pytest.approx((0.1 + 0.3 - 0.2 + 0.5 - 0.4) / 5)
        assert dist["min"] == -0.4
        assert dist["max"] == 0.5

    def test_distribution_respects_window(self):
        db = _make_db()
        metrics = TradeMetrics(db)
        old = datetime.now() - timedelta(days=100)
        recent = datetime.now() - timedelta(days=5)
        metrics.record_signal(old, score=0.9)
        metrics.record_signal(recent, score=0.1)
        dist = metrics.signal_distribution(n_days=30)
        assert dist["n"] == 1
        assert dist["mean"] == pytest.approx(0.1)

    def test_distribution_empty_returns_zeros(self):
        db = _make_db()
        metrics = TradeMetrics(db)
        dist = metrics.signal_distribution(n_days=30)
        assert dist["n"] == 0
        assert dist["mean"] == 0.0


class TestStopAttribution:
    """Counts of exit reasons over a window — surfaces "trailing dominates"
    or "time stop is dragging" patterns the dashboard should highlight."""

    def test_attribution_counts_by_reason(self):
        db = _make_db()
        metrics = TradeMetrics(db)
        base = datetime.now() - timedelta(days=2)
        for reason in ["take_profit", "take_profit", "stop_loss", "trailing_stop", "time_stop"]:
            metrics.record_exit(
                timestamp=base, symbol="SPY", side="sell",
                expected_price=500.0, fill_price=500.0, qty=10,
                exit_reason=reason, pnl_pct=0.01,
            )
            base += timedelta(minutes=15)
        attribution = metrics.stop_attribution(n_days=7)
        assert attribution["take_profit"] == 2
        assert attribution["stop_loss"] == 1
        assert attribution["trailing_stop"] == 1
        assert attribution["time_stop"] == 1

    def test_attribution_empty_window(self):
        db = _make_db()
        metrics = TradeMetrics(db)
        assert metrics.stop_attribution(n_days=7) == {}


class TestRegimeKPIs:
    """Per-VIX-bucket expectancy lets us see if edge concentrates in one regime."""

    def test_expectancy_by_vix_bucket(self):
        db = _make_db()
        metrics = TradeMetrics(db)
        base = datetime.now() - timedelta(days=2)
        # Low-VIX trades: small wins
        for _ in range(3):
            metrics.record_exit(
                timestamp=base, symbol="SPY", side="sell",
                expected_price=500.0, fill_price=500.0, qty=10,
                exit_reason="take_profit", pnl_pct=0.005, vix_close=12.0,
            )
            base += timedelta(minutes=15)
        # High-VIX trades: big losses
        for _ in range(2):
            metrics.record_exit(
                timestamp=base, symbol="SPY", side="sell",
                expected_price=500.0, fill_price=500.0, qty=10,
                exit_reason="stop_loss", pnl_pct=-0.02, vix_close=32.0,
            )
            base += timedelta(minutes=15)

        kpis = metrics.regime_kpis(n_days=7)
        assert "low" in kpis and "high" in kpis
        assert kpis["low"]["n"] == 3
        assert kpis["low"]["expectancy"] == pytest.approx(0.005)
        assert kpis["high"]["n"] == 2
        assert kpis["high"]["expectancy"] == pytest.approx(-0.02)

    def test_regime_kpis_skips_exits_without_vix(self):
        """Old rows missing vix_close shouldn't poison the per-bucket math."""
        db = _make_db()
        metrics = TradeMetrics(db)
        metrics.record_exit(
            timestamp=datetime.now(), symbol="SPY", side="sell",
            expected_price=500.0, fill_price=500.0, qty=10,
            exit_reason="take_profit", pnl_pct=0.01,
        )
        kpis = metrics.regime_kpis(n_days=7)
        # No buckets reported when no exit has vix_close
        assert all(b["n"] == 0 for b in kpis.values())


class TestBacktestDivergence:
    def test_reports_backtest_comparison(self):
        db = _make_db()
        metrics = TradeMetrics(db)
        base = datetime.now() - timedelta(days=5)
        for s in [0.1, 0.3, -0.2, 0.5, -0.4]:
            metrics.record_signal(base, score=s)
            base += timedelta(hours=1)

        # Backtest baseline: signals should have mean ~0 and std ~0.3
        divergence = metrics.backtest_divergence(
            backtest_mean=0.0,
            backtest_std=0.3,
            n_days=30,
        )
        assert "live_mean" in divergence
        assert "live_std" in divergence
        assert "mean_z" in divergence

    def test_mean_z_uses_standard_error_not_std(self):
        """mean_z must equal (live_mean - baseline_mean) / (baseline_std / sqrt(live_n)).

        This is a true 1-sample z-test, not a standardised difference.
        With the old formula (dividing by baseline_std only) the z-score was
        independent of sample size; with the correct SE formula the z grows as
        sqrt(n) for a fixed observed difference.
        """
        import math

        db = _make_db()
        metrics = TradeMetrics(db)
        base = datetime.now() - timedelta(days=5)
        live_scores = [0.05, 0.10, 0.15, 0.05, 0.10]  # live mean = 0.09
        for s in live_scores:
            metrics.record_signal(base, score=s)
            base += timedelta(hours=1)

        backtest_mean = 0.0
        backtest_std = 0.30
        n = len(live_scores)
        import statistics as _stats
        live_mean = _stats.fmean(live_scores)

        expected_z = (live_mean - backtest_mean) / (backtest_std / math.sqrt(n))

        divergence = metrics.backtest_divergence(
            backtest_mean=backtest_mean,
            backtest_std=backtest_std,
            n_days=30,
        )
        assert divergence["live_n"] == n
        assert divergence["mean_z"] == pytest.approx(expected_z, rel=1e-6)
        # Sanity: SE-based z must differ from the old std-based z when n != 1
        old_z = (live_mean - backtest_mean) / backtest_std
        assert divergence["mean_z"] != pytest.approx(old_z, rel=1e-3)

    def test_small_live_n_does_not_give_spurious_z(self):
        """When live mean is close to baseline, z must stay near zero regardless of n.

        Regression guard: the old formula could be fooled by small differences;
        the SE formula amplifies a real shift and keeps a near-zero shift near zero.
        """
        db = _make_db()
        metrics = TradeMetrics(db)
        base = datetime.now() - timedelta(days=5)
        # Live scores very close to baseline mean of 0.0
        for s in [0.001, -0.001, 0.002, -0.002]:
            metrics.record_signal(base, score=s)
            base += timedelta(hours=1)

        divergence = metrics.backtest_divergence(
            backtest_mean=0.0,
            backtest_std=0.3,
            n_days=30,
        )
        # z should be well below any reasonable alert threshold (e.g. 3.0)
        assert abs(divergence["mean_z"]) < 1.0

    def test_zero_live_n_returns_zero_z(self):
        """No live signals should return mean_z=0 (not divide-by-zero)."""
        db = _make_db()
        metrics = TradeMetrics(db)
        divergence = metrics.backtest_divergence(
            backtest_mean=0.1,
            backtest_std=0.3,
            n_days=30,
        )
        assert divergence["mean_z"] == 0.0
        assert divergence["live_n"] == 0
