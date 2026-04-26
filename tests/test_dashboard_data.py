from __future__ import annotations

"""Tests for src/broker/dashboard_data.py — pure data-loading layer for the dashboard."""

import tempfile
from datetime import date, datetime, timedelta

import pandas as pd
import pytest

from src.broker.dashboard_data import (
    account_info,
    env_check,
    equity_curve,
    load_btc_state,
    loop_status,
    open_position_summary,
    recent_commands,
    recent_orders,
    recent_trades,
    risk_state,
    signal_distribution_df,
    slippage_trend,
    system_status,
)
from src.broker.control_bus import ControlBus
from src.broker.order_stream import OrderEvent, OrderEventStore
from src.broker.metrics import TradeMetrics
from src.broker.state import StateManager
from src.data.database import Database
from src.execution.engine import Position
from src.execution.stops import StopState


def _make_db() -> Database:
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    db = Database(tmp.name)
    db.create_tables()
    return db


def _insert_trade(db: Database, entry_time: datetime, exit_time: datetime | None,
                  side: str, entry: float, exit_: float | None, size: int, pnl: float | None) -> None:
    db.insert_trade({
        "entry_time": entry_time.isoformat(),
        "exit_time": exit_time.isoformat() if exit_time else None,
        "side": side,
        "entry_price": entry,
        "exit_price": exit_,
        "size": size,
        "pnl": pnl,
    })


class TestRecentTrades:
    def test_returns_most_recent_first(self):
        db = _make_db()
        _insert_trade(db, datetime(2026, 4, 14), datetime(2026, 4, 15), "long", 500, 510, 10, 0.02)
        _insert_trade(db, datetime(2026, 4, 16), datetime(2026, 4, 16, 15), "long", 505, 503, 10, -0.004)
        df = recent_trades(db, limit=10)
        assert len(df) == 2
        assert df.iloc[0]["entry_time"] == "2026-04-16T00:00:00"

    def test_respects_limit(self):
        db = _make_db()
        for i in range(5):
            _insert_trade(db, datetime(2026, 4, 10) + timedelta(days=i),
                          datetime(2026, 4, 10) + timedelta(days=i, hours=6),
                          "long", 500, 505, 10, 0.01)
        df = recent_trades(db, limit=3)
        assert len(df) == 3

    def test_empty_db_returns_empty_df(self):
        db = _make_db()
        df = recent_trades(db, limit=10)
        assert isinstance(df, pd.DataFrame)
        assert df.empty


class TestEquityCurve:
    def test_cumulates_pnl_chronologically(self):
        db = _make_db()
        _insert_trade(db, datetime(2026, 4, 14), datetime(2026, 4, 14, 15), "long", 500, 510, 10, 0.02)
        _insert_trade(db, datetime(2026, 4, 15), datetime(2026, 4, 15, 15), "long", 510, 505, 10, -0.01)
        _insert_trade(db, datetime(2026, 4, 16), datetime(2026, 4, 16, 15), "long", 505, 520, 10, 0.03)

        df = equity_curve(db, starting_equity=100_000)
        assert len(df) == 3
        # Cumulative pnl fraction: 0.02, 0.01, 0.04 → equity: 102k, 101k, 104k
        assert df.iloc[0]["equity"] == pytest.approx(100_000 * 1.02)
        assert df.iloc[1]["equity"] == pytest.approx(100_000 * 1.02 * (1 - 0.01))
        assert df.iloc[2]["equity"] == pytest.approx(100_000 * 1.02 * 0.99 * 1.03)

    def test_excludes_open_trades(self):
        db = _make_db()
        _insert_trade(db, datetime(2026, 4, 14), datetime(2026, 4, 14, 15), "long", 500, 510, 10, 0.02)
        _insert_trade(db, datetime(2026, 4, 15), None, "long", 510, None, 10, None)
        df = equity_curve(db, starting_equity=100_000)
        assert len(df) == 1

    def test_empty_db_returns_empty_df(self):
        db = _make_db()
        df = equity_curve(db, starting_equity=100_000)
        assert df.empty


class TestSlippageTrend:
    def test_returns_rows_per_event(self):
        db = _make_db()
        m = TradeMetrics(db)
        m.record_entry(datetime(2026, 4, 16, 10), "SPY", "buy", 500.0, 500.25, 10, 0.3, "signal")
        m.record_exit(datetime(2026, 4, 16, 14), "SPY", "sell", 510.0, 509.90, 10, "take_profit", 0.02)

        df = slippage_trend(db, n_days=30)
        assert len(df) == 2
        assert set(df["event_type"]) == {"entry", "exit"}
        assert "slippage_bps" in df.columns

    def test_filters_by_lookback(self):
        db = _make_db()
        m = TradeMetrics(db)
        m.record_entry(datetime.now() - timedelta(days=60), "SPY", "buy", 500, 500.1, 10, 0.3, "signal")
        m.record_entry(datetime.now() - timedelta(days=5), "SPY", "buy", 500, 500.1, 10, 0.3, "signal")
        df = slippage_trend(db, n_days=30)
        assert len(df) == 1

    def test_empty_returns_empty_df(self):
        db = _make_db()
        TradeMetrics(db)  # just ensure tables exist
        df = slippage_trend(db, n_days=30)
        assert df.empty


class TestSignalDistributionDf:
    def test_returns_timestamped_scores(self):
        db = _make_db()
        m = TradeMetrics(db)
        m.record_signal(datetime(2026, 4, 16, 10), 0.3)
        m.record_signal(datetime(2026, 4, 16, 11), -0.1)
        df = signal_distribution_df(db, n_days=30)
        assert len(df) == 2
        assert "timestamp" in df.columns
        assert "score" in df.columns

    def test_empty_returns_empty_df(self):
        db = _make_db()
        TradeMetrics(db)
        df = signal_distribution_df(db, n_days=30)
        assert df.empty


class TestOpenPositionSummary:
    def test_returns_dict_when_position_exists(self):
        db = _make_db()
        sm = StateManager(db)
        pos = Position(
            side="long",
            entry_price=500.0,
            entry_bar=1,
            entry_time=datetime(2026, 4, 16, 10),
            size=0.05,
            stop_state=StopState(
                side="long",
                entry_price=500.0,
                entry_bar=1,
                stop_loss_price=495.0,
                take_profit_price=515.0,
                trailing_stop_pct=0.015,
                trailing_active=False,
                trailing_stop_price=None,
                highest_price=500.0,
                lowest_price=500.0,
                partial_profit_pct=0.5,
                partial_profit_threshold=0.04,
                partial_taken=False,
                time_stop_bars=999999,
            ),
        )
        sm.save_position(pos)

        summary = open_position_summary(db)
        assert summary is not None
        assert summary["side"] == "long"
        assert summary["entry_price"] == 500.0
        assert summary["stop_loss"] == 495.0
        assert summary["take_profit"] == 515.0

    def test_returns_none_when_no_position(self):
        db = _make_db()
        StateManager(db)
        assert open_position_summary(db) is None


class TestRiskState:
    def test_returns_cumulative_and_daily_pnl(self):
        db = _make_db()
        sm = StateManager(db)
        sm.save_risk_state(cumulative_pnl=-0.015, daily_pnl=-0.008)
        state = risk_state(db)
        assert state["cumulative_pnl"] == pytest.approx(-0.015)
        assert state["daily_pnl"] == pytest.approx(-0.008)

    def test_defaults_to_zero(self):
        db = _make_db()
        state = risk_state(db)
        assert state["cumulative_pnl"] == 0.0
        assert state["daily_pnl"] == 0.0


class TestSystemStatus:
    def test_returns_todays_metrics(self):
        db = _make_db()
        m = TradeMetrics(db)
        today = datetime.now()
        m.record_entry(today, "SPY", "buy", 500, 500.1, 10, 0.3, "signal")
        status = system_status(db)
        assert status["trades_today"] >= 0  # structural check
        assert "last_signal_score" in status


class TestLoopStatus:
    def test_no_heartbeat_means_dead(self):
        db = _make_db()
        s = loop_status(db)
        assert s["is_alive"] is False
        assert s["last_heartbeat"] is None

    def test_recent_heartbeat_means_alive(self):
        db = _make_db()
        db.set_state("heartbeat_iso", datetime.now().isoformat())
        db.set_state("paused", "0")
        db.set_state("model_path", "models/fold_7.lgb")
        db.set_state("stream_mode", "1")
        s = loop_status(db)
        assert s["is_alive"] is True
        assert s["paused"] is False
        assert s["model_path"] == "models/fold_7.lgb"
        assert s["stream_mode"] is True

    def test_old_heartbeat_means_dead(self):
        db = _make_db()
        db.set_state("heartbeat_iso", (datetime.now() - timedelta(minutes=5)).isoformat())
        s = loop_status(db)
        assert s["is_alive"] is False

    def test_degraded_flags_default_false(self):
        db = _make_db()
        db.set_state("heartbeat_iso", datetime.now().isoformat())
        s = loop_status(db)
        assert s["fetch_circuit_tripped"] is False
        assert s["signal_fallback_active"] is False
        assert s["atr_fallback_active"] is False
        assert s["degraded"] is False
        assert s["atr_staleness_age_days"] is None

    def test_fetch_circuit_flag_surfaces(self):
        db = _make_db()
        db.set_state("heartbeat_iso", datetime.now().isoformat())
        db.set_state("fetch_circuit_tripped", "1")
        s = loop_status(db)
        assert s["fetch_circuit_tripped"] is True
        assert s["degraded"] is True

    def test_atr_fallback_with_age(self):
        db = _make_db()
        db.set_state("heartbeat_iso", datetime.now().isoformat())
        db.set_state("atr_fallback_active", "1")
        db.set_state("atr_staleness_age_days", "2")
        s = loop_status(db)
        assert s["atr_fallback_active"] is True
        assert s["atr_staleness_age_days"] == 2
        assert s["degraded"] is True

    def test_signal_fallback_flag_surfaces(self):
        db = _make_db()
        db.set_state("heartbeat_iso", datetime.now().isoformat())
        db.set_state("signal_fallback_active", "1")
        s = loop_status(db)
        assert s["signal_fallback_active"] is True
        assert s["degraded"] is True


class TestRecentOrders:
    def test_empty_when_no_table(self):
        db = _make_db()
        df = recent_orders(db)
        assert df.empty

    def test_returns_recorded_orders(self):
        db = _make_db()
        store = OrderEventStore(db)
        store.record(OrderEvent(
            order_id="o1", event_type="fill", symbol="SPY", side="buy",
            qty=10, filled_qty=10, filled_avg_price=470.0, status="filled",
            timestamp=datetime.now(),
        ))
        df = recent_orders(db)
        assert len(df) == 1
        assert df.iloc[0]["event_type"] == "fill"


class TestRecentCommands:
    def test_empty_when_no_table(self):
        db = _make_db()
        df = recent_commands(db)
        assert df.empty

    def test_returns_submitted_commands(self):
        db = _make_db()
        bus = ControlBus(db)
        bus.submit("pause")
        bus.submit("resume")
        df = recent_commands(db)
        assert len(df) == 2
        assert set(df["command"]) == {"pause", "resume"}


class TestAccountInfo:
    def test_returns_synthetic_when_state_empty(self):
        db = _make_db()
        info = account_info(db, fallback_equity=100_000)
        assert info["source"] == "synthetic"
        assert info["equity"] == 100_000
        assert info["cash"] is None
        assert info["last_updated"] is None

    def test_returns_broker_values_when_state_populated(self):
        db = _make_db()
        now_iso = datetime.now().isoformat()
        db.set_state("account_equity", "98453.21")
        db.set_state("account_cash", "12345.67")
        db.set_state("account_buying_power", "150000.00")
        db.set_state("account_equity_iso", now_iso)

        info = account_info(db, fallback_equity=100_000)
        assert info["source"] == "broker"
        assert info["equity"] == pytest.approx(98453.21)
        assert info["cash"] == pytest.approx(12345.67)
        assert info["buying_power"] == pytest.approx(150000.00)
        assert info["last_updated"] is not None
        assert info["age_seconds"] is not None
        assert info["age_seconds"] < 5  # just written

    def test_corrupt_equity_falls_back_silently(self):
        db = _make_db()
        db.set_state("account_equity", "not-a-number")
        info = account_info(db, fallback_equity=100_000)
        # Source still 'broker' (state was present) but equity falls back
        assert info["source"] == "broker"
        assert info["equity"] == 100_000

    def test_handles_tz_aware_timestamp_without_typeerror(self):
        """Regression: account_equity_iso may be written tz-aware by a future
        live_loop refactor (it's already done for heartbeat). Subtracting a
        naive datetime.now() from a tz-aware stored value raises TypeError
        and crashes the entire dashboard render. The _seconds_since helper
        must match awareness."""
        from datetime import timezone
        db = _make_db()
        aware_iso = datetime.now(timezone.utc).isoformat()
        db.set_state("account_equity", "50000.00")
        db.set_state("account_equity_iso", aware_iso)

        # Must not raise TypeError.
        info = account_info(db, fallback_equity=100_000)
        assert info["age_seconds"] is not None
        assert info["age_seconds"] < 5

    def test_handles_tz_aware_heartbeat_without_typeerror(self):
        """Same regression for loop_status — heartbeat_iso is now written
        tz-aware by live_loop. Both fields go through _seconds_since."""
        from datetime import timezone
        db = _make_db()
        aware_iso = datetime.now(timezone.utc).isoformat()
        db.set_state("heartbeat_iso", aware_iso)

        status = loop_status(db)
        assert status["last_heartbeat"] is not None
        assert status["seconds_since_heartbeat"] is not None
        assert status["is_alive"] is True


class TestMarketState:
    def _et(self, year, month, day, hour, minute=0):
        from zoneinfo import ZoneInfo
        return datetime(year, month, day, hour, minute, tzinfo=ZoneInfo("US/Eastern"))

    def test_open_during_regular_hours(self):
        from src.broker.dashboard_data import market_state
        # Tuesday 11:00 ET — clearly mid-session, no holiday
        m = market_state(self._et(2026, 4, 21, 11, 0))
        assert m["status"] == "OPEN"
        assert m["open"] is True
        assert m["seconds_to_open"] == 0
        assert "OPEN" in m["label"]

    def test_pre_market_before_930(self):
        from src.broker.dashboard_data import market_state
        m = market_state(self._et(2026, 4, 21, 7, 0))  # Tue 7am ET
        assert m["status"] == "PRE_MARKET"
        assert m["open"] is False
        # 9:30 - 7:00 = 2h 30m = 9000s
        assert 8000 < m["seconds_to_open"] < 10000

    def test_after_hours_after_close(self):
        from src.broker.dashboard_data import market_state
        m = market_state(self._et(2026, 4, 21, 17, 0))  # Tue 5pm ET
        assert m["status"] == "AFTER_HOURS"
        assert m["open"] is False
        # Next open Wed 9:30 ET ≈ 16h 30m
        assert 50_000 < m["seconds_to_open"] < 70_000

    def test_weekend_status_and_jump_to_monday(self):
        from src.broker.dashboard_data import market_state
        m = market_state(self._et(2026, 4, 25, 12, 0))  # Saturday noon ET
        assert m["status"] == "WEEKEND"
        # Next open Monday Apr 27 9:30 ET — at least 36h away from Sat noon
        assert m["seconds_to_open"] > 36 * 3600

    def test_holiday_skipped_for_next_open(self):
        from src.broker.dashboard_data import market_state
        # Memorial Day 2026 = Monday May 25. Sunday May 24 at 20:00 ET should
        # skip Monday's normal open (it's a holiday) and point to Tuesday
        # May 26 09:30 ET. Sun 20:00 → Tue 09:30 ≈ 37.5h.
        m = market_state(self._et(2026, 5, 24, 20, 0))
        assert m["status"] == "WEEKEND"
        # 35h-40h band: catches off-by-one timezone math without being so
        # tight that the test breaks if the boundary handling shifts by a
        # minute or two.
        assert 35 * 3600 < m["seconds_to_open"] < 40 * 3600
        # And the resolved next_open must be the Tuesday after the holiday,
        # not Monday — the explicit assertion that locks in the holiday skip.
        assert m["next_open"].date() == date(2026, 5, 26)


class TestFormatCountdown:
    def test_hours_and_minutes(self):
        from src.broker.dashboard_data import format_countdown
        assert format_countdown(58 * 3600 + 9 * 60) == "58h 9m"

    def test_minutes_only(self):
        from src.broker.dashboard_data import format_countdown
        assert format_countdown(45 * 60) == "45m"

    def test_seconds_only(self):
        from src.broker.dashboard_data import format_countdown
        assert format_countdown(38) == "38s"

    def test_zero_or_negative_clamped(self):
        from src.broker.dashboard_data import format_countdown
        assert format_countdown(0) == "0s"
        assert format_countdown(-100) == "0s"


class TestEnvCheck:
    def test_returns_bools_only(self, monkeypatch):
        monkeypatch.setenv("ALPACA_API_KEY", "secret-not-leaked")
        monkeypatch.delenv("FMP_API_KEY", raising=False)
        result = env_check()
        assert result["ALPACA_API_KEY"] is True
        assert result["FMP_API_KEY"] is False
        # No values leaked through
        assert all(isinstance(v, bool) for v in result.values())


# ---------------------------------------------------------------------------
# M1: load_btc_state
# ---------------------------------------------------------------------------

class TestLoadBtcState:
    def test_returns_defaults_when_no_data(self):
        """load_btc_state returns safe defaults when the BTC bot has never run."""
        from src.broker.dashboard_data import load_btc_state
        db = _make_db()
        result = load_btc_state(db)
        assert result["halted"] is False
        assert result["position"] is None
        assert result["last_check"] is None

    def test_reads_halt_flag(self):
        """halted=True when mt5_btc:halted key is '1'."""
        from src.broker.dashboard_data import load_btc_state
        db = _make_db()
        db.set_state("mt5_btc:halted", "1")
        result = load_btc_state(db)
        assert result["halted"] is True

    def test_reads_position_json(self):
        """position dict is deserialized from mt5_btc:btc_position."""
        import json
        from src.broker.dashboard_data import load_btc_state
        db = _make_db()
        pos = {"entry_price": 55_000.0, "lots": 0.05, "sl_price": 52_000.0}
        db.set_state("mt5_btc:btc_position", json.dumps(pos))
        result = load_btc_state(db)
        assert result["position"] is not None
        assert result["position"]["entry_price"] == pytest.approx(55_000.0)
        assert result["position"]["lots"] == pytest.approx(0.05)

    def test_position_none_when_empty_string(self):
        """Empty position string (cleared on close) yields position=None."""
        from src.broker.dashboard_data import load_btc_state
        db = _make_db()
        db.set_state("mt5_btc:btc_position", "")
        result = load_btc_state(db)
        assert result["position"] is None

    def test_reads_last_signal_check(self):
        """last_check is read from mt5_btc:last_signal_check."""
        from src.broker.dashboard_data import load_btc_state
        db = _make_db()
        db.set_state("mt5_btc:last_signal_check", "2026-04-25T00:15:00+00:00")
        result = load_btc_state(db)
        assert result["last_check"] == "2026-04-25T00:15:00+00:00"

    def test_returns_halted_false_when_flag_is_zero(self):
        """halted=False when mt5_btc:halted is '0' or absent."""
        from src.broker.dashboard_data import load_btc_state
        db = _make_db()
        db.set_state("mt5_btc:halted", "0")
        result = load_btc_state(db)
        assert result["halted"] is False


class TestLoadForexState:
    def test_returns_defaults_when_no_data(self):
        from src.broker.dashboard_data import load_forex_state
        db = _make_db()
        result = load_forex_state(db)
        assert result["halted"] is False
        assert result["positions"] == {}
        assert result["last_check"] is None

    def test_reads_halt_flag(self):
        from src.broker.dashboard_data import load_forex_state
        db = _make_db()
        db.set_state("mt5_forex:halted", "1")
        assert load_forex_state(db)["halted"] is True

    def test_collects_per_symbol_positions(self):
        """One row per open forex pair, keyed by symbol."""
        import json
        from src.broker.dashboard_data import load_forex_state

        db = _make_db()
        db.set_state(
            "mt5_forex:position:EURUSD.sim",
            json.dumps({"entry_price": 1.10, "lots": 0.05, "sl_price": 1.08}),
        )
        db.set_state(
            "mt5_forex:position:GBPJPY.sim",
            json.dumps({"entry_price": 180.0, "lots": 0.03, "sl_price": 177.0}),
        )

        result = load_forex_state(db)
        assert set(result["positions"].keys()) == {"EURUSD.sim", "GBPJPY.sim"}
        assert result["positions"]["EURUSD.sim"]["entry_price"] == pytest.approx(1.10)
        assert result["positions"]["GBPJPY.sim"]["lots"] == pytest.approx(0.03)

    def test_skips_empty_position_blob(self):
        """Cleared positions (empty string after close) are not surfaced."""
        from src.broker.dashboard_data import load_forex_state
        db = _make_db()
        db.set_state("mt5_forex:position:EURUSD.sim", "")
        assert load_forex_state(db)["positions"] == {}

    def test_skips_malformed_json(self):
        """Garbage in one symbol's row does not poison the whole panel."""
        import json
        from src.broker.dashboard_data import load_forex_state

        db = _make_db()
        db.set_state("mt5_forex:position:EURUSD.sim", "NOT_JSON")
        db.set_state(
            "mt5_forex:position:GBPJPY.sim",
            json.dumps({"entry_price": 180.0, "lots": 0.05}),
        )
        result = load_forex_state(db)
        # Only the valid pair is included.
        assert "EURUSD.sim" not in result["positions"]
        assert "GBPJPY.sim" in result["positions"]


class TestSendTradeForexFormatting:
    def test_forex_trade_uses_5_decimals_no_dollar(self):
        """FOREX-tagged opens render as 1.10500, not $1.10."""
        from src.broker.discord import DiscordNotifier

        captured: list[dict] = []

        class _FakeNotifier(DiscordNotifier):
            def _enqueue_embed(self, title, description, color):  # type: ignore[override]
                captured.append({"title": title, "desc": description, "color": color})

        n = _FakeNotifier(webhook_url=None)
        n.send_trade({
            "bot": "FOREX",
            "symbol": "EURUSD.sim",
            "side": "long",
            "entry_price": 1.10523,
            "size": 0.05,
            "reason": "golden_cross",
        })
        assert len(captured) == 1
        desc = captured[0]["desc"]
        assert "1.10523" in desc
        assert "$1.10" not in desc and "$" not in desc.split("Entry:")[1].split("\n")[0]
        assert "EURUSD.sim" in desc

    def test_btc_trade_keeps_dollar_2_decimals(self):
        """BTC and equity trades keep the legacy $1234.56 formatting."""
        from src.broker.discord import DiscordNotifier

        captured: list[dict] = []

        class _FakeNotifier(DiscordNotifier):
            def _enqueue_embed(self, title, description, color):  # type: ignore[override]
                captured.append({"title": title, "desc": description, "color": color})

        n = _FakeNotifier(webhook_url=None)
        n.send_trade({
            "bot": "BTC",
            "side": "long",
            "entry_price": 55_321.45,
            "size": 0.05,
            "reason": "golden_cross",
        })
        assert "$55321.45" in captured[0]["desc"]
