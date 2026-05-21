from __future__ import annotations

"""Tests for src/broker/dashboard_data.py — pure data-loading layer for the dashboard."""

import json
import tempfile
from datetime import date, datetime, timedelta, timezone

import pandas as pd
import pytest

from src.broker.dashboard_data import (
    account_info,
    closed_trades_recent,
    daily_equity_curve,
    env_check,
    equity_curve,
    ftmo_drawdown_state,
    last_trade_activity,
    load_btc_state,
    loop_status,
    open_position_summary,
    performance_by_symbol,
    performance_summary,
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
        recent = datetime.now() - timedelta(days=5)
        m.record_entry(recent, "SPY", "buy", 500.0, 500.25, 10, 0.3, "signal")
        m.record_exit(recent + timedelta(hours=4), "SPY", "sell", 510.0, 509.90, 10, "take_profit", 0.02)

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
        recent = datetime.now() - timedelta(days=5)
        m.record_signal(recent, 0.3)
        m.record_signal(recent + timedelta(hours=1), -0.1)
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
        monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
        result = env_check()
        assert result["ALPACA_API_KEY"] is True
        assert result["DISCORD_WEBHOOK_URL"] is False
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


@pytest.fixture
def db():
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    d = Database(tmp.name)
    d.create_tables()
    yield d
    d.close()


class TestLoadBotIntent:
    def test_returns_none_for_missing_key(self, db):
        from src.broker.dashboard_data import load_bot_intent
        assert load_bot_intent(db, "nope:last_intent") is None

    def test_returns_dict_for_valid_blob(self, db):
        import json as _json
        from src.broker.dashboard_data import load_bot_intent
        db.set_state("x:last_intent", _json.dumps({"direction": "flat", "reason": "cooldown"}))
        out = load_bot_intent(db, "x:last_intent")
        assert out == {"direction": "flat", "reason": "cooldown"}

    def test_returns_none_for_malformed_json(self, db):
        from src.broker.dashboard_data import load_bot_intent
        db.set_state("x:last_intent", "not-json{{{")
        assert load_bot_intent(db, "x:last_intent") is None

    def test_returns_none_for_non_dict_blob(self, db):
        from src.broker.dashboard_data import load_bot_intent
        db.set_state("x:last_intent", "[1, 2, 3]")
        assert load_bot_intent(db, "x:last_intent") is None


class TestLoadEquityTradeMarkers:
    def test_returns_empty_for_no_trades(self, db):
        from src.broker.dashboard_data import load_equity_trade_markers
        out = load_equity_trade_markers(db)
        assert out.empty
        assert list(out.columns) == ["timestamp", "price", "side"]

    def test_returns_entry_and_exit_rows_for_closed_trade(self, db):
        from datetime import datetime
        from src.broker.dashboard_data import load_equity_trade_markers
        db.insert_trade({
            "entry_time": datetime(2026, 4, 15, 10).isoformat(),
            "exit_time": datetime(2026, 4, 15, 15).isoformat(),
            "side": "long",
            "entry_price": 500.0,
            "exit_price": 510.0,
            "size": 10,
            "pnl": 0.02,
        })
        out = load_equity_trade_markers(db)
        sides = sorted(out["side"].tolist())
        assert sides == ["entry", "exit"]
        assert 500.0 in out["price"].tolist()
        assert 510.0 in out["price"].tolist()

    def test_open_trade_only_emits_entry(self, db):
        from datetime import datetime
        from src.broker.dashboard_data import load_equity_trade_markers
        db.insert_trade({
            "entry_time": datetime(2026, 4, 20, 10).isoformat(),
            "exit_time": None,
            "side": "long",
            "entry_price": 505.0,
            "exit_price": None,
            "size": 5,
            "pnl": None,
        })
        out = load_equity_trade_markers(db)
        assert out["side"].tolist() == ["entry"]
        assert out["price"].tolist() == [505.0]


class TestLoadOpenPositionMarker:
    def test_returns_none_when_flat(self, db):
        from src.broker.dashboard_data import load_open_position_marker
        assert load_open_position_marker(db, "mt5_btc:btc_position") is None

    def test_returns_marker_dict_when_open(self, db):
        import json as _json
        from src.broker.dashboard_data import load_open_position_marker
        db.set_state(
            "mt5_btc:btc_position",
            _json.dumps({
                "entry_price": 98_500.0,
                "entry_time": "2026-04-20T00:15:00+00:00",
                "lots": 0.05,
            }),
        )
        out = load_open_position_marker(db, "mt5_btc:btc_position")
        assert out["price"] == 98_500.0
        assert out["side"] == "entry"
        assert "2026-04-20" in str(out["timestamp"])

    def test_returns_none_for_malformed_blob(self, db):
        from src.broker.dashboard_data import load_open_position_marker
        db.set_state("mt5_btc:btc_position", "not-json{{")
        assert load_open_position_marker(db, "mt5_btc:btc_position") is None

    def test_returns_none_when_blob_missing_required_fields(self, db):
        import json as _json
        from src.broker.dashboard_data import load_open_position_marker
        db.set_state("mt5_btc:btc_position", _json.dumps({"lots": 0.05}))
        assert load_open_position_marker(db, "mt5_btc:btc_position") is None

    def test_returns_none_for_non_dict_blob(self, db):
        from src.broker.dashboard_data import load_open_position_marker
        db.set_state("mt5_btc:btc_position", "[1, 2, 3]")
        assert load_open_position_marker(db, "mt5_btc:btc_position") is None


def _empty_yf_frame():
    import pandas as pd
    return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])


class TestLoadBtcChart:
    def test_returns_empty_on_yfinance_failure(self, monkeypatch):
        import src.broker.dashboard_data as dd
        def boom(*a, **k):
            raise RuntimeError("network down")
        monkeypatch.setattr(dd, "_fetch_yf_history", boom)
        out = dd.load_btc_chart(n_days=60)
        assert out.empty
        assert list(out.columns) == ["timestamp", "close", "fast_ma", "slow_ma"]

    def test_computes_fast_and_slow_mas(self, monkeypatch):
        import pandas as pd
        import src.broker.dashboard_data as dd
        # Fake bars: 100 days of monotonically increasing closes.
        idx = pd.date_range("2026-01-01", periods=100, freq="D", name="Date")
        fake = pd.DataFrame({
            "Close": list(range(100, 200)),
            "Open": list(range(100, 200)),
            "High": list(range(100, 200)),
            "Low": list(range(100, 200)),
            "Volume": [1] * 100,
        }, index=idx)
        monkeypatch.setattr(dd, "_fetch_yf_history", lambda *a, **k: fake)
        out = dd.load_btc_chart(n_days=60, fast=10, slow=30)
        assert "fast_ma" in out.columns
        assert "slow_ma" in out.columns
        # On a monotonically increasing series, fast MA > slow MA after warmup.
        last = out.dropna().iloc[-1]
        assert last["fast_ma"] > last["slow_ma"]

    def test_uses_btc_usd_ticker(self, monkeypatch):
        # Ensures we don't accidentally hardcode a different ticker.
        import src.broker.dashboard_data as dd
        captured = {}
        def fake_fetch(ticker, period):
            captured["ticker"] = ticker
            return _empty_yf_frame()
        monkeypatch.setattr(dd, "_fetch_yf_history", fake_fetch)
        dd.load_btc_chart(n_days=60)
        assert captured["ticker"] == "BTC-USD"

    def test_reads_btc_windows_from_settings_yaml(self, monkeypatch):
        """Regression: dashboard overlay must match the live BTC strategy
        windows, not silently fall back to defaults."""
        import src.broker.dashboard_data as dd
        # Stub load_config so we test the reader path independent of the
        # real settings.yaml.
        def fake_load_config():
            return {"broker": {"btc": {"fast_ma_window": 7, "slow_ma_window": 42}}}
        # `_read_btc_windows` does the import lazily; patch on the module
        # the function imports from.
        import src.config as cfgmod
        monkeypatch.setattr(cfgmod, "load_config", fake_load_config)
        captured = {}
        def fake_fetch(ticker, period):
            captured["period"] = period
            return _empty_yf_frame()
        monkeypatch.setattr(dd, "_fetch_yf_history", fake_fetch)
        dd.load_btc_chart(n_days=60)
        # period should be max(60, slow=42) + 5 = 65 days
        assert captured["period"] == "65d"


class TestLoadForexChart:
    def test_returns_empty_on_yfinance_failure(self, monkeypatch):
        import src.broker.dashboard_data as dd
        monkeypatch.setattr(dd, "_fetch_yf_history",
                            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("net")))
        out = dd.load_forex_chart("GBPJPY", n_days=60)
        assert out.empty

    def test_translates_symbol_to_yfinance_ticker(self, monkeypatch):
        import src.broker.dashboard_data as dd
        seen = {}
        def fake(ticker, period):
            seen["t"] = ticker
            return _empty_yf_frame()
        monkeypatch.setattr(dd, "_fetch_yf_history", fake)
        dd.load_forex_chart("GBPJPY", n_days=60)
        assert seen["t"] == "GBPJPY=X"

    def test_strips_sim_suffix_before_yf_lookup(self, monkeypatch):
        import src.broker.dashboard_data as dd
        seen = {}
        def fake(ticker, period):
            seen["t"] = ticker
            return _empty_yf_frame()
        monkeypatch.setattr(dd, "_fetch_yf_history", fake)
        dd.load_forex_chart("GBPJPY.sim", n_days=60)
        assert seen["t"] == "GBPJPY=X"

    def test_computes_mas(self, monkeypatch):
        import pandas as pd
        import src.broker.dashboard_data as dd
        # name="Date" so reset_index produces the column the rename map expects
        idx = pd.date_range("2026-01-01", periods=80, freq="D", name="Date")
        fake = pd.DataFrame({
            "Close": [1.5 + i * 0.001 for i in range(80)],
            "Open": [1.5] * 80, "High": [1.5] * 80, "Low": [1.5] * 80, "Volume": [1] * 80,
        }, index=idx)
        monkeypatch.setattr(dd, "_fetch_yf_history", lambda *a, **k: fake)
        out = dd.load_forex_chart("GBPJPY", n_days=60, fast=5, slow=20)
        last = out.dropna().iloc[-1]
        assert last["fast_ma"] > last["slow_ma"]

    def test_reads_forex_windows_from_settings_yaml(self, monkeypatch):
        """Regression: dashboard overlay must match the live forex pair's windows."""
        import src.broker.dashboard_data as dd
        import src.config as cfgmod
        def fake_load_config():
            return {"broker": {"forex": {"pairs": [
                {"symbol": "GBPJPY", "fast_ma_window": 8, "slow_ma_window": 21},
            ]}}}
        monkeypatch.setattr(cfgmod, "load_config", fake_load_config)
        captured = {}
        def fake_fetch(ticker, period):
            captured["period"] = period
            return _empty_yf_frame()
        monkeypatch.setattr(dd, "_fetch_yf_history", fake_fetch)
        dd.load_forex_chart("GBPJPY", n_days=60)
        # period should be max(60, slow=21) + 5 = 65 days
        assert captured["period"] == "65d"


class TestLoadEquityChart:
    def test_returns_empty_when_yfinance_fails(self, db, monkeypatch):
        import src.broker.dashboard_data as dd
        monkeypatch.setattr(dd, "_fetch_yf_history",
                            lambda *a, **k: (_ for _ in ()).throw(RuntimeError("x")))
        out = dd.load_equity_chart(db, n_days=30)
        assert out.empty
        assert list(out.columns) == ["timestamp", "close", "signal_score"]

    def test_merges_signal_scores(self, db, monkeypatch):
        import pandas as pd
        from datetime import datetime, timedelta
        import src.broker.dashboard_data as dd
        from src.broker.metrics import TradeMetrics
        # Fake price frame for 5 days. name="Date" so the rename map matches.
        base = datetime(2026, 4, 21)
        idx = pd.date_range(base, periods=5, freq="D", name="Date")
        fake = pd.DataFrame({
            "Close": [500.0, 501, 502, 503, 504],
            "Open": [500] * 5, "High": [505] * 5, "Low": [495] * 5, "Volume": [1] * 5,
        }, index=idx)
        monkeypatch.setattr(dd, "_fetch_yf_history", lambda *a, **k: fake)
        # Two recorded scores on day 2 and day 4.
        m = TradeMetrics(db)
        m.record_signal(base + timedelta(days=1), 0.42)
        m.record_signal(base + timedelta(days=3), -0.10)
        out = dd.load_equity_chart(db, n_days=10)
        assert len(out) == 5
        # Days with signals get the score; other days get NaN.
        scores = out["signal_score"].tolist()
        non_nan = [s for s in scores if pd.notna(s)]
        assert len(non_nan) == 2


def _insert_snapshot(db: Database, snap_date: date, balance: float, equity: float,
                     open_pnl: float = 0.0, positions: int = 0,
                     provider: str = "mt5") -> None:
    db.conn.execute(
        """
        INSERT INTO daily_snapshots
            (snapshot_date, provider, balance, equity, margin_used, margin_free,
             margin_level, open_pnl, open_positions, captured_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (snap_date.isoformat(), provider, balance, equity, 0.0, balance,
         None, open_pnl, positions, datetime.now().isoformat()),
    )
    db.conn.commit()


def _insert_closed_trade(db: Database, position_id: int, symbol: str, side: str,
                         net_pnl: float, close_offset_days: int = 0,
                         profit: float | None = None,
                         commission: float = -1.0, swap: float = 0.0) -> None:
    open_t = datetime(2026, 4, 20, 10) + timedelta(days=close_offset_days)
    close_t = open_t + timedelta(hours=4)
    if profit is None:
        profit = net_pnl - commission - swap
    db.conn.execute(
        """
        INSERT INTO closed_trades (position_id, symbol, side, open_time,
            close_time, open_price, close_price, volume, profit, commission,
            swap, net_pnl, captured_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (position_id, symbol, side, open_t.isoformat(), close_t.isoformat(),
         100.0, 101.0, 0.1, profit, commission, swap, net_pnl,
         datetime.now().isoformat()),
    )
    db.conn.commit()


class TestDailyEquityCurve:
    def test_empty_db_returns_empty_df(self):
        db = _make_db()
        df = daily_equity_curve(db, n_days=30)
        assert isinstance(df, pd.DataFrame)
        assert df.empty

    def test_returns_rows_in_date_order(self):
        db = _make_db()
        d1 = date.today() - timedelta(days=2)
        d2 = date.today() - timedelta(days=1)
        _insert_snapshot(db, d1, 100000.0, 100100.0)
        _insert_snapshot(db, d2, 100100.0, 100050.0)
        df = daily_equity_curve(db, n_days=30)
        assert len(df) == 2
        assert df.iloc[0]["equity"] == 100100.0
        assert df.iloc[1]["equity"] == 100050.0

    def test_respects_n_days_cutoff(self):
        db = _make_db()
        old = date.today() - timedelta(days=120)
        recent = date.today() - timedelta(days=10)
        _insert_snapshot(db, old, 100000.0, 99000.0)
        _insert_snapshot(db, recent, 100000.0, 100500.0)
        df = daily_equity_curve(db, n_days=90)
        # Only the recent snapshot survives the cutoff
        assert len(df) == 1
        assert df.iloc[0]["equity"] == 100500.0


class TestClosedTradesRecent:
    def test_empty_db_returns_empty_df(self):
        db = _make_db()
        df = closed_trades_recent(db, limit=10)
        assert isinstance(df, pd.DataFrame)
        assert df.empty

    def test_returns_most_recent_close_first(self):
        db = _make_db()
        _insert_closed_trade(db, 1, "BTCUSD.sim", "long", 50.0, close_offset_days=0)
        _insert_closed_trade(db, 2, "GBPJPY.sim", "long", -20.0, close_offset_days=2)
        df = closed_trades_recent(db, limit=10)
        assert len(df) == 2
        assert df.iloc[0]["position_id"] == 2  # closed later

    def test_respects_limit(self):
        db = _make_db()
        for i in range(5):
            _insert_closed_trade(db, i + 100, "X", "long", 1.0, close_offset_days=i)
        df = closed_trades_recent(db, limit=3)
        assert len(df) == 3


class TestPerformanceSummary:
    def test_empty_db_returns_zero_struct(self):
        db = _make_db()
        s = performance_summary(db)
        assert s["n_trades"] == 0
        assert s["win_rate"] == 0.0
        assert s["total_pnl"] == 0.0

    def test_aggregates_wins_losses(self):
        db = _make_db()
        _insert_closed_trade(db, 1, "BTCUSD.sim", "long", 100.0)
        _insert_closed_trade(db, 2, "BTCUSD.sim", "long", -40.0)
        _insert_closed_trade(db, 3, "GBPJPY.sim", "long", 60.0)
        s = performance_summary(db)
        assert s["n_trades"] == 3
        assert s["wins"] == 2
        assert s["losses"] == 1
        assert s["win_rate"] == pytest.approx(2 / 3)
        assert s["total_pnl"] == pytest.approx(120.0)
        assert s["best"] == 100.0
        assert s["worst"] == -40.0
        assert s["expectancy"] == pytest.approx(40.0)

    def test_zero_pnl_counts_as_loss(self):
        """A break-even trade is a non-win — wins counter only credits >0."""
        db = _make_db()
        _insert_closed_trade(db, 1, "X", "long", 0.0)
        s = performance_summary(db)
        assert s["wins"] == 0
        assert s["losses"] == 1


class TestPerformanceBySymbol:
    def test_empty_db_returns_empty_df(self):
        db = _make_db()
        df = performance_by_symbol(db)
        assert df.empty
        assert list(df.columns) == ["symbol", "n_trades", "win_rate", "total_pnl", "expectancy"]

    def test_groups_per_symbol_sorted_by_total_pnl(self):
        db = _make_db()
        _insert_closed_trade(db, 1, "BTCUSD.sim", "long", 50.0)
        _insert_closed_trade(db, 2, "BTCUSD.sim", "long", -10.0)
        _insert_closed_trade(db, 3, "GBPJPY.sim", "long", 200.0)
        df = performance_by_symbol(db)
        assert len(df) == 2
        # sorted by total_pnl desc
        assert df.iloc[0]["symbol"] == "GBPJPY.sim"
        assert df.iloc[0]["total_pnl"] == 200.0
        assert df.iloc[1]["symbol"] == "BTCUSD.sim"
        assert df.iloc[1]["total_pnl"] == 40.0
        assert df.iloc[1]["n_trades"] == 2
        assert df.iloc[1]["win_rate"] == 0.5


class TestLastTradeActivity:
    def test_empty_db_returns_unknown(self):
        db = _make_db()
        out = last_trade_activity(db)
        assert out["status"] == "unknown"
        assert out["days_ago"] is None

    def test_uses_closed_trade_when_no_open_position(self):
        db = _make_db()
        _insert_closed_trade(db, 1, "BTCUSD.sim", "long", 50.0, close_offset_days=-5)
        out = last_trade_activity(db)
        assert out["source"] == "closed_trades"
        assert out["days_ago"] is not None

    def test_uses_open_position_when_more_recent(self):
        """An open position with recent entry_time beats older closed trades."""
        db = _make_db()
        # Closed trade with open_time long ago
        old_open = datetime.now(timezone.utc) - timedelta(days=20)
        db.conn.execute(
            "INSERT INTO closed_trades (position_id, symbol, side, open_time, "
            "close_time, open_price, close_price, volume, profit, commission, "
            "swap, net_pnl, captured_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (999, "X", "long", old_open.isoformat(),
             (old_open + timedelta(hours=1)).isoformat(),
             100.0, 101.0, 0.1, 1.0, 0.0, 0.0, 1.0, datetime.now().isoformat()),
        )
        # Currently-open BTC position with recent entry_time (3 days ago)
        recent_entry = datetime.now(timezone.utc) - timedelta(days=3)
        db.conn.execute(
            "INSERT INTO state (key, value) VALUES (?, ?)",
            ("mt5_btc:btc_position",
             json.dumps({"entry_price": 100, "entry_time": recent_entry.isoformat(),
                         "lots": 0.1})),
        )
        db.conn.commit()
        out = last_trade_activity(db)
        # Should pick the more recent open position over the old closed trade
        assert out["source"] == "open_position"
        assert out["days_ago"] == 3
        assert out["status"] == "green"

    def test_status_band_green(self):
        db = _make_db()
        recent = datetime.now(timezone.utc) - timedelta(days=5)
        db.conn.execute(
            "INSERT INTO state (key, value) VALUES (?, ?)",
            ("mt5_forex:position:GBPJPY.sim",
             json.dumps({"entry_time": recent.isoformat(), "lots": 0.03})),
        )
        db.conn.commit()
        assert last_trade_activity(db)["status"] == "green"

    def test_status_band_yellow(self):
        db = _make_db()
        ts = datetime.now(timezone.utc) - timedelta(days=20)
        db.conn.execute(
            "INSERT INTO state (key, value) VALUES (?, ?)",
            ("mt5_btc:btc_position",
             json.dumps({"entry_time": ts.isoformat(), "lots": 0.1})),
        )
        db.conn.commit()
        out = last_trade_activity(db)
        assert out["status"] == "yellow"
        assert out["days_ago"] == 20

    def test_status_band_red(self):
        db = _make_db()
        ts = datetime.now(timezone.utc) - timedelta(days=27)
        db.conn.execute(
            "INSERT INTO state (key, value) VALUES (?, ?)",
            ("mt5_btc:btc_position",
             json.dumps({"entry_time": ts.isoformat(), "lots": 0.1})),
        )
        db.conn.commit()
        out = last_trade_activity(db)
        assert out["status"] == "red"

    def test_skips_malformed_state_blob(self):
        """A bad position blob must not crash the tracker."""
        db = _make_db()
        db.conn.execute(
            "INSERT INTO state (key, value) VALUES (?, ?)",
            ("mt5_btc:btc_position", "{not json"),
        )
        db.conn.commit()
        out = last_trade_activity(db)
        assert out["status"] == "unknown"

    def test_picks_most_recent_across_multiple_open_positions(self):
        db = _make_db()
        old = (datetime.now(timezone.utc) - timedelta(days=18)).isoformat()
        new = (datetime.now(timezone.utc) - timedelta(days=4)).isoformat()
        db.conn.execute(
            "INSERT INTO state (key, value) VALUES (?, ?)",
            ("mt5_forex:position:GBPJPY.sim",
             json.dumps({"entry_time": old, "lots": 0.03})),
        )
        db.conn.execute(
            "INSERT INTO state (key, value) VALUES (?, ?)",
            ("mt5_forex:position:USDJPY.sim",
             json.dumps({"entry_time": new, "lots": 0.05})),
        )
        db.conn.commit()
        out = last_trade_activity(db)
        assert out["days_ago"] == 4
        assert out["status"] == "green"


class TestFtmoDrawdownState:
    def test_no_snapshots_returns_unknown(self):
        db = _make_db()
        out = ftmo_drawdown_state(db, initial_balance=100_000.0)
        assert out["status"] == "unknown"
        assert out["drawdown_pct"] is None
        assert out["days_in_danger"] == 0

    def test_green_band_above_5pct_buffer(self):
        db = _make_db()
        _insert_snapshot(db, date.today(), 100000.0, 99500.0)  # -0.5%
        out = ftmo_drawdown_state(db, initial_balance=100_000.0)
        assert out["status"] == "green"
        assert out["drawdown_pct"] == pytest.approx(0.005)
        assert out["days_in_danger"] == 0

    def test_yellow_band_5_to_8pct(self):
        db = _make_db()
        _insert_snapshot(db, date.today(), 100000.0, 93000.0)  # -7%
        out = ftmo_drawdown_state(db, initial_balance=100_000.0)
        assert out["status"] == "yellow"
        assert out["days_in_danger"] == 0

    def test_orange_band_8pct_short_timer(self):
        db = _make_db()
        _insert_snapshot(db, date.today(), 100000.0, 91500.0)  # -8.5%
        out = ftmo_drawdown_state(db, initial_balance=100_000.0)
        assert out["status"] == "orange"
        assert out["days_in_danger"] == 1

    def test_red_band_8pct_long_timer(self):
        db = _make_db()
        # 25 consecutive days at -9%
        for i in range(25):
            d = date.today() - timedelta(days=24 - i)
            _insert_snapshot(db, d, 100000.0, 91000.0)
        out = ftmo_drawdown_state(db, initial_balance=100_000.0)
        assert out["status"] == "red"
        assert out["days_in_danger"] == 25

    def test_timer_resets_on_recovery_above_8pct(self):
        """One-day recovery breaks the streak — timer counts only consecutive."""
        db = _make_db()
        # Old: 5 days at -9%
        for i in range(5):
            d = date.today() - timedelta(days=10 + (4 - i))
            _insert_snapshot(db, d, 100000.0, 91000.0)
        # Recovery day at -7% (exits danger)
        _insert_snapshot(db, date.today() - timedelta(days=5), 100000.0, 93000.0)
        # Then 4 days back at -9% — these are the only "consecutive" ones
        for i in range(4):
            d = date.today() - timedelta(days=4 - i)
            _insert_snapshot(db, d, 100000.0, 91000.0)
        out = ftmo_drawdown_state(db, initial_balance=100_000.0)
        assert out["status"] == "orange"
        # Counter only sees the most-recent run of 4 below threshold
        assert out["days_in_danger"] == 4

    def test_uses_custom_initial_balance(self):
        db = _make_db()
        _insert_snapshot(db, date.today(), 50000.0, 47000.0)  # -6% on $50K
        out = ftmo_drawdown_state(db, initial_balance=50_000.0)
        assert out["drawdown_pct"] == pytest.approx(0.06)
        assert out["status"] == "yellow"

    def test_drawdown_clamped_at_zero_when_above_initial(self):
        """An equity ABOVE initial means zero DD, not negative."""
        db = _make_db()
        _insert_snapshot(db, date.today(), 100000.0, 105000.0)
        out = ftmo_drawdown_state(db, initial_balance=100_000.0)
        assert out["drawdown_pct"] == 0.0
        assert out["status"] == "green"


def test_load_shadow_strategy_summary(tmp_db):
    from src.broker.dashboard_data import load_shadow_summary
    from src.data.database import Database

    db = Database(tmp_db)
    db.create_tables()
    db.conn.execute(
        "INSERT INTO shadow_trades (strategy_name, symbol, side, open_time, "
        "close_time, open_price, close_price, volume, simulated_pnl, cost_paid, "
        "swap_paid, days_held, exit_reason) VALUES "
        "('test_strat', 'BTCUSD.sim', 'long', '2026-05-01', '2026-05-05', "
        "60000, 60500, 0.15, 0.012, 0.001, 0.0001, 4, 'signal_flip')"
    )
    db.conn.execute(
        "INSERT INTO shadow_trades (strategy_name, symbol, side, open_time, "
        "close_time, open_price, close_price, volume, simulated_pnl, cost_paid, "
        "swap_paid, days_held, exit_reason) VALUES "
        "('test_strat', 'BTCUSD.sim', 'long', '2026-05-06', '2026-05-08', "
        "60500, 60200, 0.15, -0.005, 0.001, 0.0001, 2, 'signal_flip')"
    )
    summary = load_shadow_summary(db)
    assert "test_strat" in {row["strategy_name"] for row in summary}
    row = next(r for r in summary if r["strategy_name"] == "test_strat")
    assert row["n_trades"] == 2
    assert row["total_pnl"] > 0
    assert row["win_rate"] == 0.5
    db.close()
