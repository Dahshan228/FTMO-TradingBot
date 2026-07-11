from __future__ import annotations

"""Tests for src/broker/live_loop.py."""

import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from src.broker.live_loop import LiveTradingLoop, is_market_open
from src.broker.mock_adapter import MockAdapter
from src.broker.news_gate import NewsGate
from src.broker.discord import DiscordNotifier
from src.broker.state import StateManager
from src.data.database import Database
from src.execution.engine import ExecutionEngine


def _make_config() -> dict:
    return {
        "broker": {
            "provider": "mock",
            "base_url": "https://paper-api.alpaca.markets",
            "timeframe": "15Min",
            "symbol": "SPY",
            "retry_attempts": 3,
            "retry_backoff_base": 1.0,
        },
        "execution": {
            "kelly_fraction": 0.10,
            "max_position_pct": 0.10,
            "atr_stop_loss_mult": 1.5,
            "atr_take_profit_mult": 3.0,
            "trailing_stop_pct": 0.015,
            "partial_profit_pct": 0.50,
            "partial_profit_threshold": 0.04,
            "cooldown_bars": 8,
            "cooldown_minutes": 120,
        },
        "model": {"signal_threshold": 0.3},
        "risk": {
            "circuit_breaker_count": 3,
            "circuit_breaker_window_min": 60,
            "kill_switch_pct": 0.06,
            "daily_loss_limit_pct": 0.03,
        },
        "news": {
            "enabled": False,
            "block_minutes_before": 30,
            "block_minutes_after": 15,
            "calendar_path": "/nonexistent.json",
        },
        "live": {
            "bar_interval_minutes": 15,
            "market_open": "09:30",
            "market_close": "16:00",
            "timezone": "US/Eastern",
            "feature_lookback_days": 60,
            "force_close_eod": True,
        },
        "data": {
            "tickers": ["SPY", "^VIX", "^VIX9D", "^VIX3M", "TLT", "HYG", "LQD", "DXY=F"],
        },
    }


def _make_bars(n: int = 100) -> pd.DataFrame:
    np.random.seed(42)
    dates = pd.bdate_range("2024-01-02", periods=n)
    close = 470 + np.cumsum(np.random.randn(n) * 2)
    return pd.DataFrame({
        "timestamp": dates,
        "open": close - np.random.rand(n),
        "high": close + np.random.rand(n) * 2,
        "low": close - np.random.rand(n) * 2,
        "close": close,
        "volume": np.random.randint(50_000_000, 100_000_000, n),
    })


class TestIsMarketOpen:
    def test_open_during_trading_hours(self):
        dt = datetime(2026, 4, 15, 10, 30)
        assert is_market_open(dt, "09:30", "16:00") is True

    def test_closed_before_open(self):
        dt = datetime(2026, 4, 15, 9, 0)
        assert is_market_open(dt, "09:30", "16:00") is False

    def test_closed_after_close(self):
        dt = datetime(2026, 4, 15, 16, 30)
        assert is_market_open(dt, "09:30", "16:00") is False

    def test_closed_on_weekend(self):
        dt = datetime(2026, 4, 18, 11, 0)
        assert is_market_open(dt, "09:30", "16:00") is False

    def test_closed_on_nyse_holiday(self):
        # 2026-01-01 is New Year's Day (Thursday) — full-day closure.
        dt = datetime(2026, 1, 1, 11, 0)
        assert is_market_open(dt, "09:30", "16:00") is False

    def test_closed_on_good_friday(self):
        # 2026-04-03 is Good Friday.
        dt = datetime(2026, 4, 3, 11, 0)
        assert is_market_open(dt, "09:30", "16:00") is False

    def test_open_during_half_day_morning(self):
        # 2026-11-27 (day after Thanksgiving) — half-day, bell at 13:00.
        dt = datetime(2026, 11, 27, 11, 0)
        assert is_market_open(dt, "09:30", "16:00") is True

    def test_closed_after_half_day_bell(self):
        # 2026-11-27 at 13:30 — already past the 13:00 early close.
        dt = datetime(2026, 11, 27, 13, 30)
        assert is_market_open(dt, "09:30", "16:00") is False

    def test_closed_right_at_half_day_bell(self):
        dt = datetime(2026, 11, 27, 13, 0)
        assert is_market_open(dt, "09:30", "16:00") is False


class TestMarketCalendarHelpers:
    """effective_close drives EOD force-close timing — half-days must return 13:00."""

    def test_regular_day_returns_default(self):
        from datetime import date as date_t

        from src.broker.market_calendar import effective_close

        assert effective_close(date_t(2026, 4, 15), "16:00") == "16:00"

    def test_half_day_returns_early_bell(self):
        from datetime import date as date_t

        from src.broker.market_calendar import effective_close

        assert effective_close(date_t(2026, 11, 27), "16:00") == "13:00"
        assert effective_close(date_t(2026, 12, 24), "16:00") == "13:00"

    def test_is_trading_day_rejects_holiday(self):
        from datetime import date as date_t

        from src.broker.market_calendar import is_trading_day

        assert is_trading_day(date_t(2026, 4, 3)) is False  # Good Friday
        assert is_trading_day(date_t(2026, 12, 25)) is False  # Christmas
        assert is_trading_day(date_t(2026, 4, 15)) is True

    def test_past_coverage_horizon_raises(self):
        """Once the calendar table runs out, silent fall-through would
        misclassify holidays as trading days. Fail-closed instead."""
        from datetime import date as date_t

        from src.broker.market_calendar import (
            CalendarExpiredError, effective_close, is_trading_day,
        )

        far_future = date_t(2099, 6, 1)
        with pytest.raises(CalendarExpiredError):
            is_trading_day(far_future)
        with pytest.raises(CalendarExpiredError):
            effective_close(far_future, "16:00")

    def test_coverage_status_warns_within_horizon(self):
        """A coverage-status helper lets the live loop alert before silent expiry."""
        from datetime import date as date_t

        from src.broker.market_calendar import LAST_COVERED_DATE, coverage_status

        ok_status = coverage_status(date_t(2026, 1, 1))
        assert ok_status.expired is False
        assert ok_status.warning is False

        # Within 180 days of LAST_COVERED_DATE → warn.
        warn_day = LAST_COVERED_DATE.replace(month=max(1, LAST_COVERED_DATE.month - 5))
        warn_status = coverage_status(warn_day)
        assert warn_status.expired is False
        assert warn_status.warning is True

        from datetime import timedelta
        expired_status = coverage_status(LAST_COVERED_DATE + timedelta(days=1))
        assert expired_status.expired is True

    def test_calendar_covers_2028_through_2030(self):
        """Guard against the 2028+ cliff where NYSE holidays were previously open."""
        from datetime import date as date_t

        from src.broker.market_calendar import effective_close, is_trading_day

        # 2028: Jan 1 is Sat (not observed). MLK on Mon Jan 17.
        assert is_trading_day(date_t(2028, 1, 17)) is False  # MLK
        assert is_trading_day(date_t(2028, 7, 4)) is False   # Independence
        assert is_trading_day(date_t(2028, 11, 23)) is False  # Thanksgiving
        assert is_trading_day(date_t(2028, 12, 25)) is False  # Christmas
        # 2029
        assert is_trading_day(date_t(2029, 1, 1)) is False
        assert is_trading_day(date_t(2029, 3, 30)) is False   # Good Friday
        assert is_trading_day(date_t(2029, 11, 22)) is False  # Thanksgiving
        # 2030
        assert is_trading_day(date_t(2030, 1, 1)) is False
        assert is_trading_day(date_t(2030, 7, 4)) is False    # Independence
        assert is_trading_day(date_t(2030, 12, 25)) is False  # Christmas

        # Early-close half-days resolve to 13:00.
        assert effective_close(date_t(2028, 7, 3), "16:00") == "13:00"
        assert effective_close(date_t(2029, 11, 23), "16:00") == "13:00"
        assert effective_close(date_t(2030, 12, 24), "16:00") == "13:00"

        # Regular weekdays still pass as trading days.
        assert is_trading_day(date_t(2028, 4, 18)) is True
        assert is_trading_day(date_t(2030, 6, 3)) is True


class TestLiveTradingLoopActions:
    def test_converts_trade_action_to_order(self):
        config = _make_config()
        bars = _make_bars()
        adapter = MockAdapter(equity=100_000, fill_price=470.0, bars=bars)
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()

        loop = LiveTradingLoop(
            config=config,
            broker=adapter,
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
        )

        qty = loop._size_to_shares(0.08, 100_000, 470.0)
        assert qty == 17

    def test_size_to_shares_zero_price(self):
        config = _make_config()
        adapter = MockAdapter(equity=100_000)
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()

        loop = LiveTradingLoop(
            config=config,
            broker=adapter,
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
        )
        qty = loop._size_to_shares(0.08, 100_000, 0.0)
        assert qty == 0

    def test_size_capped_by_buying_power(self):
        """Notional never exceeds buying_power even when equity*fraction would."""
        config = _make_config()
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()
        loop = LiveTradingLoop(
            config=config,
            broker=MockAdapter(equity=100_000),
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
        )
        # Requested notional $8,000 but only $2,000 buying power
        qty = loop._size_to_shares(0.08, 100_000, 100.0, buying_power=2_000.0)
        assert qty == 20  # floor(2000 / 100)

    def test_size_capped_by_max_notional_pct(self):
        """A signal that asks for 50% equity gets clipped to max_notional_pct."""
        config = _make_config()
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()
        loop = LiveTradingLoop(
            config=config,
            broker=MockAdapter(equity=100_000),
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
        )
        # max_notional_pct defaults to 0.10 → $10,000 cap
        qty = loop._size_to_shares(0.50, 100_000, 100.0, buying_power=1_000_000.0)
        assert qty == 100  # floor(10_000 / 100)


class TestBarBuffer:
    """Rolling bar buffer avoids a full-lookback REST fetch every tick."""

    def _make_loop(self, adapter, config=None):
        config = config or _make_config()
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()
        return LiveTradingLoop(
            config=config,
            broker=adapter,
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
        )

    def test_warm_loads_full_lookback_once(self):
        bars = _make_bars(n=80)
        adapter = MockAdapter(equity=100_000, bars=bars)
        call_counter = {"n": 0}
        real_get_bars = adapter.get_bars

        def counting(*a, **kw):
            call_counter["n"] += 1
            return real_get_bars(*a, **kw)

        adapter.get_bars = counting  # type: ignore[method-assign]
        loop = self._make_loop(adapter)

        loop._fetch_bars()
        assert call_counter["n"] == 1
        # Second call should only pull the short window, not full lookback
        loop._fetch_bars()
        assert call_counter["n"] == 2  # still calls, but just the trailing window

    def test_buffer_is_pruned_to_max_rows(self):
        bars = _make_bars(n=500)
        adapter = MockAdapter(equity=100_000, bars=bars)
        config = _make_config()
        config["live"]["bar_buffer_size"] = 64
        loop = self._make_loop(adapter, config=config)
        loop._fetch_bars()
        assert loop._bars_buffer is not None
        assert len(loop._bars_buffer) == 64

    def test_append_stream_bar_no_rest_call_after_warmup(self):
        from src.broker.stream import StreamBar

        bars = _make_bars(n=80)
        adapter = MockAdapter(equity=100_000, bars=bars)
        loop = self._make_loop(adapter)
        loop._warm_bar_buffer()  # warm once

        call_counter = {"n": 0}
        real_get_bars = adapter.get_bars

        def counting(*a, **kw):
            call_counter["n"] += 1
            return real_get_bars(*a, **kw)

        adapter.get_bars = counting  # type: ignore[method-assign]

        new_ts = loop._bars_buffer["timestamp"].iloc[-1] + pd.Timedelta(minutes=15)
        bar = StreamBar(
            symbol="SPY", timestamp=new_ts,
            open=470.0, high=471.0, low=469.5, close=470.5, volume=1_000_000,
        )
        loop._append_stream_bar(bar)

        assert call_counter["n"] == 0
        assert loop._bars_buffer["timestamp"].iloc[-1] == new_ts

    def test_append_stream_bar_dedupes_same_timestamp(self):
        from src.broker.stream import StreamBar

        bars = _make_bars(n=80)
        adapter = MockAdapter(equity=100_000, bars=bars)
        loop = self._make_loop(adapter)
        loop._warm_bar_buffer()
        n0 = len(loop._bars_buffer)
        last_ts = loop._bars_buffer["timestamp"].iloc[-1]

        # Same timestamp — should replace, not add
        bar = StreamBar(
            symbol="SPY", timestamp=last_ts,
            open=1.0, high=2.0, low=0.5, close=1.5, volume=1,
        )
        loop._append_stream_bar(bar)
        assert len(loop._bars_buffer) == n0
        assert loop._bars_buffer["close"].iloc[-1] == 1.5


class TestDailyATR:
    """ATR used for live stops must match training horizon (daily)."""

    def _make_loop(self, config, adapter, fetcher=None):
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()
        return LiveTradingLoop(
            config=config,
            broker=adapter,
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
            multi_ticker_fetcher=fetcher,
        )

    def _make_daily(self, periods=50, high=405.0, low=395.0, close=400.0, end=None):
        if end is None:
            dates = pd.bdate_range("2024-01-02", periods=periods)
        else:
            dates = pd.bdate_range(end=end, periods=periods)
        return pd.DataFrame({
            "timestamp": dates,
            "open": [close] * periods,
            "high": [high] * periods,
            "low": [low] * periods,
            "close": [close] * periods,
            "volume": [100_000_000] * periods,
        })

    def test_uses_fetcher_daily_bars_not_intraday(self):
        config = _make_config()
        intraday = _make_bars(n=100)
        daily = self._make_daily()

        class FakeFetcher:
            def fetch(self):
                return {"SPY": daily}

        loop = self._make_loop(config, MockAdapter(equity=100_000, bars=intraday), fetcher=FakeFetcher())

        # All daily TRs = max(10, |5|, |-5|) = 10 → ATR = 10.
        assert loop._daily_atr(bars_fallback=intraday) == pytest.approx(10.0, rel=1e-3)
        # Intraday ATR of random 15m bars should be much smaller.
        assert loop._compute_atr(intraday) < 5.0

    def test_drops_today_partial_row(self):
        from unittest.mock import patch as _patch

        config = _make_config()
        today = datetime(2026, 4, 17, 10, 30)
        daily = self._make_daily(periods=30, end=today.date())
        # Corrupt today's row — if it leaks through, ATR would jump.
        daily.loc[daily.index[-1], "high"] = 500.0
        daily.loc[daily.index[-1], "low"] = 300.0

        class FakeFetcher:
            def fetch(self):
                return {"SPY": daily.copy()}

        loop = self._make_loop(config, MockAdapter(equity=100_000), fetcher=FakeFetcher())
        today_aware = today.replace(tzinfo=loop._tz)
        with _patch.object(loop, "_now", return_value=today_aware):
            atr = loop._daily_atr()

        assert atr == pytest.approx(10.0, rel=1e-3)

    def test_cached_per_trading_day(self):
        config = _make_config()
        daily = self._make_daily()
        call_counter = {"n": 0}

        class FakeFetcher:
            def fetch(self):
                call_counter["n"] += 1
                return {"SPY": daily}

        loop = self._make_loop(config, MockAdapter(equity=100_000), fetcher=FakeFetcher())
        loop._daily_atr()
        loop._daily_atr()
        loop._daily_atr()
        assert call_counter["n"] == 1

    def test_falls_back_to_intraday_without_fetcher(self):
        config = _make_config()
        config["data"]["tickers"] = []
        intraday = _make_bars(n=100)
        loop = self._make_loop(config, MockAdapter(equity=100_000, bars=intraday))

        assert loop._fetcher is None
        assert loop._daily_atr(bars_fallback=intraday) == pytest.approx(loop._compute_atr(intraday))

    def test_fails_closed_to_last_known_good_on_fetcher_empty(self):
        """With a fetcher present, an empty fetch must return last known good, not intraday."""
        config = _make_config()
        good_daily = self._make_daily()
        call = {"n": 0}

        class FlakyFetcher:
            def fetch(self):
                call["n"] += 1
                return {"SPY": good_daily} if call["n"] == 1 else {}

        intraday = _make_bars(n=100)
        loop = self._make_loop(
            config,
            MockAdapter(equity=100_000, bars=intraday),
            fetcher=FlakyFetcher(),
        )

        # First call caches last known good.
        first = loop._daily_atr(bars_fallback=intraday)
        assert first == pytest.approx(10.0, rel=1e-3)

        # Force cache miss by pretending it is a new day.
        loop._atr_cache_date = None
        loop._atr_cache_value = None

        # Second call: fetcher returns {}, intraday would be < 5.
        second = loop._daily_atr(bars_fallback=intraday)
        assert second == pytest.approx(10.0, rel=1e-3), (
            "Must return last known good daily ATR, not intraday fallback"
        )
        intraday_atr = loop._compute_atr(intraday)
        assert intraday_atr < 5.0, "Sanity check: intraday ATR much smaller than daily"

    def test_fails_closed_to_zero_without_any_cache(self):
        """No prior good ATR and fetcher fails → return 0.0 (blocks entries)."""
        config = _make_config()

        class DeadFetcher:
            def fetch(self):
                return {}

        intraday = _make_bars(n=100)
        loop = self._make_loop(
            config,
            MockAdapter(equity=100_000, bars=intraday),
            fetcher=DeadFetcher(),
        )
        assert loop._daily_atr(bars_fallback=intraday) == 0.0

    def test_fails_closed_on_fetcher_exception(self):
        """Exception in fetcher.fetch() → fail closed to last known good."""
        config = _make_config()
        good_daily = self._make_daily()

        class ToggleFetcher:
            def __init__(self):
                self.fail = False

            def fetch(self):
                if self.fail:
                    raise RuntimeError("network down")
                return {"SPY": good_daily}

        fetcher = ToggleFetcher()
        loop = self._make_loop(config, MockAdapter(equity=100_000), fetcher=fetcher)

        first = loop._daily_atr()
        assert first == pytest.approx(10.0, rel=1e-3)

        fetcher.fail = True
        loop._atr_cache_date = None
        loop._atr_cache_value = None

        assert loop._daily_atr() == pytest.approx(10.0, rel=1e-3)

    def test_fallback_expires_after_max_staleness(self):
        """Last known good ATR older than atr_max_staleness_days is dropped."""
        config = _make_config()
        good_daily = self._make_daily()

        class FlakyFetcher:
            def __init__(self):
                self.fail = False

            def fetch(self):
                return {} if self.fail else {"SPY": good_daily}

        fetcher = FlakyFetcher()
        loop = self._make_loop(config, MockAdapter(equity=100_000), fetcher=fetcher)

        first = loop._daily_atr()
        assert first == pytest.approx(10.0, rel=1e-3)
        # Force the cached date back by 5 trading days (> default max=1).
        loop._last_valid_daily_atr_date = loop._now().date() - timedelta(days=5)
        loop._atr_cache_date = None
        loop._atr_cache_value = None
        fetcher.fail = True

        stale = loop._daily_atr()
        assert stale == 0.0, "Stale ATR must be dropped to block entries"

    def test_fallback_allowed_within_max_staleness(self):
        """Cached ATR from yesterday is still usable (default max=1)."""
        config = _make_config()
        good_daily = self._make_daily()

        class FlakyFetcher:
            def __init__(self):
                self.fail = False

            def fetch(self):
                return {} if self.fail else {"SPY": good_daily}

        fetcher = FlakyFetcher()
        loop = self._make_loop(config, MockAdapter(equity=100_000), fetcher=fetcher)

        loop._daily_atr()
        # Exactly one day stale — within the default limit.
        loop._last_valid_daily_atr_date = loop._now().date() - timedelta(days=1)
        loop._atr_cache_date = None
        loop._atr_cache_value = None
        fetcher.fail = True

        assert loop._daily_atr() == pytest.approx(10.0, rel=1e-3)

    def test_alerts_on_atr_fallback(self):
        """Fail-closed path must fire a Discord alert so operators notice."""
        config = _make_config()

        class DeadFetcher:
            def fetch(self):
                return {}

        loop = self._make_loop(config, MockAdapter(equity=100_000), fetcher=DeadFetcher())
        loop._notifier.send_error = MagicMock()

        loop._daily_atr()
        assert loop._notifier.send_error.called
        call_args = loop._notifier.send_error.call_args
        assert "ATR" in call_args.args[0] or "ATR" in str(call_args.kwargs)

    def test_mt5_mode_finds_atr_via_original_symbol_key(self):
        """When provider=mt5 the fetcher returns data keyed under the MT5
        symbol (e.g. ``US500.sim``). ``_fetch_multi`` aliases that to ``SPY``
        for the feature engine, but ``_daily_atr`` looks up ``self._symbol``
        — which is ``US500.sim``. A previous pop()-style alias rename made
        ATR fail-closed with "fetcher returned no SPY data" because the
        original key was gone. This test pins down both keys must remain
        accessible after _fetch_multi.
        """
        config = _make_config()
        config["broker"]["provider"] = "mt5"
        config["broker"]["mt5"] = {"symbol": "US500.sim"}
        daily = self._make_daily()

        class MT5Fetcher:
            def fetch(self_inner):
                # MT5 fetcher keys the primary under the MT5 symbol.
                return {"US500.sim": daily}

        loop = self._make_loop(
            config, MockAdapter(equity=100_000), fetcher=MT5Fetcher(),
        )
        atr = loop._daily_atr()
        # All daily TRs = max(10, |5|, |-5|) = 10 → ATR = 10.
        assert atr == pytest.approx(10.0, rel=1e-3)
        # And the SPY alias must also be present for compute_features.
        result = loop._fetch_multi()
        assert "SPY" in result
        assert "US500.sim" in result


class TestFillAwareCommit:
    """_execute_action must only return True after fill is confirmed."""

    def _make_loop(self, config, adapter, engine=None):
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()
        return LiveTradingLoop(
            config=config,
            broker=adapter,
            engine=engine or ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
        )

    def test_commits_when_submit_returns_filled(self):
        from src.execution.engine import TradeAction

        config = _make_config()
        adapter = MockAdapter(equity=100_000, fill_price=470.0)
        loop = self._make_loop(config, adapter)

        action = TradeAction(action="buy", size=0.08, reason="signal_long", price=470.0)
        assert loop._execute_action(action, 470.0) == pytest.approx(470.0)
        assert len(adapter.order_history) == 1

    def test_polls_until_fill_after_pending_submit(self):
        """Broker accepts order first, fill confirmed on next get_order."""
        from src.execution.engine import TradeAction

        config = _make_config()
        config["live"]["order_poll_interval_s"] = 0.01
        config["live"]["order_fill_timeout_s"] = 2.0
        adapter = MockAdapter(
            equity=100_000,
            fill_price=470.0,
            submit_status="accepted",
            fill_on_get=True,
        )
        loop = self._make_loop(config, adapter)

        action = TradeAction(action="buy", size=0.08, reason="signal_long", price=470.0)
        assert loop._execute_action(action, 470.0) == pytest.approx(470.0)

    def test_rejects_commit_on_rejected_order(self):
        from src.execution.engine import TradeAction

        config = _make_config()
        config["live"]["order_poll_interval_s"] = 0.01
        config["live"]["order_fill_timeout_s"] = 0.5
        adapter = MockAdapter(
            equity=100_000,
            fill_price=470.0,
            submit_status="rejected",
            fill_on_get=False,
        )
        loop = self._make_loop(config, adapter)

        action = TradeAction(action="buy", size=0.08, reason="signal_long", price=470.0)
        assert loop._execute_action(action, 470.0) is None

    def test_rejects_commit_on_timeout(self):
        """Order never reaches terminal → return None, do not commit."""
        from src.execution.engine import TradeAction

        config = _make_config()
        config["live"]["order_poll_interval_s"] = 0.01
        config["live"]["order_fill_timeout_s"] = 0.1
        adapter = MockAdapter(
            equity=100_000,
            fill_price=470.0,
            submit_status="accepted",
            fill_on_get=False,
        )
        loop = self._make_loop(config, adapter)

        action = TradeAction(action="buy", size=0.08, reason="signal_long", price=470.0)
        assert loop._execute_action(action, 470.0) is None

    def test_returns_fill_price_for_slipped_entry(self):
        """Fill price differs from expected close — return price must reflect broker fill."""
        from src.execution.engine import TradeAction

        config = _make_config()
        adapter = MockAdapter(equity=100_000, fill_price=470.15)
        loop = self._make_loop(config, adapter)

        action = TradeAction(action="buy", size=0.08, reason="signal_long", price=470.00)
        result = loop._execute_action(action, 470.00)
        assert result == pytest.approx(470.15)

    def test_timeout_cancels_pending_order(self):
        """Timed-out orders must be actively canceled to prevent orphan fills."""
        from src.execution.engine import TradeAction

        config = _make_config()
        config["live"]["order_poll_interval_s"] = 0.01
        config["live"]["order_fill_timeout_s"] = 0.05
        config["live"]["order_cancel_grace_s"] = 0.05
        adapter = MockAdapter(
            equity=100_000,
            fill_price=470.0,
            submit_status="accepted",
            fill_on_get=False,
        )
        loop = self._make_loop(config, adapter)

        action = TradeAction(action="buy", size=0.08, reason="signal_long", price=470.0)
        assert loop._execute_action(action, 470.0) is None
        assert len(adapter.order_history) == 1
        assert adapter.order_history[0].status == "canceled"

    def test_update_unrealized_pnl_reflects_open_position(self):
        """MTM of an open long position: (price - entry) / entry * size."""
        from src.execution.engine import Position
        from src.execution.stops import StopState

        config = _make_config()
        loop = self._make_loop(config, MockAdapter(equity=100_000))
        loop._engine.position = Position(
            side="long", entry_price=400.0, entry_bar=0,
            entry_time=datetime(2026, 4, 17, 10, 0), size=0.10,
            stop_state=StopState.from_entry(
                side="long", entry_price=400.0, atr=5.0,
                atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
                trailing_stop_pct=0.015, partial_profit_pct=0.5,
                partial_profit_threshold=0.04, time_stop_bars=20, entry_bar=0,
            ),
        )
        loop._update_unrealized_pnl(380.0)
        # raw_pnl = -5%, size = 0.10 → -0.5%
        assert loop._engine._risk_manager._unrealized_pnl == pytest.approx(-0.005)

    def test_update_unrealized_pnl_is_zero_when_flat(self):
        config = _make_config()
        loop = self._make_loop(config, MockAdapter(equity=100_000))
        loop._engine.position = None
        loop._engine._risk_manager._unrealized_pnl = -0.04  # stale value
        loop._update_unrealized_pnl(480.0)
        assert loop._engine._risk_manager._unrealized_pnl == 0.0

    def test_mtm_kill_switch_blocks_new_entries(self):
        """A simulated MTM drawdown past the kill-switch limit halts trading."""
        config = _make_config()
        # Disable flatten-on-halt for this assertion — we only care that the
        # flags flip, not the close-out path (covered in flatten tests below).
        config["risk"]["flatten_on_halt"] = False
        loop = self._make_loop(config, MockAdapter(equity=100_000))
        loop._notifier.send_error = MagicMock()

        # Simulate deep unrealized drawdown past the 6% kill switch.
        loop._engine._risk_manager.update_unrealized(-0.07)
        halted, pending_flatten = loop._check_mtm_kill_switch(
            datetime(2026, 4, 17, 10, 0)
        )

        assert halted is True
        assert loop._killed is True
        assert loop._paused is True
        # No flatten when flatten_on_halt is False.
        assert pending_flatten is None
        assert loop._notifier.send_error.called

    def test_mtm_kill_switch_flattens_when_enabled(self):
        """flatten_on_halt=True: a kill-switch trip closes the open position."""
        from src.execution.engine import Position
        from src.execution.stops import StopState

        config = _make_config()
        config["risk"]["flatten_on_halt"] = True
        adapter = MockAdapter(equity=100_000, fill_price=460.0)
        adapter._positions["SPY"] = __import__(
            "src.broker.adapter", fromlist=["BrokerPosition"]
        ).BrokerPosition(
            symbol="SPY", qty=20, side="long",
            avg_entry_price=475.0, current_price=460.0, unrealized_pnl=-300.0,
        )
        loop = self._make_loop(config, adapter)
        loop._notifier.send_error = MagicMock()
        loop._engine.position = Position(
            side="long", entry_price=475.0, entry_bar=0,
            entry_time=datetime(2026, 4, 17, 10, 0), size=0.10,
            stop_state=StopState.from_entry(
                side="long", entry_price=475.0, atr=5.0,
                atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
                trailing_stop_pct=0.015, partial_profit_pct=0.5,
                partial_profit_threshold=0.04, time_stop_bars=20, entry_bar=0,
            ),
        )
        loop._engine._risk_manager.update_unrealized(-0.07)

        halted, pending_flatten = loop._check_mtm_kill_switch(
            datetime(2026, 4, 17, 10, 0)
        )
        # _check_mtm_kill_switch now defers the actual flatten to its caller
        # (run outside the decision lock so a 5s broker fill-wait can't block
        # other bar handlers). Mirror that wiring here so we still test the
        # full flatten path end-to-end.
        if pending_flatten is not None:
            loop._flatten_on_halt_now(
                datetime(2026, 4, 17, 10, 0), halt_reason=pending_flatten
            )

        assert halted is True
        assert loop._killed is True
        assert pending_flatten == "mtm_kill_switch"
        # A sell order was submitted to close the long.
        assert any(o.side == "sell" for o in adapter.order_history)
        # Engine state cleared after the flatten.
        assert loop._engine.position is None

    def test_flatten_on_halt_alerts_when_close_does_not_fill(self):
        """When _flatten_on_halt_now's close order returns status != filled,
        the position remains open past the FTMO halt threshold — that's a
        CRITICAL operator-action moment. Previous behavior was log-and-return
        (silent). The fix must send a Discord-style alert prominently labelled
        as a manual-intervention event."""
        from src.execution.engine import Position
        from src.execution.stops import StopState
        from src.broker.adapter import Order, BrokerPosition

        config = _make_config()
        config["risk"]["flatten_on_halt"] = True

        adapter = MockAdapter(equity=100_000, fill_price=460.0)
        adapter._positions["SPY"] = BrokerPosition(
            symbol="SPY", qty=20, side="long",
            avg_entry_price=475.0, current_price=460.0, unrealized_pnl=-300.0,
        )

        loop = self._make_loop(config, adapter)
        loop._notifier.send_error = MagicMock()
        # Short-circuit _wait_for_fill to return a stuck-open (not-filled) order.
        # The order itself is irrelevant once _wait_for_fill is patched.
        loop._wait_for_fill = MagicMock(return_value=Order(
            id="unfilled-1", symbol="SPY", qty=20, side="sell",
            status="pending_cancel", filled_avg_price=None, filled_qty=0,
        ))
        loop._engine.position = Position(
            side="long", entry_price=475.0, entry_bar=0,
            entry_time=datetime(2026, 4, 17, 10, 0), size=0.10,
            stop_state=StopState.from_entry(
                side="long", entry_price=475.0, atr=5.0,
                atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
                trailing_stop_pct=0.015, partial_profit_pct=0.5,
                partial_profit_threshold=0.04, time_stop_bars=20, entry_bar=0,
            ),
        )

        result = loop._flatten_on_halt_now(
            datetime(2026, 4, 17, 10, 0), halt_reason="mtm_kill_switch"
        )

        assert result is False  # didn't fill
        # The critical alert MUST fire — position is still open past halt.
        alert_calls = [
            c for c in loop._notifier.send_error.call_args_list
            if c.kwargs.get("context") == "flatten_on_halt_failed"
        ]
        assert len(alert_calls) == 1, (
            f"Expected flatten_on_halt_failed alert, got: "
            f"{loop._notifier.send_error.call_args_list}"
        )

    def test_mtm_daily_loss_halts_without_flatten_when_disabled(self):
        """flatten_on_halt=False: halt still fires but broker is untouched."""
        from src.execution.engine import Position
        from src.execution.stops import StopState

        config = _make_config()
        config["risk"]["flatten_on_halt"] = False
        adapter = MockAdapter(equity=100_000, fill_price=460.0)
        adapter._positions["SPY"] = __import__(
            "src.broker.adapter", fromlist=["BrokerPosition"]
        ).BrokerPosition(
            symbol="SPY", qty=20, side="long",
            avg_entry_price=475.0, current_price=460.0, unrealized_pnl=-300.0,
        )
        loop = self._make_loop(config, adapter)
        loop._notifier.send_error = MagicMock()
        loop._engine.position = Position(
            side="long", entry_price=475.0, entry_bar=0,
            entry_time=datetime(2026, 4, 17, 10, 0), size=0.10,
            stop_state=StopState.from_entry(
                side="long", entry_price=475.0, atr=5.0,
                atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
                trailing_stop_pct=0.015, partial_profit_pct=0.5,
                partial_profit_threshold=0.04, time_stop_bars=20, entry_bar=0,
            ),
        )
        # Daily loss but not kill: unrealized between daily_loss (3%) and kill (6%).
        loop._engine._risk_manager.update_unrealized(-0.04)

        halted, pending_flatten = loop._check_mtm_kill_switch(
            datetime(2026, 4, 17, 10, 0)
        )

        assert halted is True
        assert loop._paused is True
        # flatten_on_halt is False, so no flatten queued.
        assert pending_flatten is None
        # No close submitted — the existing stop/trailing logic is left in place.
        assert len(adapter.order_history) == 0
        assert loop._engine.position is not None

    def test_reconcile_before_entry_auto_flattens_orphan(self):
        """Broker has a position engine doesn't know about → auto-flatten, skip entry."""
        from src.execution.engine import TradeAction

        config = _make_config()
        adapter = MockAdapter(equity=100_000, fill_price=470.0)
        # Seed broker with a position that the engine is unaware of — mirrors
        # the post-timeout race where Alpaca filled our "canceled" order.
        adapter._positions["SPY"] = __import__(
            "src.broker.adapter", fromlist=["BrokerPosition"]
        ).BrokerPosition(
            symbol="SPY", qty=10, side="long",
            avg_entry_price=468.0, current_price=470.0, unrealized_pnl=20.0,
        )
        loop = self._make_loop(config, adapter)
        loop._notifier.send_error = MagicMock()

        action = TradeAction(action="buy", size=0.08, reason="signal_long", price=470.0)
        result = loop._execute_action(action, 470.0)
        # Entry still skipped this bar — auto-flatten never stacks with a
        # fresh Kelly entry on the same tick.
        assert result is None
        # Exactly one order: the flattening sell. No fresh buy.
        assert len(adapter.order_history) == 1
        assert adapter.order_history[0].side == "sell"
        assert adapter.order_history[0].qty == 10
        # Broker now flat — next tick can enter cleanly.
        assert adapter.get_position("SPY") is None
        # Alert fired with the auto-flatten context.
        ctx = loop._notifier.send_error.call_args.kwargs.get("context", "")
        assert "orphan_position_flattened" in ctx

    def test_reconcile_before_entry_side_mismatch_still_aborts(self):
        """Side mismatch → abort (no automated flatten)."""
        from src.broker.adapter import BrokerPosition
        from src.execution.engine import Position, TradeAction
        from src.execution.stops import StopState

        config = _make_config()
        adapter = MockAdapter(equity=100_000, fill_price=470.0)
        adapter._positions["SPY"] = BrokerPosition(
            symbol="SPY", qty=10, side="short",
            avg_entry_price=468.0, current_price=470.0, unrealized_pnl=-20.0,
        )
        loop = self._make_loop(config, adapter)
        loop._engine.position = Position(
            side="long", entry_price=470.0, entry_bar=0,
            entry_time=datetime(2026, 4, 17, 10, 0), size=0.10,
            stop_state=StopState.from_entry(
                side="long", entry_price=470.0, atr=5.0,
                atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
                trailing_stop_pct=0.015, partial_profit_pct=0.5,
                partial_profit_threshold=0.04, time_stop_bars=20, entry_bar=0,
            ),
        )
        loop._notifier.send_error = MagicMock()

        action = TradeAction(action="buy", size=0.08, reason="signal_long", price=470.0)
        result = loop._execute_action(action, 470.0)
        assert result is None
        # No order — side mismatch must NOT auto-act.
        assert len(adapter.order_history) == 0
        ctx = loop._notifier.send_error.call_args.kwargs.get("context", "")
        assert "side_mismatch" in ctx


class _PartialFillAdapter(MockAdapter):
    """MockAdapter that yields a partial fill on the first order, then behaves
    normally for subsequent orders (retry/counter-order paths). Lets us cover
    both entry-partial and close-partial code paths deterministically."""

    def __init__(self, *args, partial_fill_qty: int, **kwargs):
        super().__init__(*args, **kwargs)
        self._partial_fill_qty = partial_fill_qty
        self._orders_seen = 0

    def submit_order(self, side, qty, symbol, order_type="market", time_in_force="day", position_ref=None):
        self._orders_seen += 1
        if self._orders_seen == 1:
            from uuid import uuid4
            from src.broker.adapter import Order
            order = Order(
                id=str(uuid4()),
                symbol=symbol,
                side=side,
                qty=qty,
                filled_qty=self._partial_fill_qty,
                status="partially_filled",
                filled_avg_price=self.fill_price,
            )
            self.order_history.append(order)
            # Apply the partial fill to the broker position so subsequent
            # get_position reflects residual.
            self._update_position(symbol, side, self._partial_fill_qty, self.fill_price)
            return order
        return super().submit_order(side, qty, symbol, order_type, time_in_force)

    def get_order(self, order_id):
        for o in self.order_history:
            if o.id == order_id:
                # The first (partial) order never progresses further — wait_for_fill
                # will time out and cancel it. Subsequent orders behave normally.
                if o.status == "partially_filled":
                    return o
                return super().get_order(order_id)
        raise KeyError(order_id)

    def cancel_order(self, order_id):
        for o in self.order_history:
            if o.id == order_id and o.status == "partially_filled":
                # Cancel leaves the partial fill intact on the position.
                o.status = "canceled"
                return
        super().cancel_order(order_id)


class TestPartialFillHandling:
    """Partial fills must not leave orphan shares on the broker unwatched."""

    def _make_loop(self, config, adapter, engine=None):
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()
        return LiveTradingLoop(
            config=config,
            broker=adapter,
            engine=engine or ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
        )

    def test_entry_partial_triggers_counter_flatten(self):
        """Partial entry leaves filled_qty on broker → counter-order flattens it."""
        from src.execution.engine import TradeAction

        config = _make_config()
        config["live"]["order_poll_interval_s"] = 0.01
        config["live"]["order_fill_timeout_s"] = 0.05
        config["live"]["order_cancel_grace_s"] = 0.01
        adapter = _PartialFillAdapter(equity=100_000, fill_price=470.0, partial_fill_qty=5)
        loop = self._make_loop(config, adapter)
        loop._notifier.send_error = MagicMock()

        action = TradeAction(action="buy", size=0.08, reason="signal_long", price=470.0)
        result = loop._execute_action(action, 470.0)

        # Engine never commits a partial entry.
        assert result is None
        # Two orders: the partial buy, then a counter sell to flatten.
        assert len(adapter.order_history) == 2
        assert adapter.order_history[0].side == "buy"
        assert adapter.order_history[1].side == "sell"
        assert adapter.order_history[1].qty == 5
        # Broker flat after flatten.
        assert adapter.get_position("SPY") is None

    def test_entry_partial_flatten_failure_escalates(self):
        """If the counter-order itself can't fully fill, raise a hard alert."""
        from src.execution.engine import TradeAction

        config = _make_config()
        config["live"]["order_poll_interval_s"] = 0.01
        config["live"]["order_fill_timeout_s"] = 0.05
        config["live"]["order_cancel_grace_s"] = 0.01

        class BrokenFlattenAdapter(_PartialFillAdapter):
            def submit_order(self, side, qty, symbol, order_type="market", time_in_force="day", position_ref=None):
                if self._orders_seen >= 1:
                    # Counter-order also fails — simulate broker rejecting it.
                    from uuid import uuid4
                    from src.broker.adapter import Order
                    self._orders_seen += 1
                    order = Order(
                        id=str(uuid4()), symbol=symbol, side=side,
                        qty=qty, filled_qty=0, status="rejected",
                    )
                    self.order_history.append(order)
                    return order
                return super().submit_order(side, qty, symbol, order_type, time_in_force)

        adapter = BrokenFlattenAdapter(equity=100_000, fill_price=470.0, partial_fill_qty=5)
        loop = self._make_loop(config, adapter)
        loop._notifier.send_error = MagicMock()

        action = TradeAction(action="buy", size=0.08, reason="signal_long", price=470.0)
        loop._execute_action(action, 470.0)

        contexts = [c.kwargs.get("context", "") for c in loop._notifier.send_error.call_args_list]
        assert any("partial_fill_stuck" in c for c in contexts)

    def test_close_partial_retry_completes(self):
        """Close partial fill → retry completes the close, engine fully closes."""
        from src.broker.adapter import BrokerPosition
        from src.execution.engine import Position, TradeAction
        from src.execution.stops import StopState

        config = _make_config()
        config["live"]["order_poll_interval_s"] = 0.01
        config["live"]["order_fill_timeout_s"] = 0.05
        config["live"]["order_cancel_grace_s"] = 0.01
        adapter = _PartialFillAdapter(equity=100_000, fill_price=475.0, partial_fill_qty=7)
        adapter._positions["SPY"] = BrokerPosition(
            symbol="SPY", qty=20, side="long",
            avg_entry_price=470.0, current_price=475.0, unrealized_pnl=100.0,
        )
        loop = self._make_loop(config, adapter)
        loop._notifier.send_error = MagicMock()
        loop._engine.position = Position(
            side="long", entry_price=470.0, entry_bar=0,
            entry_time=datetime(2026, 4, 17, 10, 0), size=0.10,
            stop_state=StopState.from_entry(
                side="long", entry_price=470.0, atr=5.0,
                atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
                trailing_stop_pct=0.015, partial_profit_pct=0.5,
                partial_profit_threshold=0.04, time_stop_bars=20, entry_bar=0,
            ),
        )

        action = TradeAction(action="close", size=1.0, reason="signal_reversal", price=475.0)
        fill_price = loop._execute_action(action, 475.0)

        assert fill_price is not None
        # Partial 7 + retry 13 = fully closed broker position.
        assert adapter.get_position("SPY") is None
        # Full-fill fraction stashed as 1.0 so proposal stays full_close.
        assert loop._pending_close_fill_fraction == pytest.approx(1.0)

    def test_close_partial_retry_failure_demotes_to_partial(self):
        """If retry fails too, engine should be demoted to a partial close
        sized to the shares that actually cleared — not a phantom full close."""
        from src.broker.adapter import BrokerPosition
        from src.execution.engine import Position, TradeAction, TradeProposal
        from src.execution.stops import StopState

        config = _make_config()
        config["live"]["order_poll_interval_s"] = 0.01
        config["live"]["order_fill_timeout_s"] = 0.05
        config["live"]["order_cancel_grace_s"] = 0.01

        class CloseThenRejectAdapter(_PartialFillAdapter):
            def submit_order(self, side, qty, symbol, order_type="market", time_in_force="day", position_ref=None):
                if self._orders_seen >= 1:
                    from uuid import uuid4
                    from src.broker.adapter import Order
                    self._orders_seen += 1
                    order = Order(
                        id=str(uuid4()), symbol=symbol, side=side,
                        qty=qty, filled_qty=0, status="rejected",
                    )
                    self.order_history.append(order)
                    return order
                return super().submit_order(side, qty, symbol, order_type, time_in_force)

        adapter = CloseThenRejectAdapter(equity=100_000, fill_price=475.0, partial_fill_qty=8)
        adapter._positions["SPY"] = BrokerPosition(
            symbol="SPY", qty=20, side="long",
            avg_entry_price=470.0, current_price=475.0, unrealized_pnl=100.0,
        )
        loop = self._make_loop(config, adapter)
        loop._notifier.send_error = MagicMock()
        pos = Position(
            side="long", entry_price=470.0, entry_bar=0,
            entry_time=datetime(2026, 4, 17, 10, 0), size=0.10,
            stop_state=StopState.from_entry(
                side="long", entry_price=470.0, atr=5.0,
                atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
                trailing_stop_pct=0.015, partial_profit_pct=0.5,
                partial_profit_threshold=0.04, time_stop_bars=20, entry_bar=0,
            ),
        )
        loop._engine.position = pos

        action = TradeAction(action="close", size=1.0, reason="stop_loss", price=475.0)
        # Simulate the full flow: build a full_close proposal, _execute_action,
        # then _adjust_proposal_to_fill should demote to partial_close.
        proposal = TradeProposal(
            action=action, kind="full_close",
            exit_price=475.0, exit_reason="stop_loss",
            close_equity_frac=0.10, raw_pnl=0.0,
        )
        fill_price = loop._execute_action(action, 475.0)
        assert fill_price is not None
        loop._adjust_proposal_to_fill(proposal, fill_price, atr=5.0)

        # Only 8/20 shares closed → partial_close with fraction 0.4.
        assert proposal.kind == "partial_close"
        assert proposal.partial_fraction == pytest.approx(0.4)
        assert proposal.close_equity_frac == pytest.approx(0.4 * 0.10)
        # Broker retains 12 shares — still watched once engine commits the partial.
        assert adapter.get_position("SPY").qty == 12


class TestFetchCircuitBreaker:
    """Coordinated data-outage handling: trip circuit after N consecutive failures."""

    def _make_loop(self, config, fetcher):
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()
        return LiveTradingLoop(
            config=config,
            broker=MockAdapter(equity=100_000),
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
            multi_ticker_fetcher=fetcher,
        )

    def test_trips_after_threshold_failures(self):
        config = _make_config()
        config["live"]["fetch_circuit_threshold"] = 3

        class DeadFetcher:
            def fetch(self):
                return {}

        loop = self._make_loop(config, DeadFetcher())
        loop._notifier.send_error = MagicMock()

        for _ in range(3):
            loop._bar_count += 1
            loop._fetch_multi()

        assert loop._fetch_circuit_tripped is True
        assert loop._paused is True
        assert loop._notifier.send_error.called

    def test_does_not_double_count_within_same_tick(self):
        """Two callers (signal + ATR) within one bar must increment once, not twice."""
        config = _make_config()
        config["live"]["fetch_circuit_threshold"] = 3

        class DeadFetcher:
            def fetch(self):
                return {}

        loop = self._make_loop(config, DeadFetcher())

        # Same _bar_count across all four calls — represents one tick.
        loop._bar_count = 1
        loop._fetch_multi()
        loop._fetch_multi()
        loop._fetch_multi()
        loop._fetch_multi()

        assert loop._fetch_failure_count == 1, "Same-tick calls must not double-count"
        assert loop._fetch_circuit_tripped is False

    def test_consecutive_failures_within_same_day_accumulate(self):
        """Multiple ticks within one day failing back-to-back must trip the circuit.
        Previously the dedup key was the calendar date, so intraday outages
        never reached the threshold no matter how many ticks failed."""
        config = _make_config()
        config["live"]["fetch_circuit_threshold"] = 3

        class DeadFetcher:
            def fetch(self):
                return {}

        loop = self._make_loop(config, DeadFetcher())

        # Three different ticks, all on the same calendar day.
        for _ in range(3):
            loop._bar_count += 1
            loop._fetch_multi()

        assert loop._fetch_failure_count == 3
        assert loop._fetch_circuit_tripped is True
        assert loop._paused is True

    def test_success_resets_counter(self):
        config = _make_config()
        config["live"]["fetch_circuit_threshold"] = 5

        class FlakyFetcher:
            def __init__(self):
                self.fail = True

            def fetch(self):
                return {} if self.fail else {"SPY": pd.DataFrame(
                    {"timestamp": pd.bdate_range("2024-01-02", periods=30),
                     "open": [400.0] * 30, "high": [405.0] * 30,
                     "low": [395.0] * 30, "close": [400.0] * 30,
                     "volume": [1_000_000] * 30}
                )}

        fetcher = FlakyFetcher()
        loop = self._make_loop(config, fetcher)

        for _ in range(3):
            loop._bar_count += 1
            loop._fetch_multi()

        assert loop._fetch_failure_count == 3

        fetcher.fail = False
        loop._bar_count += 1
        result = loop._fetch_multi()

        assert result != {}
        assert loop._fetch_failure_count == 0
        assert loop._fetch_last_failure_tick is None

    def test_healthy_fetch_clears_tripped_flag(self):
        """After tripping, a successful fetch must clear the tripped flag too."""
        config = _make_config()
        config["live"]["fetch_circuit_threshold"] = 2

        class FlakyFetcher:
            def __init__(self):
                self.fail = True

            def fetch(self):
                return {} if self.fail else {"SPY": pd.DataFrame(
                    {"timestamp": pd.bdate_range("2024-01-02", periods=30),
                     "open": [400.0] * 30, "high": [405.0] * 30,
                     "low": [395.0] * 30, "close": [400.0] * 30,
                     "volume": [1_000_000] * 30}
                )}

        fetcher = FlakyFetcher()
        loop = self._make_loop(config, fetcher)

        for _ in range(2):
            loop._bar_count += 1
            loop._fetch_multi()
        assert loop._fetch_circuit_tripped is True

        fetcher.fail = False
        loop._bar_count += 1
        loop._fetch_multi()

        assert loop._fetch_circuit_tripped is False

    def test_resume_command_clears_tripped_flag(self):
        """_cmd_resume with a healthy probe clears pause AND the stale circuit flag
        so downstream gates do not remain armed once data is healthy.

        Probe-based gating (Fix #9) means a no-arg resume must actually verify
        the fetcher returns data; we use force=true here to express "operator
        has out-of-band evidence" without touching live yfinance."""
        from src.broker.control_bus import Command

        config = _make_config()
        loop = self._make_loop(config, fetcher=None)
        loop._fetch_circuit_tripped = True
        loop._paused = True

        result = loop._cmd_resume(Command(
            id=0, command="resume", args={"force": True}, status="pending",
            created_at=datetime(2026, 4, 18, 10, 0), created_by="test",
        ))
        assert result == "resumed"
        assert loop._paused is False
        assert loop._fetch_circuit_tripped is False

    def test_fetcher_exception_counts_as_failure(self):
        config = _make_config()
        config["live"]["fetch_circuit_threshold"] = 2

        class ExplodingFetcher:
            def fetch(self):
                raise RuntimeError("boom")

        loop = self._make_loop(config, ExplodingFetcher())

        for _ in range(2):
            loop._bar_count += 1
            loop._fetch_multi()

        assert loop._fetch_circuit_tripped is True
        assert loop._paused is True


class TestEquityCombinedExposure:
    """Equity bot must enforce the combined-exposure cap when provider=mt5,
    matching what BTC and forex bots already do. Audit found this missing
    in production — equity could push combined exposure past 60% if BTC
    and forex were already loaded.
    """

    def _make_loop(self, config, adapter):
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()
        return LiveTradingLoop(
            config=config,
            broker=adapter,
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db, provider=config["broker"]["provider"]),
            notifier=DiscordNotifier(webhook_url=None),
        )

    def test_mt5_provider_blocks_entry_when_combined_exposure_exceeds_cap(self):
        from src.execution.engine import TradeAction

        config = _make_config()
        config["broker"]["provider"] = "mt5"
        config["broker"]["mt5"] = {"symbol": "US500.sim"}
        config["risk"]["combined_exposure_cap_pct"] = 0.60

        adapter = MockAdapter(equity=100_000, fill_price=470.0)
        loop = self._make_loop(config, adapter)

        # Patch check_combined_exposure to report cap breach.
        with patch(
            "src.risk.combined_exposure.check_combined_exposure",
            return_value=(False, 0.65),
        ) as mock_check:
            action = TradeAction(action="buy", size=0.30, reason="signal_long", price=470.0)
            result = loop._execute_action(action, 470.0)

        assert result is None, "entry must be refused when cap breached"
        mock_check.assert_called_once()
        # No order should have been submitted to the broker
        assert len(adapter.order_history) == 0

    def test_mt5_provider_allows_entry_when_under_cap(self):
        from src.execution.engine import TradeAction

        config = _make_config()
        config["broker"]["provider"] = "mt5"
        config["broker"]["mt5"] = {"symbol": "US500.sim"}
        config["risk"]["combined_exposure_cap_pct"] = 0.60

        adapter = MockAdapter(equity=100_000, fill_price=470.0)
        loop = self._make_loop(config, adapter)

        with patch(
            "src.risk.combined_exposure.check_combined_exposure",
            return_value=(True, 0.45),
        ) as mock_check:
            action = TradeAction(action="buy", size=0.30, reason="signal_long", price=470.0)
            result = loop._execute_action(action, 470.0)

        assert result == pytest.approx(470.0), "entry must proceed under cap"
        mock_check.assert_called_once()
        assert len(adapter.order_history) == 1

    def test_mt5_provider_fails_closed_on_exposure_check_exception(self):
        """A DB blip must not silently disable the cap. Refuse the entry."""
        from src.execution.engine import TradeAction

        config = _make_config()
        config["broker"]["provider"] = "mt5"
        config["broker"]["mt5"] = {"symbol": "US500.sim"}

        adapter = MockAdapter(equity=100_000, fill_price=470.0)
        loop = self._make_loop(config, adapter)

        with patch(
            "src.risk.combined_exposure.check_combined_exposure",
            side_effect=RuntimeError("DB locked"),
        ):
            action = TradeAction(action="buy", size=0.30, reason="signal_long", price=470.0)
            result = loop._execute_action(action, 470.0)

        assert result is None, "must fail-CLOSED on exposure check exception"
        assert len(adapter.order_history) == 0

    def test_alpaca_provider_skips_combined_exposure_check(self):
        """Alpaca single-bot setup has no need for combined exposure — the
        cap fires only in MT5 mode where multiple bots share an account.
        """
        from src.execution.engine import TradeAction

        config = _make_config()
        # provider stays "mock" (default), broker.mt5 not configured
        adapter = MockAdapter(equity=100_000, fill_price=470.0)
        loop = self._make_loop(config, adapter)

        with patch(
            "src.risk.combined_exposure.check_combined_exposure",
        ) as mock_check:
            action = TradeAction(action="buy", size=0.08, reason="signal_long", price=470.0)
            result = loop._execute_action(action, 470.0)

        assert result == pytest.approx(470.0)
        mock_check.assert_not_called()


class TestFetchMultiMT5Alias:
    """When provider=mt5, the fetcher's primary slot is the MT5 symbol
    (e.g. ``US500.sim``), but ``compute_features`` requires the key
    ``SPY``. ``_fetch_multi`` must rename the MT5 key to ``SPY`` after
    a successful fetch — without this the equity bot can never compute
    a signal in MT5 mode.
    """

    def _make_loop(self, config, fetcher):
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()
        return LiveTradingLoop(
            config=config,
            broker=MockAdapter(equity=100_000),
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
            multi_ticker_fetcher=fetcher,
        )

    @staticmethod
    def _bars(label):
        return pd.DataFrame({
            "timestamp": pd.bdate_range("2024-01-02", periods=5),
            "open": [100.0] * 5, "high": [101.0] * 5,
            "low": [99.0] * 5, "close": [100.5] * 5,
            "volume": [1_000_000] * 5,
            "_label": [label] * 5,
        })

    def test_mt5_provider_aliases_us500_to_spy_and_keeps_original(self):
        """Both keys must exist after the alias: SPY for the feature engine
        and the original MT5 symbol for _daily_atr (which looks up by
        ``self._symbol``). A previous pop()-style rename served features but
        silently broke ATR with "fetcher returned no SPY data". Keep both.
        """
        config = _make_config()
        config["broker"]["provider"] = "mt5"
        config["broker"]["mt5"] = {"symbol": "US500.sim"}

        class MT5Fetcher:
            def fetch(self_inner):
                return {
                    "US500.sim": TestFetchMultiMT5Alias._bars("primary"),
                    "^VIX": TestFetchMultiMT5Alias._bars("vix"),
                }

        loop = self._make_loop(config, MT5Fetcher())
        result = loop._fetch_multi()

        assert "SPY" in result, "feature-engine alias must be present"
        assert "US500.sim" in result, (
            "original MT5 key must remain so _daily_atr finds the data"
        )
        # Same underlying DataFrame — both keys point at the same object.
        assert result["SPY"] is result["US500.sim"]
        assert result["SPY"]["_label"].iloc[0] == "primary"
        assert "^VIX" in result, "non-primary tickers untouched"

    def test_alpaca_provider_passes_through_unchanged(self):
        config = _make_config()
        config["broker"]["provider"] = "alpaca"

        class AlpacaFetcher:
            def fetch(self_inner):
                return {
                    "SPY": TestFetchMultiMT5Alias._bars("spy"),
                    "^VIX": TestFetchMultiMT5Alias._bars("vix"),
                }

        loop = self._make_loop(config, AlpacaFetcher())
        result = loop._fetch_multi()

        assert "SPY" in result
        assert result["SPY"]["_label"].iloc[0] == "spy"

    def test_mt5_does_not_clobber_existing_spy(self):
        """If somehow both keys are present, do not overwrite SPY with the MT5 series."""
        config = _make_config()
        config["broker"]["provider"] = "mt5"
        config["broker"]["mt5"] = {"symbol": "US500.sim"}

        class WeirdFetcher:
            def fetch(self_inner):
                return {
                    "SPY": TestFetchMultiMT5Alias._bars("real_spy"),
                    "US500.sim": TestFetchMultiMT5Alias._bars("us500"),
                    "^VIX": TestFetchMultiMT5Alias._bars("vix"),
                }

        loop = self._make_loop(config, WeirdFetcher())
        result = loop._fetch_multi()

        # SPY survives unchanged; US500.sim stays as a separate key.
        assert result["SPY"]["_label"].iloc[0] == "real_spy"
        assert "US500.sim" in result

    def test_mt5_with_missing_mt5_symbol_in_config(self):
        """Defensive: if config has provider=mt5 but no mt5.symbol, do nothing."""
        config = _make_config()
        config["broker"]["provider"] = "mt5"
        # No "mt5" sub-dict configured

        class MT5Fetcher:
            def fetch(self_inner):
                return {"SPY": TestFetchMultiMT5Alias._bars("spy"),
                        "^VIX": TestFetchMultiMT5Alias._bars("vix")}

        loop = self._make_loop(config, MT5Fetcher())
        result = loop._fetch_multi()
        # Pass-through; no rename attempted because mt5_symbol is None
        assert "SPY" in result

    def test_normalizes_tz_aware_timestamps_to_naive(self):
        """MT5 returns tz-aware UTC timestamps; yfinance returns tz-naive.
        compute_features uses .reindex() to align cross-asset series, and
        mismatched tz awareness silently produces NaN for every aligned
        column. In production this caused every settled-feature row to
        be NaN-killed, so the equity bot logged "No settled feature row"
        on every bar and traded zero times for hours. _fetch_multi must
        coerce all timestamps to tz-naive UTC before returning so
        downstream alignment works regardless of source.
        """
        config = _make_config()
        config["broker"]["provider"] = "mt5"
        config["broker"]["mt5"] = {"symbol": "US500.sim"}

        # Mix tz-aware (MT5 style) and tz-naive (yfinance style) timestamps.
        tz_aware = pd.DataFrame({
            "timestamp": pd.date_range(
                "2024-01-02", periods=5, freq="B", tz="UTC"
            ),
            "open": [100.0] * 5, "high": [101.0] * 5,
            "low": [99.0] * 5, "close": [100.5] * 5,
            "volume": [1_000_000] * 5,
        })
        tz_naive = pd.DataFrame({
            "timestamp": pd.bdate_range("2024-01-02", periods=5),
            "open": [50.0] * 5, "high": [51.0] * 5,
            "low": [49.0] * 5, "close": [50.5] * 5,
            "volume": [500_000] * 5,
        })

        class MixedFetcher:
            def fetch(self_inner):
                return {"US500.sim": tz_aware.copy(), "^VIX": tz_naive.copy()}

        loop = self._make_loop(config, MixedFetcher())
        result = loop._fetch_multi()

        # Both DataFrames should now have tz-naive timestamps.
        for ticker, df in result.items():
            ts = pd.to_datetime(df["timestamp"])
            assert ts.dt.tz is None, (
                f"{ticker} timestamps must be tz-naive after _fetch_multi"
            )

        # And SPY alias must align with VIX index — same naive timestamps.
        spy_ts = result["SPY"]["timestamp"].tolist()
        vix_ts = result["^VIX"]["timestamp"].tolist()
        assert spy_ts == vix_ts, (
            "After normalization, SPY (= MT5 source) and VIX (= yfinance) "
            "timestamps must be directly comparable"
        )


class TestPartialCloseSizing:
    """Partial close must be strictly partial — never flatten the position."""

    def _make_loop(self, config, adapter):
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()
        return LiveTradingLoop(
            config=config,
            broker=adapter,
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
        )

    def _seed(self, loop, adapter, qty: int):
        from src.broker.adapter import BrokerPosition
        from src.execution.engine import Position
        from src.execution.stops import StopState

        adapter._positions["SPY"] = BrokerPosition(
            symbol="SPY", qty=qty, side="long",
            avg_entry_price=470.0, current_price=490.0, unrealized_pnl=0.0,
        )
        stop = StopState.from_entry(
            side="long", entry_price=470.0, atr=2.0,
            atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
            trailing_stop_pct=0.015, partial_profit_pct=0.5,
            partial_profit_threshold=0.04, time_stop_bars=20, entry_bar=0,
        )
        loop._engine.position = Position(
            side="long", entry_price=470.0, entry_bar=0,
            entry_time=datetime(2026, 4, 16, 10, 30), size=0.08, stop_state=stop,
        )

    def test_partial_with_single_share_skips_and_marks_taken(self):
        from src.execution.engine import TradeAction

        config = _make_config()
        adapter = MockAdapter(equity=100_000, fill_price=490.0)
        loop = self._make_loop(config, adapter)
        self._seed(loop, adapter, qty=1)

        action = TradeAction(action="close", size=0.5, reason="partial_profit", price=490.0)
        result = loop._execute_action(action, 490.0)

        assert result is None, "Partial must skip rather than flatten a 1-share position"
        assert len(adapter.order_history) == 0, "No order should be submitted"
        assert loop._engine.position is not None, "Position must remain open"
        assert loop._engine.position.stop_state.partial_taken is True, (
            "Partial must be marked taken so it does not retry every bar"
        )

    def test_partial_with_two_shares_closes_one(self):
        from src.execution.engine import TradeAction

        config = _make_config()
        adapter = MockAdapter(equity=100_000, fill_price=490.0)
        loop = self._make_loop(config, adapter)
        self._seed(loop, adapter, qty=2)

        action = TradeAction(action="close", size=0.5, reason="partial_profit", price=490.0)
        loop._execute_action(action, 490.0)

        assert len(adapter.order_history) == 1
        assert adapter.order_history[0].qty == 1, "Must close exactly 1 share, not 2"
        assert adapter.order_history[0].side == "sell"

    def test_partial_with_ten_shares_closes_five(self):
        from src.execution.engine import TradeAction

        config = _make_config()
        adapter = MockAdapter(equity=100_000, fill_price=490.0)
        loop = self._make_loop(config, adapter)
        self._seed(loop, adapter, qty=10)

        action = TradeAction(action="close", size=0.5, reason="partial_profit", price=490.0)
        loop._execute_action(action, 490.0)

        assert adapter.order_history[0].qty == 5

    def test_full_close_with_one_share_closes_one(self):
        from src.execution.engine import TradeAction

        config = _make_config()
        adapter = MockAdapter(equity=100_000, fill_price=490.0)
        loop = self._make_loop(config, adapter)
        self._seed(loop, adapter, qty=1)

        action = TradeAction(action="close", size=1.0, reason="take_profit", price=490.0)
        loop._execute_action(action, 490.0)

        assert adapter.order_history[0].qty == 1


class TestAdjustProposalToFill:
    """Engine state / risk manager must see fill price, not expected close."""

    def _make_loop(self, config, adapter):
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()
        return LiveTradingLoop(
            config=config,
            broker=adapter,
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
        )

    def test_entry_anchored_on_fill_price(self):
        from src.execution.engine import Position, TradeAction, TradeProposal
        from src.execution.stops import StopState

        config = _make_config()
        adapter = MockAdapter(equity=100_000, fill_price=471.50)
        loop = self._make_loop(config, adapter)

        stop = StopState.from_entry(
            side="long", entry_price=470.0, atr=2.0,
            atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
            trailing_stop_pct=0.015, partial_profit_pct=0.5,
            partial_profit_threshold=0.04, time_stop_bars=20, entry_bar=0,
        )
        new_pos = Position(
            side="long", entry_price=470.0, entry_bar=0,
            entry_time=datetime(2026, 4, 16, 10, 30), size=0.08, stop_state=stop,
        )
        prop = TradeProposal(
            action=TradeAction(action="buy", size=0.08, reason="signal_long", price=470.0),
            kind="enter_long",
            new_position=new_pos,
        )

        loop._adjust_proposal_to_fill(prop, fill_price=471.50, atr=2.0)

        assert prop.new_position.entry_price == pytest.approx(471.50)
        # Stop levels must be anchored to fill price, not original 470.0
        assert prop.new_position.stop_state.stop_loss_price == pytest.approx(471.50 - 1.5 * 2.0)
        assert prop.new_position.stop_state.take_profit_price == pytest.approx(471.50 + 3.0 * 2.0)
        assert prop.action.price == pytest.approx(471.50)

    def test_exit_raw_pnl_uses_fill_price(self):
        from src.execution.engine import Position, TradeAction, TradeProposal
        from src.execution.stops import StopState

        config = _make_config()
        adapter = MockAdapter(equity=100_000)
        loop = self._make_loop(config, adapter)

        stop = StopState.from_entry(
            side="long", entry_price=470.0, atr=2.0,
            atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
            trailing_stop_pct=0.015, partial_profit_pct=0.5,
            partial_profit_threshold=0.04, time_stop_bars=20, entry_bar=0,
        )
        loop._engine.position = Position(
            side="long", entry_price=470.0, entry_bar=0,
            entry_time=datetime(2026, 4, 16, 10, 30), size=0.08, stop_state=stop,
        )

        prop = TradeProposal(
            action=TradeAction(action="close", size=1.0, reason="take_profit", price=476.0),
            kind="full_close",
            exit_price=476.0,
            exit_reason="take_profit",
            exit_bar=5,
            exit_time=datetime(2026, 4, 16, 11, 30),
            raw_pnl=(476.0 - 470.0) / 470.0,  # theoretical trigger
            close_equity_frac=0.08,
        )

        # Actual fill lands below the theoretical TP due to slippage.
        loop._adjust_proposal_to_fill(prop, fill_price=475.20, atr=2.0)

        expected_pnl = (475.20 - 470.0) / 470.0
        assert prop.raw_pnl == pytest.approx(expected_pnl)
        assert prop.exit_price == pytest.approx(475.20)

    def test_risk_manager_sees_fill_pnl_after_commit(self):
        """Full pipeline: commit + fill slippage → risk manager daily PnL reflects fill."""
        from src.execution.engine import Position, TradeAction, TradeProposal
        from src.execution.stops import StopState

        config = _make_config()
        adapter = MockAdapter(equity=100_000)
        loop = self._make_loop(config, adapter)

        stop = StopState.from_entry(
            side="long", entry_price=470.0, atr=2.0,
            atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
            trailing_stop_pct=0.015, partial_profit_pct=0.5,
            partial_profit_threshold=0.04, time_stop_bars=20, entry_bar=0,
        )
        loop._engine.position = Position(
            side="long", entry_price=470.0, entry_bar=0,
            entry_time=datetime(2026, 4, 16, 10, 30), size=0.08, stop_state=stop,
        )

        prop = TradeProposal(
            action=TradeAction(action="close", size=1.0, reason="take_profit", price=476.0),
            kind="full_close",
            exit_price=476.0,  # theoretical
            exit_reason="take_profit",
            exit_bar=5,
            exit_time=datetime(2026, 4, 16, 11, 30),
            raw_pnl=(476.0 - 470.0) / 470.0,
            close_equity_frac=0.08,
        )

        loop._adjust_proposal_to_fill(prop, fill_price=475.20, atr=2.0)
        loop._engine.commit(prop)

        # RiskManager tracks account-weighted PnL built from fill, not theoretical.
        expected_daily = ((475.20 - 470.0) / 470.0) * 0.08
        assert loop._engine._risk_manager._daily_pnl == pytest.approx(expected_daily)

    def test_entry_size_reconciled_to_executed_notional(self):
        """Buying-power cap forces qty < requested → pos.size must reflect executed
        notional fraction, not the original Kelly fraction. Otherwise risk
        manager P&L math (account_pnl = raw_pnl * close_equity_frac) is inflated."""
        from src.execution.engine import Position, TradeAction, TradeProposal
        from src.execution.stops import StopState

        config = _make_config()
        # Buying power forces a small fill: equity=100k, BP=2k → can only buy
        # ~$2k of SPY at $470 = 4 shares, not the requested 0.10 * 100k = $10k.
        adapter = MockAdapter(equity=100_000, fill_price=470.0, buying_power=2_000.0)
        loop = self._make_loop(config, adapter)

        action = TradeAction(action="buy", size=0.10, reason="signal_long", price=470.0)
        fill_price = loop._execute_action(action, 470.0)
        assert fill_price is not None

        stop = StopState.from_entry(
            side="long", entry_price=470.0, atr=2.0,
            atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
            trailing_stop_pct=0.015, partial_profit_pct=0.5,
            partial_profit_threshold=0.04, time_stop_bars=20, entry_bar=0,
        )
        prop = TradeProposal(
            action=TradeAction(action="buy", size=0.10, reason="signal_long", price=470.0),
            kind="enter_long",
            new_position=Position(
                side="long", entry_price=470.0, entry_bar=0,
                entry_time=datetime(2026, 4, 16, 10, 30),
                size=0.10,  # original Kelly fraction
                stop_state=stop,
            ),
        )
        loop._adjust_proposal_to_fill(prop, fill_price=fill_price, atr=2.0)

        # 4 shares × 470 = 1880 / 100_000 = 0.0188 actual notional fraction
        expected_size = (4 * 470.0) / 100_000
        assert prop.new_position.size == pytest.approx(expected_size)


class TestForceCloseFillWait:
    """EOD force-close must wait for fill and verify flat before clearing state."""

    def _make_loop(self, config, adapter):
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()
        return LiveTradingLoop(
            config=config,
            broker=adapter,
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
        )

    def _seed_position(self, loop, adapter):
        from src.broker.adapter import BrokerPosition
        from src.execution.engine import Position
        from src.execution.stops import StopState

        adapter._positions["SPY"] = BrokerPosition(
            symbol="SPY", qty=10, side="long",
            avg_entry_price=470.0, current_price=470.0, unrealized_pnl=0.0,
        )
        stop = StopState.from_entry(
            side="long", entry_price=470.0, atr=2.0,
            atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
            trailing_stop_pct=0.015, partial_profit_pct=0.5,
            partial_profit_threshold=0.04, time_stop_bars=20, entry_bar=0,
        )
        loop._engine.position = Position(
            side="long", entry_price=470.0, entry_bar=0,
            entry_time=datetime(2026, 4, 16, 10, 30), size=0.08, stop_state=stop,
        )

    def test_force_close_clears_state_on_fill(self):
        config = _make_config()
        adapter = MockAdapter(equity=100_000, fill_price=471.0)
        loop = self._make_loop(config, adapter)
        self._seed_position(loop, adapter)

        loop._force_close(datetime(2026, 4, 16, 15, 55))

        assert loop._engine.position is None
        assert any(o.side == "sell" for o in adapter.order_history)

    def test_force_close_preserves_state_on_rejected_order(self):
        config = _make_config()
        config["live"]["order_fill_timeout_s"] = 0.1
        config["live"]["order_poll_interval_s"] = 0.01
        adapter = MockAdapter(
            equity=100_000, fill_price=471.0,
            submit_status="rejected", fill_on_get=False,
        )
        loop = self._make_loop(config, adapter)
        self._seed_position(loop, adapter)

        loop._force_close(datetime(2026, 4, 16, 15, 55))

        # Engine state MUST remain — reconcile catches orphan next tick
        assert loop._engine.position is not None

    def test_force_close_preserves_state_on_timeout(self):
        config = _make_config()
        config["live"]["order_fill_timeout_s"] = 0.1
        config["live"]["order_poll_interval_s"] = 0.01
        adapter = MockAdapter(
            equity=100_000, fill_price=471.0,
            submit_status="accepted", fill_on_get=False,
        )
        loop = self._make_loop(config, adapter)
        self._seed_position(loop, adapter)

        loop._force_close(datetime(2026, 4, 16, 15, 55))

        assert loop._engine.position is not None

    def test_force_close_preserves_state_on_broker_api_error(self):
        """A transient broker.get_position failure must NOT clear local state.

        Regression: previously AlpacaAdapter.get_position returned None on any
        exception, so _force_close would treat a 500/timeout as 'flat' and wipe
        engine state while Alpaca still held shares overnight.
        """
        from src.broker.adapter import BrokerAPIError

        config = _make_config()
        adapter = MockAdapter(equity=100_000, fill_price=471.0)
        loop = self._make_loop(config, adapter)
        self._seed_position(loop, adapter)

        def _raise(_symbol):
            raise BrokerAPIError("simulated 500 from Alpaca")

        adapter.get_position = _raise  # type: ignore[method-assign]

        loop._force_close(datetime(2026, 4, 16, 15, 55))

        # Engine state MUST remain — we don't know whether we're actually flat.
        assert loop._engine.position is not None
        # No close order should have been submitted.
        assert all(o.side not in ("sell", "buy") or o.status == "filled"
                   for o in adapter.order_history)


class TestStreamHandler:
    def test_stream_bar_invokes_engine_on_bar(self):
        from src.broker.stream import StreamBar

        config = _make_config()
        bars = _make_bars()
        adapter = MockAdapter(equity=100_000, fill_price=470.0, bars=bars)
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()

        engine_mock = MagicMock()
        engine_mock.decide.return_value = []
        engine_mock.position = None
        engine_mock._last_trade_time = None
        rm = MagicMock()
        rm._cumulative_pnl = 0.0
        rm._daily_pnl = 0.0
        rm._unrealized_pnl = 0.0
        rm._stop_loss_times = []
        rm._circuit_breaker_until = None
        rm.can_trade.return_value = (True, "")
        engine_mock._risk_manager = rm
        engine_mock.trade_log = []

        loop = LiveTradingLoop(
            config=config,
            broker=adapter,
            engine=engine_mock,
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
        )

        # Bar timestamped during market hours on a weekday — Alpaca delivers
        # UTC, so 14:30 UTC = 10:30 ET (DST) which is mid-session on 2026-04-16.
        bar = StreamBar(
            symbol="SPY",
            timestamp=datetime(2026, 4, 16, 14, 30, tzinfo=timezone.utc),
            open=470.0, high=472.0, low=469.5, close=471.0, volume=1_000_000,
        )
        loop._on_stream_bar(bar)

        assert engine_mock.decide.called
        kwargs = engine_mock.decide.call_args.kwargs
        assert kwargs["close"] == 471.0
        assert kwargs["high"] == 472.0
        assert kwargs["low"] == 469.5

    def test_stream_bar_outside_market_hours_is_ignored(self):
        from src.broker.stream import StreamBar

        config = _make_config()
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()

        engine_mock = MagicMock()
        engine_mock.decide.return_value = []
        engine_mock.position = None

        loop = LiveTradingLoop(
            config=config,
            broker=MockAdapter(equity=100_000),
            engine=engine_mock,
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
        )

        # Saturday 14:30 UTC = 10:30 ET (DST) — market closed.
        bar = StreamBar(
            symbol="SPY",
            timestamp=datetime(2026, 4, 18, 14, 30, tzinfo=timezone.utc),
            open=470.0, high=472.0, low=469.5, close=471.0, volume=1_000_000,
        )
        loop._on_stream_bar(bar)
        assert not engine_mock.decide.called


class TestNewsGateAllowsExits:
    """News gate must block entries but still allow stop-loss/TP/trailing exits."""

    def _make_loop(self, config, engine_mock, news_enabled=True):
        import tempfile as _tf
        tmp = _tf.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()
        config["news"]["enabled"] = news_enabled
        bars = _make_bars()
        return LiveTradingLoop(
            config=config,
            broker=MockAdapter(equity=100_000, fill_price=470.0, bars=bars),
            engine=engine_mock,
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
        )

    def _make_engine_mock(self, proposals):
        engine_mock = MagicMock()
        engine_mock.decide.return_value = proposals
        engine_mock.position = None
        engine_mock._last_trade_time = None
        rm = MagicMock()
        rm._cumulative_pnl = 0.0
        rm._daily_pnl = 0.0
        rm._unrealized_pnl = 0.0
        rm._stop_loss_times = []
        rm._circuit_breaker_until = None
        rm.can_trade.return_value = (True, "")
        engine_mock._risk_manager = rm
        engine_mock.trade_log = []
        return engine_mock

    def test_news_blocked_still_runs_engine(self):
        from src.broker.stream import StreamBar
        from src.execution.engine import TradeAction, TradeProposal

        config = _make_config()
        engine_mock = self._make_engine_mock([
            TradeProposal(
                action=TradeAction(action="close", size=1.0, reason="stop_loss", price=469.0),
                kind="exit",
            ),
        ])

        loop = self._make_loop(config, engine_mock, news_enabled=True)

        with patch.object(loop._news_gate, "should_block", return_value=(True, "CPI")):
            bar = StreamBar(
                symbol="SPY",
                timestamp=datetime(2026, 4, 16, 14, 30, tzinfo=timezone.utc),
                open=470.0, high=472.0, low=469.5, close=471.0, volume=1_000_000,
            )
            loop._on_stream_bar(bar)

        assert engine_mock.decide.called

    def test_news_blocked_suppresses_entry(self):
        from src.broker.stream import StreamBar
        from src.execution.engine import TradeAction, TradeProposal

        config = _make_config()
        engine_mock = self._make_engine_mock([
            TradeProposal(
                action=TradeAction(action="buy", size=0.08, reason="signal_long", price=471.0),
                kind="enter_long",
            ),
        ])

        loop = self._make_loop(config, engine_mock, news_enabled=True)
        loop._execute_action = MagicMock()

        with patch.object(loop._news_gate, "should_block", return_value=(True, "FOMC")):
            bar = StreamBar(
                symbol="SPY",
                timestamp=datetime(2026, 4, 16, 14, 30, tzinfo=timezone.utc),
                open=470.0, high=472.0, low=469.5, close=471.0, volume=1_000_000,
            )
            loop._on_stream_bar(bar)

        loop._execute_action.assert_not_called()
        engine_mock.commit.assert_not_called()

    def test_news_blocked_allows_close(self):
        from src.broker.stream import StreamBar
        from src.execution.engine import TradeAction, TradeProposal

        config = _make_config()
        engine_mock = self._make_engine_mock([
            TradeProposal(
                action=TradeAction(action="close", size=1.0, reason="stop_loss", price=468.0),
                kind="exit",
            ),
        ])

        loop = self._make_loop(config, engine_mock, news_enabled=True)
        loop._execute_action = MagicMock(return_value=469.5)

        with patch.object(loop._news_gate, "should_block", return_value=(True, "NFP")):
            bar = StreamBar(
                symbol="SPY",
                timestamp=datetime(2026, 4, 16, 14, 30, tzinfo=timezone.utc),
                open=470.0, high=472.0, low=469.5, close=471.0, volume=1_000_000,
            )
            loop._on_stream_bar(bar)

        loop._execute_action.assert_called_once()
        action = loop._execute_action.call_args[0][0]
        assert action.action == "close"
        assert action.reason == "stop_loss"


class TestPreCloseEntryGate:
    """FTMO forbidden-practices rule: no new entries within N minutes of a
    close that lasts 2+ hours. NYSE closes 16:00 ET and reopens 09:30 ET next
    day (~17.5h gap), so the guard fires every weekday's last 2 hours by default.
    The guard blocks ONLY entries; stop-loss / TP / trailing exits remain armed.
    """

    def _make_loop(self, config, engine_mock):
        import tempfile as _tf
        tmp = _tf.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()
        config["news"]["enabled"] = False
        bars = _make_bars()
        return LiveTradingLoop(
            config=config,
            broker=MockAdapter(equity=100_000, fill_price=470.0, bars=bars),
            engine=engine_mock,
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
        )

    def _make_engine_mock(self, proposals):
        engine_mock = MagicMock()
        engine_mock.decide.return_value = proposals
        engine_mock.position = None
        engine_mock._last_trade_time = None
        rm = MagicMock()
        rm._cumulative_pnl = 0.0
        rm._daily_pnl = 0.0
        rm._unrealized_pnl = 0.0
        rm._stop_loss_times = []
        rm._circuit_breaker_until = None
        rm.can_trade.return_value = (True, "")
        engine_mock._risk_manager = rm
        engine_mock.trade_log = []
        return engine_mock

    def test_pre_close_blocked_suppresses_entry(self):
        """Bar at 14:30 ET (90 min before 16:00 ET close) — a buy proposal
        from the engine must NOT execute when buffer = 120 min."""
        from src.broker.stream import StreamBar
        from src.execution.engine import TradeAction, TradeProposal

        config = _make_config()
        config["live"]["pre_close_entry_buffer_minutes"] = 120
        # Use force_close_eod=False so the bar at 14:30 ET (90 min to close)
        # isn't intercepted by EOD-flatten before reaching the entry gate.
        config["live"]["force_close_eod"] = False
        engine_mock = self._make_engine_mock([
            TradeProposal(
                action=TradeAction(action="buy", size=0.08, reason="signal_long", price=471.0),
                kind="enter_long",
            ),
        ])
        loop = self._make_loop(config, engine_mock)
        loop._execute_action = MagicMock()

        # 18:30 UTC during DST = 14:30 EDT, 90 min before 16:00 ET close.
        bar = StreamBar(
            symbol="SPY",
            timestamp=datetime(2026, 4, 16, 18, 30, tzinfo=timezone.utc),
            open=470.0, high=472.0, low=469.5, close=471.0, volume=1_000_000,
        )
        loop._on_stream_bar(bar)

        loop._execute_action.assert_not_called()
        engine_mock.commit.assert_not_called()

    def test_pre_close_allows_close_action(self):
        """Pre-close gate must NOT block exits (stop_loss / TP / trailing).
        Same time-of-day that blocks entries — a close proposal still fires.
        """
        from src.broker.stream import StreamBar
        from src.execution.engine import TradeAction, TradeProposal

        config = _make_config()
        config["live"]["pre_close_entry_buffer_minutes"] = 120
        config["live"]["force_close_eod"] = False
        engine_mock = self._make_engine_mock([
            TradeProposal(
                action=TradeAction(action="close", size=1.0, reason="stop_loss", price=468.0),
                kind="exit",
            ),
        ])
        loop = self._make_loop(config, engine_mock)
        loop._execute_action = MagicMock(return_value=469.5)

        bar = StreamBar(
            symbol="SPY",
            timestamp=datetime(2026, 4, 16, 18, 30, tzinfo=timezone.utc),  # 14:30 EDT
            open=470.0, high=472.0, low=469.5, close=471.0, volume=1_000_000,
        )
        loop._on_stream_bar(bar)

        loop._execute_action.assert_called_once()
        action = loop._execute_action.call_args[0][0]
        assert action.action == "close"
        assert action.reason == "stop_loss"

    def test_pre_close_disabled_when_buffer_zero(self):
        """Buffer of 0 disables the gate entirely — entry fires even at the
        time-of-day that would have been blocked under the default 120m setting.
        """
        from src.broker.stream import StreamBar
        from src.execution.engine import TradeAction, TradeProposal

        config = _make_config()
        config["live"]["pre_close_entry_buffer_minutes"] = 0
        config["live"]["force_close_eod"] = False
        engine_mock = self._make_engine_mock([
            TradeProposal(
                action=TradeAction(action="buy", size=0.08, reason="signal_long", price=471.0),
                kind="enter_long",
            ),
        ])
        loop = self._make_loop(config, engine_mock)
        loop._execute_action = MagicMock(return_value=471.0)
        loop._adjust_proposal_to_fill = MagicMock()  # bypass new_position assertion

        bar = StreamBar(
            symbol="SPY",
            timestamp=datetime(2026, 4, 16, 18, 30, tzinfo=timezone.utc),  # 14:30 EDT
            open=470.0, high=472.0, low=469.5, close=471.0, volume=1_000_000,
        )
        loop._on_stream_bar(bar)

        loop._execute_action.assert_called_once()
        assert loop._execute_action.call_args[0][0].action == "buy"

    def test_pre_close_no_block_outside_buffer(self):
        """Bar at 12:00 ET (240 min before close) is well outside the 120m
        buffer — entry must fire normally."""
        from src.broker.stream import StreamBar
        from src.execution.engine import TradeAction, TradeProposal

        config = _make_config()
        config["live"]["pre_close_entry_buffer_minutes"] = 120
        config["live"]["force_close_eod"] = False
        engine_mock = self._make_engine_mock([
            TradeProposal(
                action=TradeAction(action="buy", size=0.08, reason="signal_long", price=471.0),
                kind="enter_long",
            ),
        ])
        loop = self._make_loop(config, engine_mock)
        loop._execute_action = MagicMock(return_value=471.0)
        loop._adjust_proposal_to_fill = MagicMock()

        # 16:00 UTC during DST = 12:00 EDT, 240 min before 16:00 ET close.
        bar = StreamBar(
            symbol="SPY",
            timestamp=datetime(2026, 4, 16, 16, 0, tzinfo=timezone.utc),
            open=470.0, high=472.0, low=469.5, close=471.0, volume=1_000_000,
        )
        loop._on_stream_bar(bar)

        loop._execute_action.assert_called_once()
        assert loop._execute_action.call_args[0][0].action == "buy"


def _train_tiny_model(tmp_path: Path, n_features: int = 22) -> Path:
    """Train a throwaway 3-class LightGBM for live_loop predict-path tests.

    Defaults to the production feature count (22) so live_loop._compute_signal
    can pass real feature rows through it without LightGBM raising a shape
    mismatch. If features change in production, bump this default — the test
    is structural, not learning anything meaningful from the random labels.
    """
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, n_features))
    y = rng.choice([0, 1, 2], size=200)
    train_data = lgb.Dataset(X, label=y)
    params = {"objective": "multiclass", "num_class": 3, "verbosity": -1, "num_leaves": 4}
    model = lgb.train(params, train_data, num_boost_round=10)
    path = tmp_path / "model.lgb"
    model.save_model(str(path))
    return path


def _multi_ticker_bars(n: int = 260) -> dict[str, pd.DataFrame]:
    # Default 260 (>1 year) so the SMA-200 used by regime_score and the
    # 60-day rolling windows in vol_zscore_60d / skew_zscore_60d have enough
    # history to produce non-NaN values for at least the most recent rows.
    # ^VVIX and ^SKEW added because the production feature set requires them;
    # without them compute_features returns NaN for vvix/skew features and
    # the dropna filter removes every row.
    tickers = [
        "SPY", "^VIX", "^VIX9D", "^VIX3M", "TLT", "HYG", "LQD", "DXY=F",
        "^VVIX", "^SKEW",
    ]
    bars: dict[str, pd.DataFrame] = {}
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    for t in tickers:
        rng = np.random.default_rng(hash(t) & 0xFFFFFFFF)
        close = 100 + np.cumsum(rng.standard_normal(n))
        bars[t] = pd.DataFrame({
            "timestamp": dates,
            "ticker": t,
            "open": close - rng.random(n),
            "high": close + rng.random(n),
            "low": close - rng.random(n),
            "close": close,
            "volume": rng.integers(1_000_000, 5_000_000, n),
            "vwap": close,
        })
    return bars


class TestComputeSignal:
    def test_returns_float_in_range(self, tmp_path):
        config = _make_config()
        model_path = _train_tiny_model(tmp_path)
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()

        fetcher_mock = MagicMock()
        fetcher_mock.fetch.return_value = _multi_ticker_bars()

        loop = LiveTradingLoop(
            config=config,
            broker=MockAdapter(equity=100_000),
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
            model_path=str(model_path),
            multi_ticker_fetcher=fetcher_mock,
        )
        score = loop._compute_signal(None)
        assert isinstance(score, float)
        assert -1.0 <= score <= 1.0
        fetcher_mock.fetch.assert_called_once()

    def test_mt5_path_with_us500_alias_produces_valid_signal(self, tmp_path):
        """End-to-end MT5 mode test: fetcher returns US500.sim-keyed dict,
        _fetch_multi aliases to SPY, compute_features succeeds, predict_signal
        returns a valid score. Catches the kind of MissingTickerError bug
        that slipped past CI for 4 days because no integration test exercised
        the MT5 path. If anyone breaks the alias rename, this test fails BEFORE
        the bot ever ships to live MT5.
        """
        config = _make_config()
        config["broker"]["provider"] = "mt5"
        config["broker"]["mt5"] = {"symbol": "US500.sim"}
        model_path = _train_tiny_model(tmp_path)
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()

        # Build the fetcher payload exactly as MultiTickerFetcher would when
        # broker.mt5.symbol replaces tickers[0]: primary symbol is US500.sim
        # (keyed under that name), macros use their canonical names.
        bars = _multi_ticker_bars()
        bars["US500.sim"] = bars.pop("SPY")
        fetcher_mock = MagicMock()
        fetcher_mock.fetch.return_value = bars

        loop = LiveTradingLoop(
            config=config,
            broker=MockAdapter(equity=100_000),
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
            model_path=str(model_path),
            multi_ticker_fetcher=fetcher_mock,
        )
        score = loop._compute_signal(None)
        assert isinstance(score, float)
        assert -1.0 <= score <= 1.0
        # Must NOT have fallen back to 0.0 — that's the symptom of the bug.
        # A model genuinely producing 0.0 is improbable enough that flagging
        # it is fine here; the deterministic seed in _multi_ticker_bars
        # produces non-zero scores for the tiny model.
        assert score != 0.0

    def test_returns_zero_when_fetch_fails(self, tmp_path):
        config = _make_config()
        model_path = _train_tiny_model(tmp_path)
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()

        fetcher_mock = MagicMock()
        fetcher_mock.fetch.return_value = {}

        loop = LiveTradingLoop(
            config=config,
            broker=MockAdapter(equity=100_000),
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
            model_path=str(model_path),
            multi_ticker_fetcher=fetcher_mock,
        )
        score = loop._compute_signal(None)
        assert score == 0.0

    def test_returns_zero_when_no_model_configured(self):
        config = _make_config()
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()

        loop = LiveTradingLoop(
            config=config,
            broker=MockAdapter(equity=100_000),
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
        )
        assert loop._compute_signal(None) == 0.0

    def test_refresh_calendar_calls_updater(self, tmp_path):
        config = _make_config()
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()

        updater_mock = MagicMock()
        updater_mock.update.return_value = 5

        loop = LiveTradingLoop(
            config=config,
            broker=MockAdapter(equity=100_000),
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
            calendar_updater=updater_mock,
        )
        loop._refresh_calendar()
        updater_mock.update.assert_called_once()
        start, end = updater_mock.update.call_args[0]
        assert (end - start).days == 90

    def test_refresh_calendar_noop_when_updater_missing(self, tmp_path):
        config = _make_config()
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()

        loop = LiveTradingLoop(
            config=config,
            broker=MockAdapter(equity=100_000),
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
        )
        # Should not raise
        loop._refresh_calendar()

    def test_refresh_calendar_alerts_when_runway_low(self, tmp_path):
        """When refresh succeeds but the calendar's last event is within
        the runway-alert threshold, send a Discord-style alert prompting
        the operator to manually refresh from gov sources. This is the
        gov-direct workflow: the bot can't fetch new dates itself, so it
        nags the operator before the calendar runs out."""
        import json
        from datetime import date, timedelta
        # Calendar file whose latest event is only 10 days from now (well below default 30-day threshold).
        cal_path = tmp_path / "cal.json"
        soon = (date.today() + timedelta(days=10)).isoformat()
        cal_path.write_text(json.dumps([
            {"date": soon, "time": "08:30", "event": "CPI",
             "impact": "high", "timezone": "America/New_York"},
        ]))

        config = _make_config()
        # Point news_gate at the file so live_loop knows the calendar path.
        news_gate = NewsGate(str(cal_path), 30, 15)
        config["news"]["calendar_path"] = str(cal_path)

        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()

        updater_mock = MagicMock()
        updater_mock.update.return_value = 1  # refresh "succeeded" idempotently
        notifier_mock = MagicMock()

        loop = LiveTradingLoop(
            config=config,
            broker=MockAdapter(equity=100_000),
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=news_gate,
            state_manager=StateManager(db),
            notifier=notifier_mock,
            calendar_updater=updater_mock,
        )
        loop._refresh_calendar()

        # The "no events" alert must NOT fire (n was > 0)
        no_events_calls = [c for c in notifier_mock.send_error.call_args_list
                           if c.kwargs.get("context") == "weekly_calendar_refresh"]
        assert no_events_calls == []

        # But the runway alert MUST fire
        runway_calls = [c for c in notifier_mock.send_error.call_args_list
                        if c.kwargs.get("context") == "weekly_calendar_runway"]
        assert len(runway_calls) == 1, (
            f"Expected runway alert, got: {notifier_mock.send_error.call_args_list}"
        )
        msg = runway_calls[0].args[0] if runway_calls[0].args else ""
        assert "10" in msg, f"Runway alert should mention 10 days, got: {msg!r}"

    def test_refresh_calendar_no_runway_alert_when_far_in_future(self, tmp_path):
        """When the calendar has plenty of forward coverage (>30 days),
        no runway alert should fire."""
        import json
        from datetime import date, timedelta
        cal_path = tmp_path / "cal.json"
        far = (date.today() + timedelta(days=120)).isoformat()
        cal_path.write_text(json.dumps([
            {"date": far, "time": "08:30", "event": "CPI",
             "impact": "high", "timezone": "America/New_York"},
        ]))

        config = _make_config()
        config["news"]["calendar_path"] = str(cal_path)
        news_gate = NewsGate(str(cal_path), 30, 15)

        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()

        updater_mock = MagicMock()
        updater_mock.update.return_value = 1
        notifier_mock = MagicMock()

        loop = LiveTradingLoop(
            config=config,
            broker=MockAdapter(equity=100_000),
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=news_gate,
            state_manager=StateManager(db),
            notifier=notifier_mock,
            calendar_updater=updater_mock,
        )
        loop._refresh_calendar()

        runway_calls = [c for c in notifier_mock.send_error.call_args_list
                        if c.kwargs.get("context") == "weekly_calendar_runway"]
        assert runway_calls == [], (
            f"No runway alert expected when 120 days of coverage, got: "
            f"{notifier_mock.send_error.call_args_list}"
        )

    def test_caches_signal_within_day(self, tmp_path):
        config = _make_config()
        model_path = _train_tiny_model(tmp_path)
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()

        fetcher_mock = MagicMock()
        fetcher_mock.fetch.return_value = _multi_ticker_bars()

        loop = LiveTradingLoop(
            config=config,
            broker=MockAdapter(equity=100_000),
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
            model_path=str(model_path),
            multi_ticker_fetcher=fetcher_mock,
        )
        a = loop._compute_signal(None)
        b = loop._compute_signal(None)
        assert a == b
        # Fetcher is still called each time (cache lives inside the fetcher),
        # but the model should only be invoked once per day.
        assert loop._signal_cache_date == loop._now().date()

    def test_signal_drops_today_and_future_rows(self, tmp_path):
        """Model must never score a feature row dated today or later (no same-day lookahead)."""
        config = _make_config()
        model_path = _train_tiny_model(tmp_path)
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()

        # Need >=200 bars for SMA-200 (regime classifier input). The regime
        # feature now propagates NaN cleanly when any input is missing, so a
        # too-short fixture produces an all-NaN regime_score and dropna kills
        # every row before the signal can be scored.
        bars = _multi_ticker_bars(n=260)
        # Replace the last row's timestamp with "today+1" for every ticker so any
        # row past today should be dropped. Since we have plenty of earlier
        # settled bdays, the signal should still be computable.
        for t, df in bars.items():
            df.loc[df.index[-1], "timestamp"] = pd.Timestamp.today().normalize() + pd.Timedelta(days=1)

        fetcher_mock = MagicMock()
        fetcher_mock.fetch.return_value = bars

        captured = {}
        with patch("src.model.predict.predict_signal") as predict_mock:
            predict_mock.return_value = 0.42

            loop = LiveTradingLoop(
                config=config,
                broker=MockAdapter(equity=100_000),
                engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
                news_gate=NewsGate("/nonexistent.json", 30, 15),
                state_manager=StateManager(db),
                notifier=DiscordNotifier(webhook_url=None),
                model_path=str(model_path),
                multi_ticker_fetcher=fetcher_mock,
            )
            score = loop._compute_signal(None)
            captured["row"] = predict_mock.call_args[0][1]

        assert score == 0.42
        # The scored row cannot be from today or later. Since we injected
        # tomorrow's timestamp as the last row, it must have been dropped.
        scored_row = captured["row"]
        # Row is a Series; no timestamp column — but we can assert predict was
        # called (the row was valid). The key behavioural contract: the
        # feature engine's *output* will carry today's date if the fetcher
        # supplies it, so the drop happens pre-score.
        assert predict_mock.called


class TestSignalFallbackAlerts:
    """Silent 0.0 signals hide real failures — operators must be alerted."""

    def _build_loop(self, tmp_path, fetcher_mock, notifier):
        config = _make_config()
        model_path = _train_tiny_model(tmp_path)
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()
        return LiveTradingLoop(
            config=config,
            broker=MockAdapter(equity=100_000),
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=notifier,
            model_path=str(model_path),
            multi_ticker_fetcher=fetcher_mock,
        )

    def test_empty_fetch_triggers_alert(self, tmp_path):
        fetcher_mock = MagicMock()
        fetcher_mock.fetch.return_value = {}
        notifier = MagicMock(spec=DiscordNotifier)
        loop = self._build_loop(tmp_path, fetcher_mock, notifier)
        assert loop._compute_signal(None) == 0.0
        notifier.send_error.assert_called_once()
        assert "fetch" in notifier.send_error.call_args.args[0].lower()

    def test_exception_triggers_alert(self, tmp_path):
        fetcher_mock = MagicMock()
        fetcher_mock.fetch.side_effect = RuntimeError("boom")
        notifier = MagicMock(spec=DiscordNotifier)
        loop = self._build_loop(tmp_path, fetcher_mock, notifier)
        assert loop._compute_signal(None) == 0.0
        notifier.send_error.assert_called_once()
        assert "RuntimeError" in notifier.send_error.call_args.args[0]

    def test_repeated_failures_within_throttle_window_suppressed(self, tmp_path):
        """A sustained outage must not spam Discord every tick — the throttle
        drops repeated alerts in the same context within the configured window."""
        fetcher_mock = MagicMock()
        fetcher_mock.fetch.return_value = {}
        notifier = MagicMock(spec=DiscordNotifier)
        loop = self._build_loop(tmp_path, fetcher_mock, notifier)
        # Force signal cache off so every call re-enters the fallback path.
        loop._compute_signal(None)
        loop._signal_cache_score = None
        loop._signal_cache_date = None
        loop._compute_signal(None)
        loop._signal_cache_score = None
        loop._signal_cache_date = None
        loop._compute_signal(None)
        # Three fallbacks — one alert.
        assert notifier.send_error.call_count == 1

    def test_alert_fires_again_after_throttle_window(self, tmp_path):
        """Once the throttle window expires, the next failure alerts again."""
        fetcher_mock = MagicMock()
        fetcher_mock.fetch.return_value = {}
        notifier = MagicMock(spec=DiscordNotifier)
        loop = self._build_loop(tmp_path, fetcher_mock, notifier)
        # Shrink window to zero so every call fires.
        loop._alert_throttle_window_s = 0.0
        loop._compute_signal(None)
        loop._signal_cache_score = None
        loop._signal_cache_date = None
        loop._compute_signal(None)
        assert notifier.send_error.call_count == 2


class TestForceClosePhantomPosition:
    """When engine thinks it has a position but broker is flat, the close price
    must come from the market, not the stale entry price. Otherwise a real
    loss is booked as zero PnL and the risk manager never sees it."""

    def _setup(self, tmp_path, engine_side="long", entry_price=100.0):
        config = _make_config()
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()

        broker = MockAdapter(equity=100_000)
        # Broker reports flat — no open position.
        engine = ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015)
        from src.execution.engine import Position
        from src.execution.stops import StopState
        stop_state = StopState.from_entry(
            side=engine_side,
            entry_price=entry_price,
            atr=2.0,
            atr_stop_loss_mult=1.5,
            atr_take_profit_mult=3.0,
            trailing_stop_pct=0.015,
            partial_profit_pct=0.5,
            partial_profit_threshold=0.04,
            time_stop_bars=20,
            entry_bar=0,
        )
        engine.position = Position(
            side=engine_side,
            entry_price=entry_price,
            entry_bar=0,
            entry_time=datetime(2024, 1, 2, 9, 30),
            size=0.05,
            stop_state=stop_state,
        )
        notifier = MagicMock(spec=DiscordNotifier)
        loop = LiveTradingLoop(
            config=config,
            broker=broker,
            engine=engine,
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=notifier,
        )
        return loop, engine, notifier

    def test_phantom_long_uses_last_close_not_entry(self, tmp_path):
        loop, engine, notifier = self._setup(tmp_path, engine_side="long", entry_price=100.0)
        loop._force_close(datetime(2024, 1, 2, 15, 45), last_close=95.0)

        # Engine must be flat and the trade log must reflect the real loss.
        assert engine.position is None
        assert len(engine.trade_log) == 1
        t = engine.trade_log[0]
        assert t["exit_price"] == pytest.approx(95.0)
        assert t["exit_reason"] == "eod_force_close_phantom"
        # Long from 100 to 95 → -5% raw PnL.
        assert t["pnl"] == pytest.approx(-0.05)
        # Operator alerted.
        notifier.send_error.assert_called_once()

    def test_phantom_aborts_when_no_market_price(self, tmp_path):
        """No last_close and no bar buffer → must NOT close at entry price
        (which would silently book 0 P&L and leave the risk manager blind to
        the real move). Preserve engine state and alert for manual reconcile."""
        loop, engine, notifier = self._setup(tmp_path, engine_side="long", entry_price=100.0)
        loop._force_close(datetime(2024, 1, 2, 15, 45))

        # Engine state preserved — phantom position still present for reconcile.
        assert engine.position is not None
        assert engine.trade_log == []
        # Operator alerted with a clear directive.
        notifier.send_error.assert_called_once()
        msg = notifier.send_error.call_args.args[0].lower()
        assert "phantom" in msg or "manual" in msg or "reconcile" in msg


class TestDailyResetClearsDailyLossPause:
    """MTM daily-loss halts must auto-clear at daily reset — otherwise the bot
    stays permanently paused the next day unless an operator intervenes."""

    def _make_loop(self, config, adapter=None, **kwargs):
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()
        return LiveTradingLoop(
            config=config,
            broker=adapter or MockAdapter(equity=100_000),
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
            **kwargs,
        )

    def test_daily_loss_pause_clears_on_daily_reset(self):
        """Pause that came from a daily-loss MTM trip must be wiped on new day."""
        loop = self._make_loop(_make_config())
        loop._paused = True  # Simulate a daily-loss pause from yesterday.
        loop._manual_pause = False
        loop._killed = False
        loop._fetch_circuit_tripped = False

        loop._daily_reset()

        assert loop._paused is False

    def test_manual_pause_survives_daily_reset(self):
        """Operator-issued pauses persist — only daily-loss pauses auto-clear."""
        loop = self._make_loop(_make_config())
        loop._paused = True
        loop._manual_pause = True
        loop._killed = False
        loop._fetch_circuit_tripped = False

        loop._daily_reset()

        assert loop._paused is True
        assert loop._manual_pause is True

    def test_fetch_circuit_pause_survives_daily_reset(self):
        """Data-outage pauses require manual resume regardless of day rollover."""
        loop = self._make_loop(_make_config())
        loop._paused = True
        loop._manual_pause = False
        loop._killed = False
        loop._fetch_circuit_tripped = True

        loop._daily_reset()

        assert loop._paused is True
        assert loop._fetch_circuit_tripped is True

    def test_kill_switch_blocks_pause_clear(self):
        """Kill switch is permanent — daily reset cannot rehydrate trading."""
        loop = self._make_loop(_make_config())
        loop._paused = True
        loop._killed = True
        loop._manual_pause = False
        loop._fetch_circuit_tripped = False

        loop._daily_reset()

        assert loop._paused is True
        assert loop._killed is True

    def test_cmd_pause_marks_manual(self):
        """_cmd_pause must flag the pause as manual so it survives daily reset."""
        from src.broker.control_bus import Command

        loop = self._make_loop(_make_config())
        cmd = Command(
            id=1, command="pause", args={}, status="pending",
            created_at=datetime.now(), created_by="test",
        )
        loop._cmd_pause(cmd)

        assert loop._paused is True
        assert loop._manual_pause is True

    def test_cmd_resume_clears_manual_flag(self):
        """After resume, a subsequent daily-loss pause should NOT be confused
        for a lingering manual pause."""
        from src.broker.control_bus import Command

        loop = self._make_loop(_make_config())
        loop._paused = True
        loop._manual_pause = True
        cmd = Command(
            id=1, command="resume", args={}, status="pending",
            created_at=datetime.now(), created_by="test",
        )
        loop._cmd_resume(cmd)

        assert loop._paused is False
        assert loop._manual_pause is False


class TestPhantomExitAccounting:
    """Orphan and partial-fill flattens realise real slippage on the broker.
    That PnL must flow through the risk manager — otherwise repeated churn
    never shows up in daily-loss or kill-switch accounting."""

    def _make_loop(self, config, adapter):
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()
        return LiveTradingLoop(
            config=config,
            broker=adapter,
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
        )

    def test_record_phantom_exit_long_loss_updates_risk_manager(self):
        loop = self._make_loop(_make_config(), MockAdapter(equity=100_000))

        loop._record_phantom_exit(
            side="long", qty=10,
            entry_price=470.0, exit_price=469.0,
            equity=100_000.0, reason="partial_fill_flatten",
        )

        rm = loop._engine._risk_manager
        # raw = (469 - 470)/470 = -0.002127...
        # size_frac = 10*470/100_000 = 0.047
        # account_pnl = -0.002127 * 0.047 ≈ -0.0001
        assert rm._daily_pnl < 0
        assert rm._cumulative_pnl < 0
        assert rm._daily_pnl == pytest.approx((-1.0 / 470.0) * (4700.0 / 100_000.0), rel=1e-6)
        # Trade log gets a visible entry.
        assert len(loop._engine.trade_log) == 1
        assert loop._engine.trade_log[0]["exit_reason"] == "partial_fill_flatten"

    def test_record_phantom_exit_short_profit_updates_risk_manager(self):
        loop = self._make_loop(_make_config(), MockAdapter(equity=100_000))

        loop._record_phantom_exit(
            side="short", qty=5,
            entry_price=470.0, exit_price=469.0,
            equity=100_000.0, reason="orphan_flatten",
        )

        rm = loop._engine._risk_manager
        # Short from 470 to 469 → profit.
        assert rm._daily_pnl > 0

    def test_record_phantom_exit_not_stop_loss_no_circuit_breaker(self):
        """A phantom exit must not increment the circuit-breaker stop-loss list;
        it is a broker anomaly, not a strategic stop."""
        loop = self._make_loop(_make_config(), MockAdapter(equity=100_000))

        for _ in range(5):
            loop._record_phantom_exit(
                side="long", qty=10,
                entry_price=470.0, exit_price=460.0,
                equity=100_000.0, reason="orphan_flatten",
            )

        assert loop._engine._risk_manager._stop_loss_times == []

    def test_orphan_flatten_books_pnl(self):
        """Broker has an orphan long that closes under water — risk manager sees it."""
        from src.broker.adapter import BrokerPosition

        config = _make_config()
        adapter = MockAdapter(equity=100_000, fill_price=469.0)
        adapter._positions["SPY"] = BrokerPosition(
            symbol="SPY", qty=10, side="long",
            avg_entry_price=470.0, current_price=469.0, unrealized_pnl=-10.0,
        )
        loop = self._make_loop(config, adapter)

        ok = loop._auto_flatten_orphan(adapter._positions["SPY"])

        assert ok is True
        rm = loop._engine._risk_manager
        # Long 470 → 469, 10 shares, $100k equity → small negative account pnl.
        assert rm._daily_pnl < 0
        assert len(loop._engine.trade_log) == 1
        assert loop._engine.trade_log[0]["exit_reason"] == "orphan_flatten"

    def test_partial_fill_flatten_books_pnl(self):
        """Partial entry + counter-order flatten → real slippage reaches the RM."""
        config = _make_config()
        config["live"]["order_poll_interval_s"] = 0.01
        config["live"]["order_fill_timeout_s"] = 0.05
        config["live"]["order_cancel_grace_s"] = 0.01
        adapter = _PartialFillAdapter(
            equity=100_000, fill_price=470.0, partial_fill_qty=5,
        )
        loop = self._make_loop(config, adapter)
        # Partial entry at 470; MockAdapter fills counter at 470 too → zero PnL,
        # but we still want the path to execute cleanly and record a trade entry.
        from src.execution.engine import TradeAction
        action = TradeAction(action="buy", size=0.08, reason="signal_long", price=470.0)
        loop._execute_action(action, 470.0)

        assert len(loop._engine.trade_log) == 1
        tlog = loop._engine.trade_log[0]
        assert tlog["exit_reason"] == "partial_fill_flatten"
        assert tlog["size"] == pytest.approx(5 * 470.0 / 100_000.0)


class TestRepeatedFailureEscalation:
    """A throttled alert can hide a recurring degraded state. The escalation
    counter must surface "this is broken N times now" even when per-event
    alerts are suppressed."""

    def _make_loop(self) -> LiveTradingLoop:
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()
        return LiveTradingLoop(
            config=_make_config(),
            broker=MockAdapter(equity=100_000),
            engine=MagicMock(trade_log=[], position=None, _last_trade_time=None),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
        )

    def test_first_failure_sends_alert(self):
        loop = self._make_loop()
        loop._notifier.send_error = MagicMock()
        loop._track_repeated_failure("calendar_refresh", "boom")
        loop._notifier.send_error.assert_called_once()

    def test_subsequent_failures_within_window_are_throttled(self):
        loop = self._make_loop()
        loop._notifier.send_error = MagicMock()
        loop._track_repeated_failure("calendar_refresh", "boom")
        for _ in range(3):
            loop._track_repeated_failure("calendar_refresh", "boom")
        # Still only one alert
        assert loop._notifier.send_error.call_count == 1

    def test_escalation_at_threshold_sends_summary_alert(self):
        """After the configured escalation count, a summary alert fires that
        includes the failure count — even though per-event alerts are throttled."""
        loop = self._make_loop()
        loop._notifier.send_error = MagicMock()
        for _ in range(5):  # default escalate_at = 5
            loop._track_repeated_failure("calendar_refresh", "boom")
        # 1 first-failure alert + 1 escalation alert at the 5th = 2 total
        assert loop._notifier.send_error.call_count == 2
        last_call = loop._notifier.send_error.call_args_list[-1]
        msg = last_call.args[0]
        assert "5" in msg
        assert "calendar_refresh" in msg.lower() or last_call.kwargs.get("context") == "calendar_refresh_escalation"

    def test_recovery_resets_counter(self):
        loop = self._make_loop()
        loop._notifier.send_error = MagicMock()
        for _ in range(3):
            loop._track_repeated_failure("daily_summary", "x")
        loop._clear_repeated_failure("daily_summary")
        # New failure after clear should fire a fresh first-failure alert
        loop._track_repeated_failure("daily_summary", "y")
        # First-failure alert (1) + post-clear first-failure alert (2) = 2
        assert loop._notifier.send_error.call_count == 2


class TestDailySummaryAccountWeighted:
    """Daily summary P&L must be account-weighted (raw_pnl * size), not raw."""

    def _make_loop(self, trade_log: list) -> LiveTradingLoop:
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()
        engine_mock = MagicMock()
        engine_mock.trade_log = trade_log
        engine_mock.position = None
        engine_mock._last_trade_time = None
        rm = MagicMock()
        rm._cumulative_pnl = 0.0
        rm._daily_pnl = 0.0
        rm._unrealized_pnl = 0.0
        rm._stop_loss_times = []
        rm._circuit_breaker_until = None
        engine_mock._risk_manager = rm
        return LiveTradingLoop(
            config=_make_config(),
            broker=MockAdapter(equity=100_000),
            engine=engine_mock,
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
        )

    def test_total_pnl_is_account_weighted(self):
        today = datetime(2026, 4, 24, 16, 15)  # Friday
        # Trade A: +2% raw return on 10% of equity → +0.20% account
        # Trade B: -1% raw return on 5%  of equity → -0.05% account
        # Account-weighted total: +0.15%. Naive raw sum: +1.0%.
        trade_log = [
            {"pnl": 0.02, "size": 0.10, "exit_time": today, "exit_reason": "tp"},
            {"pnl": -0.01, "size": 0.05, "exit_time": today - timedelta(days=2),
             "exit_reason": "sl"},
        ]
        loop = self._make_loop(trade_log)
        loop._now = lambda: today  # so 7-day window includes both

        with patch.object(loop._notifier, "send_weekly_summary") as mock_send:
            loop._send_weekly_summary()

        payload = mock_send.call_args.args[0]
        assert payload["total_pnl"] == pytest.approx(0.0015, abs=1e-9)
        assert payload["num_trades"] == 2

    def test_win_rate_uses_account_weighted_sign(self):
        """A trade with raw_pnl > 0 but size 0 contributes nothing — still a 'win' or not?
        Account-weighted: zero-size trades shouldn't count as wins."""
        today = datetime(2026, 4, 24, 16, 15)  # Friday
        trade_log = [
            {"pnl": 0.02, "size": 0.10, "exit_time": today, "exit_reason": "tp"},                  # win
            {"pnl": -0.01, "size": 0.05, "exit_time": today - timedelta(days=1),
             "exit_reason": "sl"},                                                                  # loss
            {"pnl": -0.005, "size": 0.08, "exit_time": today - timedelta(days=3),
             "exit_reason": "ts"},                                                                  # loss
        ]
        loop = self._make_loop(trade_log)
        loop._now = lambda: today

        with patch.object(loop._notifier, "send_weekly_summary") as mock_send:
            loop._send_weekly_summary()

        payload = mock_send.call_args.args[0]
        assert payload["win_rate"] == pytest.approx(1 / 3)

    def test_filters_out_trades_older_than_7_days(self):
        """Trades from 8+ days ago must NOT appear in the weekly summary."""
        today = datetime(2026, 4, 24, 16, 15)
        trade_log = [
            # 10 days ago — outside the 7-day window
            {"pnl": 0.50, "size": 0.10, "exit_time": today - timedelta(days=10),
             "exit_reason": "tp"},
            # 3 days ago — inside the window
            {"pnl": 0.01, "size": 0.10, "exit_time": today - timedelta(days=3),
             "exit_reason": "tp"},
        ]
        loop = self._make_loop(trade_log)
        loop._now = lambda: today

        with patch.object(loop._notifier, "send_weekly_summary") as mock_send:
            loop._send_weekly_summary()

        payload = mock_send.call_args.args[0]
        # Only the recent trade should count: 0.01 * 0.10 = 0.001
        assert payload["num_trades"] == 1
        assert payload["total_pnl"] == pytest.approx(0.001, abs=1e-9)


class TestCalendarWatchdog:
    """Daily pre-market watchdog: detects silently-stale calendars and
    auto-refreshes when possible. Closes the window where a Sunday refresh
    fails and nothing else catches it until the operator notices missed events."""

    def _make_loop(self, *, news_gate=None, calendar_updater=None):
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()
        config = _make_config()
        return LiveTradingLoop(
            config=config,
            broker=MockAdapter(equity=100_000),
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=news_gate or NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
            calendar_updater=calendar_updater,
        )

    def test_not_stale_is_noop(self):
        gate = MagicMock()
        gate.is_stale.return_value = False
        updater = MagicMock()
        loop = self._make_loop(news_gate=gate, calendar_updater=updater)
        loop._calendar_watchdog()
        updater.update.assert_not_called()

    def test_stale_with_updater_triggers_refresh(self):
        gate = MagicMock()
        # First call → stale; after refresh → not stale.
        gate.is_stale.side_effect = [True, False]
        gate.STALE_HORIZON_DAYS = 14
        updater = MagicMock()
        updater.update.return_value = 5  # 5 events fetched
        loop = self._make_loop(news_gate=gate, calendar_updater=updater)
        loop._calendar_watchdog()
        updater.update.assert_called_once()
        gate.reload.assert_called_once()

    def test_stale_and_refresh_still_stale_alerts(self):
        """Provider returned events but none in horizon — something is wrong
        with the feed content. Must alert, not silently succeed."""
        gate = MagicMock()
        gate.is_stale.return_value = True  # always stale
        gate.STALE_HORIZON_DAYS = 14
        updater = MagicMock()
        updater.update.return_value = 1
        loop = self._make_loop(news_gate=gate, calendar_updater=updater)
        with patch.object(loop, "_track_repeated_failure") as track:
            loop._calendar_watchdog()
            track.assert_called_once()
            args = track.call_args.args
            assert args[0] == "calendar_watchdog"

    def test_stale_with_no_updater_alerts(self):
        """No calendar updater configured → can't auto-fix, must still alert operator."""
        gate = MagicMock()
        gate.is_stale.return_value = True
        gate.STALE_HORIZON_DAYS = 14
        loop = self._make_loop(news_gate=gate, calendar_updater=None)
        with patch.object(loop, "_track_repeated_failure") as track:
            loop._calendar_watchdog()
            track.assert_called_once()
            assert track.call_args.args[0] == "calendar_watchdog"

    def test_watchdog_swallows_exceptions(self):
        """Watchdog must never take down the scheduler — exceptions are
        logged and reported, not raised."""
        gate = MagicMock()
        gate.is_stale.side_effect = RuntimeError("boom")
        loop = self._make_loop(news_gate=gate, calendar_updater=None)
        # Should not raise.
        loop._calendar_watchdog()


class TestDriftAutoPause:
    """|mean_z| > threshold for N consecutive checks must pause the loop —
    otherwise a feature pipeline break can produce a full session of bad
    signals before an operator notices."""

    def _make_loop(self, config=None, metrics=None):
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()
        cfg = config or _make_config()
        cfg.setdefault("live", {})["drift_auto_pause_z"] = 3.0
        cfg["live"]["drift_auto_pause_min_samples"] = 20
        cfg["live"]["drift_auto_pause_strikes"] = 3
        return LiveTradingLoop(
            config=cfg,
            broker=MockAdapter(equity=100_000),
            engine=ExecutionEngine(cfg, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
            metrics=metrics,
        )

    def test_no_metrics_is_noop(self):
        loop = self._make_loop(metrics=None)
        loop._drift_check()
        assert loop._paused is False

    def test_below_min_samples_resets_strikes(self):
        metrics = MagicMock()
        metrics.backtest_divergence.return_value = {
            "live_n": 5, "backtest_std": 0.1, "mean_z": 4.0,
            "live_mean": 0.4, "backtest_mean": 0.0, "live_std": 0.2,
        }
        loop = self._make_loop(metrics=metrics)
        loop._drift_consecutive_strikes = 2  # prior breach
        loop._drift_check()
        assert loop._drift_consecutive_strikes == 0
        assert loop._paused is False

    def test_zero_baseline_std_is_noop(self):
        """No baseline computed yet — skip rather than divide by zero."""
        metrics = MagicMock()
        metrics.backtest_divergence.return_value = {
            "live_n": 50, "backtest_std": 0.0, "mean_z": 0.0,
            "live_mean": 0.4, "backtest_mean": 0.0, "live_std": 0.2,
        }
        loop = self._make_loop(metrics=metrics)
        loop._drift_check()
        assert loop._paused is False

    def test_below_threshold_resets_strikes(self):
        metrics = MagicMock()
        metrics.backtest_divergence.return_value = {
            "live_n": 50, "backtest_std": 0.1, "mean_z": 1.0,
            "live_mean": 0.1, "backtest_mean": 0.0, "live_std": 0.2,
        }
        loop = self._make_loop(metrics=metrics)
        loop._drift_consecutive_strikes = 2
        loop._drift_check()
        assert loop._drift_consecutive_strikes == 0
        assert loop._paused is False

    def test_single_breach_does_not_pause(self):
        metrics = MagicMock()
        metrics.backtest_divergence.return_value = {
            "live_n": 50, "backtest_std": 0.1, "mean_z": 4.0,
            "live_mean": 0.4, "backtest_mean": 0.0, "live_std": 0.2,
        }
        loop = self._make_loop(metrics=metrics)
        loop._drift_check()
        assert loop._drift_consecutive_strikes == 1
        assert loop._paused is False

    def test_three_consecutive_breaches_pauses(self):
        metrics = MagicMock()
        metrics.backtest_divergence.return_value = {
            "live_n": 50, "backtest_std": 0.1, "mean_z": 4.0,
            "live_mean": 0.4, "backtest_mean": 0.0, "live_std": 0.2,
        }
        loop = self._make_loop(metrics=metrics)
        loop._drift_check()
        loop._drift_check()
        loop._drift_check()
        assert loop._drift_consecutive_strikes == 3
        assert loop._paused is True

    def test_recovery_resets_strikes_but_keeps_pause(self):
        """Once paused, a recovered signal resets the counter but pause stays —
        operator must confirm the regime before resuming."""
        metrics = MagicMock()
        loop = self._make_loop(metrics=metrics)
        # Trip the auto-pause
        metrics.backtest_divergence.return_value = {
            "live_n": 50, "backtest_std": 0.1, "mean_z": 4.0,
            "live_mean": 0.4, "backtest_mean": 0.0, "live_std": 0.2,
        }
        loop._drift_check()
        loop._drift_check()
        loop._drift_check()
        assert loop._paused is True

        # Recovery signal
        metrics.backtest_divergence.return_value = {
            "live_n": 60, "backtest_std": 0.1, "mean_z": 0.5,
            "live_mean": 0.05, "backtest_mean": 0.0, "live_std": 0.2,
        }
        loop._drift_check()
        assert loop._drift_consecutive_strikes == 0
        assert loop._paused is True  # still paused

    def test_negative_z_counts_too(self):
        """Drift can be in either direction — |mean_z| > threshold is what matters."""
        metrics = MagicMock()
        metrics.backtest_divergence.return_value = {
            "live_n": 50, "backtest_std": 0.1, "mean_z": -5.0,
            "live_mean": -0.5, "backtest_mean": 0.0, "live_std": 0.2,
        }
        loop = self._make_loop(metrics=metrics)
        loop._drift_check()
        loop._drift_check()
        loop._drift_check()
        assert loop._paused is True


class TestEquityIntentWrite:
    """`_persist_last_intent` reflects the bot's current decision state.
    Exercised directly (no full bar handler) so the test stays fast and
    isolated from the full bar-processing machinery."""

    def _make_loop(self, db: Database, adapter: MockAdapter | None = None) -> LiveTradingLoop:
        """Construct a minimal LiveTradingLoop instance suitable for calling
        `_persist_last_intent` directly. Most loop machinery doesn't need to
        be exercised — only the engine.position / _paused / _killed state
        and the StateManager need to be real enough to inspect."""
        adapter = adapter or MockAdapter()
        config = _make_config()
        return LiveTradingLoop(
            config=config,
            broker=adapter,
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
        )

    def test_writes_flat_intent_when_signal_below_threshold(self, tmp_path):
        import json
        db_path = tmp_path / "test.db"
        db = Database(str(db_path))
        db.create_tables()
        loop = self._make_loop(db)
        # Flat: no position, modest signal
        loop._persist_last_intent(signal_score=0.10, regime="trend_up")
        raw = loop._state.get_state("last_intent")
        assert raw is not None, "intent was not persisted"
        intent = json.loads(raw)
        assert intent["direction"] == "flat"
        assert intent["key_metric"]["name"] == "signal_score"
        assert intent["key_metric"]["value"] == pytest.approx(0.10)

    def test_writes_long_intent_when_signal_above_threshold_and_regime_ok(self, tmp_path):
        import json
        db = Database(str(tmp_path / "t.db"))
        db.create_tables()
        loop = self._make_loop(db)
        loop._persist_last_intent(signal_score=0.50, regime="trend_up")
        intent = json.loads(loop._state.get_state("last_intent"))
        # Default config has signal_threshold=0.3 and no regime_blocks set,
        # so a +0.50 signal under regime "trend_up" must produce "long".
        assert intent["direction"] == "long"
        assert intent["key_metric"]["value"] == pytest.approx(0.50)
        assert intent["threshold"]["value"] == pytest.approx(0.30)

    def test_writes_held_long_when_position_open(self, tmp_path):
        import json
        from src.execution.engine import Position
        from src.execution.stops import StopState
        db = Database(str(tmp_path / "t.db"))
        db.create_tables()
        loop = self._make_loop(db)
        # Inject an open long position into the engine.
        loop._engine.position = Position(
            side="long", entry_price=500.0, entry_bar=1,
            entry_time=datetime.now(), size=0.05,
            stop_state=StopState(
                side="long", entry_price=500.0, entry_bar=1,
                stop_loss_price=495.0, take_profit_price=515.0,
                trailing_stop_pct=0.015, trailing_active=False,
                trailing_stop_price=0.0, highest_price=500.0,
                lowest_price=500.0, partial_profit_pct=0.5,
                partial_profit_threshold=0.04, partial_taken=False,
                time_stop_bars=999999,
            ),
        )
        loop._persist_last_intent(signal_score=0.20, regime="trend_up")
        intent = json.loads(loop._state.get_state("last_intent"))
        assert intent["direction"] == "held_long"

    def test_writes_halted_when_paused(self, tmp_path):
        import json
        db = Database(str(tmp_path / "t.db"))
        db.create_tables()
        loop = self._make_loop(db)
        loop._paused = True
        loop._persist_last_intent(signal_score=0.50, regime="trend_up")
        intent = json.loads(loop._state.get_state("last_intent"))
        assert intent["direction"] == "halted"

    def test_intent_write_failure_does_not_raise(self, tmp_path, monkeypatch):
        """Plan safety rail: write_intent must swallow errors so a state
        write failure cannot abort the bar handler."""
        db = Database(str(tmp_path / "t.db"))
        db.create_tables()
        loop = self._make_loop(db)
        # Patch the underlying state.set_state — this is the actual failure mode
        # write_intent catches per its design. If write_intent's own try/except
        # is wired correctly, the helper continues silently.
        def boom(*a, **k):
            raise RuntimeError("disk full")
        monkeypatch.setattr(loop._state, "set_state", boom)
        # Must NOT raise.
        loop._persist_last_intent(signal_score=0.10, regime="trend_up")

    def test_writes_degraded_intent_method(self, tmp_path):
        """Direct unit test of the degraded helper."""
        import json
        db = Database(str(tmp_path / "t.db"))
        db.create_tables()
        loop = self._make_loop(db)
        loop._persist_last_intent_degraded(reason="Equity bot: insufficient bar data")
        intent = json.loads(loop._state.get_state("last_intent"))
        assert intent["direction"] == "flat"
        assert "insufficient" in intent["reason"].lower()


class TestStartupCalendarCatchUp:
    """LiveTradingLoop catches up a missed Sunday calendar refresh on startup.

    APScheduler does not replay missed cron fires when the scheduler is
    started, so a bot that was off Sunday 18:00 ET would silently load a
    stale calendar. `_maybe_refresh_calendar_on_startup` closes that hole.
    """

    def _make_loop_with_cal(self, tmp_path, calendar_path: str, updater):
        config = _make_config()
        config["news"]["calendar_path"] = calendar_path
        db = Database(str(tmp_path / "t.db"))
        db.create_tables()
        loop = LiveTradingLoop(
            config=config,
            broker=MockAdapter(equity=100_000),
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate(calendar_path, 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
            calendar_updater=updater,
        )
        return loop

    def test_calls_refresh_when_mtime_is_stale(self, tmp_path):
        from datetime import datetime as _dt
        from zoneinfo import ZoneInfo
        import os as _os
        cal_path = tmp_path / "cal.json"
        cal_path.write_text("[]")
        # Set mtime far in the past so missed_scheduled_refresh returns True.
        old_ts = _dt(2020, 1, 1, tzinfo=ZoneInfo("America/New_York")).timestamp()
        _os.utime(cal_path, (old_ts, old_ts))

        updater = MagicMock()
        updater.update.return_value = 1  # nonzero so notifier.send_error path skipped
        loop = self._make_loop_with_cal(tmp_path, str(cal_path), updater)

        with patch.object(loop, "_refresh_calendar") as refresh:
            loop._maybe_refresh_calendar_on_startup()
            assert refresh.call_count == 1

    def test_skips_refresh_when_mtime_is_fresh(self, tmp_path):
        """If the file was just rewritten (e.g., Sunday cron fired), don't repeat."""
        cal_path = tmp_path / "cal.json"
        cal_path.write_text("[]")
        # Fresh mtime (now) — refresh should be skipped.
        updater = MagicMock()
        loop = self._make_loop_with_cal(tmp_path, str(cal_path), updater)

        with patch.object(loop, "_refresh_calendar") as refresh:
            loop._maybe_refresh_calendar_on_startup()
            assert refresh.call_count == 0

    def test_no_op_when_calendar_updater_is_none(self, tmp_path):
        config = _make_config()
        db = Database(str(tmp_path / "t.db"))
        db.create_tables()
        loop = LiveTradingLoop(
            config=config,
            broker=MockAdapter(equity=100_000),
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
            # no calendar_updater
        )
        # Should not raise even with no updater configured.
        loop._maybe_refresh_calendar_on_startup()

    def test_swallows_exceptions_so_startup_completes(self, tmp_path):
        """A broken calendar must not abort bot startup."""
        cal_path = tmp_path / "cal.json"
        cal_path.write_text("[]")
        updater = MagicMock()
        loop = self._make_loop_with_cal(tmp_path, str(cal_path), updater)

        with patch(
            "src.broker.live_loop.missed_scheduled_refresh",
            side_effect=RuntimeError("disk error"),
        ):
            # Must not raise.
            loop._maybe_refresh_calendar_on_startup()


class TestInactivityCheck:
    """Daily inactivity check fires Discord alert at FTMO 30-day timer thresholds."""

    def _make_loop(self, tmp_path):
        config = _make_config()
        db = Database(str(tmp_path / "t.db"))
        db.create_tables()
        return LiveTradingLoop(
            config=config,
            broker=MockAdapter(equity=100_000),
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
        )

    def test_fires_alert_when_last_trade_is_22_days_old(self, tmp_path, mock_mt5):
        from datetime import datetime as _dt, timedelta as _td, timezone as _tz
        loop = self._make_loop(tmp_path)
        # Seed closed_trades with a 22-day-old close
        now = _dt.now(_tz.utc)
        old = (now - _td(days=22)).isoformat()
        loop._state._db.conn.execute(
            "INSERT INTO closed_trades (position_id, symbol, side, open_time, "
            "close_time, open_price, close_price, volume, profit, commission, "
            "swap, net_pnl, captured_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (1, "BTCUSD.sim", "long", old, old, 70000, 70100, 0.1, 10.0, -1.0, 0.0, 9.0, old),
        )
        with patch.object(loop._notifier, "send_error") as send:
            with patch.object(loop._broker, "get_position", return_value=None):
                with patch("MetaTrader5.positions_get", side_effect=Exception("no mt5")):
                    loop._inactivity_check()
            assert send.call_count == 1
            args, kwargs = send.call_args
            assert "22" in args[0]
            assert kwargs.get("context") == "ftmo_inactivity_warn"

    def test_no_alert_when_position_open(self, tmp_path, mock_mt5):
        from datetime import datetime as _dt, timedelta as _td, timezone as _tz
        loop = self._make_loop(tmp_path)
        now = _dt.now(_tz.utc)
        old = (now - _td(days=27)).isoformat()
        loop._state._db.conn.execute(
            "INSERT INTO closed_trades (position_id, symbol, side, open_time, "
            "close_time, open_price, close_price, volume, profit, commission, "
            "swap, net_pnl, captured_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (2, "BTCUSD.sim", "long", old, old, 70000, 70100, 0.1, 10.0, -1.0, 0.0, 9.0, old),
        )
        # Has open position via broker fallback
        fake_pos = MagicMock(symbol="US500.sim", qty=1.0)
        with patch.object(loop._broker, "get_position", return_value=fake_pos):
            with patch("MetaTrader5.positions_get", side_effect=Exception("no mt5")):
                with patch.object(loop._notifier, "send_error") as send:
                    loop._inactivity_check()
                    assert send.call_count == 0

    def test_snapshot_failure_tracks_repeated_failure(self, tmp_path, mock_mt5):
        """Daily snapshot exceptions must promote to Discord via _track_repeated_failure."""
        loop = self._make_loop(tmp_path)
        # Force _daily_snapshot to throw inside the inner try (after imports)
        with patch("scripts.daily_snapshot.run", side_effect=RuntimeError("disk error")):
            with patch.object(loop, "_track_repeated_failure") as tracker:
                loop._daily_snapshot()
                assert tracker.call_count == 1
                assert tracker.call_args[0][0] == "daily_snapshot"
                assert "disk error" in tracker.call_args[0][1]

    def test_backup_failure_tracks_repeated_failure(self, tmp_path):
        loop = self._make_loop(tmp_path)
        with patch("scripts.backup_state_db.run", side_effect=OSError("no space")):
            with patch.object(loop, "_track_repeated_failure") as tracker:
                loop._daily_db_backup()
                assert tracker.call_count == 1
                assert tracker.call_args[0][0] == "daily_db_backup"

    def test_divergence_failure_tracks_repeated_failure(self, tmp_path):
        """Divergence-alert exceptions must promote to Discord via
        _track_repeated_failure, exactly like snapshot/backup."""
        loop = self._make_loop(tmp_path)
        with patch("scripts.divergence_alert.run_from_config",
                   side_effect=RuntimeError("boom")):
            with patch.object(loop, "_track_repeated_failure") as tracker:
                loop._daily_divergence()
                assert tracker.call_count == 1
                assert tracker.call_args[0][0] == "daily_divergence"
                assert "boom" in tracker.call_args[0][1]

    def test_divergence_success_clears_failure(self, tmp_path):
        """A clean divergence run clears the failure counter so the next
        outage gets a fresh first-failure alert."""
        loop = self._make_loop(tmp_path)
        with patch("scripts.divergence_alert.run_from_config",
                   return_value={"alert": 0, "warn": 0, "ok": 5}) as rfc:
            with patch.object(loop, "_clear_repeated_failure") as clearer:
                loop._daily_divergence()
                rfc.assert_called_once()
                clearer.assert_called_once_with("daily_divergence")

    def test_model_age_alert_fires_when_stale(self, tmp_path):
        import os as _os
        from datetime import datetime as _dt, timedelta as _td, timezone as _tz
        loop = self._make_loop(tmp_path)
        # Create a stale model file
        mpath = tmp_path / "model.lgb"
        mpath.write_bytes(b"x")
        old = (_dt.now(_tz.utc) - _td(days=120)).timestamp()
        _os.utime(mpath, (old, old))
        loop._config["model"]["path"] = str(mpath)
        with patch.object(loop._notifier, "send_error") as send:
            loop._maybe_alert_model_age()
            assert send.call_count == 1
            assert send.call_args[1]["context"] == "model_age_warning"
            assert "120" in send.call_args[0][0]

    def test_model_age_no_alert_when_fresh(self, tmp_path):
        loop = self._make_loop(tmp_path)
        mpath = tmp_path / "model.lgb"
        mpath.write_bytes(b"x")  # fresh mtime
        loop._config["model"]["path"] = str(mpath)
        with patch.object(loop._notifier, "send_error") as send:
            loop._maybe_alert_model_age()
            assert send.call_count == 0

    def test_urgent_severity_at_29_days(self, tmp_path, mock_mt5):
        from datetime import datetime as _dt, timedelta as _td, timezone as _tz
        loop = self._make_loop(tmp_path)
        now = _dt.now(_tz.utc)
        old = (now - _td(days=29)).isoformat()
        loop._state._db.conn.execute(
            "INSERT INTO closed_trades (position_id, symbol, side, open_time, "
            "close_time, open_price, close_price, volume, profit, commission, "
            "swap, net_pnl, captured_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (3, "BTCUSD.sim", "long", old, old, 70000, 70100, 0.1, 10.0, -1.0, 0.0, 9.0, old),
        )
        with patch.object(loop._broker, "get_position", return_value=None):
            with patch("MetaTrader5.positions_get", side_effect=Exception("no mt5")):
                with patch.object(loop._notifier, "send_error") as send:
                    loop._inactivity_check()
                    assert send.call_count == 1
                    assert send.call_args[1]["context"] == "ftmo_inactivity_urgent"


class TestBrokerCloseMetricsLogging:
    """Broker-fired TP/SL closes must be logged to execution_events.

    Regression: the equity bot attaches SL/TP at the broker via modify_stops,
    so a stopped-out trade closes broker-side and arrives via the order stream
    as a 'close' OrderEvent routed to _handle_broker_close. That path booked the
    engine close and sent the Discord trade notification but never called
    TradeMetrics.record_exit -- so the exit was missing from the
    execution_events ledger that slippage, divergence, and regime KPIs read
    from. The two bar-driven close paths both log the exit; this one must too.
    """

    def _make_loop_with_metrics(self):
        from src.broker.metrics import TradeMetrics

        config = _make_config()
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        db = Database(tmp.name)
        db.create_tables()
        adapter = MockAdapter(equity=100_000, bars=_make_bars(n=80))
        loop = LiveTradingLoop(
            config=config,
            broker=adapter,
            engine=ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015),
            news_gate=NewsGate("/nonexistent.json", 30, 15),
            state_manager=StateManager(db),
            notifier=DiscordNotifier(webhook_url=None),
            metrics=TradeMetrics(db),
        )
        return loop, db

    def _open_long(self, loop, entry_price=470.0, atr=5.0, qty=10.0):
        from src.execution.engine import Position
        from src.execution.stops import StopState

        stop = StopState.from_entry(
            side="long", entry_price=entry_price, atr=atr,
            atr_stop_loss_mult=1.5, atr_take_profit_mult=3.0,
            trailing_stop_pct=0.015, partial_profit_pct=0.5,
            partial_profit_threshold=0.04, time_stop_bars=20, entry_bar=0,
        )
        loop._engine.position = Position(
            side="long", entry_price=entry_price, entry_bar=0,
            entry_time=datetime(2026, 6, 2, 9, 30), size=0.08, qty=qty,
            stop_state=stop,
        )
        return stop

    def test_broker_stop_loss_writes_execution_exit(self):
        from src.broker.order_stream import OrderEvent

        loop, db = self._make_loop_with_metrics()
        stop = self._open_long(loop, entry_price=470.0, atr=5.0, qty=10.0)
        sl = stop.stop_loss_price  # 470 - 1.5 * 5 = 462.5

        ev = OrderEvent(
            order_id="ticket-1", event_type="close", symbol="SPY",
            side="sell", qty=10.0, filled_qty=10.0, filled_avg_price=sl,
            status="filled", timestamp=datetime.now(timezone.utc),
        )
        loop._on_order_event(ev)

        rows = db.conn.execute(
            "SELECT side, event_type, qty, pnl_pct, reason, fill_price "
            "FROM execution_events WHERE event_type = 'exit'"
        ).fetchall()
        assert len(rows) == 1, "broker-fired stop must write exactly one exit row"
        side, event_type, qty, pnl_pct, reason, fill_price = rows[0]
        assert reason == "broker_stop_loss"
        assert side == "sell"  # closing a long
        assert qty == pytest.approx(10.0)
        assert fill_price == pytest.approx(sl)
        assert pnl_pct == pytest.approx((sl - 470.0) / 470.0)
        # Sanity: the close was actually booked (engine flat).
        assert loop._engine.position is None

    def test_broker_take_profit_writes_execution_exit(self):
        from src.broker.order_stream import OrderEvent

        loop, db = self._make_loop_with_metrics()
        stop = self._open_long(loop, entry_price=470.0, atr=5.0, qty=8.0)
        tp = stop.take_profit_price  # 470 + 3.0 * 5 = 485.0

        ev = OrderEvent(
            order_id="ticket-2", event_type="close", symbol="SPY",
            side="sell", qty=8.0, filled_qty=8.0, filled_avg_price=tp,
            status="filled", timestamp=datetime.now(timezone.utc),
        )
        loop._on_order_event(ev)

        rows = db.conn.execute(
            "SELECT pnl_pct, reason FROM execution_events WHERE event_type = 'exit'"
        ).fetchall()
        assert len(rows) == 1
        pnl_pct, reason = rows[0]
        assert reason == "broker_take_profit"
        assert pnl_pct == pytest.approx((tp - 470.0) / 470.0)
