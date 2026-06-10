from __future__ import annotations

"""Forming-bar exclusion tests (audit 2026-06-09).

MT5's copy_rates_range includes the current, still-FORMING daily bar, and
the BTC/forex runners' hourly signal checks computed golden-cross MAs on it.
The backtests that validated 3/50 (BTC) and 5/20 / 10/30 (forex) use
completed closes only — the partial bar flips the cross intraday and the
emulated cost was 2.6x the round-trips and about -$2,191/yr live at $200K
on BTC alone. The equity bot already trades settled rows only
(``ts_dates < today`` in live_loop._compute_signal); these tests pin the
same discipline onto the rule-based runners via
``btc_trend.drop_forming_daily_bar``.
"""

import sys
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest


def _server_today():
    return datetime.now(ZoneInfo("Europe/Prague")).date()


def _completed_then_forming(n: int = 250, forming_close: float | None = None,
                            base: float = 30_000.0, slope: float = -1.0) -> pd.DataFrame:
    """n completed daily bars ending YESTERDAY (server tz), optionally plus a
    forming bar stamped with the server's current date."""
    today = _server_today()
    dates = pd.date_range(
        end=pd.Timestamp(today) - pd.Timedelta(days=1), periods=n, freq="D",
    )
    close = base + slope * np.arange(n)
    df = pd.DataFrame({
        "timestamp": dates,
        "open": close,
        "high": close + 50.0,
        "low": close - 50.0,
        "close": close,
        "volume": np.ones(n, dtype=int) * 1000,
    })
    if forming_close is not None:
        forming = pd.DataFrame({
            "timestamp": [pd.Timestamp(today)],
            "open": [close[-1]],
            "high": [forming_close + 50.0],
            "low": [close[-1] - 50.0],
            "close": [forming_close],
            "volume": [1000],
        })
        df = pd.concat([df, forming], ignore_index=True)
    return df


# ---------------------------------------------------------------------------
# Helper: drop_forming_daily_bar
# ---------------------------------------------------------------------------


def test_helper_drops_trailing_today_row():
    from src.strategies.btc_trend import drop_forming_daily_bar

    bars = _completed_then_forming(n=10, forming_close=31_000.0)
    out = drop_forming_daily_bar(bars, _server_today())
    assert len(out) == 10
    assert out["timestamp"].iloc[-1].date() < _server_today()


def test_helper_keeps_completed_bars_over_weekend_gap():
    """Forex weekend: the last bar is Friday's COMPLETED bar (today Sunday).
    It must be kept — dropping it would trade off Thursday's close."""
    from src.strategies.btc_trend import drop_forming_daily_bar

    today = _server_today()
    bars = _completed_then_forming(n=10)
    # Shift everything back 2 days so the last bar is 3 days old.
    bars["timestamp"] = bars["timestamp"] - pd.Timedelta(days=2)
    out = drop_forming_daily_bar(bars, today)
    assert len(out) == 10


def test_helper_passthrough_on_empty_or_missing_timestamp():
    from src.strategies.btc_trend import drop_forming_daily_bar

    empty = pd.DataFrame(columns=["timestamp", "close"])
    assert len(drop_forming_daily_bar(empty, _server_today())) == 0

    no_ts = pd.DataFrame({"close": [1.0, 2.0]})
    out = drop_forming_daily_bar(no_ts, _server_today())
    assert len(out) == 2


def test_helper_drops_multiple_trailing_future_rows():
    """Defensive: every trailing row dated today-or-later goes, not just one."""
    from src.strategies.btc_trend import drop_forming_daily_bar

    today = _server_today()
    bars = _completed_then_forming(n=10, forming_close=31_000.0)
    tomorrow_row = bars.iloc[[-1]].copy()
    tomorrow_row["timestamp"] = pd.Timestamp(today) + pd.Timedelta(days=1)
    bars = pd.concat([bars, tomorrow_row], ignore_index=True)
    out = drop_forming_daily_bar(bars, today)
    assert len(out) == 10
    assert out["timestamp"].iloc[-1].date() < today


# ---------------------------------------------------------------------------
# BTC runner — fetch strips the forming bar; forming-bar-only cross no longer
# enters
# ---------------------------------------------------------------------------


def _make_btc_config(db_path: str) -> dict:
    return {
        "broker": {
            "provider": "mt5",
            "mt5": {
                "symbol": "US500.sim",
                "timeframe": "M15",
                "server_tz": "Europe/Prague",
                "challenge_initial_balance": 100_000,
                "profit_target_pct": 0.10,
            },
            "btc": {
                "symbol": "BTCUSD.sim",
                "timeframe": "D1",
                "position_size_pct": 0.10,
                "atr_stop_mult": 3.0,
                "fast_ma_window": 50,
                "slow_ma_window": 200,
            },
        },
        "data": {"db_path": db_path},
        "risk": {"daily_loss_limit_pct": 0.03, "kill_switch_pct": 0.06},
    }


def _make_btc_runner(tmp_path, broker):
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.btc_runner import BTCTrendRunner

    db_path = str(tmp_path / "test.db")
    db = Database(db_path)
    db.create_tables()
    state = StateManager(db, provider="mt5_btc")
    return BTCTrendRunner(
        config=_make_btc_config(db_path),
        broker=broker,
        state_manager=state,
        notifier=MagicMock(),
    )


def test_btc_fetch_strips_forming_mt5_bar(tmp_path):
    bars = _completed_then_forming(n=250, forming_close=45_000.0)
    broker = MagicMock()
    broker.get_bars.return_value = bars
    runner = _make_btc_runner(tmp_path, broker)

    fetched, from_yf = runner._fetch_daily_bars_with_source()
    assert from_yf is False
    assert len(fetched) == 250
    assert fetched["timestamp"].iloc[-1].date() < _server_today()


def test_btc_forming_bar_cross_does_not_enter(tmp_path):
    """A golden cross that exists ONLY because of the forming bar must not
    trigger an entry — the backtest would not have entered until the cross
    confirmed at the daily close."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter
    from src.strategies.btc_trend import golden_cross_signals

    bars = _completed_then_forming(n=250, forming_close=45_000.0)
    # Premise: forming row flips the 50/200 cross; settled rows do not.
    assert int(golden_cross_signals(bars, 50, 200).iloc[-1]) == 1
    assert int(golden_cross_signals(bars.iloc[:-1], 50, 200).iloc[-1]) == 0

    broker = MockMT5Adapter(
        symbol="BTCUSD.sim", initial_equity=100_000.0,
        price=float(bars["close"].iloc[-2]),
        volume_min=0.01, volume_step=0.01, contract_size_per_lot=1.0,
    )
    broker.seed_bars(bars)
    runner = _make_btc_runner(tmp_path, broker)

    runner._check_signal()

    assert runner._position is None


def test_btc_yfinance_fallback_strips_forming_bar(tmp_path):
    """The yfinance fallback path must also drop today's partial row (UTC
    date basis — BTC-USD trades 24/7, so yfinance always serves one)."""
    today_utc = datetime.now(timezone.utc).date()
    n = 250
    dates = pd.DatetimeIndex(
        pd.date_range(end=pd.Timestamp(today_utc), periods=n, freq="D"),
        name="Date",
    )
    close = 30_000.0 - np.arange(n)
    yf_frame = pd.DataFrame(
        {
            "Open": close, "High": close + 50.0,
            "Low": close - 50.0, "Close": close, "Volume": 1000,
        },
        index=dates,
    )

    fake_ticker = MagicMock()
    fake_ticker.history.return_value = yf_frame
    fake_yf = SimpleNamespace(Ticker=MagicMock(return_value=fake_ticker))

    broker = MagicMock()
    broker.get_bars.return_value = pd.DataFrame(
        columns=["timestamp", "open", "high", "low", "close", "volume"]
    )
    runner = _make_btc_runner(tmp_path, broker)

    orig = sys.modules.get("yfinance")
    sys.modules["yfinance"] = fake_yf  # type: ignore[assignment]
    try:
        fetched, from_yf = runner._fetch_daily_bars_with_source()
    finally:
        if orig is not None:
            sys.modules["yfinance"] = orig
        else:
            sys.modules.pop("yfinance", None)

    assert from_yf is True
    assert fetched["timestamp"].iloc[-1].date() < today_utc


# ---------------------------------------------------------------------------
# Forex runner — fetch strips the forming bar; completed weekend bars kept
# ---------------------------------------------------------------------------


def _make_forex_runner(tmp_path, broker):
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.forex_runner import ForexTrendRunner

    db_path = str(tmp_path / "test.db")
    config = {
        "broker": {
            "provider": "mt5",
            "mt5": {
                "symbol": "US500.sim",
                "server_tz": "Europe/Prague",
                "challenge_initial_balance": 100_000,
                "profit_target_pct": 0.10,
            },
            "forex": {
                "pairs": [
                    {"symbol": "GBPJPY.sim", "fast_ma_window": 5,
                     "slow_ma_window": 20, "atr_stop_mult": 2.0,
                     "position_size_pct": 0.10},
                ],
                "timeframe": "D1",
            },
        },
        "data": {"db_path": db_path},
        "risk": {"daily_loss_limit_pct": 0.03, "kill_switch_pct": 0.06},
    }
    db = Database(db_path)
    db.create_tables()
    state = StateManager(db, provider="mt5_forex")
    return ForexTrendRunner(
        config=config, broker=broker,
        state_manager=state, notifier=MagicMock(),
    )


def test_forex_fetch_strips_forming_mt5_bar(tmp_path):
    bars = _completed_then_forming(
        n=250, forming_close=200.0, base=180.0, slope=-0.01,
    )
    broker = MagicMock()
    broker.get_bars.return_value = bars
    runner = _make_forex_runner(tmp_path, broker)

    fetched, from_yf = runner._fetch_daily_bars_with_source("GBPJPY.sim")
    assert from_yf is False
    assert len(fetched) == 250
    assert fetched["timestamp"].iloc[-1].date() < _server_today()


def test_forex_fetch_keeps_completed_friday_bar(tmp_path):
    """Weekend fetch: last bar is Friday's completed bar — must survive."""
    bars = _completed_then_forming(n=250, base=180.0, slope=-0.01)
    bars["timestamp"] = bars["timestamp"] - pd.Timedelta(days=2)
    broker = MagicMock()
    broker.get_bars.return_value = bars
    runner = _make_forex_runner(tmp_path, broker)

    fetched, _ = runner._fetch_daily_bars_with_source("GBPJPY.sim")
    assert len(fetched) == 250
