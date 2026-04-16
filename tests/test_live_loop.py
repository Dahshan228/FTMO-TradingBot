from __future__ import annotations

"""Tests for src/broker/live_loop.py."""

import tempfile
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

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
            "max_open_orders": 1,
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
