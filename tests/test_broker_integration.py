from __future__ import annotations

"""Integration test — full mock trading session through LiveTradingLoop."""

import tempfile
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from src.broker.discord import DiscordNotifier
from src.broker.live_loop import LiveTradingLoop
from src.broker.mock_adapter import MockAdapter
from src.broker.news_gate import NewsGate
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
            "cooldown_bars": 0,
            "cooldown_minutes": 0,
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


def _make_bars(n: int = 60) -> pd.DataFrame:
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


def _setup():
    config = _make_config()
    bars = _make_bars()
    adapter = MockAdapter(equity=100_000, fill_price=470.0, bars=bars)

    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    db = Database(tmp.name)
    db.create_tables()

    engine = ExecutionEngine(config, win_rate=0.55, avg_win=0.02, avg_loss=0.015)
    news_gate = NewsGate("/nonexistent.json", 30, 15)
    state_mgr = StateManager(db)
    notifier = DiscordNotifier(webhook_url=None)

    loop = LiveTradingLoop(
        config=config,
        broker=adapter,
        engine=engine,
        news_gate=news_gate,
        state_manager=state_mgr,
        notifier=notifier,
    )
    return loop, engine, adapter, state_mgr


class TestBrokerIntegration:
    def test_size_to_shares_calculation(self):
        loop, engine, adapter, state_mgr = _setup()
        qty = loop._size_to_shares(0.08, 100_000, 470.0)
        assert qty == 17

    def test_state_persistence_roundtrip(self):
        loop, engine, adapter, state_mgr = _setup()

        ts = datetime(2024, 1, 2, 10, 30)
        actions = engine.on_bar(0, ts, 470.0, 472.0, 468.0, 470.0, 0.6, 5.0)
        assert engine.position is not None

        state_mgr.save_position(engine.position)
        state_mgr.save_risk_state(0.0, 0.0)
        state_mgr.save_last_trade_time(ts)

        loaded_pos = state_mgr.load_position()
        assert loaded_pos is not None
        assert loaded_pos.side == engine.position.side
        assert loaded_pos.entry_price == engine.position.entry_price

    def test_mock_adapter_order_flow(self):
        _, _, adapter, _ = _setup()
        order = adapter.submit_order("buy", 10, "SPY")
        assert order.status == "filled"
        assert order.filled_qty == 10

        pos = adapter.get_position("SPY")
        assert pos is not None
        assert pos.side == "long"
        assert pos.qty == 10

        adapter.fill_price = 475.0
        order = adapter.submit_order("sell", 10, "SPY")
        assert order.status == "filled"

        pos = adapter.get_position("SPY")
        assert pos is None

        assert len(adapter.order_history) == 2
