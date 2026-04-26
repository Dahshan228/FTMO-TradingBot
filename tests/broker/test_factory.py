"""make_broker / make_bar_stream / make_order_stream factories."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest


def _alpaca_config():
    return {
        "broker": {
            "provider": "alpaca",
            "retry_attempts": 3,
            "retry_backoff_base": 1.0,
            "alpaca": {
                "base_url": "https://paper-api.alpaca.markets",
                "symbol": "SPY",
                "timeframe": "15Min",
            },
            "mt5": {},
        },
        "live": {"websocket": False, "bar_interval_minutes": 15, "websocket_feed": "iex"},
    }


def _mt5_config():
    return {
        "broker": {
            "provider": "mt5",
            "retry_attempts": 3,
            "retry_backoff_base": 1.0,
            "alpaca": {},
            "mt5": {
                "symbol": "US500",
                "timeframe": "M15",
                "server": "FTMO-Demo",
                "contract_size_per_lot": 1.0,
                "bar_poll_interval_s": 5,
                "order_poll_interval_s": 2,
            },
        },
        "live": {"websocket": False, "bar_interval_minutes": 15, "websocket_feed": "iex"},
    }


def test_make_broker_returns_alpaca_for_alpaca_provider(monkeypatch):
    monkeypatch.setenv("ALPACA_API_KEY", "k")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "s")

    from src.broker.main import make_broker
    from src.broker.adapter import AlpacaAdapter

    with patch("alpaca.trading.client.TradingClient"), \
         patch("alpaca.data.historical.StockHistoricalDataClient"):
        broker = make_broker(_alpaca_config())
    assert isinstance(broker, AlpacaAdapter)


def test_make_broker_returns_mt5_for_mt5_provider(mock_mt5, monkeypatch):
    monkeypatch.setenv("FTMO_MT5_ACCOUNT", "12345")
    monkeypatch.setenv("FTMO_MT5_PASSWORD", "secret")
    info = SimpleNamespace(
        name="US500", point=0.01, trade_contract_size=1.0,
        volume_min=0.01, volume_max=100.0, volume_step=0.01,
    )
    mock_mt5.symbols_get.return_value = [info]
    mock_mt5.symbol_info.return_value = info

    from src.broker.main import make_broker
    from src.broker.mt5_adapter import MT5Adapter

    broker = make_broker(_mt5_config())
    assert isinstance(broker, MT5Adapter)


def test_make_broker_raises_on_unknown_provider():
    from src.broker.main import make_broker
    bad = _alpaca_config()
    bad["broker"]["provider"] = "ibkr"
    with pytest.raises(ValueError, match="Unknown provider"):
        make_broker(bad)


def test_make_bar_stream_returns_none_when_websocket_disabled():
    from src.broker.main import make_bar_stream
    stream = make_bar_stream(_alpaca_config())
    assert stream is None


def test_make_bar_stream_returns_none_for_mt5_when_websocket_disabled():
    from src.broker.main import make_bar_stream
    stream = make_bar_stream(_mt5_config())
    assert stream is None


def test_active_symbol_alpaca():
    from src.broker.main import active_symbol
    assert active_symbol(_alpaca_config()) == "SPY"


def test_active_symbol_mt5():
    from src.broker.main import active_symbol
    assert active_symbol(_mt5_config()) == "US500"


def test_get_active_broker_config_alpaca():
    from src.broker.main import get_active_broker_config
    cfg = get_active_broker_config(_alpaca_config())
    assert cfg["base_url"] == "https://paper-api.alpaca.markets"
    assert cfg["timeframe"] == "15Min"


def test_get_active_broker_config_mt5():
    from src.broker.main import get_active_broker_config
    cfg = get_active_broker_config(_mt5_config())
    assert cfg["symbol"] == "US500"
    assert cfg["server"] == "FTMO-Demo"


def test_make_order_stream_raises_on_unknown_provider():
    from src.broker.main import make_order_stream
    bad = _alpaca_config()
    bad["broker"]["provider"] = "ibkr"
    with pytest.raises(ValueError, match="Unknown provider"):
        make_order_stream(bad)
