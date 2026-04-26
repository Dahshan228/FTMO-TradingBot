"""main.py wires FTMOCompliance into LiveTradingLoop when provider=mt5."""
from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch


def _mt5_config(tmp_path):
    return {
        "broker": {
            "provider": "mt5",
            "retry_attempts": 3,
            "retry_backoff_base": 1.0,
            "alpaca": {},
            "mt5": {
                "symbol": "US500", "timeframe": "M15", "server": "FTMO-Demo",
                "contract_size_per_lot": 1.0, "bar_poll_interval_s": 5,
                "order_poll_interval_s": 2, "sl_modify_min_delta_bps": 5,
                "challenge_initial_balance": 100_000, "profit_target_pct": 0.10,
                "server_tz": "Europe/Prague",
                "reconcile_qty_tolerance": 0,
                "reconcile_price_tolerance_bps": 25.0,
            },
        },
        "data": {"db_path": str(tmp_path / "test.db")},
        "model": {},
        "live": {
            "websocket": False, "bar_interval_minutes": 15,
            "feature_lookback_days": 365, "timezone": "US/Eastern",
        },
        "execution": {},
        "risk": {"daily_loss_limit_pct": 0.03, "kill_switch_pct": 0.06},
        "news": {"enabled": False, "calendar_path": "config/economic_calendar.json"},
    }


def _alpaca_config(tmp_path):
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
        "data": {"db_path": str(tmp_path / "test.db")},
        "model": {},
        "live": {
            "websocket": False, "bar_interval_minutes": 15,
            "feature_lookback_days": 365, "timezone": "US/Eastern",
        },
        "execution": {},
        "risk": {"daily_loss_limit_pct": 0.03, "kill_switch_pct": 0.06},
        "news": {"enabled": False, "calendar_path": "config/economic_calendar.json"},
    }


def _make_flat_broker():
    """Return a mock broker adapter that reports no open position."""
    broker = MagicMock()
    broker.get_position.return_value = None
    broker.get_account.return_value = SimpleNamespace(equity=100_000.0)
    return broker


def test_ftmo_compliance_built_when_provider_mt5(mock_mt5, monkeypatch, tmp_path):
    monkeypatch.setenv("FTMO_MT5_ACCOUNT", "12345")
    monkeypatch.setenv("FTMO_MT5_PASSWORD", "secret")
    monkeypatch.setattr(sys, "argv", ["main.py"])

    info = SimpleNamespace(
        name="US500", point=0.01, trade_contract_size=1.0,
        volume_min=0.01, volume_max=100.0, volume_step=0.01,
    )
    mock_mt5.symbols_get.return_value = [info]
    mock_mt5.symbol_info.return_value = info
    mock_mt5.positions_get.return_value = ()

    captured = {}

    def fake_loop_init(self, *args, **kwargs):
        captured["ftmo_compliance"] = kwargs.get("ftmo_compliance")
        captured["broker"] = kwargs.get("broker")

    config = _mt5_config(tmp_path)
    fake_broker = _make_flat_broker()

    with patch("src.broker.main.LiveTradingLoop.__init__", fake_loop_init), \
         patch("src.broker.main.LiveTradingLoop.start", lambda self: None), \
         patch("src.broker.main.load_config", return_value=config), \
         patch("src.broker.main.ExecutionEngine", MagicMock()), \
         patch("src.broker.main.load_sizing_stats", return_value=None), \
         patch("src.broker.main.make_broker", return_value=fake_broker):
        from src.broker.main import main
        main()

    assert captured["ftmo_compliance"] is not None
    assert captured["ftmo_compliance"].initial_balance == 100_000.0
    assert captured["ftmo_compliance"].profit_target_pct == 0.10


def test_alpaca_path_does_not_build_ftmo_compliance(monkeypatch, tmp_path):
    monkeypatch.setenv("ALPACA_API_KEY", "k")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "s")
    monkeypatch.setattr(sys, "argv", ["main.py"])

    captured = {}

    def fake_loop_init(self, *args, **kwargs):
        captured["ftmo_compliance"] = kwargs.get("ftmo_compliance")

    config = _alpaca_config(tmp_path)
    fake_broker = _make_flat_broker()

    with patch("src.broker.main.LiveTradingLoop.__init__", fake_loop_init), \
         patch("src.broker.main.LiveTradingLoop.start", lambda self: None), \
         patch("src.broker.main.load_config", return_value=config), \
         patch("src.broker.main.ExecutionEngine", MagicMock()), \
         patch("src.broker.main.load_sizing_stats", return_value=None), \
         patch("src.broker.main.make_broker", return_value=fake_broker):
        from src.broker.main import main
        main()

    assert captured["ftmo_compliance"] is None
