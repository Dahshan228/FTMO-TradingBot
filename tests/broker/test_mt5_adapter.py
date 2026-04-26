"""MT5Adapter -- connection lifecycle, symbol resolution, read methods."""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest


def _config():
    return {
        "broker": {
            "provider": "mt5",
            "retry_attempts": 3,
            "retry_backoff_base": 0.01,
            "mt5": {
                "symbol": "US500",
                "timeframe": "M15",
                "server": "FTMO-Demo",
                "contract_size_per_lot": 1.0,
                "bar_poll_interval_s": 5,
                "order_poll_interval_s": 2,
                "sl_modify_min_delta_bps": 5,
            },
        }
    }


def _seed_symbol_info(mt5, symbol="US500"):
    info = SimpleNamespace(
        name=symbol, point=0.01, trade_contract_size=1.0,
        volume_min=0.01, volume_max=100.0, volume_step=0.01,
    )
    mt5.symbols_get.return_value = [info]
    mt5.symbol_info.return_value = info
    return info


def test_initialize_calls_mt5_initialize_and_login(mock_mt5, monkeypatch):
    # Explicitly override all MT5 env vars (including any leaked from .env at
    # process startup via src/config.py load_dotenv()) so the adapter sees only
    # the values set here and uses the config-file server "FTMO-Demo".
    monkeypatch.setenv("FTMO_MT5_ACCOUNT", "12345")
    monkeypatch.setenv("FTMO_MT5_PASSWORD", "secret")
    monkeypatch.delenv("FTMO_MT5_SERVER", raising=False)
    _seed_symbol_info(mock_mt5)
    mock_mt5.account_info.return_value = SimpleNamespace(
        margin_mode=mock_mt5.ACCOUNT_MARGIN_MODE_RETAIL_NETTING,
        equity=100_000.0, balance=100_000.0, margin_free=100_000.0,
    )

    from src.broker.mt5_adapter import MT5Adapter
    a = MT5Adapter(_config())

    mock_mt5.initialize.assert_called_once()
    mock_mt5.login.assert_called_once_with(12345, password="secret", server="FTMO-Demo")


def test_initialize_warns_but_proceeds_on_hedging_mode(mock_mt5, monkeypatch, caplog):
    """FTMO Free Trial demos are hedging -- adapter must warn and proceed."""
    import logging
    monkeypatch.setenv("FTMO_MT5_ACCOUNT", "12345")
    monkeypatch.setenv("FTMO_MT5_PASSWORD", "secret")
    _seed_symbol_info(mock_mt5)
    mock_mt5.account_info.return_value = SimpleNamespace(
        margin_mode=mock_mt5.ACCOUNT_MARGIN_MODE_RETAIL_HEDGING,
        equity=100_000.0, balance=100_000.0, margin_free=100_000.0,
    )

    from src.broker.mt5_adapter import MT5Adapter
    with caplog.at_level(logging.WARNING):
        a = MT5Adapter(_config())
    assert a._is_hedging is True
    assert any("HEDGING mode" in r.message for r in caplog.records)


def test_initialize_fails_when_no_credentials(mock_mt5, monkeypatch):
    # Remove all MT5 credential env vars (including any loaded from .env by
    # src/config.py load_dotenv() at process startup) so the adapter raises.
    monkeypatch.delenv("FTMO_MT5_ACCOUNT", raising=False)
    monkeypatch.delenv("FTMO_MT5_PASSWORD", raising=False)
    monkeypatch.delenv("FTMO_MT5_SERVER", raising=False)
    _seed_symbol_info(mock_mt5)
    from src.broker.mt5_adapter import MT5Adapter
    with pytest.raises(EnvironmentError, match="FTMO_MT5_ACCOUNT"):
        MT5Adapter(_config())


def test_get_account_maps_fields(mock_mt5, monkeypatch):
    monkeypatch.setenv("FTMO_MT5_ACCOUNT", "12345")
    monkeypatch.setenv("FTMO_MT5_PASSWORD", "secret")
    _seed_symbol_info(mock_mt5)
    mock_mt5.account_info.return_value = SimpleNamespace(
        margin_mode=mock_mt5.ACCOUNT_MARGIN_MODE_RETAIL_NETTING,
        equity=99_500.0, balance=100_000.0, margin_free=80_000.0,
    )
    from src.broker.mt5_adapter import MT5Adapter
    a = MT5Adapter(_config())

    acct = a.get_account()
    assert acct.equity == 99_500.0
    assert acct.cash == 100_000.0
    assert acct.buying_power == 80_000.0


def test_get_position_returns_none_when_flat(mock_mt5, monkeypatch):
    monkeypatch.setenv("FTMO_MT5_ACCOUNT", "12345")
    monkeypatch.setenv("FTMO_MT5_PASSWORD", "secret")
    _seed_symbol_info(mock_mt5)
    mock_mt5.account_info.return_value = SimpleNamespace(
        margin_mode=mock_mt5.ACCOUNT_MARGIN_MODE_RETAIL_NETTING,
        equity=100_000.0, balance=100_000.0, margin_free=100_000.0,
    )
    mock_mt5.positions_get.return_value = ()  # MT5 returns empty tuple

    from src.broker.mt5_adapter import MT5Adapter
    a = MT5Adapter(_config())

    assert a.get_position("US500") is None


def test_get_position_maps_long_position(mock_mt5, monkeypatch):
    monkeypatch.setenv("FTMO_MT5_ACCOUNT", "12345")
    monkeypatch.setenv("FTMO_MT5_PASSWORD", "secret")
    _seed_symbol_info(mock_mt5)
    mock_mt5.account_info.return_value = SimpleNamespace(
        margin_mode=mock_mt5.ACCOUNT_MARGIN_MODE_RETAIL_NETTING,
        equity=100_000.0, balance=100_000.0, margin_free=100_000.0,
    )
    mock_mt5.positions_get.return_value = (
        SimpleNamespace(
            ticket=987654321, symbol="US500", volume=0.10,
            type=mock_mt5.POSITION_TYPE_BUY, price_open=5500.0,
            price_current=5510.0, profit=10.0,
        ),
    )

    from src.broker.mt5_adapter import MT5Adapter
    a = MT5Adapter(_config())

    pos = a.get_position("US500")
    assert pos is not None
    assert pos.side == "long"
    assert pos.qty == pytest.approx(0.10)
    assert pos.avg_entry_price == 5500.0
    assert pos.current_price == 5510.0
    assert pos.unrealized_pnl == 10.0


def test_get_bars_maps_M15_timeframe(mock_mt5, monkeypatch):
    monkeypatch.setenv("FTMO_MT5_ACCOUNT", "12345")
    monkeypatch.setenv("FTMO_MT5_PASSWORD", "secret")
    _seed_symbol_info(mock_mt5)
    mock_mt5.account_info.return_value = SimpleNamespace(
        margin_mode=mock_mt5.ACCOUNT_MARGIN_MODE_RETAIL_NETTING,
        equity=100_000.0, balance=100_000.0, margin_free=100_000.0,
    )
    mock_mt5.copy_rates_range.return_value = np.array([
        (1714062600, 5500.0, 5505.0, 5498.0, 5503.0, 1000, 0, 0),
    ], dtype=[
        ("time", "i8"), ("open", "f8"), ("high", "f8"), ("low", "f8"),
        ("close", "f8"), ("tick_volume", "i8"), ("spread", "i4"),
        ("real_volume", "i8"),
    ])

    from src.broker.mt5_adapter import MT5Adapter
    a = MT5Adapter(_config())

    bars = a.get_bars(
        symbol="US500", timeframe="M15",
        start=datetime(2026, 4, 25, 14, 30, tzinfo=timezone.utc),
        end=datetime(2026, 4, 25, 14, 45, tzinfo=timezone.utc),
    )
    args, _ = mock_mt5.copy_rates_range.call_args
    assert args[1] == mock_mt5.TIMEFRAME_M15
    assert len(bars) == 1
    assert bars.iloc[0]["close"] == 5503.0
    assert bars.iloc[0]["volume"] == 1000


# ------------------------------------------------------------------ #
# Task 6: submit_order, cancel_order, modify_stops, quantize_size     #
# ------------------------------------------------------------------ #

def _make_adapter(mock_mt5, monkeypatch, equity=100_000.0):
    monkeypatch.setenv("FTMO_MT5_ACCOUNT", "12345")
    monkeypatch.setenv("FTMO_MT5_PASSWORD", "secret")
    _seed_symbol_info(mock_mt5)
    mock_mt5.account_info.return_value = SimpleNamespace(
        margin_mode=mock_mt5.ACCOUNT_MARGIN_MODE_RETAIL_NETTING,
        equity=equity, balance=equity, margin_free=equity,
    )
    from src.broker.mt5_adapter import MT5Adapter
    return MT5Adapter(_config())


def test_submit_buy_order_attaches_sl_and_tp(mock_mt5, monkeypatch):
    a = _make_adapter(mock_mt5, monkeypatch)

    mock_mt5.order_send.return_value = SimpleNamespace(
        retcode=mock_mt5.TRADE_RETCODE_DONE,
        order=999_111,
        deal=999_112,
        volume=0.10,
        price=5500.0,
        comment="ok",
    )
    order = a.submit_order(
        side="buy", qty=0.10, symbol="US500",
        sl=5450.0, tp=5600.0,
    )

    sent = mock_mt5.order_send.call_args[0][0]
    assert sent["action"] == mock_mt5.TRADE_ACTION_DEAL
    assert sent["symbol"] == "US500"
    assert sent["volume"] == 0.10
    assert sent["type"] == mock_mt5.ORDER_TYPE_BUY
    assert sent["sl"] == 5450.0
    assert sent["tp"] == 5600.0
    assert "magic" in sent and isinstance(sent["magic"], int)
    assert order.status == "filled"
    assert order.filled_avg_price == 5500.0


def test_submit_order_idempotent_on_retry_finds_existing_position(mock_mt5, monkeypatch):
    """If mt5.order_send raises but the position landed, the next attempt
    should find the matching magic and return that ticket instead of double-submitting."""
    a = _make_adapter(mock_mt5, monkeypatch)

    captured_magic = []
    def order_send_raises_first(req):
        captured_magic.append(req["magic"])
        if len(captured_magic) == 1:
            raise ConnectionError("timeout")
        return SimpleNamespace(
            retcode=mock_mt5.TRADE_RETCODE_DONE, order=42, deal=43,
            volume=0.10, price=5500.0, comment="ok",
        )

    def positions_get_finds_match(symbol=None):
        magic = captured_magic[0]
        return (SimpleNamespace(
            ticket=12345, symbol="US500", volume=0.10,
            type=mock_mt5.POSITION_TYPE_BUY, price_open=5500.0,
            price_current=5500.0, profit=0.0, magic=magic,
        ),)

    mock_mt5.order_send.side_effect = order_send_raises_first
    mock_mt5.positions_get.side_effect = positions_get_finds_match

    order = a.submit_order(side="buy", qty=0.10, symbol="US500", sl=5450.0, tp=5600.0)
    assert order.id == "12345"
    # order_send should have been called exactly once (retry skipped because magic-scan found it)
    assert mock_mt5.order_send.call_count == 1


def test_submit_order_raises_on_no_money(mock_mt5, monkeypatch):
    a = _make_adapter(mock_mt5, monkeypatch)
    mock_mt5.order_send.return_value = SimpleNamespace(
        retcode=mock_mt5.TRADE_RETCODE_NO_MONEY,
        order=0, deal=0, volume=0.0, price=0.0,
        comment="not enough money",
    )
    from src.broker.adapter import BrokerAPIError
    with pytest.raises(BrokerAPIError, match="NO_MONEY"):
        a.submit_order(side="buy", qty=0.10, symbol="US500", sl=5450.0, tp=5600.0)


def test_quantize_size_lot_floor(mock_mt5, monkeypatch):
    a = _make_adapter(mock_mt5, monkeypatch)
    # 5% x $100k @ 5500 = $5000 notional / (5500 x 1.0 contract_size) = 0.909 lots
    # Floor to volume_step 0.01 -> 0.90
    lots = a.quantize_size(size_frac=0.05, equity=100_000.0, price=5500.0)
    assert lots == pytest.approx(0.90)


def test_quantize_size_below_min_returns_zero(mock_mt5, monkeypatch):
    a = _make_adapter(mock_mt5, monkeypatch)
    lots = a.quantize_size(size_frac=0.0001, equity=100_000.0, price=5500.0)
    assert lots == 0.0


def test_modify_stops_sends_sltp_action(mock_mt5, monkeypatch):
    a = _make_adapter(mock_mt5, monkeypatch)
    mock_mt5.order_send.return_value = SimpleNamespace(
        retcode=mock_mt5.TRADE_RETCODE_DONE, comment="ok",
    )
    a.modify_stops(position_ref="12345", sl=5470.0, tp=5610.0)
    sent = mock_mt5.order_send.call_args[0][0]
    assert sent["action"] == mock_mt5.TRADE_ACTION_SLTP
    assert sent["position"] == 12345
    assert sent["sl"] == 5470.0
    assert sent["tp"] == 5610.0


# ------------------------------------------------------------------ #
# Hedging-mode tests                                                   #
# ------------------------------------------------------------------ #

def test_hedging_close_uses_position_ticket(mock_mt5, monkeypatch):
    """When in hedging mode and an opposite-side position exists, submit_order
    must include `position=<ticket>` so MT5 closes the existing position
    rather than opening a hedge."""
    monkeypatch.setenv("FTMO_MT5_ACCOUNT", "12345")
    monkeypatch.setenv("FTMO_MT5_PASSWORD", "secret")
    _seed_symbol_info(mock_mt5)
    mock_mt5.account_info.return_value = SimpleNamespace(
        margin_mode=mock_mt5.ACCOUNT_MARGIN_MODE_RETAIL_HEDGING,
        equity=100_000.0, balance=100_000.0, margin_free=100_000.0,
    )
    # Existing long position with ticket 999
    mock_mt5.positions_get.return_value = (
        SimpleNamespace(
            ticket=999, symbol="US500", volume=0.10,
            type=mock_mt5.POSITION_TYPE_BUY, price_open=5500.0,
            price_current=5500.0, profit=0.0, magic=0,
        ),
    )
    mock_mt5.order_send.return_value = SimpleNamespace(
        retcode=mock_mt5.TRADE_RETCODE_DONE, order=42, deal=43,
        volume=0.10, price=5500.0, comment="ok",
    )

    from src.broker.mt5_adapter import MT5Adapter
    a = MT5Adapter(_config())
    a.submit_order(side="sell", qty=0.10, symbol="US500", sl=None, tp=None)

    sent = mock_mt5.order_send.call_args[0][0]
    assert sent["position"] == 999, "Hedging close must include the position ticket"
    assert sent["volume"] == 0.10


def test_hedging_partial_close_caps_volume_at_existing(mock_mt5, monkeypatch):
    """Defensive: if engine sends qty > existing.volume, adapter caps at existing."""
    monkeypatch.setenv("FTMO_MT5_ACCOUNT", "12345")
    monkeypatch.setenv("FTMO_MT5_PASSWORD", "secret")
    _seed_symbol_info(mock_mt5)
    mock_mt5.account_info.return_value = SimpleNamespace(
        margin_mode=mock_mt5.ACCOUNT_MARGIN_MODE_RETAIL_HEDGING,
        equity=100_000.0, balance=100_000.0, margin_free=100_000.0,
    )
    mock_mt5.positions_get.return_value = (
        SimpleNamespace(
            ticket=999, symbol="US500", volume=0.05,
            type=mock_mt5.POSITION_TYPE_BUY, price_open=5500.0,
            price_current=5500.0, profit=0.0, magic=0,
        ),
    )
    mock_mt5.order_send.return_value = SimpleNamespace(
        retcode=mock_mt5.TRADE_RETCODE_DONE, order=42, deal=43,
        volume=0.05, price=5500.0, comment="ok",
    )

    from src.broker.mt5_adapter import MT5Adapter
    a = MT5Adapter(_config())
    a.submit_order(side="sell", qty=0.10, symbol="US500", sl=None, tp=None)

    sent = mock_mt5.order_send.call_args[0][0]
    assert sent["volume"] == 0.05  # capped at existing


def test_hedging_open_does_not_use_position_field(mock_mt5, monkeypatch):
    """When no opposite-side position exists, the request must NOT include
    a position field (otherwise MT5 rejects with INVALID_REQUEST)."""
    monkeypatch.setenv("FTMO_MT5_ACCOUNT", "12345")
    monkeypatch.setenv("FTMO_MT5_PASSWORD", "secret")
    _seed_symbol_info(mock_mt5)
    mock_mt5.account_info.return_value = SimpleNamespace(
        margin_mode=mock_mt5.ACCOUNT_MARGIN_MODE_RETAIL_HEDGING,
        equity=100_000.0, balance=100_000.0, margin_free=100_000.0,
    )
    mock_mt5.positions_get.return_value = ()  # flat
    mock_mt5.order_send.return_value = SimpleNamespace(
        retcode=mock_mt5.TRADE_RETCODE_DONE, order=42, deal=43,
        volume=0.10, price=5500.0, comment="ok",
    )

    from src.broker.mt5_adapter import MT5Adapter
    a = MT5Adapter(_config())
    a.submit_order(side="buy", qty=0.10, symbol="US500", sl=5450.0, tp=5600.0)

    sent = mock_mt5.order_send.call_args[0][0]
    assert "position" not in sent, "Open request must not include position field"
    assert sent["volume"] == 0.10
    assert sent["sl"] == 5450.0


# ------------------------------------------------------------------ #
# H3 — SL verification after successful submit                        #
# ------------------------------------------------------------------ #

def test_submit_order_verifies_sl_attached_after_fill(mock_mt5, monkeypatch):
    """After submit_order success, must verify the broker actually attached
    the requested SL. If missing (sl=0), attempt modify_stops as a defensive
    fallback."""
    a = _make_adapter(mock_mt5, monkeypatch)

    # Position landed but SL was silently dropped by the broker (sl=0)
    dropped_position = SimpleNamespace(
        ticket=999_111, symbol="US500", volume=0.10,
        type=mock_mt5.POSITION_TYPE_BUY, price_open=5500.0,
        price_current=5500.0, profit=0.0, magic=0, sl=0.0, tp=5600.0,
    )
    mock_mt5.positions_get.return_value = (dropped_position,)

    # First order_send fills the trade; second is the defensive SLTP modify.
    mock_mt5.order_send.side_effect = [
        SimpleNamespace(
            retcode=mock_mt5.TRADE_RETCODE_DONE, order=999_111, deal=999_112,
            volume=0.10, price=5500.0, comment="ok",
        ),
        SimpleNamespace(retcode=mock_mt5.TRADE_RETCODE_DONE, comment="sltp ok"),
    ]

    order = a.submit_order(side="buy", qty=0.10, symbol="US500", sl=5450.0, tp=5600.0)

    assert order.status == "filled"
    # Two order_send calls: the DEAL, then the defensive SLTP.
    assert mock_mt5.order_send.call_count == 2
    sltp_call = mock_mt5.order_send.call_args_list[1][0][0]
    assert sltp_call["action"] == mock_mt5.TRADE_ACTION_SLTP
    assert sltp_call["sl"] == 5450.0


def test_submit_order_no_sl_verify_when_stops_not_requested(mock_mt5, monkeypatch):
    """When sl and tp are both None (close order), SL verification is skipped."""
    a = _make_adapter(mock_mt5, monkeypatch)

    mock_mt5.order_send.return_value = SimpleNamespace(
        retcode=mock_mt5.TRADE_RETCODE_DONE, order=42, deal=43,
        volume=0.10, price=5500.0, comment="ok",
    )
    # No positions to verify (flat after close)
    mock_mt5.positions_get.return_value = ()

    a.submit_order(side="sell", qty=0.10, symbol="US500", sl=None, tp=None)

    # Only one order_send — no defensive SLTP call.
    assert mock_mt5.order_send.call_count == 1


def test_submit_order_raises_when_defensive_modify_also_fails(mock_mt5, monkeypatch):
    """If the position is naked AND the defensive modify_stops also fails,
    BrokerAPIError must be raised so the live loop can halt."""
    from src.broker.adapter import BrokerAPIError
    a = _make_adapter(mock_mt5, monkeypatch)

    dropped_position = SimpleNamespace(
        ticket=77, symbol="US500", volume=0.10,
        type=mock_mt5.POSITION_TYPE_BUY, price_open=5500.0,
        price_current=5500.0, profit=0.0, magic=0, sl=0.0, tp=0.0,
    )
    mock_mt5.positions_get.return_value = (dropped_position,)

    # First call fills the trade; second (defensive modify) fails.
    mock_mt5.order_send.side_effect = [
        SimpleNamespace(
            retcode=mock_mt5.TRADE_RETCODE_DONE, order=77, deal=78,
            volume=0.10, price=5500.0, comment="ok",
        ),
        SimpleNamespace(retcode=mock_mt5.TRADE_RETCODE_NO_MONEY, comment="fail"),
    ]

    with pytest.raises(BrokerAPIError, match="naked"):
        a.submit_order(side="buy", qty=0.10, symbol="US500", sl=5450.0, tp=5600.0)
