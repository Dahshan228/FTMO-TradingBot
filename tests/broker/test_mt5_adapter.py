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


def _seed_symbol_info(mt5, symbol="US500", filling_mode=None):
    if filling_mode is None:
        filling_mode = mt5.SYMBOL_FILLING_FOK | mt5.SYMBOL_FILLING_IOC
    info = SimpleNamespace(
        name=symbol, point=0.01, trade_contract_size=1.0,
        volume_min=0.01, volume_max=100.0, volume_step=0.01,
        filling_mode=filling_mode,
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


def test_get_position_carries_ticket_ref(mock_mt5, monkeypatch):
    """get_position must expose the broker ticket as ``ref``.

    In hedging mode positions_get can return the scale-on-profit ADD-ON
    leg first; the runners' close-time lot-drift reconcile needs the
    ticket to confirm the read is for THEIR leg before adopting its
    volume (audit 2026-06-09 LOW finding).
    """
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
    assert pos.ref == "987654321"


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


def test_submit_order_done_partial_returns_partial_without_retry(mock_mt5, monkeypatch):
    """MT5's DONE_PARTIAL retcode (10010) means the broker accepted only part
    of the volume. Treating it as a retryable error and re-issuing the order
    risks double-filling on top of the existing partial fill. The success
    path must be entered with the broker's confirmed partial volume."""
    a = _make_adapter(mock_mt5, monkeypatch)

    captured_magic = []
    def order_send(req):
        captured_magic.append(req["magic"])
        return SimpleNamespace(
            retcode=mock_mt5.TRADE_RETCODE_DONE_PARTIAL,
            order=88, deal=89,
            volume=0.05, price=5500.0,
            comment="partial fill",
        )

    def positions_get(symbol=None):
        magic = captured_magic[0] if captured_magic else 0
        return (SimpleNamespace(
            ticket=99, symbol="US500", volume=0.05,
            type=mock_mt5.POSITION_TYPE_BUY, price_open=5500.0,
            price_current=5500.0, profit=0.0, magic=magic,
        ),)

    mock_mt5.order_send.side_effect = order_send
    mock_mt5.positions_get.side_effect = positions_get

    order = a.submit_order(side="buy", qty=0.10, symbol="US500", sl=5450.0, tp=5600.0)
    # ``order.id`` is the MT5 deal/order id (matching the DONE path); the
    # position ticket (99) is reachable via positions_get for SL modify ops.
    assert order.id == "88"
    assert order.filled_qty == pytest.approx(0.05)
    assert order.status == "partially_filled"
    # Critical: order_send called exactly ONCE — DONE_PARTIAL must not retry.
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
    # 5% x $100k @ 5500 = $5000 notional / (5500 x 1.0 contract_size) = 0.909 lots.
    # Round-to-nearest 0.01 step -> 0.91 (was 0.90 with floor; round is closer
    # to backtest's continuous-lot semantics).
    lots = a.quantize_size(size_frac=0.05, equity=100_000.0, price=5500.0)
    assert lots == pytest.approx(0.91)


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


def test_modify_stops_treats_no_changes_as_success(mock_mt5, monkeypatch):
    """retcode 10025 means SL/TP already match what we sent — no-op success.

    Without this guard, the adapter raises BrokerAPIError every bar where
    the trailing SL hasn't moved enough to exceed the modify-min-delta
    threshold but the live_loop still pushes the same value, causing 100+
    spurious WARNING log lines per trading day.
    """
    a = _make_adapter(mock_mt5, monkeypatch)
    mock_mt5.order_send.return_value = SimpleNamespace(
        retcode=mock_mt5.TRADE_RETCODE_NO_CHANGES, comment="no changes",
    )
    # Must not raise — NO_CHANGES is success: stop already at the requested level.
    a.modify_stops(position_ref="12345", sl=5470.0, tp=5610.0)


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


# ------------------------------------------------------------------ #
# Filling-mode selection (BTC retcode 10030 fix)                       #
# ------------------------------------------------------------------ #

def test_submit_order_uses_fok_when_symbol_advertises_fok_only(mock_mt5, monkeypatch):
    """BTCUSD.sim on FTMO advertises filling_mode=SYMBOL_FILLING_FOK and
    rejects IOC with retcode 10030. Adapter must pick FOK from the symbol
    bitmask, not the legacy hardcoded IOC."""
    monkeypatch.setenv("FTMO_MT5_ACCOUNT", "12345")
    monkeypatch.setenv("FTMO_MT5_PASSWORD", "secret")
    _seed_symbol_info(mock_mt5, filling_mode=mock_mt5.SYMBOL_FILLING_FOK)
    mock_mt5.account_info.return_value = SimpleNamespace(
        margin_mode=mock_mt5.ACCOUNT_MARGIN_MODE_RETAIL_NETTING,
        equity=100_000.0, balance=100_000.0, margin_free=100_000.0,
    )
    mock_mt5.order_send.return_value = SimpleNamespace(
        retcode=mock_mt5.TRADE_RETCODE_DONE, order=1, deal=2,
        volume=0.10, price=5500.0, comment="ok",
    )

    from src.broker.mt5_adapter import MT5Adapter
    a = MT5Adapter(_config())
    a.submit_order(side="buy", qty=0.10, symbol="US500", sl=5450.0, tp=5600.0)

    sent = mock_mt5.order_send.call_args[0][0]
    assert sent["type_filling"] == mock_mt5.ORDER_FILLING_FOK


def test_submit_order_uses_ioc_when_symbol_advertises_ioc_only(mock_mt5, monkeypatch):
    """If a symbol's bitmask advertises IOC only, adapter picks IOC (not FOK)."""
    monkeypatch.setenv("FTMO_MT5_ACCOUNT", "12345")
    monkeypatch.setenv("FTMO_MT5_PASSWORD", "secret")
    _seed_symbol_info(mock_mt5, filling_mode=mock_mt5.SYMBOL_FILLING_IOC)
    mock_mt5.account_info.return_value = SimpleNamespace(
        margin_mode=mock_mt5.ACCOUNT_MARGIN_MODE_RETAIL_NETTING,
        equity=100_000.0, balance=100_000.0, margin_free=100_000.0,
    )
    mock_mt5.order_send.return_value = SimpleNamespace(
        retcode=mock_mt5.TRADE_RETCODE_DONE, order=1, deal=2,
        volume=0.10, price=5500.0, comment="ok",
    )

    from src.broker.mt5_adapter import MT5Adapter
    a = MT5Adapter(_config())
    a.submit_order(side="buy", qty=0.10, symbol="US500", sl=5450.0, tp=5600.0)

    sent = mock_mt5.order_send.call_args[0][0]
    assert sent["type_filling"] == mock_mt5.ORDER_FILLING_IOC


def test_submit_order_swaps_filling_on_invalid_fill_retcode(mock_mt5, monkeypatch):
    """If broker rejects with retcode 10030 INVALID_FILL despite the symbol
    bitmask claiming support, adapter swaps FOK<->IOC and retries. Defends
    against incorrect symbol metadata from the broker."""
    monkeypatch.setenv("FTMO_MT5_ACCOUNT", "12345")
    monkeypatch.setenv("FTMO_MT5_PASSWORD", "secret")
    _seed_symbol_info(mock_mt5, filling_mode=mock_mt5.SYMBOL_FILLING_IOC)
    mock_mt5.account_info.return_value = SimpleNamespace(
        margin_mode=mock_mt5.ACCOUNT_MARGIN_MODE_RETAIL_NETTING,
        equity=100_000.0, balance=100_000.0, margin_free=100_000.0,
    )
    mock_mt5.positions_get.return_value = ()

    # Record type_filling at call time. MagicMock's call_args_list stores
    # request dicts by reference, so the adapter's in-place dict mutation
    # would otherwise overwrite the captured first-call value.
    fillings_seen: list[int] = []

    def order_send_records(req):
        fillings_seen.append(req["type_filling"])
        if len(fillings_seen) == 1:
            return SimpleNamespace(
                retcode=mock_mt5.TRADE_RETCODE_INVALID_FILL,
                order=0, deal=0, volume=0.0, price=0.0,
                comment="Unsupported filling mode",
            )
        return SimpleNamespace(
            retcode=mock_mt5.TRADE_RETCODE_DONE, order=1, deal=2,
            volume=0.10, price=5500.0, comment="ok",
        )

    mock_mt5.order_send.side_effect = order_send_records

    from src.broker.mt5_adapter import MT5Adapter
    a = MT5Adapter(_config())
    order = a.submit_order(side="buy", qty=0.10, symbol="US500", sl=None, tp=None)

    assert order.status == "filled"
    assert len(fillings_seen) == 2
    assert fillings_seen[0] == mock_mt5.ORDER_FILLING_IOC
    assert fillings_seen[1] == mock_mt5.ORDER_FILLING_FOK


def test_submit_order_raises_when_both_fillings_rejected(mock_mt5, monkeypatch):
    """If both FOK and IOC return INVALID_FILL, raise BrokerAPIError so the
    bot doesn't retry forever and the operator gets a visible error."""
    from src.broker.adapter import BrokerAPIError
    monkeypatch.setenv("FTMO_MT5_ACCOUNT", "12345")
    monkeypatch.setenv("FTMO_MT5_PASSWORD", "secret")
    _seed_symbol_info(mock_mt5, filling_mode=mock_mt5.SYMBOL_FILLING_FOK)
    mock_mt5.account_info.return_value = SimpleNamespace(
        margin_mode=mock_mt5.ACCOUNT_MARGIN_MODE_RETAIL_NETTING,
        equity=100_000.0, balance=100_000.0, margin_free=100_000.0,
    )
    mock_mt5.positions_get.return_value = ()
    mock_mt5.order_send.return_value = SimpleNamespace(
        retcode=mock_mt5.TRADE_RETCODE_INVALID_FILL,
        order=0, deal=0, volume=0.0, price=0.0,
        comment="Unsupported filling mode",
    )

    from src.broker.mt5_adapter import MT5Adapter
    a = MT5Adapter(_config())
    with pytest.raises(BrokerAPIError, match="INVALID_FILL"):
        a.submit_order(side="buy", qty=0.10, symbol="US500", sl=None, tp=None)


# ------------------------------------------------------------------ #
# Forex sizing — quantize_size uses order_calc_profit                  #
# ------------------------------------------------------------------ #

def _seed_forex_symbol_info(mt5, symbol="GBPJPY.sim"):
    """Forex pair: contract_size=100,000, volume_min=0.01, FOK supported.

    Seeds both the forex pair AND the config-default ``US500`` so the
    strict symbol resolver in adapter __init__ doesn't fail when no
    explicit equity-bot symbol is wired up by the test.
    """
    fx = SimpleNamespace(
        name=symbol, point=0.001, trade_contract_size=100_000.0,
        volume_min=0.01, volume_max=100.0, volume_step=0.01,
        filling_mode=mt5.SYMBOL_FILLING_FOK,
    )
    us500 = SimpleNamespace(
        name="US500", point=0.01, trade_contract_size=1.0,
        volume_min=0.01, volume_max=100.0, volume_step=0.01,
        filling_mode=mt5.SYMBOL_FILLING_FOK | mt5.SYMBOL_FILLING_IOC,
    )
    registry = {symbol: fx, "US500": us500}
    mt5.symbols_get.side_effect = lambda group=None: list(registry.values())
    mt5.symbol_info.side_effect = lambda name: registry.get(name)
    return fx


def test_quantize_size_forex_uses_calc_profit(mock_mt5, monkeypatch):
    """The legacy formula notional/(price*contract_size) returns 0.0002 lots
    for forex (below 0.01 min). The new formula uses order_calc_profit to
    derive lots via PnL-per-1%-move and gets a usable lot size for forex."""
    monkeypatch.setenv("FTMO_MT5_ACCOUNT", "12345")
    monkeypatch.setenv("FTMO_MT5_PASSWORD", "secret")
    _seed_forex_symbol_info(mock_mt5, symbol="GBPJPY.sim")
    mock_mt5.account_info.return_value = SimpleNamespace(
        margin_mode=mock_mt5.ACCOUNT_MARGIN_MODE_RETAIL_NETTING,
        equity=100_000.0, balance=100_000.0, margin_free=100_000.0,
    )
    # GBPJPY at 215.66 → 217.82 (1% move). Per FTMO/FX engine, 1 lot of
    # GBPJPY P&L is roughly 100,000 GBP × 2.1566 JPY/GBP ÷ 159 USD/JPY
    # ≈ $1356. Stub that here.
    mock_mt5.order_calc_profit.side_effect = None
    mock_mt5.order_calc_profit.return_value = 1356.0

    from src.broker.mt5_adapter import MT5Adapter
    a = MT5Adapter(_config())

    # 5% size on $100K → target $50 PnL per 1% move. raw_lots = 50/1356 ≈ 0.0369.
    # Round-to-nearest 0.01 → 0.04 (was 0.03 with floor; round closer to target).
    lots = a.quantize_size(
        size_frac=0.05, equity=100_000.0, price=215.66, symbol="GBPJPY.sim",
    )
    assert lots == pytest.approx(0.04)


def test_quantize_size_falls_back_when_calc_profit_returns_none(mock_mt5, monkeypatch):
    """When order_calc_profit returns None (older SDK or broker glitch),
    quantize_size falls back to the legacy notional/contract_size formula."""
    monkeypatch.setenv("FTMO_MT5_ACCOUNT", "12345")
    monkeypatch.setenv("FTMO_MT5_PASSWORD", "secret")
    _seed_symbol_info(mock_mt5)  # contract_size=1, US500-style
    mock_mt5.account_info.return_value = SimpleNamespace(
        margin_mode=mock_mt5.ACCOUNT_MARGIN_MODE_RETAIL_NETTING,
        equity=100_000.0, balance=100_000.0, margin_free=100_000.0,
    )
    mock_mt5.order_calc_profit.side_effect = None
    mock_mt5.order_calc_profit.return_value = None

    from src.broker.mt5_adapter import MT5Adapter
    a = MT5Adapter(_config())

    # Legacy: 5% × 100K / (5500 × 1) = 0.909 → round to nearest 0.01 step → 0.91
    lots = a.quantize_size(size_frac=0.05, equity=100_000.0, price=5500.0)
    assert lots == pytest.approx(0.91)


def test_quantize_size_floor_handles_fp_boundary(mock_mt5, monkeypatch):
    """0.30 / 0.01 = 29.999... in float; without tolerance, math.floor drops
    one full step. With +1e-9 tolerance, the lot count rounds correctly to 30."""
    monkeypatch.setenv("FTMO_MT5_ACCOUNT", "12345")
    monkeypatch.setenv("FTMO_MT5_PASSWORD", "secret")
    _seed_symbol_info(mock_mt5)
    mock_mt5.account_info.return_value = SimpleNamespace(
        margin_mode=mock_mt5.ACCOUNT_MARGIN_MODE_RETAIL_NETTING,
        equity=100_000.0, balance=100_000.0, margin_free=100_000.0,
    )
    # Configure order_calc_profit so raw_lots lands exactly on 0.30:
    # target_pnl = 0.30 × 0.01 × 100_000 = 300; one_lot_pnl = 1000;
    # raw_lots = 300/1000 = 0.30 exactly. Test that floor doesn't drop a step.
    mock_mt5.order_calc_profit.side_effect = None
    mock_mt5.order_calc_profit.return_value = 1000.0

    from src.broker.mt5_adapter import MT5Adapter
    a = MT5Adapter(_config())
    lots = a.quantize_size(size_frac=0.30, equity=100_000.0, price=5500.0)
    assert lots == pytest.approx(0.30)


# ------------------------------------------------------------------ #
# Idempotency — final magic-scan after retry exhaustion                #
# ------------------------------------------------------------------ #

def test_submit_order_recovers_on_final_attempt_landed(mock_mt5, monkeypatch):
    """If every order_send attempt raises but the order actually landed
    broker-side at some point, adapter must eventually find it via the
    magic+comment scan and return the filled Order rather than raising."""
    a = _make_adapter(mock_mt5, monkeypatch)

    captured_magic: list[int] = []
    captured_comment: list[str] = []

    def order_send_always_raises(req):
        captured_magic.append(req["magic"])
        captured_comment.append(req["comment"])
        raise ConnectionError("flaky connection")

    landed_position = SimpleNamespace(
        ticket=4242, symbol="US500", volume=0.10,
        type=mock_mt5.POSITION_TYPE_BUY, price_open=5500.0,
        price_current=5500.0, profit=0.0,
    )

    pos_call_count = {"n": 0}

    def positions_get_finds_on_last_scan(symbol=None):
        # First few scans (between retries) report empty so the loop keeps
        # retrying. The final scan after retry exhaustion finds it.
        pos_call_count["n"] += 1
        if pos_call_count["n"] >= 4 and captured_magic:
            landed_position.magic = captured_magic[0]
            landed_position.comment = captured_comment[0]
            return (landed_position,)
        return ()

    mock_mt5.order_send.side_effect = order_send_always_raises
    mock_mt5.positions_get.side_effect = positions_get_finds_on_last_scan

    order = a.submit_order(side="buy", qty=0.10, symbol="US500", sl=5450.0, tp=5600.0)
    assert order.id == "4242"
    assert order.status == "filled"


# ------------------------------------------------------------------ #
# modify_stops / cancel_order — MARKET_CLOSED quiet path               #
# ------------------------------------------------------------------ #

def test_modify_stops_raises_market_closed_on_closed_market(mock_mt5, monkeypatch):
    """When the broker reports MARKET_CLOSED on a modify_stops call (typical
    on weekends), the adapter must raise MarketClosedError, not the generic
    BrokerAPIError. This lets the live loop quiet-handle the expected case
    instead of alerting 'naked position'."""
    from src.broker.adapter import MarketClosedError
    a = _make_adapter(mock_mt5, monkeypatch)
    mock_mt5.order_send.return_value = SimpleNamespace(
        retcode=mock_mt5.TRADE_RETCODE_MARKET_CLOSED,
        comment="market is closed",
    )
    with pytest.raises(MarketClosedError):
        a.modify_stops(position_ref="12345", sl=5450.0, tp=5600.0)


def test_cancel_order_raises_market_closed_on_closed_market(mock_mt5, monkeypatch):
    """Same MARKET_CLOSED handling for cancel_order."""
    from src.broker.adapter import MarketClosedError
    a = _make_adapter(mock_mt5, monkeypatch)
    mock_mt5.order_send.return_value = SimpleNamespace(
        retcode=mock_mt5.TRADE_RETCODE_MARKET_CLOSED,
        comment="market is closed",
    )
    with pytest.raises(MarketClosedError):
        a.cancel_order(order_id="98765")


# ------------------------------------------------------------------ #
# Post-fill avg_entry_price reconciliation                             #
# ------------------------------------------------------------------ #

def test_submit_order_uses_broker_avg_entry_when_slippage(mock_mt5, monkeypatch):
    """When result.price disagrees with the broker's recorded avg_entry_price
    (slippage between request and fill), the adapter must use the broker's
    price_open. Otherwise a startup reconcile sees a price mismatch and halts
    even though the position is healthy.
    """
    a = _make_adapter(mock_mt5, monkeypatch)

    # order_send returns the request-time price; broker's actual fill
    # avg_entry was lower (e.g. BTC drift between signal and fill).
    captured: dict[str, object] = {}
    def order_send_with_slippage(req):
        captured["magic"] = req["magic"]
        captured["comment"] = req["comment"]
        return SimpleNamespace(
            retcode=mock_mt5.TRADE_RETCODE_DONE,
            order=999_111, deal=999_112,
            volume=0.10, price=5500.0, comment="ok",  # request-time price
        )
    mock_mt5.order_send.side_effect = order_send_with_slippage

    def positions_get_returns_actual_fill(symbol=None):
        # Broker preserves both magic and comment from the order request, so
        # post-fill scans match by both fields.
        return (SimpleNamespace(
            ticket=999_111, symbol="US500", volume=0.10,
            type=mock_mt5.POSITION_TYPE_BUY,
            price_open=5460.0,   # broker's actual fill price (slipped down)
            price_current=5460.0, profit=0.0,
            magic=captured.get("magic", 0),
            comment=captured.get("comment", ""),
            sl=5450.0, tp=5600.0,
        ),)
    mock_mt5.positions_get.side_effect = positions_get_returns_actual_fill

    order = a.submit_order(
        side="buy", qty=0.10, symbol="US500", sl=5450.0, tp=5600.0,
    )
    # Engine should record the broker's actual price, not the request price.
    assert order.filled_avg_price == 5460.0, (
        f"expected broker's price_open=5460.0, got {order.filled_avg_price}"
    )


def test_submit_order_falls_back_to_result_price_when_position_not_found(mock_mt5, monkeypatch):
    """If positions_get returns nothing matching our magic (broker-side delay
    / odd timing), fall back to result.price rather than crashing."""
    a = _make_adapter(mock_mt5, monkeypatch)

    mock_mt5.order_send.return_value = SimpleNamespace(
        retcode=mock_mt5.TRADE_RETCODE_DONE,
        order=42, deal=43, volume=0.10, price=5500.0, comment="ok",
    )
    mock_mt5.positions_get.return_value = ()  # no match

    order = a.submit_order(
        side="buy", qty=0.10, symbol="US500", sl=None, tp=None,
    )
    assert order.filled_avg_price == 5500.0  # falls back to result.price


def test_verify_sl_attached_treats_missing_attr_as_missing(mock_mt5, monkeypatch):
    """When SL is requested but the broker-side position object lacks an
    `sl` attribute (or `sl=None`), defensive modify_stops MUST fire. The
    previous logic only flagged explicit zero, letting a degraded MT5
    response with stripped attributes silently pass — leaving the bot
    convinced its SL is attached when there is no broker-side stop.
    """
    a = _make_adapter(mock_mt5, monkeypatch)

    # Position object missing the sl attribute entirely.
    pos_without_sl = SimpleNamespace(
        ticket=12345, symbol="US500", volume=0.10, price_open=5500.0,
        # no sl, no tp
    )
    mock_mt5.positions_get.return_value = (pos_without_sl,)

    # Track modify_stops invocations on the adapter
    modify_calls = []
    original_modify = a.modify_stops

    def _spy_modify(*args, **kwargs):
        modify_calls.append((args, kwargs))
        return original_modify(*args, **kwargs)

    a.modify_stops = _spy_modify  # type: ignore[assignment]
    # Prevent the spy's underlying call from doing real work — mock out
    # mt5.order_send so a defensive modify is a no-op.
    mock_mt5.order_send.return_value = SimpleNamespace(
        retcode=mock_mt5.TRADE_RETCODE_DONE,
    )

    # Call the verifier with sl requested.
    a._verify_sl_attached(ticket=12345, symbol="US500", sl=5400.0, tp=None)

    # Defensive modify must have been attempted because sl was missing
    assert len(modify_calls) == 1, (
        "modify_stops must fire when broker-side position has no sl attribute"
    )


def test_verify_sl_attached_skips_when_no_sl_was_requested(mock_mt5, monkeypatch):
    """If the caller didn't request a SL, missing attribute is fine —
    no defensive modify needed. Pins the contract: the verifier only
    fails-closed when there's a request to verify against.
    """
    a = _make_adapter(mock_mt5, monkeypatch)
    pos_without_sl = SimpleNamespace(
        ticket=99, symbol="US500", volume=0.10, price_open=5500.0,
    )
    mock_mt5.positions_get.return_value = (pos_without_sl,)

    modify_calls = []
    original_modify = a.modify_stops
    def _spy(*args, **kwargs):
        modify_calls.append(args)
        return original_modify(*args, **kwargs)
    a.modify_stops = _spy  # type: ignore[assignment]

    # No SL or TP requested — verifier should not flag anything.
    a._verify_sl_attached(ticket=99, symbol="US500", sl=None, tp=None)
    assert modify_calls == []


# ------------------------------------------------------------------ #
# Hedging-mode close-by-ticket via explicit position_ref               #
# ------------------------------------------------------------------ #

def _make_hedging_adapter(mock_mt5, monkeypatch, equity=100_000.0):
    monkeypatch.setenv("FTMO_MT5_ACCOUNT", "12345")
    monkeypatch.setenv("FTMO_MT5_PASSWORD", "secret")
    _seed_symbol_info(mock_mt5)
    mock_mt5.account_info.return_value = SimpleNamespace(
        margin_mode=mock_mt5.ACCOUNT_MARGIN_MODE_RETAIL_HEDGING,
        equity=equity, balance=equity, margin_free=equity,
    )
    from src.broker.mt5_adapter import MT5Adapter
    return MT5Adapter(_config())


def test_submit_order_position_ref_routes_close_when_positions_get_empty(mock_mt5, monkeypatch):
    """Regression: at 05:40 UTC on 2026-04-30 a forex close went through as a
    fresh opposing OPEN because ``positions_get`` momentarily returned empty.
    With position_ref supplied, the close-by-ticket route MUST fire even when
    ``positions_get`` cannot find the position right now — broker-side replay
    on the explicit ticket is authoritative.
    """
    a = _make_hedging_adapter(mock_mt5, monkeypatch)

    # positions_get returns empty in BOTH the auto-detect branch and the
    # explicit ticket lookup — simulating a transient broker latency.
    mock_mt5.positions_get.return_value = ()
    mock_mt5.order_send.return_value = SimpleNamespace(
        retcode=mock_mt5.TRADE_RETCODE_DONE, order=42, deal=43,
        volume=0.03, price=213.53, comment="ok",
    )

    a.submit_order(
        side="sell", qty=0.03, symbol="US500",
        position_ref="36542842",
    )

    sent = mock_mt5.order_send.call_args[0][0]
    # Close-by-ticket attached even though positions_get said "no position".
    assert sent.get("position") == 36542842, (
        "position_ref must route to close-by-ticket regardless of "
        "positions_get availability"
    )


def test_submit_order_skips_sl_verify_on_close_by_ticket(mock_mt5, monkeypatch):
    """When the request was routed as close-by-ticket, the order CLOSED an
    existing position rather than opening a new one. The SL verifier must
    not fire — it would look for a (non-existent) new position and either
    fall back to the wrong ticket or raise a spurious naked-position alarm.
    """
    a = _make_hedging_adapter(mock_mt5, monkeypatch)
    mock_mt5.positions_get.return_value = ()
    mock_mt5.order_send.return_value = SimpleNamespace(
        retcode=mock_mt5.TRADE_RETCODE_DONE, order=999, deal=1000,
        volume=0.04, price=211.58, comment="ok",
    )

    # Caller supplies sl/tp (engine-side intent) but it's a close: verifier
    # must skip rather than raise.
    a.submit_order(
        side="buy", qty=0.04, symbol="US500",
        sl=209.07, tp=None,
        position_ref="36542842",
    )

    # Only ONE order_send — no defensive SLTP modify-stops call would fire,
    # because the close-by-ticket path skips the verifier entirely.
    assert mock_mt5.order_send.call_count == 1


def test_submit_order_position_ref_caps_volume_to_existing(mock_mt5, monkeypatch):
    """When position_ref points to a position smaller than the requested qty,
    the close volume must be capped to what actually exists. Mirrors the
    legacy auto-detect cap so a partial close passes through cleanly.
    """
    a = _make_hedging_adapter(mock_mt5, monkeypatch)

    # positions_get(ticket=...) returns the existing 0.03 position; the
    # caller asked to close 0.04 — adapter must cap to 0.03.
    existing = SimpleNamespace(
        ticket=36542842, symbol="US500", volume=0.03,
        type=mock_mt5.POSITION_TYPE_SELL, price_open=215.72,
    )
    mock_mt5.positions_get.return_value = (existing,)
    mock_mt5.order_send.return_value = SimpleNamespace(
        retcode=mock_mt5.TRADE_RETCODE_DONE, order=99, deal=100,
        volume=0.03, price=213.53, comment="ok",
    )

    a.submit_order(
        side="buy", qty=0.04, symbol="US500",
        position_ref="36542842",
    )
    sent = mock_mt5.order_send.call_args[0][0]
    assert sent["position"] == 36542842
    assert sent["volume"] == pytest.approx(0.03)


def test_verify_sl_attached_no_match_skips_without_modifying_other_position(mock_mt5, monkeypatch):
    """Regression: previously _verify_sl_attached fell back to
    positions_list[0] when no position matched the requested ticket, then
    called modify_stops on the wrong ticket. Now: warn and skip.
    """
    a = _make_hedging_adapter(mock_mt5, monkeypatch)

    # positions_get returns a DIFFERENT position — the requested ticket is
    # absent (close-by-ticket transaction in flight, replication delay).
    other = SimpleNamespace(
        ticket=99999, symbol="US500", volume=0.10, price_open=5500.0,
        sl=0.0, tp=0.0,
    )
    mock_mt5.positions_get.return_value = (other,)

    modify_calls: list = []
    original_modify = a.modify_stops

    def _spy_modify(*args, **kwargs):
        modify_calls.append((args, kwargs))
        return original_modify(*args, **kwargs)

    a.modify_stops = _spy_modify  # type: ignore[assignment]

    # Verifier called with ticket NOT present in positions_get response.
    # Must not modify the unrelated position 99999.
    a._verify_sl_attached(ticket=12345, symbol="US500", sl=5400.0, tp=None)

    assert modify_calls == [], (
        "modify_stops must NOT fire on an unrelated position when the "
        "requested ticket is absent — that was the original bug."
    )
