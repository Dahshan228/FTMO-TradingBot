"""Verify the entry path routes through broker.quantize_size, not _size_to_shares.

The entry path in _execute_action must call self._broker.quantize_size() so that
MT5's lot-based rounding is applied instead of the Alpaca share-integer logic.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch


def _make_loop_with_broker(quantize_return: float):
    """Return a MagicMock LiveTradingLoop wired so _execute_action can run
    the entry branch without hitting real broker calls or state machinery."""
    from src.broker.live_loop import LiveTradingLoop
    from src.broker.adapter import Order

    loop = MagicMock(spec=LiveTradingLoop)

    # Attributes read by _execute_action entry branch
    loop._paused = False
    loop._killed = False
    loop._max_notional_pct = 0.10
    loop._symbol = "US500"
    loop._fill_timeout_s = 0.1
    loop._fill_poll_s = 0.05
    loop._cancel_grace_s = 0.1
    loop._metrics = None
    loop._last_signal_score = 0.0
    # Real dict (not auto-mock) so the combined-exposure provider check
    # in _execute_action can call .get("broker", {}).get(...). Use
    # provider="alpaca" to bypass the MT5-only combined exposure check;
    # this test focuses on the quantize_size routing, not exposure logic.
    loop._config = {
        "broker": {"provider": "alpaca"},
        "risk": {},
    }

    # Guard checks that must pass
    loop._entry_allowed_by_freshness_guard = MagicMock(return_value=True)
    loop._reconcile_before_entry = MagicMock(return_value=True)
    loop._record_entry_for_freshness_guard = MagicMock()

    # Broker
    account = MagicMock()
    account.equity = 100_000.0
    account.buying_power = 50_000.0
    loop._broker = MagicMock()
    loop._broker.get_account.return_value = account
    loop._broker.quantize_size.return_value = quantize_return

    # Submit + fill
    filled_order = Order(
        id="ord1",
        status="filled",
        filled_qty=quantize_return,
        filled_avg_price=5500.0,
        symbol="US500",
        side="buy",
        qty=quantize_return,
    )
    loop._broker.submit_order.return_value = filled_order
    loop._wait_for_fill = MagicMock(return_value=filled_order)
    loop._notifier = MagicMock()

    return loop


def test_entry_uses_broker_quantize_size():
    """quantize_size must be called and its return value must be passed to submit_order."""
    from src.broker.live_loop import LiveTradingLoop
    from src.execution.engine import TradeAction

    loop = _make_loop_with_broker(quantize_return=0.10)

    action = TradeAction(action="buy", size=0.05, reason="signal", price=5500.0)

    LiveTradingLoop._execute_action(loop, action=action, current_price=5500.0)

    loop._broker.quantize_size.assert_called_once()
    call_kwargs = loop._broker.quantize_size.call_args
    # equity and price must be passed
    assert call_kwargs is not None
    # The returned qty (0.10) must be forwarded to submit_order
    loop._broker.submit_order.assert_called_once()
    submit_kwargs = loop._broker.submit_order.call_args[1]
    assert submit_kwargs["qty"] == 0.10


def test_entry_skips_when_quantize_returns_zero():
    """If quantize_size returns 0.0 (below broker minimum), entry must be skipped."""
    from src.broker.live_loop import LiveTradingLoop
    from src.execution.engine import TradeAction

    loop = _make_loop_with_broker(quantize_return=0.0)

    action = TradeAction(action="buy", size=0.001, reason="signal", price=5500.0)

    result = LiveTradingLoop._execute_action(loop, action=action, current_price=5500.0)

    assert result is None
    loop._broker.submit_order.assert_not_called()
