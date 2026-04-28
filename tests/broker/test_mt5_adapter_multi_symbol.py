"""MT5Adapter multi-symbol routing tests.

The adapter has a configured default symbol (typically the equity bot's
US500.sim) but every read/write method takes a per-call ``symbol``. These
tests verify that when forex callers pass GBPJPY.sim the adapter routes
to GBPJPY — not silently to the configured default. Without this, the
forex bot would catastrophically submit BUY EURUSD orders against US500.
"""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest


def _config():
    return {
        "broker": {
            "provider": "mt5",
            "retry_attempts": 3,
            "retry_backoff_base": 0.0,
            "mt5": {
                "symbol": "US500",
                "timeframe": "M15",
                "server": "FTMO-Demo",
                "contract_size_per_lot": 1.0,
            },
        }
    }


def _make_symbol(name, contract_size=1.0, volume_min=0.01, volume_step=0.01):
    return SimpleNamespace(
        name=name, point=0.01, trade_contract_size=contract_size,
        volume_min=volume_min, volume_max=100.0, volume_step=volume_step,
    )


def _wire_symbol_lookup(mt5):
    """Make symbols_get and symbol_info return distinct rows per query."""
    registry = {
        "US500": _make_symbol("US500", contract_size=1.0),
        "EURUSD.sim": _make_symbol(
            "EURUSD.sim", contract_size=100_000.0,
            volume_min=0.01, volume_step=0.01,
        ),
        "GBPJPY.sim": _make_symbol(
            "GBPJPY.sim", contract_size=100_000.0,
            volume_min=0.01, volume_step=0.01,
        ),
    }
    mt5.symbols_get.side_effect = lambda group=None: [
        info for name, info in registry.items() if group and name in group
    ]
    mt5.symbol_info.side_effect = lambda name: registry.get(name)
    return registry


def _build_adapter(mock_mt5, monkeypatch):
    monkeypatch.setenv("FTMO_MT5_ACCOUNT", "12345")
    monkeypatch.setenv("FTMO_MT5_PASSWORD", "secret")
    monkeypatch.delenv("FTMO_MT5_SERVER", raising=False)
    _wire_symbol_lookup(mock_mt5)
    mock_mt5.account_info.return_value = SimpleNamespace(
        margin_mode=mock_mt5.ACCOUNT_MARGIN_MODE_RETAIL_NETTING,
        equity=100_000.0, balance=100_000.0, margin_free=100_000.0,
    )
    from src.broker.mt5_adapter import MT5Adapter
    return MT5Adapter(_config())


# ---------------------------------------------------------------------------
# get_position routes to the requested symbol
# ---------------------------------------------------------------------------


def test_get_position_routes_to_requested_symbol(mock_mt5, monkeypatch):
    a = _build_adapter(mock_mt5, monkeypatch)
    captured: list[str] = []

    def fake_positions_get(symbol=None):
        captured.append(symbol)
        return ()

    mock_mt5.positions_get.side_effect = fake_positions_get

    a.get_position("EURUSD.sim")
    a.get_position("GBPJPY.sim")

    assert "EURUSD.sim" in captured
    assert "GBPJPY.sim" in captured
    # Default-symbol path still works.
    a.get_position("US500")
    assert "US500" in captured


def test_get_position_falls_back_to_configured_when_unknown_symbol(mock_mt5, monkeypatch):
    """Asking for a symbol that doesn't resolve raises BrokerAPIError, NOT silently
    routes to the configured default. The forex bot would corrupt state if a typo
    sent its order to the equity symbol."""
    from src.broker.adapter import BrokerAPIError
    a = _build_adapter(mock_mt5, monkeypatch)

    # Unknown symbol; symbols_get returns nothing for it.
    mock_mt5.symbols_get.side_effect = lambda group=None: []
    with pytest.raises(BrokerAPIError, match="No symbol matching"):
        a.get_position("BADSYMBOL")


# ---------------------------------------------------------------------------
# get_bars routes to the requested symbol
# ---------------------------------------------------------------------------


def test_get_bars_routes_to_requested_symbol(mock_mt5, monkeypatch):
    a = _build_adapter(mock_mt5, monkeypatch)

    selected: list[str] = []
    bar_targets: list[str] = []
    # Adapter now treats falsy symbol_select() as a hard error (B14 fix);
    # return True so the success path keeps flowing.
    mock_mt5.symbol_select.side_effect = lambda sym, on: (selected.append(sym), True)[1]

    def fake_copy_rates_range(sym, tf, start, end):
        bar_targets.append(sym)
        return np.array([], dtype=[("time", "i8"), ("open", "f8"), ("high", "f8"),
                                    ("low", "f8"), ("close", "f8"),
                                    ("tick_volume", "i8")])

    mock_mt5.copy_rates_range.side_effect = fake_copy_rates_range

    a.get_bars("EURUSD.sim", "D1", datetime.now(timezone.utc))
    a.get_bars("GBPJPY.sim", "D1", datetime.now(timezone.utc))

    assert "EURUSD.sim" in selected and "GBPJPY.sim" in selected
    assert "EURUSD.sim" in bar_targets and "GBPJPY.sim" in bar_targets


# ---------------------------------------------------------------------------
# submit_order routes to the requested symbol
# ---------------------------------------------------------------------------


def test_submit_order_request_carries_resolved_symbol(mock_mt5, monkeypatch):
    a = _build_adapter(mock_mt5, monkeypatch)

    captured_requests: list[dict] = []

    def fake_send(request):
        captured_requests.append(request)
        return SimpleNamespace(
            retcode=mock_mt5.TRADE_RETCODE_DONE,
            order=987654321, price=1.10, comment="ok",
        )

    mock_mt5.order_send.side_effect = fake_send
    # Disable verify_sl_attached side-effects.
    mock_mt5.positions_get.return_value = ()

    a.submit_order(
        side="buy", qty=0.10, symbol="EURUSD.sim", sl=1.05, tp=1.20,
    )
    a.submit_order(
        side="buy", qty=0.10, symbol="GBPJPY.sim", sl=170.0, tp=200.0,
    )

    assert captured_requests[0]["symbol"] == "EURUSD.sim"
    assert captured_requests[1]["symbol"] == "GBPJPY.sim"
    # Critical: NEITHER request silently used the configured US500.
    for req in captured_requests:
        assert req["symbol"] != "US500"


# ---------------------------------------------------------------------------
# quantize_size uses the right contract size per symbol
# ---------------------------------------------------------------------------


def test_quantize_size_uses_per_symbol_contract_size(mock_mt5, monkeypatch):
    """An equity index CFD has contract_size=1.0; a forex pair has 100_000.

    Sized via order_calc_profit (PnL per 1% move on 1 lot):
      - US500: 1 lot * 1% of 1.10 = $0.011 PnL/1%/lot. Target $50 PnL/1% →
        50/0.011 ≈ 4545 lots.
      - EURUSD.sim: 100_000 base * 0.011 quote = $1100 PnL/1%/lot. Target
        $50 → 50/1100 ≈ 0.045 lots, floored to 0.04.

    The 100_000x contract_size difference must be reflected in the live MT5
    order_calc_profit response — that's what the broker engine returns. We
    simulate that here and verify the adapter sizes correctly.
    """
    a = _build_adapter(mock_mt5, monkeypatch)

    # Per-symbol order_calc_profit: emulate what MT5 returns for 1 lot * 1%.
    def calc_profit_per_symbol(action, symbol, volume, open_price, close_price):
        delta = float(close_price) - float(open_price)
        if symbol.startswith("US500"):
            return float(volume) * delta * 1.0       # contract_size 1
        if "EUR" in symbol or "GBP" in symbol or "USD" in symbol:
            return float(volume) * delta * 100_000.0  # standard forex lot
        return float(volume) * delta

    mock_mt5.order_calc_profit.side_effect = calc_profit_per_symbol

    lots_us500 = a.quantize_size(
        size_frac=0.05, equity=100_000.0, price=1.10, symbol="US500",
    )
    lots_eurusd = a.quantize_size(
        size_frac=0.05, equity=100_000.0, price=1.10, symbol="EURUSD.sim",
    )

    assert lots_us500 > 4000  # ~4545 contracts of US500 (volume_step 0.01)
    assert lots_eurusd < 1.0  # ~0.04 lots of EURUSD
    # Sanity ratio.
    assert lots_us500 / max(lots_eurusd, 1e-9) > 1000


def test_quantize_size_default_symbol_unchanged(mock_mt5, monkeypatch):
    """Without a symbol argument, behavior matches the legacy single-symbol path."""
    a = _build_adapter(mock_mt5, monkeypatch)

    explicit = a.quantize_size(
        size_frac=0.05, equity=100_000.0, price=1.10, symbol="US500",
    )
    legacy = a.quantize_size(size_frac=0.05, equity=100_000.0, price=1.10)
    assert explicit == legacy


def test_min_order_qty_per_symbol(mock_mt5, monkeypatch):
    a = _build_adapter(mock_mt5, monkeypatch)
    assert a.min_order_qty(symbol="EURUSD.sim") == pytest.approx(0.01)
    assert a.min_order_qty() == pytest.approx(0.01)  # default-symbol path


# ---------------------------------------------------------------------------
# Cache behavior
# ---------------------------------------------------------------------------


def test_resolve_symbol_caches_lookup(mock_mt5, monkeypatch):
    a = _build_adapter(mock_mt5, monkeypatch)
    mock_mt5.symbols_get.reset_mock()

    a._resolve_symbol("EURUSD.sim")
    a._resolve_symbol("EURUSD.sim")
    a._resolve_symbol("EURUSD.sim")

    # Only one symbols_get call, despite 3 resolution requests.
    assert mock_mt5.symbols_get.call_count == 1


def test_lookup_symbol_info_caches_query(mock_mt5, monkeypatch):
    a = _build_adapter(mock_mt5, monkeypatch)
    # Clear the count for the post-init symbol_info call.
    mock_mt5.symbol_info.reset_mock()

    a._lookup_symbol_info("EURUSD.sim")
    a._lookup_symbol_info("EURUSD.sim")

    assert mock_mt5.symbol_info.call_count == 1
