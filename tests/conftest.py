import tempfile
from pathlib import Path

import pandas as pd
import numpy as np
import pytest


@pytest.fixture
def sample_bars():
    """20 rows of realistic SPY daily bars."""
    np.random.seed(42)
    dates = pd.bdate_range("2024-01-02", periods=20)
    close = 470 + np.cumsum(np.random.randn(20) * 2)
    return pd.DataFrame({
        "timestamp": dates,
        "ticker": "SPY",
        "open": close - np.random.rand(20),
        "high": close + np.random.rand(20) * 2,
        "low": close - np.random.rand(20) * 2,
        "close": close,
        "volume": np.random.randint(50_000_000, 100_000_000, 20),
        "vwap": close + np.random.randn(20) * 0.1,
    })


@pytest.fixture
def tmp_db():
    """Temporary SQLite database path."""
    with tempfile.TemporaryDirectory() as d:
        yield str(Path(d) / "test.db")


import sys
from unittest.mock import MagicMock


@pytest.fixture
def mock_mt5():
    """Stub the MetaTrader5 module so tests run on non-Windows.

    Returns the MagicMock so individual tests can configure return values
    on initialize/login/copy_rates_*/order_send/positions_get/etc.
    """
    mt5 = MagicMock()
    # Sensible defaults so __init__ paths succeed
    mt5.initialize.return_value = True
    mt5.login.return_value = True
    mt5.last_error.return_value = (0, "no error")
    # Constants used by MT5Adapter
    mt5.TIMEFRAME_M1 = 1
    mt5.TIMEFRAME_M5 = 5
    mt5.TIMEFRAME_M15 = 15
    mt5.TIMEFRAME_M30 = 30
    mt5.TIMEFRAME_H1 = 60
    mt5.TIMEFRAME_D1 = 1440
    mt5.ORDER_TYPE_BUY = 0
    mt5.ORDER_TYPE_SELL = 1
    mt5.POSITION_TYPE_BUY = 0
    mt5.POSITION_TYPE_SELL = 1
    mt5.TRADE_ACTION_DEAL = 1
    mt5.TRADE_ACTION_SLTP = 7
    mt5.TRADE_ACTION_REMOVE = 8
    mt5.ORDER_FILLING_FOK = 0
    mt5.ORDER_FILLING_IOC = 1
    mt5.ORDER_FILLING_RETURN = 2
    mt5.SYMBOL_FILLING_FOK = 1
    mt5.SYMBOL_FILLING_IOC = 2
    mt5.ACCOUNT_MARGIN_MODE_RETAIL_NETTING = 0
    mt5.ACCOUNT_MARGIN_MODE_RETAIL_HEDGING = 2
    mt5.TRADE_RETCODE_DONE = 10009
    mt5.TRADE_RETCODE_REQUOTE = 10004
    mt5.TRADE_RETCODE_CONNECTION = 10031
    mt5.TRADE_RETCODE_INVALID_VOLUME = 10014
    mt5.TRADE_RETCODE_NO_MONEY = 10019
    mt5.TRADE_RETCODE_MARKET_CLOSED = 10018
    mt5.TRADE_RETCODE_INVALID_FILL = 10030
    mt5.TRADE_RETCODE_INVALID_PRICE = 10015
    mt5.TRADE_RETCODE_INVALID_STOPS = 10016
    mt5.TRADE_RETCODE_TRADE_DISABLED = 10017
    mt5.TRADE_RETCODE_LIMIT_ORDERS = 10027
    mt5.TRADE_RETCODE_LIMIT_VOLUME = 10028
    mt5.TRADE_RETCODE_REJECT = 10006
    mt5.TRADE_RETCODE_NO_CHANGES = 10025
    mt5.TRADE_RETCODE_DONE_PARTIAL = 10010

    # Default order_calc_profit: assume contract_size=1 (PnL = volume * dprice).
    # Forex/index tests can override with side_effect for symbol-specific math.
    def _calc_profit_default(action, symbol, volume, open_price, close_price):
        return float(volume) * (float(close_price) - float(open_price))
    mt5.order_calc_profit.side_effect = _calc_profit_default

    # Sensible default account_info so test files don't all need to set it
    from types import SimpleNamespace
    mt5.account_info.return_value = SimpleNamespace(
        margin_mode=mt5.ACCOUNT_MARGIN_MODE_RETAIL_NETTING,
        equity=100_000.0, balance=100_000.0, margin_free=100_000.0,
    )

    sys.modules["MetaTrader5"] = mt5
    yield mt5
    del sys.modules["MetaTrader5"]
