from __future__ import annotations

"""Tests for ForexTrendRunner.

Mirrors tests/strategies/test_btc_runner.py but parametric over the multi-pair
config.  Uses a small MultiSymbolMockAdapter helper so the broker can hold
distinct positions for EURUSD and GBPJPY at the same time (the shipped
MockMT5Adapter is single-symbol).
"""

import json
import uuid
from datetime import datetime, timezone
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from src.broker.adapter import (
    AccountInfo,
    BrokerAdapter,
    BrokerPosition,
    Order,
)


# ---------------------------------------------------------------------------
# Multi-symbol mock broker
# ---------------------------------------------------------------------------


class MultiSymbolMockAdapter(BrokerAdapter):
    """Per-symbol position tracker so multi-pair forex tests work."""

    def __init__(
        self,
        symbols: list[str],
        initial_equity: float = 100_000.0,
        prices: dict[str, float] | None = None,
        volume_min: float = 0.01,
        volume_step: float = 0.01,
        contract_size_per_lot: float = 100_000.0,
    ) -> None:
        self._symbols = symbols
        self._equity = initial_equity
        self._prices = dict(prices) if prices else {s: 1.0 for s in symbols}
        self._positions: dict[str, BrokerPosition | None] = {s: None for s in symbols}
        self._sl: dict[str, float | None] = {s: None for s in symbols}
        self._volume_min = volume_min
        self._volume_step = volume_step
        self._contract_size = contract_size_per_lot
        self._connected = True
        self._orders: list[Order] = []
        # Open broker ticket refs per symbol. Lets tests model a
        # scale-on-profit add-on (a 2nd ticket on the same symbol) closing on
        # its own break-even SL while the main position stays open.
        self._open_refs: dict[str, set[str]] = {s: set() for s in symbols}

    def set_price(self, symbol: str, price: float) -> None:
        self._prices[symbol] = price

    def simulate_disconnect(self) -> None:
        self._connected = False

    def restore_connection(self) -> None:
        self._connected = True

    # ---- BrokerAdapter contract ----

    def submit_order(self, side, qty, symbol, order_type="market",
                     time_in_force="day", sl=None, tp=None,
                     position_ref=None) -> Order:
        ticket = uuid.uuid4().hex[:12]
        price = self._prices.get(symbol, 1.0)
        if side == "buy":
            self._positions[symbol] = BrokerPosition(
                symbol=symbol, qty=float(qty), side="long",
                avg_entry_price=price, unrealized_pnl=0.0,
                current_price=price,
            )
            self._sl[symbol] = sl
            self._open_refs[symbol] = {ticket}
        elif side == "sell":
            if self._positions.get(symbol) is not None:
                self._positions[symbol] = None
                self._sl[symbol] = None
                self._open_refs[symbol] = set()
            else:
                self._positions[symbol] = BrokerPosition(
                    symbol=symbol, qty=float(qty), side="short",
                    avg_entry_price=price, unrealized_pnl=0.0,
                    current_price=price,
                )
                self._open_refs[symbol] = {ticket}
        order = Order(
            id=ticket, symbol=symbol, side=side,
            qty=float(qty), filled_qty=float(qty),
            status="filled", filled_avg_price=price,
        )
        self._orders.append(order)
        return order

    def cancel_order(self, order_id: str) -> None:
        pass

    def get_order(self, order_id: str) -> Order:
        for o in self._orders:
            if o.id == order_id:
                return o
        raise RuntimeError(f"Order {order_id} not found")

    def get_position(self, symbol: str) -> BrokerPosition | None:
        return self._positions.get(symbol)

    def list_positions(self) -> list[BrokerPosition]:
        return [p for p in self._positions.values() if p is not None]

    def get_open_refs(self, symbol: str) -> set[str]:
        return set(self._open_refs.get(symbol, set()))

    def get_account(self) -> AccountInfo:
        return AccountInfo(
            cash=self._equity, equity=self._equity,
            buying_power=self._equity * 4,
        )

    def get_bars(self, symbol, timeframe, start=None, limit=None):
        return None  # tests stub _fetch_daily_bars_with_source instead

    def get_clock(self):
        return SimpleClock()

    def is_market_open(self) -> bool:
        return True

    def is_connected(self) -> bool:
        return self._connected

    def quantize_size(
        self,
        size_frac: float,
        equity: float,
        price: float,
        symbol: str | None = None,
    ) -> float:
        # Mock uses one contract size for all symbols — sufficient for the
        # multi-pair runner tests, which exercise routing not sizing realism.
        notional = size_frac * equity
        units = notional / price
        lots = units / self._contract_size
        steps = int(lots / self._volume_step)
        lots_q = steps * self._volume_step
        if lots_q < self._volume_min:
            return 0.0
        return lots_q


class SimpleClock:
    is_open = True
    next_open = datetime.now(timezone.utc)
    next_close = datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


def _make_config(db_path: str, pairs: list[dict] | None = None) -> dict:
    if pairs is None:
        pairs = [
            {"symbol": "EURUSD.sim", "fast_ma_window": 30, "slow_ma_window": 150,
             "position_size_pct": 0.05, "atr_stop_mult": 4.0},
            {"symbol": "GBPJPY.sim", "fast_ma_window": 50, "slow_ma_window": 200,
             "position_size_pct": 0.05, "atr_stop_mult": 3.0},
        ]
    return {
        "broker": {
            "provider": "mt5",
            "mt5": {
                "symbol": "US500.sim",
                "timeframe": "M15",
                "challenge_initial_balance": 100_000,
                "profit_target_pct": 0.10,
            },
            "forex": {
                "pairs": pairs,
                "timeframe": "D1",
                "monitoring_interval_min": 5,
                "signal_check_hour_utc": 0,
                "signal_check_minute_utc": 20,
                "inner_kill_pct": 0.04,
            },
        },
        "data": {"db_path": db_path},
        "risk": {
            "daily_loss_limit_pct": 0.03,
            "kill_switch_pct": 0.06,
            "combined_exposure_cap_pct": 0.60,
        },
    }


def _make_daily_bars(n: int = 250, trend: str = "up", base: float = 1.10) -> pd.DataFrame:
    """Synthetic forex daily bars. trend='up' produces a golden cross."""
    np.random.seed(42)
    if trend == "up":
        # Steady rise so 50d MA > 200d MA after warm-up.
        close = base + np.arange(n) * 0.0005 + np.random.randn(n) * 0.002
    elif trend == "flat":
        close = base - np.arange(n) * 0.0001 + np.random.randn(n) * 0.002
    else:
        raise ValueError(f"Unknown trend: {trend}")
    high = close + np.random.rand(n) * 0.003
    low = close - np.random.rand(n) * 0.003
    return pd.DataFrame({
        "timestamp": pd.date_range("2022-01-01", periods=n, freq="D"),
        "open": close - np.random.rand(n) * 0.001,
        "high": high,
        "low": low,
        "close": close,
        "volume": np.zeros(n, dtype=int),
    })


@pytest.fixture
def tmp_db_path(tmp_path):
    return str(tmp_path / "test.db")


@pytest.fixture
def mock_notifier():
    return MagicMock()


@pytest.fixture
def mock_ftmo():
    ftmo = MagicMock()
    ftmo.check_daily_limit.return_value = True
    ftmo.check_overall_limit.return_value = True
    return ftmo


def _make_runner(
    db_path: str,
    broker=None,
    notifier=None,
    ftmo=None,
    pairs=None,
    bars=None,
    position=None,
    position_symbol=None,
    news_gate=None,
):
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.forex_runner import ForexTrendRunner

    config = _make_config(db_path, pairs=pairs)
    symbols = [p["symbol"] for p in config["broker"]["forex"]["pairs"]]
    if broker is None:
        broker = MultiSymbolMockAdapter(
            symbols=symbols,
            initial_equity=100_000.0,
            prices={s: 1.10 for s in symbols},
        )
    if notifier is None:
        notifier = MagicMock()

    db = Database(db_path)
    db.create_tables()
    state = StateManager(db, provider="mt5_forex")

    runner = ForexTrendRunner(
        config=config,
        broker=broker,
        state_manager=state,
        notifier=notifier,
        ftmo_compliance=ftmo,
        news_gate=news_gate,
    )
    if bars is not None:
        runner._fetch_daily_bars_with_source = lambda sym: (bars, False)
    if position is not None:
        target_sym = position_symbol if position_symbol is not None else runner._symbols[0]
        runner._positions[target_sym] = dict(position)
    return runner


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_runner_construction(tmp_db_path):
    runner = _make_runner(tmp_db_path)
    assert runner._symbols == ["EURUSD.sim", "GBPJPY.sim"]
    assert runner._positions == {"EURUSD.sim": None, "GBPJPY.sim": None}
    assert runner._pair_params["EURUSD.sim"]["fast_ma_window"] == 30
    assert runner._pair_params["GBPJPY.sim"]["slow_ma_window"] == 200


def test_runner_construction_empty_pairs_raises(tmp_db_path):
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.forex_runner import ForexTrendRunner

    db = Database(tmp_db_path)
    db.create_tables()
    state = StateManager(db, provider="mt5_forex")
    config = _make_config(tmp_db_path, pairs=[])

    with pytest.raises(ValueError, match="at least one pair"):
        ForexTrendRunner(
            config=config,
            broker=MagicMock(),
            state_manager=state,
            notifier=MagicMock(),
        )


def test_yfinance_symbol_mapping():
    from src.strategies.forex_runner import _to_yfinance_symbol
    assert _to_yfinance_symbol("EURUSD.sim") == "EURUSD=X"
    assert _to_yfinance_symbol("GBPJPY.sim") == "GBPJPY=X"
    assert _to_yfinance_symbol("USDJPY") == "USDJPY=X"  # funded variant (no .sim)


# ---------------------------------------------------------------------------
# Per-pair signal detection
# ---------------------------------------------------------------------------


def test_check_signal_enters_eurusd_on_golden_cross(tmp_db_path, monkeypatch):
    bars = _make_daily_bars(n=250, trend="up")
    broker = MultiSymbolMockAdapter(
        symbols=["EURUSD.sim", "GBPJPY.sim"],
        prices={"EURUSD.sim": float(bars["close"].iloc[-1]),
                "GBPJPY.sim": 180.0},
    )
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)

    # Stub yfinance fallback so we don't hit the network.
    runner._fetch_daily_bars_with_source = lambda sym: (bars, False)

    # Force the market-open guard True so the test result is independent of
    # wall-clock time (the runner skips entry when forex is closed, which is
    # correct production behavior but makes this test fail every weekend).
    from src.strategies import forex_runner as fr
    monkeypatch.setattr(fr, "_is_forex_market_open", lambda now=None: True)

    runner._check_signal("EURUSD.sim")
    assert runner._positions["EURUSD.sim"] is not None
    assert runner._positions["EURUSD.sim"]["lots"] > 0
    # GBPJPY untouched.
    assert runner._positions["GBPJPY.sim"] is None


def test_check_signal_stays_flat_on_no_cross(tmp_db_path):
    bars = _make_daily_bars(n=250, trend="flat")
    broker = MultiSymbolMockAdapter(
        symbols=["EURUSD.sim", "GBPJPY.sim"],
        prices={"EURUSD.sim": float(bars["close"].iloc[-1]),
                "GBPJPY.sim": 180.0},
    )
    runner = _make_runner(tmp_db_path, broker=broker)
    runner._fetch_daily_bars_with_source = lambda sym: (bars, False)

    runner._check_signal("EURUSD.sim")
    assert runner._positions["EURUSD.sim"] is None


def test_check_signal_exits_on_death_cross(tmp_db_path):
    bars_down = _make_daily_bars(n=250, trend="flat")
    broker = MultiSymbolMockAdapter(
        symbols=["EURUSD.sim", "GBPJPY.sim"],
        prices={"EURUSD.sim": float(bars_down["close"].iloc[-1]),
                "GBPJPY.sim": 180.0},
    )
    runner = _make_runner(tmp_db_path, broker=broker)

    # Pretend we already have an open EURUSD position.
    runner._positions["EURUSD.sim"] = {
        "entry_price": 1.10, "entry_atr_price": 0.005,
        "atr_stop_mult": 4.0, "lots": 0.1,
        "broker_ref": "ref1", "entry_time": datetime.now(timezone.utc),
        "sl_price": 1.08,
    }

    runner._fetch_daily_bars_with_source = lambda sym: (bars_down, False)
    runner._check_signal("EURUSD.sim")
    assert runner._positions["EURUSD.sim"] is None


def test_independent_positions_per_pair(tmp_db_path):
    """Closing EURUSD must not touch GBPJPY position."""
    bars_eur_down = _make_daily_bars(n=250, trend="flat")
    bars_gbp_up = _make_daily_bars(n=250, trend="up", base=180.0)

    broker = MultiSymbolMockAdapter(
        symbols=["EURUSD.sim", "GBPJPY.sim"],
        prices={"EURUSD.sim": float(bars_eur_down["close"].iloc[-1]),
                "GBPJPY.sim": float(bars_gbp_up["close"].iloc[-1])},
    )
    runner = _make_runner(tmp_db_path, broker=broker)

    # Both pairs have open positions.
    runner._positions["EURUSD.sim"] = {
        "entry_price": 1.10, "entry_atr_price": 0.005,
        "atr_stop_mult": 4.0, "lots": 0.1,
        "broker_ref": "ref1", "entry_time": datetime.now(timezone.utc),
        "sl_price": 1.08,
    }
    runner._positions["GBPJPY.sim"] = {
        "entry_price": 180.0, "entry_atr_price": 1.0,
        "atr_stop_mult": 3.0, "lots": 0.05,
        "broker_ref": "ref2", "entry_time": datetime.now(timezone.utc),
        "sl_price": 177.0,
    }

    # EURUSD will see a death-cross (flat bars), GBPJPY will see golden cross
    # (uptrend bars). After signal check: EURUSD closes, GBPJPY stays open.
    def stub_fetch(sym):
        if sym == "EURUSD.sim":
            return bars_eur_down, False
        return bars_gbp_up, False

    runner._fetch_daily_bars_with_source = stub_fetch

    runner._check_all_signals()

    assert runner._positions["EURUSD.sim"] is None
    assert runner._positions["GBPJPY.sim"] is not None


# ---------------------------------------------------------------------------
# Per-pair ATR stop
# ---------------------------------------------------------------------------


def test_atr_stop_fires_per_pair(tmp_db_path):
    broker = MultiSymbolMockAdapter(
        symbols=["EURUSD.sim", "GBPJPY.sim"],
        prices={"EURUSD.sim": 1.06, "GBPJPY.sim": 180.0},
    )
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)

    runner._positions["EURUSD.sim"] = {
        "entry_price": 1.10, "entry_atr_price": 0.005,
        "atr_stop_mult": 4.0, "lots": 0.1,
        "broker_ref": "ref1", "entry_time": datetime.now(timezone.utc),
        "sl_price": 1.08,
    }
    runner._positions["GBPJPY.sim"] = {
        "entry_price": 180.0, "entry_atr_price": 1.0,
        "atr_stop_mult": 3.0, "lots": 0.05,
        "broker_ref": "ref2", "entry_time": datetime.now(timezone.utc),
        "sl_price": 177.0,
    }

    runner._check_atr_stop("EURUSD.sim", current_price=1.06)
    assert runner._positions["EURUSD.sim"] is None
    # GBPJPY untouched.
    assert runner._positions["GBPJPY.sim"] is not None


def test_atr_stop_does_not_fire_when_above_threshold(tmp_db_path):
    broker = MultiSymbolMockAdapter(symbols=["EURUSD.sim", "GBPJPY.sim"])
    runner = _make_runner(tmp_db_path, broker=broker)

    runner._positions["EURUSD.sim"] = {
        "entry_price": 1.10, "entry_atr_price": 0.005,
        "atr_stop_mult": 4.0, "lots": 0.1,
        "broker_ref": "ref1", "entry_time": datetime.now(timezone.utc),
        "sl_price": 1.08,
    }

    runner._check_atr_stop("EURUSD.sim", current_price=1.09)  # above 1.08 stop
    assert runner._positions["EURUSD.sim"] is not None


# ---------------------------------------------------------------------------
# FTMO gate
# ---------------------------------------------------------------------------


def test_ftmo_overall_limit_closes_all_open_positions(tmp_db_path, mock_ftmo):
    mock_ftmo.check_overall_limit.return_value = False
    mock_ftmo.check_daily_limit.return_value = True

    broker = MultiSymbolMockAdapter(
        symbols=["EURUSD.sim", "GBPJPY.sim"],
        initial_equity=89_000.0,
        prices={"EURUSD.sim": 1.10, "GBPJPY.sim": 180.0},
    )
    runner = _make_runner(tmp_db_path, broker=broker, ftmo=mock_ftmo)

    runner._positions["EURUSD.sim"] = {
        "entry_price": 1.10, "entry_atr_price": 0.005,
        "atr_stop_mult": 4.0, "lots": 0.1,
        "broker_ref": "ref1", "entry_time": datetime.now(timezone.utc),
        "sl_price": 1.08,
    }
    runner._positions["GBPJPY.sim"] = {
        "entry_price": 180.0, "entry_atr_price": 1.0,
        "atr_stop_mult": 3.0, "lots": 0.05,
        "broker_ref": "ref2", "entry_time": datetime.now(timezone.utc),
        "sl_price": 177.0,
    }

    result = runner._enforce_ftmo()
    assert result is False
    assert runner._positions["EURUSD.sim"] is None
    assert runner._positions["GBPJPY.sim"] is None
    assert runner._halted is True


def test_ftmo_daily_limit_closes_all_and_halts(tmp_db_path, mock_ftmo):
    mock_ftmo.check_overall_limit.return_value = True
    mock_ftmo.check_daily_limit.return_value = False

    broker = MultiSymbolMockAdapter(
        symbols=["EURUSD.sim", "GBPJPY.sim"],
        initial_equity=94_000.0,
    )
    runner = _make_runner(tmp_db_path, broker=broker, ftmo=mock_ftmo)

    runner._positions["EURUSD.sim"] = {
        "entry_price": 1.10, "entry_atr_price": 0.005,
        "atr_stop_mult": 4.0, "lots": 0.1,
        "broker_ref": "ref1", "entry_time": datetime.now(timezone.utc),
        "sl_price": 1.08,
    }

    result = runner._enforce_ftmo()
    assert result is False
    assert runner._positions["EURUSD.sim"] is None
    assert runner._halted is True


def test_ftmo_ok_leaves_positions_open(tmp_db_path, mock_ftmo):
    runner = _make_runner(tmp_db_path, ftmo=mock_ftmo)
    runner._positions["EURUSD.sim"] = {
        "entry_price": 1.10, "entry_atr_price": 0.005,
        "atr_stop_mult": 4.0, "lots": 0.1,
        "broker_ref": "ref1", "entry_time": datetime.now(timezone.utc),
        "sl_price": 1.08,
    }

    assert runner._enforce_ftmo() is True
    assert runner._positions["EURUSD.sim"] is not None


def test_ftmo_none_returns_true(tmp_db_path):
    runner = _make_runner(tmp_db_path, ftmo=None)
    assert runner._enforce_ftmo() is True


# ---------------------------------------------------------------------------
# Halt persistence
# ---------------------------------------------------------------------------


def test_halt_persists_across_restart(tmp_db_path, mock_ftmo):
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.forex_runner import ForexTrendRunner

    mock_ftmo.check_overall_limit.return_value = False
    mock_ftmo.check_daily_limit.return_value = True

    db = Database(tmp_db_path)
    db.create_tables()
    state = StateManager(db, provider="mt5_forex")
    broker = MultiSymbolMockAdapter(symbols=["EURUSD.sim", "GBPJPY.sim"])
    config = _make_config(tmp_db_path)

    runner1 = ForexTrendRunner(
        config=config, broker=broker, state_manager=state,
        notifier=MagicMock(), ftmo_compliance=mock_ftmo,
    )
    runner1._enforce_ftmo()
    assert runner1._halted is True

    state2 = StateManager(db, provider="mt5_forex")
    runner2 = ForexTrendRunner(
        config=config, broker=broker, state_manager=state2,
        notifier=MagicMock(),
    )
    assert runner2._halted is True


def test_skips_signal_when_halted(tmp_db_path):
    bars = _make_daily_bars(n=250, trend="up")
    broker = MultiSymbolMockAdapter(
        symbols=["EURUSD.sim", "GBPJPY.sim"],
        prices={"EURUSD.sim": float(bars["close"].iloc[-1]), "GBPJPY.sim": 180.0},
    )
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)

    runner._halted = True
    runner._fetch_daily_bars_with_source = lambda sym: (bars, False)

    runner._check_signal("EURUSD.sim")

    assert runner._positions["EURUSD.sim"] is None
    notifier.send_trade.assert_not_called()


# ---------------------------------------------------------------------------
# State persistence per symbol
# ---------------------------------------------------------------------------


def test_position_persists_per_symbol_key(tmp_db_path):
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.forex_runner import (
        ForexTrendRunner,
        _POSITION_KEY_PREFIX,
    )

    db = Database(tmp_db_path)
    db.create_tables()
    state = StateManager(db, provider="mt5_forex")
    broker = MultiSymbolMockAdapter(symbols=["EURUSD.sim", "GBPJPY.sim"])
    config = _make_config(tmp_db_path)

    runner1 = ForexTrendRunner(
        config=config, broker=broker, state_manager=state,
        notifier=MagicMock(),
    )
    runner1._positions["EURUSD.sim"] = {
        "entry_price": 1.10, "entry_atr_price": 0.005,
        "atr_stop_mult": 4.0, "lots": 0.1,
        "broker_ref": "ref1", "entry_time": datetime.now(timezone.utc),
        "sl_price": 1.08,
    }
    runner1._persist_position("EURUSD.sim")

    # KV store has one key per symbol.
    raw_eur = db.get_state(f"{_POSITION_KEY_PREFIX}EURUSD.sim")
    raw_gbp = db.get_state(f"{_POSITION_KEY_PREFIX}GBPJPY.sim")
    assert raw_eur and "1.1" in raw_eur
    assert not raw_gbp  # never written

    # Restore in a fresh runner.
    state2 = StateManager(db, provider="mt5_forex")
    runner2 = ForexTrendRunner(
        config=config, broker=broker, state_manager=state2,
        notifier=MagicMock(),
    )
    assert runner2._positions["EURUSD.sim"] is not None
    assert runner2._positions["EURUSD.sim"]["entry_price"] == pytest.approx(1.10)
    assert runner2._positions["GBPJPY.sim"] is None


def test_position_cleared_after_close(tmp_db_path):
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.forex_runner import (
        ForexTrendRunner,
        _POSITION_KEY_PREFIX,
    )

    db = Database(tmp_db_path)
    db.create_tables()
    state = StateManager(db, provider="mt5_forex")
    broker = MultiSymbolMockAdapter(
        symbols=["EURUSD.sim", "GBPJPY.sim"],
        prices={"EURUSD.sim": 1.12, "GBPJPY.sim": 180.0},
    )
    config = _make_config(tmp_db_path)

    runner = ForexTrendRunner(
        config=config, broker=broker, state_manager=state,
        notifier=MagicMock(),
    )
    runner._positions["EURUSD.sim"] = {
        "entry_price": 1.10, "entry_atr_price": 0.005,
        "atr_stop_mult": 4.0, "lots": 0.1,
        "broker_ref": "ref1", "entry_time": datetime.now(timezone.utc),
        "sl_price": 1.08,
    }
    runner._persist_position("EURUSD.sim")

    runner._close_position("EURUSD.sim", price=1.12, reason="death_cross")

    state2 = StateManager(db, provider="mt5_forex")
    runner2 = ForexTrendRunner(
        config=config, broker=broker, state_manager=state2,
        notifier=MagicMock(),
    )
    assert runner2._positions["EURUSD.sim"] is None


# ---------------------------------------------------------------------------
# Combined exposure check on entry
# ---------------------------------------------------------------------------


def test_entry_blocked_when_combined_exposure_exceeds_cap(tmp_db_path):
    """Pre-seed BTC + equity positions in DB so adding forex breaches cap."""
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.forex_runner import ForexTrendRunner

    db = Database(tmp_db_path)
    db.create_tables()

    # Fake a BTC position taking up 50% of equity.
    db.set_state("mt5_btc:btc_position", json.dumps({
        "lots": 0.5, "entry_price": 100_000.0,  # 50_000 notional / 100k equity = 50%
    }))

    state = StateManager(db, provider="mt5_forex")
    broker = MultiSymbolMockAdapter(
        symbols=["EURUSD.sim"],
        initial_equity=100_000.0,
        prices={"EURUSD.sim": 1.10},
    )
    config = _make_config(tmp_db_path, pairs=[
        {"symbol": "EURUSD.sim", "fast_ma_window": 30, "slow_ma_window": 150,
         "position_size_pct": 0.20, "atr_stop_mult": 4.0},
    ])
    config["risk"]["combined_exposure_cap_pct"] = 0.60  # 50% btc + 20% forex = 70% > 60% cap

    notifier = MagicMock()
    runner = ForexTrendRunner(
        config=config, broker=broker, state_manager=state, notifier=notifier,
    )

    runner._enter_long("EURUSD.sim", price=1.10, atr_price=0.005, atr_stop_mult=4.0)

    # Entry must have been skipped.
    assert runner._positions["EURUSD.sim"] is None
    notifier.send_trade.assert_not_called()


# ---------------------------------------------------------------------------
# Control bus
# ---------------------------------------------------------------------------


def _make_runner_with_control_bus(tmp_db_path, broker=None, notifier=None):
    from src.broker.control_bus import ControlBus
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.forex_runner import ForexTrendRunner

    if broker is None:
        broker = MultiSymbolMockAdapter(symbols=["EURUSD.sim", "GBPJPY.sim"])
    if notifier is None:
        notifier = MagicMock()

    db = Database(tmp_db_path)
    db.create_tables()
    state = StateManager(db, provider="mt5_forex")
    config = _make_config(tmp_db_path)
    control_bus = ControlBus(db)

    runner = ForexTrendRunner(
        config=config, broker=broker, state_manager=state,
        notifier=notifier, control_bus=control_bus,
    )
    return runner, control_bus


def test_kill_switch_halts_and_closes_all(tmp_db_path):
    broker = MultiSymbolMockAdapter(
        symbols=["EURUSD.sim", "GBPJPY.sim"],
        prices={"EURUSD.sim": 1.10, "GBPJPY.sim": 180.0},
    )
    runner, cb = _make_runner_with_control_bus(tmp_db_path, broker=broker)

    runner._positions["EURUSD.sim"] = {
        "entry_price": 1.10, "entry_atr_price": 0.005,
        "atr_stop_mult": 4.0, "lots": 0.1,
        "broker_ref": "ref1", "entry_time": datetime.now(timezone.utc),
        "sl_price": 1.08,
    }
    runner._positions["GBPJPY.sim"] = {
        "entry_price": 180.0, "entry_atr_price": 1.0,
        "atr_stop_mult": 3.0, "lots": 0.05,
        "broker_ref": "ref2", "entry_time": datetime.now(timezone.utc),
        "sl_price": 177.0,
    }

    cb.submit("kill_switch", target="forex")
    runner._poll_control()

    assert runner._halted is True
    assert runner._positions["EURUSD.sim"] is None
    assert runner._positions["GBPJPY.sim"] is None


def test_forex_ignores_command_targeted_at_other_bot(tmp_db_path):
    """Equity-targeted commands must NOT halt the forex bot."""
    runner, cb = _make_runner_with_control_bus(tmp_db_path)
    cb.submit("kill_switch", target="equity")
    runner._poll_control()
    assert runner._halted is False


def test_close_position_closes_all_open(tmp_db_path):
    broker = MultiSymbolMockAdapter(
        symbols=["EURUSD.sim", "GBPJPY.sim"],
        prices={"EURUSD.sim": 1.10, "GBPJPY.sim": 180.0},
    )
    runner, cb = _make_runner_with_control_bus(tmp_db_path, broker=broker)

    runner._positions["EURUSD.sim"] = {
        "entry_price": 1.10, "entry_atr_price": 0.005,
        "atr_stop_mult": 4.0, "lots": 0.1,
        "broker_ref": "ref1", "entry_time": datetime.now(timezone.utc),
        "sl_price": 1.08,
    }

    cb.submit("close_position", target="forex")
    runner._poll_control()

    assert runner._positions["EURUSD.sim"] is None
    # halt flag NOT set on a plain close.
    assert runner._halted is False


def test_unknown_command_marked_failed(tmp_db_path):
    runner, cb = _make_runner_with_control_bus(tmp_db_path)
    cmd_id = cb.submit("nonexistent", target="forex")
    runner._poll_control()
    cmd = cb.get(cmd_id)
    assert cmd.status == "failed"


# ---------------------------------------------------------------------------
# MT5 health check
# ---------------------------------------------------------------------------


def test_check_mt5_connection_does_not_halt_on_first_disconnect(tmp_db_path):
    """Single not-connected observation must not trigger halt — see
    btc_runner equivalent for the rationale."""
    broker = MultiSymbolMockAdapter(symbols=["EURUSD.sim", "GBPJPY.sim"])
    broker.simulate_disconnect()
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)

    runner._check_mt5_connection()

    assert runner._halted is False
    notifier.send_error.assert_not_called()


def test_check_mt5_connection_halts_after_three_consecutive_disconnects(tmp_db_path):
    broker = MultiSymbolMockAdapter(symbols=["EURUSD.sim", "GBPJPY.sim"])
    broker.simulate_disconnect()
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)

    runner._check_mt5_connection()
    runner._check_mt5_connection()
    runner._check_mt5_connection()

    assert runner._halted is True
    notifier.send_error.assert_called()
    ctx = notifier.send_error.call_args[1].get("context", "")
    assert ctx == "forex_mt5_disconnect"


def test_check_mt5_connection_resets_disconnect_counter_on_reconnect(tmp_db_path):
    broker = MultiSymbolMockAdapter(symbols=["EURUSD.sim", "GBPJPY.sim"])
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)

    broker.simulate_disconnect()
    runner._check_mt5_connection()
    runner._check_mt5_connection()
    assert runner._halted is False
    broker.restore_connection()
    runner._check_mt5_connection()
    broker.simulate_disconnect()
    runner._check_mt5_connection()
    runner._check_mt5_connection()

    assert runner._halted is False


def test_check_mt5_connection_no_action_when_connected(tmp_db_path):
    broker = MultiSymbolMockAdapter(symbols=["EURUSD.sim", "GBPJPY.sim"])
    runner = _make_runner(tmp_db_path, broker=broker)

    runner._check_mt5_connection()
    assert runner._halted is False


def test_set_halted_persists_reason_and_time(tmp_db_path):
    """_set_halted(reason='...') must persist halt_reason and halt_time so
    the dashboard renders a real diagnostic instead of generic copy."""
    broker = MultiSymbolMockAdapter(symbols=["EURUSD.sim", "GBPJPY.sim"])
    runner = _make_runner(tmp_db_path, broker=broker)

    runner._set_halted(reason="MT5 broker reports disconnected (3 consecutive)")

    from src.data.database import Database
    db = Database(tmp_db_path)
    assert db.get_state("mt5_forex:halted") == "1"
    assert db.get_state("mt5_forex:halt_reason") == \
        "MT5 broker reports disconnected (3 consecutive)"
    halt_time = db.get_state("mt5_forex:halt_time")
    assert halt_time is not None and halt_time != ""
    from datetime import datetime
    parsed = datetime.fromisoformat(halt_time)
    assert parsed.tzinfo is not None


def test_check_mt5_connection_disconnect_halt_records_reason(tmp_db_path):
    """Disconnect-counter halt records halt_reason mentioning disconnect."""
    broker = MultiSymbolMockAdapter(symbols=["EURUSD.sim", "GBPJPY.sim"])
    broker.simulate_disconnect()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=MagicMock())

    runner._check_mt5_connection()
    runner._check_mt5_connection()
    runner._check_mt5_connection()

    from src.data.database import Database
    db = Database(tmp_db_path)
    halt_reason = db.get_state("mt5_forex:halt_reason") or ""
    assert "disconnect" in halt_reason.lower(), (
        f"halt_reason should mention disconnect, got: {halt_reason!r}"
    )


# ---------------------------------------------------------------------------
# Inner kill switch
# ---------------------------------------------------------------------------


def test_inner_kill_fires_per_pair(tmp_db_path, monkeypatch):
    broker = MultiSymbolMockAdapter(
        symbols=["EURUSD.sim", "GBPJPY.sim"],
        prices={"EURUSD.sim": 1.05, "GBPJPY.sim": 180.0},
    )
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)

    # Broker actually holds the pair so the broker-flat reconcile path does
    # not short-circuit -- we want to exercise the inner-kill close here.
    broker.submit_order(side="buy", qty=0.1, symbol="EURUSD.sim")

    # Entry 1.10, current 1.05 → loss 4.55% > 4% threshold.
    runner._positions["EURUSD.sim"] = {
        "entry_price": 1.10, "entry_atr_price": 0.005,
        "atr_stop_mult": 4.0, "lots": 0.1,
        "broker_ref": "ref1", "entry_time": datetime.now(timezone.utc),
        "sl_price": 0.50,  # below current; ATR stop does not fire
    }

    # Force _get_current_price to return controlled value.
    runner._get_current_price = lambda sym: (1.05 if sym == "EURUSD.sim" else 180.0)

    # Force market-open True. _check_stops_and_ftmo skips inner-kill checks
    # when forex is closed (broker prices are stale across the weekend, and
    # any close attempt would be rejected with MARKET_CLOSED). That early
    # return makes this assertion fail outside weekday market hours.
    from src.strategies import forex_runner as fr
    monkeypatch.setattr(fr, "_is_forex_market_open", lambda now=None: True)

    runner._check_stops_and_ftmo()

    assert runner._positions["EURUSD.sim"] is None


def test_check_stops_reconciles_pair_when_broker_flat(tmp_db_path, monkeypatch):
    """When the broker reports a pair flat but we still hold it in memory
    (server-side SL or manual close fired), the running loop reconciles that
    pair to flat -- it must not keep trying to manage / close a position that
    no longer exists, which previously spammed failed-close alerts every
    monitor tick until the next restart.
    """
    from src.strategies import forex_runner as fr

    # Broker holds NO position (flat); we carry a phantom for EURUSD.
    broker = MultiSymbolMockAdapter(
        symbols=["EURUSD.sim", "GBPJPY.sim"],
        prices={"EURUSD.sim": 1.10, "GBPJPY.sim": 180.0},
    )
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)
    runner._positions["EURUSD.sim"] = {
        "entry_price": 1.10, "entry_atr_price": 0.005,
        "atr_stop_mult": 4.0, "lots": 0.1,
        "broker_ref": "ref1", "entry_time": datetime.now(timezone.utc),
        "sl_price": 1.08,
    }
    # Price above entry so neither inner-kill nor ATR stop would fire -- the
    # only way the phantom clears is via broker-flat reconciliation.
    runner._get_current_price = lambda sym: 1.12
    monkeypatch.setattr(fr, "_is_forex_market_open", lambda now=None: True)

    runner._check_stops_and_ftmo()

    assert runner._positions["EURUSD.sim"] is None
    contexts = [c.kwargs.get("context") for c in notifier.send_error.call_args_list]
    assert "forex_position_reconciled_flat_EURUSD.sim" in contexts, (
        f"expected broker-flat reconcile notice, got contexts: {contexts}"
    )


def test_forex_close_position_reconciles_when_broker_already_flat(tmp_db_path):
    """If the broker is authoritatively flat when a close is requested (e.g. a
    death-cross or FTMO-forced close after the server-side SL already fired),
    _close_position must reconcile to flat rather than submit a doomed close.
    The per-tick reconcile in _check_stops_and_ftmo covers the stop path; this
    covers the signal-loop death-cross and forced-close paths. Parity with the
    BTC runner (audit 2026-05-28).
    """
    broker = MultiSymbolMockAdapter(
        symbols=["EURUSD.sim", "GBPJPY.sim"],
        prices={"EURUSD.sim": 1.10, "GBPJPY.sim": 180.0},
    )
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)
    sym = "EURUSD.sim"
    # Broker flat for sym (closed externally); bot still tracks it in memory.
    runner._positions[sym] = {
        "entry_price": 1.10, "entry_atr_price": 0.005,
        "lots": 0.1, "broker_ref": "ref1", "size_pct": 0.10,
        "entry_time": datetime.now(timezone.utc), "sl_price": 1.08,
    }
    submit_spy = MagicMock(wraps=broker.submit_order)
    broker.submit_order = submit_spy

    runner._close_position(sym, price=1.105, reason="death_cross")

    assert runner._positions[sym] is None, "phantom must be reconciled to flat"
    submit_spy.assert_not_called()
    contexts = [c.kwargs.get("context") for c in notifier.send_error.call_args_list]
    assert f"forex_position_reconciled_flat_{sym}" in contexts, (
        f"reconcile notice expected, got: {contexts}"
    )


def test_check_stops_reconciles_addon_when_addon_ticket_closed(tmp_db_path, monkeypatch):
    """A scale-on-profit add-on is a separate broker ticket with its own
    break-even SL. On a retrace it can close on that SL while the MAIN
    position stays open. The broker-flat check sees the live main, so without a
    dedicated check the stale add-on record would linger -- overstating
    combined exposure and blocking a fresh add-on -- until the main eventually
    closes. The running loop must detect the add-on ticket is gone and clear
    just the add-on, leaving the main intact. (CHFJPY add-on, 2026-06-01;
    mirrors the main-leg reconcile from the 2026-05-28 audit.)
    """
    from src.strategies import forex_runner as fr

    sym = "EURUSD.sim"
    broker = MultiSymbolMockAdapter(
        symbols=[sym, "GBPJPY.sim"],
        prices={sym: 1.10, "GBPJPY.sim": 180.0},
    )
    # Main position still open on the broker; the add-on ticket is NO LONGER
    # among the open refs (its break-even SL fired).
    broker._positions[sym] = BrokerPosition(
        symbol=sym, qty=0.1, side="long",
        avg_entry_price=1.10, current_price=1.12, unrealized_pnl=0.0,
    )
    broker._open_refs[sym] = {"main_ref"}  # addon_ref absent -> add-on closed

    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)
    runner._positions[sym] = {
        "entry_price": 1.10, "entry_atr_price": 0.005, "atr_stop_mult": 4.0,
        "lots": 0.1, "broker_ref": "main_ref", "size_pct": 0.10,
        "entry_time": datetime.now(timezone.utc), "sl_price": 1.08,
        "addon": {
            "entry_price": 1.11, "lots": 0.05, "broker_ref": "addon_ref",
            "entry_time": datetime.now(timezone.utc), "sl_price": 1.10,
            "size_pct": 0.075,
        },
    }
    # Price above entry so neither inner-kill nor ATR stop fires -- isolate the
    # add-on reconcile.
    runner._get_current_price = lambda s: 1.12
    monkeypatch.setattr(fr, "_is_forex_market_open", lambda now=None: True)

    runner._check_stops_and_ftmo()

    assert runner._positions[sym] is not None, "main position must stay open"
    assert runner._positions[sym].get("addon") is None, (
        "stale add-on record must be cleared once its broker ticket is gone"
    )
    contexts = [c.kwargs.get("context") for c in notifier.send_error.call_args_list]
    assert f"forex_addon_reconciled_flat_{sym}" in contexts, (
        f"expected add-on reconcile notice, got contexts: {contexts}"
    )


def _runner_with_live_addon(tmp_db_path, notifier):
    """A runner holding a main + add-on on EURUSD with the broker's main
    position live. Returns (runner, broker, sym) for add-on-reconcile guards."""
    sym = "EURUSD.sim"
    broker = MultiSymbolMockAdapter(
        symbols=[sym, "GBPJPY.sim"],
        prices={sym: 1.10, "GBPJPY.sim": 180.0},
    )
    broker._positions[sym] = BrokerPosition(
        symbol=sym, qty=0.1, side="long",
        avg_entry_price=1.10, current_price=1.12, unrealized_pnl=0.0,
    )
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)
    runner._positions[sym] = {
        "entry_price": 1.10, "entry_atr_price": 0.005, "atr_stop_mult": 4.0,
        "lots": 0.1, "broker_ref": "main_ref", "size_pct": 0.10,
        "entry_time": datetime.now(timezone.utc), "sl_price": 1.08,
        "addon": {
            "entry_price": 1.11, "lots": 0.05, "broker_ref": "addon_ref",
            "entry_time": datetime.now(timezone.utc), "sl_price": 1.10,
            "size_pct": 0.075,
        },
    }
    runner._get_current_price = lambda s: 1.12
    return runner, broker, sym


def test_check_stops_keeps_addon_when_addon_ticket_still_open(tmp_db_path, monkeypatch):
    """The add-on must NOT be cleared while its ticket is still open."""
    from src.strategies import forex_runner as fr

    notifier = MagicMock()
    runner, broker, sym = _runner_with_live_addon(tmp_db_path, notifier)
    broker._open_refs[sym] = {"main_ref", "addon_ref"}  # both still open
    monkeypatch.setattr(fr, "_is_forex_market_open", lambda now=None: True)

    runner._check_stops_and_ftmo()

    assert runner._positions[sym]["addon"] is not None, "add-on must be kept"
    contexts = [c.kwargs.get("context") for c in notifier.send_error.call_args_list]
    assert f"forex_addon_reconciled_flat_{sym}" not in contexts


def test_check_stops_keeps_addon_when_open_refs_check_errors(tmp_db_path, monkeypatch):
    """If the broker liveness check raises, leave the add-on untouched (we must
    never clear an add-on we can't confirm is gone)."""
    from src.strategies import forex_runner as fr

    notifier = MagicMock()
    runner, broker, sym = _runner_with_live_addon(tmp_db_path, notifier)
    broker.get_open_refs = MagicMock(side_effect=RuntimeError("comms blip"))
    monkeypatch.setattr(fr, "_is_forex_market_open", lambda now=None: True)

    runner._check_stops_and_ftmo()

    assert runner._positions[sym]["addon"] is not None, "add-on must be kept on error"
    contexts = [c.kwargs.get("context") for c in notifier.send_error.call_args_list]
    assert f"forex_addon_reconciled_flat_{sym}" not in contexts


def test_check_stops_keeps_addon_when_broker_cannot_enumerate_refs(tmp_db_path, monkeypatch):
    """A broker that can't enumerate tickets returns None; treat as unknown and
    take no action (default ABC behavior for non-MT5 adapters)."""
    from src.strategies import forex_runner as fr

    notifier = MagicMock()
    runner, broker, sym = _runner_with_live_addon(tmp_db_path, notifier)
    broker.get_open_refs = lambda s: None  # capability unsupported
    monkeypatch.setattr(fr, "_is_forex_market_open", lambda now=None: True)

    runner._check_stops_and_ftmo()

    assert runner._positions[sym]["addon"] is not None, "add-on must be kept when unknown"
    contexts = [c.kwargs.get("context") for c in notifier.send_error.call_args_list]
    assert f"forex_addon_reconciled_flat_{sym}" not in contexts


# ---------------------------------------------------------------------------
# Reconcile startup
# ---------------------------------------------------------------------------


def test_reconcile_both_flat_returns_ok(tmp_db_path):
    from src.strategies.forex_runner import reconcile_forex_startup

    runner = _make_runner(tmp_db_path)
    results = reconcile_forex_startup(runner)
    assert results["EURUSD.sim"] == ("ok", "")
    assert results["GBPJPY.sim"] == ("ok", "")


def test_reconcile_broker_orphan_returns_halt(tmp_db_path):
    from src.strategies.forex_runner import reconcile_forex_startup

    broker = MultiSymbolMockAdapter(
        symbols=["EURUSD.sim", "GBPJPY.sim"],
        prices={"EURUSD.sim": 1.10, "GBPJPY.sim": 180.0},
    )
    broker.submit_order(side="buy", qty=0.1, symbol="EURUSD.sim")

    runner = _make_runner(tmp_db_path, broker=broker)
    results = reconcile_forex_startup(runner)
    assert results["EURUSD.sim"][0] == "halt"
    assert "DB has no position" in results["EURUSD.sim"][1]
    assert results["GBPJPY.sim"] == ("ok", "")


def test_reconcile_db_orphan_returns_clear_db(tmp_db_path):
    from src.strategies.forex_runner import reconcile_forex_startup

    runner = _make_runner(tmp_db_path)
    runner._positions["EURUSD.sim"] = {
        "entry_price": 1.10, "entry_atr_price": 0.005,
        "atr_stop_mult": 4.0, "lots": 0.1,
        "broker_ref": "ref1", "entry_time": datetime.now(timezone.utc),
        "sl_price": 1.08,
    }
    results = reconcile_forex_startup(runner)
    assert results["EURUSD.sim"][0] == "clear_db"
    assert results["GBPJPY.sim"] == ("ok", "")


def test_reconcile_qty_mismatch_returns_halt(tmp_db_path):
    from src.strategies.forex_runner import reconcile_forex_startup

    broker = MultiSymbolMockAdapter(
        symbols=["EURUSD.sim", "GBPJPY.sim"],
        prices={"EURUSD.sim": 1.10, "GBPJPY.sim": 180.0},
    )
    broker.submit_order(side="buy", qty=0.5, symbol="EURUSD.sim")  # 0.5 lots

    runner = _make_runner(tmp_db_path, broker=broker)
    runner._positions["EURUSD.sim"] = {
        "entry_price": 1.10, "entry_atr_price": 0.005,
        "atr_stop_mult": 4.0, "lots": 0.1,  # only 0.1 in DB
        "broker_ref": "ref1", "entry_time": datetime.now(timezone.utc),
        "sl_price": 1.08,
    }
    results = reconcile_forex_startup(runner)
    assert results["EURUSD.sim"][0] == "halt"
    assert "lots mismatch" in results["EURUSD.sim"][1]


# ---------------------------------------------------------------------------
# Discord trade tagging
# ---------------------------------------------------------------------------


def test_enter_long_sends_bot_field_forex(tmp_db_path):
    bars = _make_daily_bars(n=250, trend="up")
    broker = MultiSymbolMockAdapter(
        symbols=["EURUSD.sim", "GBPJPY.sim"],
        prices={"EURUSD.sim": float(bars["close"].iloc[-1]), "GBPJPY.sim": 180.0},
    )
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)

    runner._enter_long("EURUSD.sim", price=1.10, atr_price=0.005, atr_stop_mult=4.0)

    notifier.send_trade.assert_called_once()
    trade = notifier.send_trade.call_args[0][0]
    assert trade.get("bot") == "FOREX"
    assert trade.get("symbol") == "EURUSD.sim"


def test_close_position_sends_bot_field_forex(tmp_db_path):
    broker = MultiSymbolMockAdapter(
        symbols=["EURUSD.sim", "GBPJPY.sim"],
        prices={"EURUSD.sim": 1.12, "GBPJPY.sim": 180.0},
    )
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)

    # Broker holds the tracked position so the close path closes it (rather
    # than the running-loop reconcile clearing an in-memory phantom).
    broker.submit_order(side="buy", qty=0.1, symbol="EURUSD.sim", order_type="market")

    runner._positions["EURUSD.sim"] = {
        "entry_price": 1.10, "entry_atr_price": 0.005,
        "atr_stop_mult": 4.0, "lots": 0.1,
        "broker_ref": "ref1", "entry_time": datetime.now(timezone.utc),
        "sl_price": 1.08,
    }
    runner._close_position("EURUSD.sim", price=1.12, reason="test")

    notifier.send_trade.assert_called_once()
    trade = notifier.send_trade.call_args[0][0]
    assert trade.get("bot") == "FOREX"
    assert trade.get("symbol") == "EURUSD.sim"


# ---------------------------------------------------------------------------
# Import smoke test
# ---------------------------------------------------------------------------


def test_import():
    from src.strategies.forex_runner import ForexTrendRunner  # noqa
    from src.strategies.forex_runner import reconcile_forex_startup  # noqa
    assert ForexTrendRunner is not None


# ---------------------------------------------------------------------------
# Market hours gate + MarketClosedError quiet handling
# ---------------------------------------------------------------------------


class TestForexMarketHoursGate:
    def test_market_open_during_weekday(self):
        from src.strategies.forex_runner import _is_forex_market_open
        # Wednesday 12:00 UTC — definitely open.
        assert _is_forex_market_open(datetime(2026, 4, 29, 12, 0, tzinfo=timezone.utc))

    def test_market_closed_saturday(self):
        from src.strategies.forex_runner import _is_forex_market_open
        for hour in (0, 6, 12, 18, 23):
            now = datetime(2026, 4, 25, hour, 0, tzinfo=timezone.utc)  # Saturday
            assert not _is_forex_market_open(now), f"Sat {hour}:00 should be closed"

    def test_market_closed_sunday_before_open_dst(self):
        from src.strategies.forex_runner import _is_forex_market_open
        # 2026-04-26 (DST) Sunday 20:59 UTC = 16:59 ET — still closed.
        assert not _is_forex_market_open(datetime(2026, 4, 26, 20, 59, tzinfo=timezone.utc))

    def test_market_open_sunday_after_open_dst(self):
        from src.strategies.forex_runner import _is_forex_market_open
        # 2026-04-26 (DST) Sunday 21:00 UTC = 17:00 ET — opens.
        assert _is_forex_market_open(datetime(2026, 4, 26, 21, 0, tzinfo=timezone.utc))

    def test_market_closed_friday_after_close_dst(self):
        from src.strategies.forex_runner import _is_forex_market_open
        # 2026-05-01 (DST) Friday 21:00 UTC = 17:00 ET — closes.
        assert not _is_forex_market_open(datetime(2026, 5, 1, 21, 0, tzinfo=timezone.utc))

    def test_market_open_friday_before_close_dst(self):
        from src.strategies.forex_runner import _is_forex_market_open
        # 2026-05-01 (DST) Friday 20:59 UTC = 16:59 ET — still open.
        assert _is_forex_market_open(datetime(2026, 5, 1, 20, 59, tzinfo=timezone.utc))

    def test_market_open_friday_at_2159_utc_in_winter_standard_time(self):
        from src.strategies.forex_runner import _is_forex_market_open
        # 2026-12-04 (US standard time) Friday 21:59 UTC = 16:59 ET — open.
        # During DST the same UTC time would map to 17:59 ET (closed).
        # This test pins the DST-aware boundary so a regression to
        # hardcoded UTC values fails visibly.
        assert _is_forex_market_open(datetime(2026, 12, 4, 21, 59, tzinfo=timezone.utc))

    def test_market_closed_friday_at_2200_utc_in_winter_standard_time(self):
        from src.strategies.forex_runner import _is_forex_market_open
        # 2026-12-04 Friday 22:00 UTC = 17:00 ET — closes (US standard time).
        assert not _is_forex_market_open(datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc))


def test_check_signal_skips_when_market_closed_no_existing_position(tmp_db_path, monkeypatch):
    """During weekend, _check_signal must NOT attempt an entry on a flat pair."""
    from src.strategies import forex_runner as fr

    bars = _make_daily_bars(n=250, trend="up")
    broker = MultiSymbolMockAdapter(
        symbols=["EURUSD.sim", "GBPJPY.sim"],
        prices={"EURUSD.sim": float(bars["close"].iloc[-1]), "GBPJPY.sim": 180.0},
    )
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier)
    runner._fetch_daily_bars_with_source = lambda sym: (bars, False)

    # Force the market-hours check to return False.
    monkeypatch.setattr(fr, "_is_forex_market_open", lambda now=None: False)

    runner._check_signal("EURUSD.sim")

    # No entry attempted, no Discord error.
    assert runner._positions["EURUSD.sim"] is None
    notifier.send_trade.assert_not_called()
    notifier.send_error.assert_not_called()


def test_check_signal_runs_with_existing_position_even_when_closed(tmp_db_path, monkeypatch):
    """An existing position MUST still be checkable — death cross can fire
    a close even when market is closed (server-side SL handles the actual
    close if broker is unreachable)."""
    from src.strategies import forex_runner as fr

    bars_down = _make_daily_bars(n=250, trend="flat")
    broker = MultiSymbolMockAdapter(
        symbols=["EURUSD.sim"],
        prices={"EURUSD.sim": float(bars_down["close"].iloc[-1])},
    )
    runner = _make_runner(tmp_db_path, broker=broker, pairs=[
        {"symbol": "EURUSD.sim", "fast_ma_window": 5, "slow_ma_window": 20,
         "position_size_pct": 0.05, "atr_stop_mult": 2.0},
    ])
    runner._positions["EURUSD.sim"] = {
        "entry_price": 1.10, "entry_atr_price": 0.005,
        "atr_stop_mult": 2.0, "lots": 0.1,
        "broker_ref": "ref1", "entry_time": datetime.now(timezone.utc),
        "sl_price": 1.08,
    }
    runner._fetch_daily_bars_with_source = lambda sym: (bars_down, False)
    monkeypatch.setattr(fr, "_is_forex_market_open", lambda now=None: False)

    # Even with market closed, an existing position can be evaluated. The flat
    # bars produce a death-cross signal so close fires.
    runner._check_signal("EURUSD.sim")
    assert runner._positions["EURUSD.sim"] is None  # closed by death cross


def test_enter_long_quiet_on_market_closed_error(tmp_db_path):
    """If broker raises MarketClosedError, no Discord notification fires."""
    from src.broker.adapter import MarketClosedError

    broker = MultiSymbolMockAdapter(
        symbols=["EURUSD.sim"], prices={"EURUSD.sim": 1.10},
    )
    # Make submit_order raise MarketClosedError.
    broker.submit_order = MagicMock(side_effect=MarketClosedError("MARKET_CLOSED"))
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier, pairs=[
        {"symbol": "EURUSD.sim", "fast_ma_window": 5, "slow_ma_window": 20,
         "position_size_pct": 0.05, "atr_stop_mult": 2.0},
    ])

    runner._enter_long("EURUSD.sim", price=1.10, atr_price=0.005, atr_stop_mult=2.0)

    assert runner._positions["EURUSD.sim"] is None
    notifier.send_error.assert_not_called()
    notifier.send_trade.assert_not_called()


def test_enter_long_blocked_by_news_gate(tmp_db_path):
    """Forex bot must consult the news gate before opening a position.
    JPY pairs around BoJ, GBP pairs around BoE, all pairs around FOMC.
    """
    broker = MagicMock()
    notifier = MagicMock()
    gate = MagicMock()
    gate.should_block.return_value = (True, "BoJ Rate Decision")

    runner = _make_runner(
        tmp_db_path, broker=broker, notifier=notifier,
        news_gate=gate,
        pairs=[{"symbol": "USDJPY.sim", "fast_ma_window": 5, "slow_ma_window": 20,
                "atr_stop_mult": 2.0, "position_size_pct": 0.05}],
    )
    runner._enter_long(
        symbol="USDJPY.sim", price=159.42, atr_price=0.85, atr_stop_mult=2.0,
    )

    gate.should_block.assert_called_once()
    broker.get_account.assert_not_called()
    broker.submit_order.assert_not_called()
    assert runner._positions["USDJPY.sim"] is None


def test_enter_long_proceeds_when_news_gate_clear_forex(tmp_db_path):
    """When the gate is clear, control proceeds past the gate check.
    Verified by observing that broker.get_account() was reached — the
    next step after the gate. Whether the order actually fills is
    incidental; the regression we want to pin is that a clear gate
    doesn't accidentally early-return.
    """
    broker = MagicMock()
    broker.get_account.side_effect = RuntimeError("intentional stop after gate")
    notifier = MagicMock()
    gate = MagicMock()
    gate.should_block.return_value = (False, "")

    runner = _make_runner(
        tmp_db_path, broker=broker, notifier=notifier,
        news_gate=gate,
        pairs=[{"symbol": "USDJPY.sim", "fast_ma_window": 5, "slow_ma_window": 20,
                "atr_stop_mult": 2.0, "position_size_pct": 0.05}],
    )
    runner._enter_long(
        symbol="USDJPY.sim", price=159.42, atr_price=0.85, atr_stop_mult=2.0,
    )

    # Gate was consulted AND we reached the next step (get_account).
    # The RuntimeError after that proves we got past the gate.
    gate.should_block.assert_called_once()
    broker.get_account.assert_called_once()


def test_enter_long_blocked_in_pre_close_buffer(tmp_db_path):
    """FTMO forbidden-practices rule: no entries within buffer_minutes of the
    Friday 17:00 ET forex close. At Friday 16:00 ET (60 min before close,
    inside the 120 min buffer), _enter_long must short-circuit before any
    broker call. Mirrors the news-gate-blocked pattern.
    """
    broker = MagicMock()
    # If the gate fails to block, control reaches get_account first; raising
    # here makes the un-gated failure mode loud and unambiguous.
    broker.get_account.side_effect = RuntimeError("gate must short-circuit before this")
    notifier = MagicMock()

    runner = _make_runner(
        tmp_db_path, broker=broker, notifier=notifier,
        pairs=[{"symbol": "USDJPY.sim", "fast_ma_window": 5, "slow_ma_window": 20,
                "atr_stop_mult": 2.0, "position_size_pct": 0.05}],
    )
    runner._pre_close_buffer_minutes = 120
    # Friday 2026-04-24, 16:00 ET = 20:00 UTC during EDT (April is DST).
    fri_pre_close = datetime(2026, 4, 24, 20, 0, tzinfo=timezone.utc)
    runner._now_utc = MagicMock(return_value=fri_pre_close)

    runner._enter_long(
        symbol="USDJPY.sim", price=159.42, atr_price=0.85, atr_stop_mult=2.0,
    )

    broker.get_account.assert_not_called()
    broker.submit_order.assert_not_called()
    assert runner._positions.get("USDJPY.sim") is None


def test_enter_long_allowed_outside_pre_close_buffer(tmp_db_path):
    """A non-Friday timestamp must NOT trip the pre-close gate. Verified by
    observing that broker.get_account() was reached — the next step after the
    gate. Mirrors the news-gate-clear pattern.
    """
    broker = MagicMock()
    broker.get_account.side_effect = RuntimeError("intentional stop after gate")
    notifier = MagicMock()

    runner = _make_runner(
        tmp_db_path, broker=broker, notifier=notifier,
        pairs=[{"symbol": "USDJPY.sim", "fast_ma_window": 5, "slow_ma_window": 20,
                "atr_stop_mult": 2.0, "position_size_pct": 0.05}],
    )
    runner._pre_close_buffer_minutes = 120
    # Tuesday 2026-04-21, 16:00 ET = 20:00 UTC during EDT.  weekday() == 1.
    tue_4pm_et = datetime(2026, 4, 21, 20, 0, tzinfo=timezone.utc)
    runner._now_utc = MagicMock(return_value=tue_4pm_et)

    runner._enter_long(
        symbol="USDJPY.sim", price=159.42, atr_price=0.85, atr_stop_mult=2.0,
    )

    # Gate fell through → reached the next step.
    broker.get_account.assert_called_once()


def test_enter_long_allowed_friday_well_before_close(tmp_db_path):
    """Friday entries are only blocked within ``buffer_minutes`` of the 17:00 ET
    close. Friday 09:00 ET is 480 min before close — well outside the 120 min
    default buffer, so the gate must NOT block.
    """
    broker = MagicMock()
    broker.get_account.side_effect = RuntimeError("intentional stop after gate")
    notifier = MagicMock()

    runner = _make_runner(
        tmp_db_path, broker=broker, notifier=notifier,
        pairs=[{"symbol": "USDJPY.sim", "fast_ma_window": 5, "slow_ma_window": 20,
                "atr_stop_mult": 2.0, "position_size_pct": 0.05}],
    )
    runner._pre_close_buffer_minutes = 120
    # Friday 2026-04-24, 09:00 ET = 13:00 UTC during EDT. 480 min before close.
    fri_morning = datetime(2026, 4, 24, 13, 0, tzinfo=timezone.utc)
    runner._now_utc = MagicMock(return_value=fri_morning)

    runner._enter_long(
        symbol="USDJPY.sim", price=159.42, atr_price=0.85, atr_stop_mult=2.0,
    )

    broker.get_account.assert_called_once()


def test_close_position_quiet_on_market_closed_error(tmp_db_path):
    """A close that fails with MarketClosedError keeps the position open and
    does NOT spam Discord."""
    from src.broker.adapter import MarketClosedError

    broker = MultiSymbolMockAdapter(
        symbols=["EURUSD.sim"], prices={"EURUSD.sim": 1.10},
    )
    # Broker holds the position: a market-closed CLOSE attempt must not be
    # mistaken for an external close. get_position still reports the position
    # when the market is closed; only submit_order raises. Create it before
    # stubbing submit_order to raise.
    broker.submit_order(side="buy", qty=0.1, symbol="EURUSD.sim", order_type="market")
    broker.submit_order = MagicMock(side_effect=MarketClosedError("MARKET_CLOSED"))
    notifier = MagicMock()
    runner = _make_runner(tmp_db_path, broker=broker, notifier=notifier, pairs=[
        {"symbol": "EURUSD.sim", "fast_ma_window": 5, "slow_ma_window": 20,
         "position_size_pct": 0.05, "atr_stop_mult": 2.0},
    ])
    runner._positions["EURUSD.sim"] = {
        "entry_price": 1.10, "entry_atr_price": 0.005,
        "atr_stop_mult": 2.0, "lots": 0.1,
        "broker_ref": "ref1", "entry_time": datetime.now(timezone.utc),
        "sl_price": 1.08,
    }

    runner._close_position("EURUSD.sim", price=1.10, reason="death_cross")

    # Position stays open.
    assert runner._positions["EURUSD.sim"] is not None
    notifier.send_error.assert_not_called()


# ---------------------------------------------------------------------------
# Task 10: Forex bot persists per-symbol last_intent
# ---------------------------------------------------------------------------


class TestForexIntentWrite:
    """Per-symbol intent writes for the dashboard."""

    def test_writes_intent_per_symbol(self, tmp_db_path):
        # Three default pairs from _make_config.
        runner = _make_runner(tmp_db_path, bars=_make_daily_bars(n=250, trend="up"))
        runner._check_all_signals()
        for sym in runner._symbols:
            raw = runner._state.get_state(f"mt5_forex:last_intent:{sym}")
            assert raw is not None, f"missing intent for {sym}"
            intent = json.loads(raw)
            assert intent["direction"] in {"flat", "long", "short", "held_long", "held_short", "halted"}

    def test_writes_held_for_open_pair(self, tmp_db_path):
        runner = _make_runner(
            tmp_db_path,
            bars=_make_daily_bars(n=250, trend="up"),
            position={"side": "long", "entry_price": 1.10, "lots": 0.05},
            position_symbol=None,  # apply to first symbol
        )
        first_sym = runner._symbols[0]
        runner._check_signal(first_sym)
        intent = json.loads(runner._state.get_state(f"mt5_forex:last_intent:{first_sym}"))
        assert intent["direction"] == "held_long"

    def test_writes_halted_intent_for_all_symbols_when_halted(self, tmp_db_path):
        runner = _make_runner(tmp_db_path, bars=_make_daily_bars(n=250, trend="up"))
        runner._halted = True
        runner._daily_signal_check()
        for sym in runner._symbols:
            raw = runner._state.get_state(f"mt5_forex:last_intent:{sym}")
            assert raw is not None, f"missing halted intent for {sym}"
            intent = json.loads(raw)
            assert intent["direction"] == "halted"

    def test_writes_degraded_intent_on_bar_fetch_failure(self, tmp_db_path, monkeypatch):
        runner = _make_runner(tmp_db_path)
        first_sym = runner._symbols[0]
        def boom(*a, **k):
            raise RuntimeError("MT5 disconnected")
        monkeypatch.setattr(runner, "_fetch_daily_bars_with_source", boom)
        runner._check_signal(first_sym)
        raw = runner._state.get_state(f"mt5_forex:last_intent:{first_sym}")
        intent = json.loads(raw)
        assert intent["direction"] == "flat"
        assert "degraded" in intent["reason"].lower()

    def test_intent_write_failure_does_not_abort_check(self, tmp_db_path, monkeypatch):
        # Use "flat" trend so no golden cross fires -- the only set_state call
        # in scope is the intent write itself, whose write_intent helper has
        # its own try/except. _persist_position must remain load-bearing
        # (errors propagate) so a real broker-fill-without-DB-persist never
        # silently happens.
        runner = _make_runner(tmp_db_path, bars=_make_daily_bars(n=250, trend="flat"))
        first_sym = runner._symbols[0]
        def boom(*a, **k):
            raise RuntimeError("disk full")
        monkeypatch.setattr(runner._state, "set_state", boom)
        # Must NOT raise.
        runner._check_signal(first_sym)
