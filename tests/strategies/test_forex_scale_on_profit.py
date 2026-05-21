from __future__ import annotations

"""Integration tests for the forex bot's scale-on-profit add-on.

Mirrors tests/strategies/test_btc_scale_on_profit.py but exercises the
multi-pair runner — adds per-pair independence, market-hours/pre-close
gates, and the multi-symbol persist+restore round-trip.
"""

import json
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import pytest


def _make_config(db_path: str, *, sop_enabled: bool = True) -> dict:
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
                "timeframe": "D1",
                "signal_check_hour_utc": 0,
                "signal_check_minute_utc": 20,
                "monitoring_interval_min": 5,
                "inner_kill_pct": 0.04,
                "pre_close_entry_buffer_minutes": 0,
                "scale_on_profit": {
                    "enabled": sop_enabled,
                    "threshold_atr": 1.0,
                    "addon_fraction": 0.5,
                },
                "pairs": [
                    {
                        "symbol": "GBPJPY.sim",
                        "fast_ma_window": 5,
                        "slow_ma_window": 20,
                        "atr_stop_mult": 2.0,
                        "position_size_pct": 0.10,
                    },
                    {
                        "symbol": "USDJPY.sim",
                        "fast_ma_window": 5,
                        "slow_ma_window": 20,
                        "atr_stop_mult": 2.0,
                        "position_size_pct": 0.10,
                    },
                    {
                        "symbol": "CHFJPY.sim",
                        "fast_ma_window": 10,
                        "slow_ma_window": 30,
                        "atr_stop_mult": 3.0,
                        "position_size_pct": 0.10,
                    },
                ],
            },
        },
        "data": {"db_path": db_path},
        "risk": {
            "daily_loss_limit_pct": 0.03,
            "kill_switch_pct": 0.06,
            "combined_exposure_cap_pct": 0.75,
        },
    }


@pytest.fixture
def tmp_db_path(tmp_path):
    return str(tmp_path / "test.db")


def _make_runner(db_path: str, *, sop_enabled: bool = True, broker=None, notifier=None):
    from src.broker.mock_mt5_adapter import MockMT5Adapter
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.forex_runner import ForexTrendRunner

    if broker is None:
        broker = MockMT5Adapter(
            symbol="GBPJPY.sim",
            initial_equity=100_000.0,
            price=150.0,
            volume_min=0.01,
            volume_step=0.01,
            contract_size_per_lot=100_000.0,
        )
    if notifier is None:
        notifier = MagicMock()

    db = Database(db_path)
    db.create_tables()
    state = StateManager(db, provider="mt5_forex")
    config = _make_config(db_path, sop_enabled=sop_enabled)

    runner = ForexTrendRunner(
        config=config,
        broker=broker,
        state_manager=state,
        notifier=notifier,
    )
    return runner


def _seed_open_position(runner, symbol: str, *, entry_price=150.0,
                       entry_atr_price=1.0, lots=0.10) -> None:
    """Manually seed an open long position on ``symbol``."""
    runner._positions[symbol] = {
        "entry_price": entry_price,
        "entry_atr_price": entry_atr_price,
        "atr_stop_mult": 2.0,
        "lots": lots,
        "size_pct": 0.10,
        "broker_ref": f"main_{symbol}_001",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": entry_price - 2.0 * entry_atr_price,
    }
    runner._persist_position(symbol)


def _stub_quantize_for_addon(runner, lot_size: float = 0.05) -> None:
    """Override quantize_size so addon orders pass the min-lot guard.

    The MockMT5Adapter at the default forex contract_size (100,000) and a
    test equity of $100K returns 0 lots for any size below ~10% — too
    small to fire an addon at the 5% addon size. Tests here aren't
    exercising broker quantization, so a constant stub is appropriate.
    """
    runner._broker.quantize_size = lambda size_frac, equity, price, symbol: lot_size


# ---------------------------------------------------------------------------
# Construction / settings
# ---------------------------------------------------------------------------


def test_sop_settings_parsed(tmp_db_path):
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    assert runner._sop_enabled is True
    assert runner._sop_threshold_atr == pytest.approx(1.0)
    assert runner._sop_addon_fraction == pytest.approx(0.5)


def test_sop_disabled_by_default_when_section_missing(tmp_db_path):
    """A legacy config (no scale_on_profit block) defaults to disabled."""
    from src.broker.mock_mt5_adapter import MockMT5Adapter
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.forex_runner import ForexTrendRunner

    config = _make_config(tmp_db_path)
    del config["broker"]["forex"]["scale_on_profit"]

    db = Database(tmp_db_path)
    db.create_tables()
    state = StateManager(db, provider="mt5_forex")
    broker = MockMT5Adapter(price=150.0)
    runner = ForexTrendRunner(
        config=config, broker=broker, state_manager=state,
        notifier=MagicMock(),
    )
    assert runner._sop_enabled is False


# ---------------------------------------------------------------------------
# Trigger guards
# ---------------------------------------------------------------------------


def test_addon_disabled_does_not_fire(tmp_db_path):
    runner = _make_runner(tmp_db_path, sop_enabled=False)
    _seed_open_position(runner, "GBPJPY.sim")
    runner._get_current_price = lambda sym: 152.0  # well above +1 ATR

    runner._check_scale_on_profit()  # top-level no-op when disabled

    assert runner._positions["GBPJPY.sim"].get("addon") is None


def test_addon_no_position_no_fire(tmp_db_path):
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    runner._get_current_price = lambda sym: 152.0

    runner._check_scale_on_profit_for("GBPJPY.sim")

    assert runner._positions["GBPJPY.sim"] is None


def test_addon_below_threshold_does_not_fire(tmp_db_path):
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner, "GBPJPY.sim", entry_price=150.0,
                        entry_atr_price=1.0)
    # +0.5 ATR profit (150.5) is below the +1.0 ATR threshold (151.0).
    runner._get_current_price = lambda sym: 150.5

    with patch("src.strategies.forex_runner._is_forex_market_open",
               return_value=True):
        runner._check_scale_on_profit_for("GBPJPY.sim")

    assert runner._positions["GBPJPY.sim"].get("addon") is None


def test_addon_already_attached_does_not_fire_again(tmp_db_path):
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner, "GBPJPY.sim", entry_price=150.0,
                        entry_atr_price=1.0)
    runner._positions["GBPJPY.sim"]["addon"] = {
        "entry_price": 151.5,
        "lots": 0.05,
        "broker_ref": "addon_001",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 150.0,
        "size_pct": 0.05,
    }
    runner._get_current_price = lambda sym: 152.0

    with patch("src.strategies.forex_runner._is_forex_market_open",
               return_value=True):
        runner._check_scale_on_profit_for("GBPJPY.sim")

    assert runner._positions["GBPJPY.sim"]["addon"]["broker_ref"] == "addon_001"


def test_addon_market_closed_no_fire(tmp_db_path):
    """Forex weekend close → no addon orders."""
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner, "GBPJPY.sim", entry_price=150.0,
                        entry_atr_price=1.0)
    runner._get_current_price = lambda sym: 152.0

    with patch("src.strategies.forex_runner._is_forex_market_open",
               return_value=False):
        runner._check_scale_on_profit_for("GBPJPY.sim")

    assert runner._positions["GBPJPY.sim"].get("addon") is None


def test_news_gate_only_logs_skip_when_price_trigger_met(tmp_db_path, caplog):
    """The 'news gate active — addon skipped' log must only fire when an
    add-on was actually eligible (price >= entry + N*ATR). Previously the
    news-gate check ran BEFORE the price-trigger check, so the log spammed
    every monitoring tick for any open position with no addon yet, regardless
    of whether the price had moved enough to justify scaling up.
    """
    import logging
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner, "GBPJPY.sim", entry_price=150.0,
                        entry_atr_price=1.0)
    # +0.16 above entry — nowhere near the +1.0 ATR threshold (151.0).
    # Matches the live USDJPY scenario that surfaced this bug.
    runner._get_current_price = lambda sym: 150.16

    # Inject a news gate that blocks everything.
    blocking_gate = MagicMock()
    blocking_gate.should_block.return_value = (True, "Test High-Impact Event")
    runner._news_gate = blocking_gate

    caplog.set_level(logging.INFO, logger="src.strategies.forex_runner")
    with patch("src.strategies.forex_runner._is_forex_market_open",
               return_value=True):
        runner._check_scale_on_profit_for("GBPJPY.sim")

    skip_logs = [
        r for r in caplog.records
        if "addon skipped" in r.getMessage() and "news gate" in r.getMessage()
    ]
    assert not skip_logs, (
        f"News-gate skip log fired for an addon that wasn't even eligible "
        f"by the price trigger. Logs: {[r.getMessage() for r in skip_logs]}"
    )
    assert runner._positions["GBPJPY.sim"].get("addon") is None


def test_news_gate_logs_skip_when_price_trigger_met_and_gate_blocks(
    tmp_db_path, caplog,
):
    """Complement of the above: when the price IS above the trigger AND the
    news gate blocks, the log SHOULD fire — that's a legitimate 'we would
    have added but news stopped us' event the operator wants to see.
    """
    import logging
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner, "GBPJPY.sim", entry_price=150.0,
                        entry_atr_price=1.0)
    # +1.5 ATR profit — well above the +1.0 trigger.
    runner._get_current_price = lambda sym: 151.5

    blocking_gate = MagicMock()
    blocking_gate.should_block.return_value = (True, "FOMC Rate Decision")
    runner._news_gate = blocking_gate

    caplog.set_level(logging.INFO, logger="src.strategies.forex_runner")
    with patch("src.strategies.forex_runner._is_forex_market_open",
               return_value=True):
        runner._check_scale_on_profit_for("GBPJPY.sim")

    skip_logs = [
        r for r in caplog.records
        if "addon skipped" in r.getMessage() and "news gate" in r.getMessage()
    ]
    assert len(skip_logs) == 1, (
        f"Expected exactly one 'news gate ... addon skipped' log, got "
        f"{len(skip_logs)}: {[r.getMessage() for r in skip_logs]}"
    )
    assert runner._positions["GBPJPY.sim"].get("addon") is None


def test_addon_disabled_pair_no_fire(tmp_db_path):
    """A pair flagged via disable_pair must not get addons either."""
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner, "GBPJPY.sim", entry_price=150.0,
                        entry_atr_price=1.0)
    runner.disable_pair("GBPJPY.sim", reason="test")
    runner._get_current_price = lambda sym: 152.0

    with patch("src.strategies.forex_runner._is_forex_market_open",
               return_value=True):
        runner._check_scale_on_profit_for("GBPJPY.sim")

    assert runner._positions["GBPJPY.sim"].get("addon") is None


def test_addon_when_halted_no_fire(tmp_db_path):
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner, "GBPJPY.sim", entry_price=150.0,
                        entry_atr_price=1.0)
    runner._halted = True
    runner._get_current_price = lambda sym: 152.0

    runner._check_scale_on_profit()  # top-level loop no-ops when halted

    assert runner._positions["GBPJPY.sim"].get("addon") is None


# ---------------------------------------------------------------------------
# Successful trigger
# ---------------------------------------------------------------------------


def test_addon_fires_when_price_clears_threshold(tmp_db_path):
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner, "GBPJPY.sim", entry_price=150.0,
                        entry_atr_price=1.0, lots=0.10)
    # +1.5 ATR profit = 151.5, above +1.0 threshold (151.0).
    runner._get_current_price = lambda sym: 151.5
    _stub_quantize_for_addon(runner)

    with patch("src.strategies.forex_runner._is_forex_market_open",
               return_value=True):
        runner._check_scale_on_profit_for("GBPJPY.sim")

    addon = runner._positions["GBPJPY.sim"].get("addon")
    assert addon is not None
    # Break-even SL = original entry.
    assert addon["sl_price"] == pytest.approx(150.0)
    # Addon size = 50% of pair size = 5% of equity.
    assert addon["size_pct"] == pytest.approx(0.05)
    assert addon["lots"] > 0


def test_addon_per_pair_independent(tmp_db_path):
    """Two pairs trigger independently; one fires, the other doesn't."""
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner, "GBPJPY.sim", entry_price=150.0,
                        entry_atr_price=1.0)
    _seed_open_position(runner, "USDJPY.sim", entry_price=140.0,
                        entry_atr_price=1.0)

    # GBPJPY at +1.5 ATR: fires. USDJPY at +0.3 ATR: doesn't.
    def price_for(sym):
        return {"GBPJPY.sim": 151.5, "USDJPY.sim": 140.3}[sym]
    runner._get_current_price = price_for
    _stub_quantize_for_addon(runner)

    with patch("src.strategies.forex_runner._is_forex_market_open",
               return_value=True):
        runner._check_scale_on_profit_for("GBPJPY.sim")
        runner._check_scale_on_profit_for("USDJPY.sim")

    assert runner._positions["GBPJPY.sim"].get("addon") is not None
    assert runner._positions["USDJPY.sim"].get("addon") is None


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------


def test_addon_persists_to_kv_store(tmp_db_path):
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner, "GBPJPY.sim", entry_price=150.0,
                        entry_atr_price=1.0)
    runner._get_current_price = lambda sym: 151.5
    _stub_quantize_for_addon(runner)

    with patch("src.strategies.forex_runner._is_forex_market_open",
               return_value=True):
        runner._check_scale_on_profit_for("GBPJPY.sim")

    raw = runner._state.get_state("mt5_forex:position:GBPJPY.sim")
    assert raw
    data = json.loads(raw)
    assert "addon" in data
    assert data["addon"]["sl_price"] == pytest.approx(150.0)
    # addon entry_time JSON-serializable
    assert isinstance(data["addon"]["entry_time"], str)


def test_addon_restored_on_runner_construction(tmp_db_path):
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner, "GBPJPY.sim", entry_price=150.0,
                        entry_atr_price=1.0)
    runner._get_current_price = lambda sym: 151.5
    _stub_quantize_for_addon(runner)
    with patch("src.strategies.forex_runner._is_forex_market_open",
               return_value=True):
        runner._check_scale_on_profit_for("GBPJPY.sim")
    addon_ref = runner._positions["GBPJPY.sim"]["addon"]["broker_ref"]

    runner2 = _make_runner(tmp_db_path, sop_enabled=True)
    pos2 = runner2._positions.get("GBPJPY.sim")
    assert pos2 is not None
    assert pos2.get("addon") is not None
    assert pos2["addon"]["broker_ref"] == addon_ref
    assert isinstance(pos2["addon"]["entry_time"], datetime)


# ---------------------------------------------------------------------------
# Combined exposure
# ---------------------------------------------------------------------------


def test_addon_blocked_by_combined_cap(tmp_db_path):
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner, "GBPJPY.sim", entry_price=150.0,
                        entry_atr_price=1.0, lots=0.10)
    runner._get_current_price = lambda sym: 151.5

    # Tighten cap so addon (5%) on top of 10% existing breaches.
    runner._config["risk"]["combined_exposure_cap_pct"] = 0.12

    with patch("src.strategies.forex_runner._is_forex_market_open",
               return_value=True):
        runner._check_scale_on_profit_for("GBPJPY.sim")

    assert runner._positions["GBPJPY.sim"].get("addon") is None


def test_combined_exposure_includes_forex_addon_after_fire(tmp_db_path):
    """Once an addon fires on a forex pair, _read_forex_exposure_pct sums it."""
    from src.risk.combined_exposure import compute_combined_exposure_pct

    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner, "GBPJPY.sim", entry_price=150.0,
                        entry_atr_price=1.0, lots=0.10)
    runner._get_current_price = lambda sym: 151.5
    _stub_quantize_for_addon(runner)
    with patch("src.strategies.forex_runner._is_forex_market_open",
               return_value=True):
        runner._check_scale_on_profit_for("GBPJPY.sim")
    assert runner._positions["GBPJPY.sim"].get("addon") is not None

    exposure = compute_combined_exposure_pct(
        db=runner._state._db,
        equity=100_000.0,
        this_provider="mt5",          # equity bot's perspective
        this_size_pct=0.0,
    )
    # Main: 10%. Addon: 5%. Combined: ~15%.
    assert exposure >= 0.13
    assert exposure <= 0.20


# ---------------------------------------------------------------------------
# Close cascading
# ---------------------------------------------------------------------------


def test_close_main_position_also_closes_addon(tmp_db_path):
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner, "GBPJPY.sim", entry_price=150.0,
                        entry_atr_price=1.0, lots=0.10)
    runner._get_current_price = lambda sym: 151.5
    _stub_quantize_for_addon(runner)
    with patch("src.strategies.forex_runner._is_forex_market_open",
               return_value=True):
        runner._check_scale_on_profit_for("GBPJPY.sim")
    assert runner._positions["GBPJPY.sim"].get("addon") is not None

    sells_before = sum(
        1 for o in runner._broker._orders
        if o.side == "sell" and o.symbol == "GBPJPY.sim"
    )

    runner._close_position("GBPJPY.sim", price=151.5, reason="death_cross")

    assert runner._positions["GBPJPY.sim"] is None
    raw = runner._state.get_state("mt5_forex:position:GBPJPY.sim")
    assert raw == ""
    sells_after = sum(
        1 for o in runner._broker._orders
        if o.side == "sell" and o.symbol == "GBPJPY.sim"
    )
    # Main close + addon close on this pair.
    assert sells_after - sells_before >= 2
