from __future__ import annotations

"""Integration tests for the BTC bot's scale-on-profit add-on.

These complement the pure-function tests in tests/test_scale_on_profit.py.
The focus here is the runner-level wiring: settings parsing, the
``_check_scale_on_profit`` scheduled job's guards, combined-exposure gate
behavior, persistence round-trip, and main-position close cascading to
the add-on close.
"""

import json
from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest


# ---------------------------------------------------------------------------
# Fixtures (mirror tests/strategies/test_btc_runner.py conventions)
# ---------------------------------------------------------------------------


def _make_config(
    db_path: str,
    *,
    sop_enabled: bool = True,
    lock_main_at_be: bool | None = None,
) -> dict:
    sop_block: dict = {
        "enabled": sop_enabled,
        "threshold_atr": 1.0,
        "addon_fraction": 0.5,
    }
    if lock_main_at_be is not None:
        sop_block["lock_main_at_be"] = lock_main_at_be
    return {
        "broker": {
            "provider": "mt5",
            "mt5": {
                "symbol": "US500.sim",
                "timeframe": "M15",
                "challenge_initial_balance": 100_000,
                "profit_target_pct": 0.10,
            },
            "btc": {
                "symbol": "BTCUSD.sim",
                "timeframe": "D1",
                "position_size_pct": 0.15,
                "atr_stop_mult": 2.0,
                "fast_ma_window": 5,
                "slow_ma_window": 75,
                "signal_check_hour_utc": 0,
                "signal_check_minute_utc": 5,
                "monitoring_interval_min": 5,
                "scale_on_profit": sop_block,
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


def _make_runner(
    db_path: str,
    *,
    sop_enabled: bool = True,
    lock_main_at_be: bool | None = None,
    broker=None,
    notifier=None,
):
    from src.broker.mock_mt5_adapter import MockMT5Adapter
    from src.broker.state import StateManager
    from src.data.database import Database
    from src.strategies.btc_runner import BTCTrendRunner

    if broker is None:
        broker = MockMT5Adapter(
            symbol="BTCUSD.sim",
            initial_equity=100_000.0,
            price=50_000.0,
            volume_min=0.01,
            volume_step=0.01,
            contract_size_per_lot=1.0,
        )
    if notifier is None:
        notifier = MagicMock()

    db = Database(db_path)
    db.create_tables()
    state = StateManager(db, provider="mt5_btc")
    config = _make_config(
        db_path, sop_enabled=sop_enabled, lock_main_at_be=lock_main_at_be,
    )

    runner = BTCTrendRunner(
        config=config,
        broker=broker,
        state_manager=state,
        notifier=notifier,
    )
    return runner


def _seed_open_position(runner, *, entry_price=50_000.0, entry_atr_price=1_000.0,
                       lots=0.15) -> None:
    """Manually seed an open BTC long position."""
    runner._position = {
        "entry_price": entry_price,
        "entry_atr_price": entry_atr_price,
        "lots": lots,
        "broker_ref": "main_ticket_001",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": entry_price - 2.0 * entry_atr_price,
    }
    runner._persist_position()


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
    from src.strategies.btc_runner import BTCTrendRunner

    config = _make_config(tmp_db_path)
    del config["broker"]["btc"]["scale_on_profit"]

    db = Database(tmp_db_path)
    db.create_tables()
    state = StateManager(db, provider="mt5_btc")
    broker = MockMT5Adapter(price=50_000.0)
    runner = BTCTrendRunner(config=config, broker=broker,
                            state_manager=state, notifier=MagicMock())
    assert runner._sop_enabled is False


# ---------------------------------------------------------------------------
# Trigger guards
# ---------------------------------------------------------------------------


def test_addon_disabled_does_not_fire(tmp_db_path):
    """When sop_enabled=False, the check is a no-op."""
    runner = _make_runner(tmp_db_path, sop_enabled=False)
    _seed_open_position(runner)
    runner._broker.set_price(60_000.0)  # well above +1 ATR

    runner._check_scale_on_profit()

    assert runner._position.get("addon") is None


def test_addon_no_position_no_fire(tmp_db_path):
    """No main position → no add-on can be created."""
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    runner._broker.set_price(60_000.0)

    runner._check_scale_on_profit()

    assert runner._position is None


def test_addon_below_threshold_does_not_fire(tmp_db_path):
    """Profit below +1 ATR → no add-on."""
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner, entry_price=50_000.0, entry_atr_price=1_000.0)
    # Price at +0.5 ATR (50_500) is below threshold of +1.0 ATR (51_000).
    runner._broker.set_price(50_500.0)

    runner._check_scale_on_profit()

    assert runner._position.get("addon") is None


def test_addon_already_attached_does_not_fire_again(tmp_db_path):
    """Once an add-on exists on a position, no second add-on can be created."""
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner, entry_price=50_000.0, entry_atr_price=1_000.0)
    runner._position["addon"] = {
        "entry_price": 51_500.0,
        "lots": 0.075,
        "broker_ref": "addon_ticket_001",
        "entry_time": datetime.now(timezone.utc),
        "sl_price": 50_000.0,
        "size_pct": 0.075,
    }
    runner._broker.set_price(60_000.0)

    runner._check_scale_on_profit()

    # Still the same addon, not replaced or doubled.
    assert runner._position["addon"]["broker_ref"] == "addon_ticket_001"


def test_addon_when_halted_does_not_fire(tmp_db_path):
    """A halted bot must not place add-on orders."""
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner)
    runner._halted = True
    runner._broker.set_price(60_000.0)

    runner._check_scale_on_profit()

    assert runner._position.get("addon") is None


# ---------------------------------------------------------------------------
# Successful trigger
# ---------------------------------------------------------------------------


def test_addon_fires_when_price_clears_threshold(tmp_db_path):
    """Price ≥ entry + 1 ATR with feature on → add-on order submitted, attached."""
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner, entry_price=50_000.0, entry_atr_price=1_000.0,
                        lots=0.15)
    # +1.5 ATR profit = 51_500. Above the +1.0 ATR threshold (51_000).
    # Patch _get_current_price directly: position was seeded without going
    # through _enter_long, so the broker doesn't know about it and the
    # default fall-through to get_bars is unstubbed in MockMT5Adapter.
    runner._get_current_price = lambda: 51_500.0

    runner._check_scale_on_profit()

    assert runner._position is not None
    addon = runner._position.get("addon")
    assert addon is not None
    # Addon's break-even SL is the original entry price.
    assert addon["sl_price"] == pytest.approx(50_000.0)
    # Addon size is 50% of original size_pct = 7.5% of equity.
    assert addon["size_pct"] == pytest.approx(0.075)
    assert addon["lots"] > 0
    assert addon["broker_ref"] is not None


def test_addon_persists_addon_record(tmp_db_path):
    """After firing, the addon survives a state round-trip via the KV store."""
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner, entry_price=50_000.0, entry_atr_price=1_000.0)
    runner._get_current_price = lambda: 51_500.0

    runner._check_scale_on_profit()
    assert runner._position.get("addon") is not None

    # Read the persisted JSON directly from the KV store.
    raw = runner._state.get_state("mt5_btc:btc_position")
    assert raw
    data = json.loads(raw)
    assert "addon" in data
    assert data["addon"]["sl_price"] == pytest.approx(50_000.0)
    # entry_time on the addon must be JSON-serializable (string after persist).
    assert isinstance(data["addon"]["entry_time"], str)


def test_addon_restored_on_restart(tmp_db_path):
    """Construction reads the persisted addon back into _position."""
    # First runner: fire the addon, persist.
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner, entry_price=50_000.0, entry_atr_price=1_000.0)
    runner._get_current_price = lambda: 51_500.0
    runner._check_scale_on_profit()
    assert runner._position.get("addon") is not None
    addon_ref = runner._position["addon"]["broker_ref"]

    # Second runner: same db path → _restore_state pulls the addon back.
    runner2 = _make_runner(tmp_db_path, sop_enabled=True)
    assert runner2._position is not None
    assert runner2._position.get("addon") is not None
    assert runner2._position["addon"]["broker_ref"] == addon_ref
    # entry_time should be a datetime, not a string, after restore.
    assert isinstance(runner2._position["addon"]["entry_time"], datetime)


# ---------------------------------------------------------------------------
# Combined exposure cap
# ---------------------------------------------------------------------------


def test_addon_blocked_by_combined_exposure_cap(tmp_db_path):
    """If combined exposure would breach the cap, the add-on is skipped."""
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner, entry_price=50_000.0, entry_atr_price=1_000.0,
                        lots=0.15)
    runner._get_current_price = lambda: 51_500.0

    # Tighten the cap to a value the existing position already meets, leaving
    # zero headroom for an add-on (BTC's 0.15*50_000 / 100_000 = 7.5% combined,
    # but with addon it would be ~11.25% — set cap at 8%).
    runner._config["risk"]["combined_exposure_cap_pct"] = 0.08

    runner._check_scale_on_profit()

    assert runner._position.get("addon") is None


def test_combined_exposure_includes_addon_after_fire(tmp_db_path):
    """After an add-on fires, combined_exposure reads include its notional."""
    from src.risk.combined_exposure import compute_combined_exposure_pct

    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner, entry_price=50_000.0, entry_atr_price=1_000.0,
                        lots=0.15)
    runner._get_current_price = lambda: 51_500.0
    runner._check_scale_on_profit()
    assert runner._position.get("addon") is not None

    # As seen from the equity (mt5) bot perspective, BTC's combined exposure
    # contribution should now include the addon notional.
    exposure_with_addon = compute_combined_exposure_pct(
        db=runner._state._db,
        equity=100_000.0,
        this_provider="mt5",          # equity bot proposing an entry
        this_size_pct=0.0,             # measure existing exposure only
    )
    # Main position notional: 0.15 * 50_000 = 7_500 → 7.5%
    # Addon notional: 0.075 * fill_price (~51_500) ≈ 3_862 → ~3.86%
    # Combined BTC: ~11.4%. Cap unchanged (75%); we just check the math.
    assert exposure_with_addon > 0.10  # well above the main-only 7.5%


# ---------------------------------------------------------------------------
# Close cascading
# ---------------------------------------------------------------------------


def test_close_main_position_also_closes_addon(tmp_db_path):
    """When the main position closes, the add-on is closed too."""
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner, entry_price=50_000.0, entry_atr_price=1_000.0,
                        lots=0.15)
    runner._get_current_price = lambda: 51_500.0
    runner._check_scale_on_profit()
    assert runner._position.get("addon") is not None

    # Snapshot order counts before the close to isolate the close's effect.
    sell_orders_before = sum(
        1 for o in runner._broker._orders if o.side == "sell"
    )

    runner._close_position(price=51_500.0, reason="death_cross")

    # Position is gone from in-memory state.
    assert runner._position is None
    # Persisted state is also empty.
    raw = runner._state.get_state("mt5_btc:btc_position")
    assert raw == ""
    # The close cascades: at least 2 new sell orders submitted (main + addon).
    sell_orders_after = sum(
        1 for o in runner._broker._orders if o.side == "sell"
    )
    assert sell_orders_after - sell_orders_before >= 2


# ---------------------------------------------------------------------------
# Main-position BE lock (Wave 2B research 2026-05-11)
#
# Companion to the scale-on-profit addon. When the same +1 ATR trigger
# fires, the MAIN position's stop is also moved to the entry price
# (break-even). Composes with B6 to produce +$310/yr at $100K live in
# backtest; super-additive interaction with the addon's own BE stop on
# retraces. See memory/project_giveback_research_2026_05_11.md.
# ---------------------------------------------------------------------------


def test_lock_main_at_be_disabled_by_default(tmp_db_path):
    """When the scale_on_profit block is present but lock_main_at_be is
    omitted, the flag defaults to False (no main BE move)."""
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    assert runner._lock_main_at_be is False


def test_lock_main_at_be_setting_parsed_true(tmp_db_path):
    """When lock_main_at_be=True in config, the runner reads it as True."""
    runner = _make_runner(tmp_db_path, sop_enabled=True, lock_main_at_be=True)
    assert runner._lock_main_at_be is True


def test_main_be_does_not_fire_when_flag_off(tmp_db_path):
    """Default (flag off): even at +1.5 ATR profit, main SL is not modified."""
    runner = _make_runner(tmp_db_path, sop_enabled=True)
    _seed_open_position(runner, entry_price=50_000.0, entry_atr_price=1_000.0)
    runner._get_current_price = lambda: 51_500.0  # +1.5 ATR

    runner._broker.modify_stops = MagicMock()
    runner._check_scale_on_profit()

    runner._broker.modify_stops.assert_not_called()
    assert runner._position.get("main_be_fired", False) is False


def test_main_be_fires_when_flag_on_and_threshold_crossed(tmp_db_path):
    """Flag on + price >= entry + 1 ATR → modify_stops(sl=entry_price) called."""
    runner = _make_runner(tmp_db_path, sop_enabled=True, lock_main_at_be=True)
    _seed_open_position(runner, entry_price=50_000.0, entry_atr_price=1_000.0)
    runner._get_current_price = lambda: 51_500.0  # +1.5 ATR

    runner._broker.modify_stops = MagicMock()
    runner._check_scale_on_profit()

    runner._broker.modify_stops.assert_called_once()
    call = runner._broker.modify_stops.call_args
    assert call.kwargs["position_ref"] == "main_ticket_001"
    assert call.kwargs["sl"] == pytest.approx(50_000.0)
    assert runner._position.get("main_be_fired") is True
    assert runner._position.get("sl_price") == pytest.approx(50_000.0)


def test_main_be_does_not_fire_below_threshold(tmp_db_path):
    """At +0.5 ATR (below the +1.0 trigger), main BE doesn't fire."""
    runner = _make_runner(tmp_db_path, sop_enabled=True, lock_main_at_be=True)
    _seed_open_position(runner, entry_price=50_000.0, entry_atr_price=1_000.0)
    runner._get_current_price = lambda: 50_500.0  # +0.5 ATR

    runner._broker.modify_stops = MagicMock()
    runner._check_scale_on_profit()

    runner._broker.modify_stops.assert_not_called()
    assert runner._position.get("main_be_fired", False) is False


def test_main_be_does_not_re_fire(tmp_db_path):
    """Once main BE is set on the position, subsequent ticks skip the
    modify_stops call. Idempotent across monitor cycles."""
    runner = _make_runner(tmp_db_path, sop_enabled=True, lock_main_at_be=True)
    _seed_open_position(runner, entry_price=50_000.0, entry_atr_price=1_000.0)
    runner._position["main_be_fired"] = True
    runner._position["sl_price"] = 50_000.0
    runner._get_current_price = lambda: 52_000.0

    runner._broker.modify_stops = MagicMock()
    runner._check_scale_on_profit()

    runner._broker.modify_stops.assert_not_called()


def test_main_be_fires_independent_of_addon_cap_denial(tmp_db_path):
    """When combined-exposure cap denies the B6 addon, main BE still fires.
    Two protections are independent — addon cap denial cannot suppress the
    main's SL move."""
    runner = _make_runner(tmp_db_path, sop_enabled=True, lock_main_at_be=True)
    _seed_open_position(runner, entry_price=50_000.0, entry_atr_price=1_000.0,
                        lots=0.15)
    runner._get_current_price = lambda: 51_500.0

    # Tighten the cap so the addon path is denied (main-only is 7.5%; cap
    # at 8% leaves no headroom for the 3.75% addon).
    runner._config["risk"]["combined_exposure_cap_pct"] = 0.08

    runner._broker.modify_stops = MagicMock()
    runner._check_scale_on_profit()

    # Addon denied
    assert runner._position.get("addon") is None
    # Main BE still fired
    runner._broker.modify_stops.assert_called_once()
    assert runner._position.get("main_be_fired") is True


def test_main_be_does_not_fire_when_halted(tmp_db_path):
    """A halted bot must not modify stops (same posture as addon fire)."""
    runner = _make_runner(tmp_db_path, sop_enabled=True, lock_main_at_be=True)
    _seed_open_position(runner)
    runner._halted = True
    runner._get_current_price = lambda: 60_000.0

    runner._broker.modify_stops = MagicMock()
    runner._check_scale_on_profit()

    runner._broker.modify_stops.assert_not_called()


def test_main_be_persists_across_restart(tmp_db_path):
    """After main BE fires and persists, a fresh runner restores main_be_fired."""
    runner = _make_runner(tmp_db_path, sop_enabled=True, lock_main_at_be=True)
    _seed_open_position(runner, entry_price=50_000.0, entry_atr_price=1_000.0)
    runner._get_current_price = lambda: 51_500.0
    runner._broker.modify_stops = MagicMock()
    runner._check_scale_on_profit()
    assert runner._position.get("main_be_fired") is True

    runner2 = _make_runner(tmp_db_path, sop_enabled=True, lock_main_at_be=True)
    assert runner2._position is not None
    assert runner2._position.get("main_be_fired") is True
    assert runner2._position.get("sl_price") == pytest.approx(50_000.0)


def test_main_be_modify_stops_failure_does_not_set_flag(tmp_db_path):
    """If modify_stops raises, main_be_fired is NOT set so the next monitor
    cycle retries the move rather than silently dropping the protection."""
    runner = _make_runner(tmp_db_path, sop_enabled=True, lock_main_at_be=True)
    _seed_open_position(runner, entry_price=50_000.0, entry_atr_price=1_000.0)
    runner._get_current_price = lambda: 51_500.0
    runner._broker.modify_stops = MagicMock(side_effect=Exception("broker error"))

    runner._check_scale_on_profit()

    assert runner._position.get("main_be_fired", False) is False


def test_main_be_and_addon_both_fire_with_flag_on(tmp_db_path):
    """Composed behavior: with both flag on and cap headroom, BOTH main BE
    and B6 addon fire on the same trigger cycle."""
    runner = _make_runner(tmp_db_path, sop_enabled=True, lock_main_at_be=True)
    _seed_open_position(runner, entry_price=50_000.0, entry_atr_price=1_000.0)
    runner._get_current_price = lambda: 51_500.0
    runner._broker.modify_stops = MagicMock()

    runner._check_scale_on_profit()

    # B6 addon fired (default cap 0.75 has room)
    assert runner._position.get("addon") is not None
    # Main BE fired
    runner._broker.modify_stops.assert_called_once()
    assert runner._position.get("main_be_fired") is True
