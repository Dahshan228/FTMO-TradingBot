"""Provider-scoped state persistence: positions, risk state, halt flags
must not leak across broker providers."""
from __future__ import annotations

from datetime import datetime, timezone

import pytest

from src.broker.state import StateManager
from src.data.database import Database
from src.execution.engine import Position
from src.execution.stops import StopState


@pytest.fixture
def db(tmp_path):
    db = Database(str(tmp_path / "test.db"))
    db.create_tables()
    return db


def _make_position(side: str, qty: float, price: float, broker_ref: str | None = None) -> Position:
    return Position(
        side=side,
        entry_price=price,
        entry_bar=0,
        entry_time=datetime(2026, 4, 25, 14, 30, tzinfo=timezone.utc),
        size=0.05,
        stop_state=StopState(
            entry_price=price,
            entry_bar=0,
            side=side,
            stop_loss_price=price - 3.0,
            take_profit_price=price + 6.0,
            trailing_stop_pct=0.0,
            trailing_active=False,
            trailing_stop_price=0.0,
            highest_price=price,
            lowest_price=price,
            partial_profit_pct=0.0,
            partial_profit_threshold=0.0,
            partial_taken=False,
            time_stop_bars=0,
        ),
        qty=qty,
        broker_ref=broker_ref,
    )


def test_alpaca_position_invisible_to_mt5_load(db):
    sm_alpaca = StateManager(db, provider="alpaca")
    sm_mt5 = StateManager(db, provider="mt5")

    pos = _make_position(side="long", qty=10.0, price=400.0)
    sm_alpaca.save_position(pos)

    assert sm_alpaca.load_position() is not None
    assert sm_mt5.load_position() is None


def test_mt5_lot_qty_round_trips_as_float(db):
    sm = StateManager(db, provider="mt5")
    pos = _make_position(side="long", qty=0.07, price=5500.0, broker_ref="123456789")
    sm.save_position(pos)

    loaded = sm.load_position()
    assert loaded is not None
    assert loaded.qty == pytest.approx(0.07)
    assert loaded.broker_ref == "123456789"


def test_legacy_alpaca_rows_default_to_alpaca_provider(db):
    """Existing rows written before the migration must be visible to a
    StateManager(provider='alpaca') after schema migration."""
    # Simulate a legacy row by inserting directly without provider column.
    # Use the actual column set the existing schema uses (read state.py to
    # match column order). Note: a freshly created DB will already have the
    # provider column from the migration, so the DEFAULT 'alpaca' clause
    # ensures rows inserted without the provider column still get it.
    with db.get_connection() as conn:
        # Inspect columns first to construct a minimal-but-valid INSERT
        cursor = conn.cursor()
        cursor.execute("PRAGMA table_info(positions)")
        cols = [row[1] for row in cursor.fetchall()]
        # Build INSERT without the provider column to simulate legacy
        insert_cols = [c for c in cols if c != "provider" and c != "id"]
        placeholders = ",".join(["?"] * len(insert_cols))
        cols_csv = ",".join(insert_cols)
        # Map column name -> a sensible default value
        defaults = {
            "side": "long", "entry_price": 400.0, "entry_bar": 0,
            "entry_time": "2026-04-25T14:30:00+00:00", "size": 0.05,
            "qty": 10, "sl_price": 397.0, "tp_price": 406.0, "atr": 2.0,
            "broker_ref": None,
        }
        values = [defaults.get(c) for c in insert_cols]
        cursor.execute(
            f"INSERT INTO positions ({cols_csv}) VALUES ({placeholders})",
            values,
        )
        conn.commit()

    sm = StateManager(db, provider="alpaca")
    loaded = sm.load_position()
    assert loaded is not None
    assert loaded.side == "long"


def test_risk_state_scoped_per_provider(db):
    sm_alpaca = StateManager(db, provider="alpaca")
    sm_mt5 = StateManager(db, provider="mt5")

    sm_alpaca.save_risk_state(cumulative_pnl=0.05, daily_pnl=0.01)
    cum_a, day_a, _, _ = sm_alpaca.load_risk_state()
    cum_m, day_m, _, _ = sm_mt5.load_risk_state()

    assert cum_a == pytest.approx(0.05)
    assert day_a == pytest.approx(0.01)
    assert cum_m == 0.0
    assert day_m == 0.0


def test_unscoped_warning_suppressed_for_allowlisted_keys(db, caplog):
    """Equity bot heartbeat writes a fixed set of unscoped keys (account_*,
    heartbeat_iso, regime, etc.) — those are owned exclusively by live_loop
    and should not trigger the cross-bot collision warning. Otherwise the
    log fills up with one warning per heartbeat cycle."""
    import logging
    sm = StateManager(db, provider="mt5")
    caplog.set_level(logging.WARNING, logger="src.broker.state")

    sm.set_state("account_equity_iso", "2026-05-09T00:00:00+00:00")
    sm.set_state("heartbeat_iso", "2026-05-09T00:00:00+00:00")
    sm.set_state_many({
        "account_equity": "100000.00",
        "drift_last_z": "0.5",
        "regime": "trend_up",
    })

    unscoped_warnings = [r for r in caplog.records if "unscoped key" in r.getMessage()]
    assert unscoped_warnings == [], (
        f"Allowlisted keys must not emit warnings, got: "
        f"{[r.getMessage() for r in unscoped_warnings]}"
    )


def test_unscoped_warning_still_fires_for_unknown_keys(db, caplog):
    """A bare key that isn't on the legacy allowlist is still suspicious —
    the warning must keep firing so genuine cross-bot collisions surface."""
    import logging
    sm = StateManager(db, provider="mt5")
    caplog.set_level(logging.WARNING, logger="src.broker.state")

    sm.set_state("halted", "1")  # not allowlisted; would collide with mt5_btc:halted

    unscoped_warnings = [r for r in caplog.records if "unscoped key" in r.getMessage()]
    assert len(unscoped_warnings) == 1, (
        f"Expected one warning for unknown unscoped key 'halted', got "
        f"{len(unscoped_warnings)}: {[r.getMessage() for r in unscoped_warnings]}"
    )
    assert "'halted'" in unscoped_warnings[0].getMessage()


def test_unscoped_warning_set_state_many_partial_allowlist(db, caplog):
    """Batch write with a mix of allowlisted and unknown keys: only the
    unknown ones should emit warnings."""
    import logging
    sm = StateManager(db, provider="mt5")
    caplog.set_level(logging.WARNING, logger="src.broker.state")

    sm.set_state_many({
        "account_equity": "100000.00",   # allowlisted
        "rogue_global_key": "x",         # not allowlisted
    })

    unscoped_warnings = [r for r in caplog.records if "unscoped key" in r.getMessage()]
    assert len(unscoped_warnings) == 1
    assert "'rogue_global_key'" in unscoped_warnings[0].getMessage()


def test_last_intent_is_allowlisted_global_key(db, caplog):
    """The equity bot persists its dashboard intent at the bare 'last_intent'
    key, read back by health.py (check_bot_activity) and the dashboard at the
    same bare key. It is equity-exclusive — BTC uses 'mt5_btc:last_intent' and
    forex uses 'mt5_forex:last_intent:<sym>' — so there is no cross-bot
    collision, and it must not emit a warning on every 15-min bar tick (the
    sole source of trading.log bloat to ~4MB)."""
    import logging
    sm = StateManager(db, provider="mt5")
    caplog.set_level(logging.WARNING, logger="src.broker.state")

    sm.set_state("last_intent", "{}")

    unscoped_warnings = [r for r in caplog.records if "unscoped key" in r.getMessage()]
    assert unscoped_warnings == [], (
        f"'last_intent' must be allowlisted as an equity-exclusive global key, "
        f"got: {[r.getMessage() for r in unscoped_warnings]}"
    )
