from __future__ import annotations

"""Tests for the forex extension to combined_exposure (multi-pair scan)."""

import json

import pytest


def _make_db(tmp_path, state_entries: dict | None = None):
    from src.data.database import Database
    db = Database(str(tmp_path / "test.db"))
    db.create_tables()
    if state_entries:
        for k, v in state_entries.items():
            db.set_state(k, v)
    return db


def test_combined_exposure_includes_forex_positions(tmp_path):
    """Open EURUSD and GBPJPY forex positions both add to combined exposure
    via the authoritative ``size_pct`` field stored at entry time."""
    from src.risk.combined_exposure import compute_combined_exposure_pct

    db = _make_db(tmp_path, {
        "mt5_forex:position:EURUSD.sim": json.dumps({
            "lots": 0.1, "entry_price": 1.10, "size_pct": 0.05,
        }),
        "mt5_forex:position:GBPJPY.sim": json.dumps({
            "lots": 0.05, "entry_price": 180.0, "size_pct": 0.10,
        }),
    })
    # Caller is the equity bot proposing 20%.
    pct = compute_combined_exposure_pct(
        db, equity=100_000.0,
        this_provider="mt5", this_size_pct=0.20,
    )
    # Equity proposal 0.20 + EURUSD 0.05 + GBPJPY 0.10 = 0.35
    assert pct == pytest.approx(0.20 + 0.05 + 0.10)


def test_combined_exposure_includes_forex_when_called_from_btc(tmp_path):
    """BTC bot proposing entry sees existing forex positions in the total."""
    from src.risk.combined_exposure import compute_combined_exposure_pct

    db = _make_db(tmp_path, {
        "mt5_forex:position:EURUSD.sim": json.dumps({
            "lots": 1000.0, "entry_price": 1.10, "size_pct": 0.10,
        }),
    })
    pct = compute_combined_exposure_pct(
        db, equity=100_000.0,
        this_provider="mt5_btc", this_size_pct=0.12,
    )
    assert pct == pytest.approx(0.12 + 0.10)


def test_combined_exposure_includes_forex_when_called_from_forex(tmp_path):
    """A forex pair proposing entry sees other open forex pairs in the total."""
    from src.risk.combined_exposure import compute_combined_exposure_pct

    # GBPJPY already open at 9% of equity.
    db = _make_db(tmp_path, {
        "mt5_forex:position:GBPJPY.sim": json.dumps({
            "lots": 50.0, "entry_price": 180.0, "size_pct": 0.09,
        }),
    })
    # EURUSD proposes a new 5% entry. Combined should be 5% + 9% = 14%.
    pct = compute_combined_exposure_pct(
        db, equity=100_000.0,
        this_provider="mt5_forex", this_size_pct=0.05,
    )
    assert pct == pytest.approx(0.05 + 0.09)


def test_legacy_forex_position_without_size_pct_fails_closed(tmp_path):
    """A legacy forex position dict without ``size_pct`` cannot be measured
    accurately (the lots*entry_price formula undercounts notional by 100,000x
    for forex due to contract_size). The reader must fail-CLOSED by returning
    +inf so the caller blocks new entries until the legacy row is fixed —
    silently undercounting would let combined exposure stack 10%+ over the
    true cap."""
    import math
    from src.risk.combined_exposure import compute_combined_exposure_pct

    db = _make_db(tmp_path, {
        "mt5_forex:position:GBPJPY.sim": json.dumps({
            # No size_pct field — pre-migration legacy entry.
            "lots": 50.0, "entry_price": 180.0,
        }),
    })
    pct = compute_combined_exposure_pct(
        db, equity=100_000.0,
        this_provider="mt5", this_size_pct=0.20,
    )
    assert pct == math.inf


def test_combined_exposure_no_forex_keys_returns_baseline(tmp_path):
    """When no forex positions exist, the forex scan adds nothing."""
    from src.risk.combined_exposure import compute_combined_exposure_pct

    db = _make_db(tmp_path)
    pct = compute_combined_exposure_pct(
        db, equity=100_000.0,
        this_provider="mt5_btc", this_size_pct=0.12,
    )
    assert pct == pytest.approx(0.12)


def test_check_combined_blocks_when_forex_pushes_over_cap(tmp_path):
    """check_combined_exposure returns False when combined > cap."""
    from src.risk.combined_exposure import check_combined_exposure

    # Two forex pairs at 25% each = 50% forex exposure already.
    db = _make_db(tmp_path, {
        "mt5_forex:position:EURUSD.sim": json.dumps({
            "lots": 25_000.0, "entry_price": 1.0, "size_pct": 0.25,
        }),
        "mt5_forex:position:GBPJPY.sim": json.dumps({
            "lots": 25_000.0, "entry_price": 1.0, "size_pct": 0.25,
        }),
    })
    # Equity bot proposes 20%; combined = 50% + 20% = 70% > 60% cap.
    allowed, combined = check_combined_exposure(
        db=db, equity=100_000.0, this_provider="mt5",
        this_size_pct=0.20, cap_pct=0.60,
    )
    assert allowed is False
    assert combined == pytest.approx(0.70)


def test_combined_exposure_skips_malformed_forex_keys(tmp_path):
    """Malformed forex JSON is silently skipped, not propagated as error."""
    from src.risk.combined_exposure import compute_combined_exposure_pct

    db = _make_db(tmp_path, {
        "mt5_forex:position:EURUSD.sim": "NOT_JSON",
        "mt5_forex:position:GBPJPY.sim": json.dumps({
            "lots": 0.05, "entry_price": 180.0, "size_pct": 0.10,
        }),
    })
    pct = compute_combined_exposure_pct(
        db, equity=100_000.0,
        this_provider="mt5", this_size_pct=0.20,
    )
    # GBPJPY counted (0.10), EURUSD ignored.
    assert pct == pytest.approx(0.20 + 0.10)


def test_database_list_state_keys_filters_by_prefix(tmp_path):
    """Database.list_state_keys returns only keys with the given prefix."""
    from src.data.database import Database

    db = Database(str(tmp_path / "test.db"))
    db.create_tables()
    db.set_state("mt5_forex:position:EURUSD.sim", "v1")
    db.set_state("mt5_forex:position:GBPJPY.sim", "v2")
    db.set_state("mt5:btc_position", "v3")
    db.set_state("mt5_btc:btc_position", "v4")

    keys = db.list_state_keys("mt5_forex:position:")
    assert sorted(keys) == [
        "mt5_forex:position:EURUSD.sim",
        "mt5_forex:position:GBPJPY.sim",
    ]


def test_database_list_state_keys_empty_when_no_match(tmp_path):
    from src.data.database import Database

    db = Database(str(tmp_path / "test.db"))
    db.create_tables()
    db.set_state("mt5:btc_position", "v1")
    assert db.list_state_keys("mt5_forex:position:") == []


# ---------------------------------------------------------------------------
# Real-world bug fixes from the final pre-launch audit (2026-04-26)
# ---------------------------------------------------------------------------


class TestEquityBotExposureVisible:
    """Pre-fix bug: combined_exposure read equity bot's position from a KV
    key that the equity bot never writes to (it uses the SQL positions table).
    Result: combined cap couldn't block when equity bot was at max sizing."""

    def test_btc_sees_equity_bot_position_via_sql_table(self, tmp_path):
        """When BTC bot checks combined exposure, it must see the equity bot's
        open position from the positions SQL table (where equity actually saves)."""
        from src.data.database import Database
        from src.risk.combined_exposure import compute_combined_exposure_pct

        db = Database(str(tmp_path / "exp.db"))
        db.create_tables()
        # Simulate equity bot at 25% sized position via the actual SQL table.
        db.conn.execute(
            "INSERT INTO positions (provider, side, entry_price, entry_bar, "
            "entry_time, size, qty, sl_price, tp_price, atr) VALUES "
            "('mt5','long',5500.0,0,'2026-04-25T10:00:00+00:00',0.25,4.5,5400,5700,50)"
        )
        db.conn.commit()

        # BTC bot proposes a new 12% entry. Combined should be 25% + 12% = 37%.
        combined = compute_combined_exposure_pct(
            db, equity=100_000, this_provider="mt5_btc", this_size_pct=0.12,
        )
        assert combined == pytest.approx(0.37)

    def test_forex_sees_equity_bot_position(self, tmp_path):
        from src.data.database import Database
        from src.risk.combined_exposure import compute_combined_exposure_pct

        db = Database(str(tmp_path / "exp.db"))
        db.create_tables()
        db.conn.execute(
            "INSERT INTO positions (provider, side, entry_price, entry_bar, "
            "entry_time, size, qty, sl_price, tp_price, atr) VALUES "
            "('mt5','long',5500.0,0,'2026-04-25T10:00:00+00:00',0.30,5.4,5400,5700,50)"
        )
        db.conn.commit()

        combined = compute_combined_exposure_pct(
            db, equity=100_000, this_provider="mt5_forex", this_size_pct=0.05,
        )
        # 0.30 (equity SQL) + 0 (no BTC) + 0.05 (proposed forex) = 0.35
        assert combined == pytest.approx(0.35)

    def test_equity_does_not_double_count_own_position(self, tmp_path):
        """If equity bot is the caller, its own position must NOT be added back."""
        from src.data.database import Database
        from src.risk.combined_exposure import compute_combined_exposure_pct

        db = Database(str(tmp_path / "exp.db"))
        db.create_tables()
        db.conn.execute(
            "INSERT INTO positions (provider, side, entry_price, entry_bar, "
            "entry_time, size, qty, sl_price, tp_price, atr) VALUES "
            "('mt5','long',5500.0,0,'2026-04-25T10:00:00+00:00',0.30,5.4,5400,5700,50)"
        )
        db.conn.commit()

        combined = compute_combined_exposure_pct(
            db, equity=100_000, this_provider="mt5", this_size_pct=0.10,
        )
        # Only this_size_pct=0.10; own position (0.30) is excluded.
        assert combined == pytest.approx(0.10)


class TestForexNotionalUsesSizePct:
    """Pre-fix bug: forex contract_size = 100,000 made lots*entry_price
    undercount notional by 100,000x. Now the runner stores size_pct directly
    and combined_exposure uses it."""

    def test_forex_size_pct_used_when_present(self, tmp_path):
        from src.data.database import Database
        from src.risk.combined_exposure import compute_combined_exposure_pct

        db = Database(str(tmp_path / "exp.db"))
        db.create_tables()
        # Realistic forex position from forex_runner._enter_long: 5% size.
        # lots = (5000 / (1.10 * 100000)) ~= 0.0455.
        db.set_state(
            "mt5_forex:position:EURUSD.sim",
            json.dumps({
                "lots": 0.0455, "entry_price": 1.10, "size_pct": 0.05,
            }),
        )
        combined = compute_combined_exposure_pct(
            db, equity=100_000, this_provider="mt5", this_size_pct=0.0,
        )
        # Should see 0.05 (the size_pct), NOT 0.0455 * 1.10 / 100000 = 5e-7.
        assert combined == pytest.approx(0.05)

    def test_three_forex_pairs_at_5pct_total_15pct(self, tmp_path):
        from src.data.database import Database
        from src.risk.combined_exposure import compute_combined_exposure_pct

        db = Database(str(tmp_path / "exp.db"))
        db.create_tables()
        for sym, price in [("EURUSD.sim", 1.10), ("GBPJPY.sim", 180.0), ("USDJPY.sim", 110.0)]:
            db.set_state(
                f"mt5_forex:position:{sym}",
                json.dumps({"lots": 0.05, "entry_price": price, "size_pct": 0.05}),
            )
        combined = compute_combined_exposure_pct(
            db, equity=100_000, this_provider="mt5", this_size_pct=0.0,
        )
        assert combined == pytest.approx(0.15)

    def test_forex_legacy_position_falls_back(self, tmp_path):
        """A position written before size_pct was added still parses (just
        with the old undercount behavior — flagged in the warning log)."""
        from src.data.database import Database
        from src.risk.combined_exposure import compute_combined_exposure_pct

        db = Database(str(tmp_path / "exp.db"))
        db.create_tables()
        # Legacy: no size_pct field.
        db.set_state(
            "mt5_forex:position:EURUSD.sim",
            json.dumps({"lots": 0.0455, "entry_price": 1.10}),
        )
        combined = compute_combined_exposure_pct(
            db, equity=100_000, this_provider="mt5", this_size_pct=0.0,
        )
        # Falls back to lots*price formula (incorrect but doesn't crash).
        assert combined > 0.0


class TestRealisticAllThreeBotsCap:
    """End-to-end: all 3 bots open at production sizing — combined cap math
    should be ~57%, well under 60% cap."""

    def test_full_stack_at_realistic_sizing(self, tmp_path):
        from src.data.database import Database
        from src.risk.combined_exposure import check_combined_exposure

        db = Database(str(tmp_path / "exp.db"))
        db.create_tables()

        # Equity bot at full Kelly 30%.
        db.conn.execute(
            "INSERT INTO positions (provider, side, entry_price, entry_bar, "
            "entry_time, size, qty, sl_price, tp_price, atr) VALUES "
            "('mt5','long',5500.0,0,'2026-04-25T10:00:00+00:00',0.30,5.4,5400,5700,50)"
        )
        db.conn.commit()
        # BTC at 12% — lots*price = notional because BTC contract_size=1.
        db.set_state(
            "mt5_btc:btc_position",
            json.dumps({"lots": 0.24, "entry_price": 50_000.0}),
        )
        # 3 forex pairs at 5% each.
        for sym in ("GBPJPY.sim", "USDJPY.sim", "GBPUSD.sim"):
            db.set_state(
                f"mt5_forex:position:{sym}",
                json.dumps({"lots": 0.05, "entry_price": 1.10, "size_pct": 0.05}),
            )

        # Any of the 3 bots running a check should see ~57% combined.
        # Use mt5_forex caller (proposing 0% — just querying).
        allowed, combined = check_combined_exposure(
            db=db, equity=100_000, this_provider="mt5_forex",
            this_size_pct=0.0, cap_pct=0.60,
        )
        # 0.30 (equity) + 0.12 (btc) + 0.15 (3 forex) = 0.57
        assert combined == pytest.approx(0.57)
        assert allowed is True

        # If a 4th forex pair tried to enter: 57% + 5% = 62% > 60% cap.
        allowed, combined = check_combined_exposure(
            db=db, equity=100_000, this_provider="mt5_forex",
            this_size_pct=0.05, cap_pct=0.60,
        )
        assert allowed is False
        assert combined == pytest.approx(0.62)
