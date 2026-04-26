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
    """Open EURUSD and GBPJPY forex positions both add to combined exposure."""
    from src.risk.combined_exposure import compute_combined_exposure_pct

    db = _make_db(tmp_path, {
        "mt5_forex:position:EURUSD.sim": json.dumps({
            "lots": 0.1, "entry_price": 1.10,
        }),
        "mt5_forex:position:GBPJPY.sim": json.dumps({
            "lots": 0.05, "entry_price": 180.0,
        }),
    })
    # Caller is the equity bot proposing 20%.
    pct = compute_combined_exposure_pct(
        db, equity=100_000.0,
        this_provider="mt5", this_size_pct=0.20,
    )
    # Equity proposal 0.20 + EURUSD (0.1*1.10/100k = 0.0000011) +
    # GBPJPY (0.05*180/100k = 0.00009).  Tiny but non-zero.
    expected = 0.20 + (0.1 * 1.10 + 0.05 * 180.0) / 100_000.0
    assert pct == pytest.approx(expected)


def test_combined_exposure_includes_forex_when_called_from_btc(tmp_path):
    """BTC bot proposing entry sees existing forex positions in the total."""
    from src.risk.combined_exposure import compute_combined_exposure_pct

    db = _make_db(tmp_path, {
        "mt5_forex:position:EURUSD.sim": json.dumps({
            "lots": 1000.0, "entry_price": 1.10,  # 1100 / 100k = 0.011
        }),
    })
    pct = compute_combined_exposure_pct(
        db, equity=100_000.0,
        this_provider="mt5_btc", this_size_pct=0.12,
    )
    expected = 0.12 + (1000.0 * 1.10) / 100_000.0
    assert pct == pytest.approx(expected)


def test_combined_exposure_includes_forex_when_called_from_forex(tmp_path):
    """A forex pair proposing entry sees other open forex pairs in the total."""
    from src.risk.combined_exposure import compute_combined_exposure_pct

    # GBPJPY already open (notional 9k = 9% of equity).
    db = _make_db(tmp_path, {
        "mt5_forex:position:GBPJPY.sim": json.dumps({
            "lots": 50.0, "entry_price": 180.0,  # 9000 / 100k = 0.09
        }),
    })
    # EURUSD proposes a new 5% entry. Combined should be 5% + 9% = 14%.
    pct = compute_combined_exposure_pct(
        db, equity=100_000.0,
        this_provider="mt5_forex", this_size_pct=0.05,
    )
    assert pct == pytest.approx(0.05 + 0.09)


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
            "lots": 25_000.0, "entry_price": 1.0,  # 25k notional
        }),
        "mt5_forex:position:GBPJPY.sim": json.dumps({
            "lots": 25_000.0, "entry_price": 1.0,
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
            "lots": 0.05, "entry_price": 180.0,
        }),
    })
    pct = compute_combined_exposure_pct(
        db, equity=100_000.0,
        this_provider="mt5", this_size_pct=0.20,
    )
    # GBPJPY counted, EURUSD ignored.
    expected = 0.20 + (0.05 * 180.0) / 100_000.0
    assert pct == pytest.approx(expected)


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
