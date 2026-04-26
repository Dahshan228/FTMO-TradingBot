from __future__ import annotations

"""Tests for src/risk/combined_exposure.py (H4: combined account-equity cap)."""

import json
import pytest
from unittest.mock import MagicMock


def _make_db(tmp_path, state_entries: dict | None = None):
    from src.data.database import Database
    db = Database(str(tmp_path / "test.db"))
    db.create_tables()
    if state_entries:
        for k, v in state_entries.items():
            db.set_state(k, v)
    return db


# ---------------------------------------------------------------------------
# compute_combined_exposure_pct
# ---------------------------------------------------------------------------


def test_returns_own_size_when_no_other_positions(tmp_path):
    """With no other bot positions, combined == this_size_pct."""
    from src.risk.combined_exposure import compute_combined_exposure_pct
    db = _make_db(tmp_path)
    combined = compute_combined_exposure_pct(db, equity=100_000.0,
                                             this_provider="mt5_btc",
                                             this_size_pct=0.10)
    assert combined == pytest.approx(0.10)


def test_includes_other_bots_position(tmp_path):
    """Reads the other provider's KV entry and adds its notional fraction."""
    from src.risk.combined_exposure import compute_combined_exposure_pct

    # Equity bot position: 10 lots at price 5000 = $50k = 50% of $100k equity.
    db = _make_db(tmp_path, {
        "mt5:btc_position": json.dumps({"entry_price": 5000.0, "lots": 10.0}),
    })
    combined = compute_combined_exposure_pct(db, equity=100_000.0,
                                             this_provider="mt5_btc",
                                             this_size_pct=0.10)
    # 0.10 + (10 * 5000 / 100_000) = 0.10 + 0.50 = 0.60
    assert combined == pytest.approx(0.60)


def test_skips_own_provider_in_loop(tmp_path):
    """The calling provider's own KV entry is not double-counted."""
    from src.risk.combined_exposure import compute_combined_exposure_pct

    # BTC bot's own persisted position (should be ignored in the sum).
    db = _make_db(tmp_path, {
        "mt5_btc:btc_position": json.dumps({"entry_price": 50_000.0, "lots": 0.1}),
    })
    combined = compute_combined_exposure_pct(db, equity=100_000.0,
                                             this_provider="mt5_btc",
                                             this_size_pct=0.10)
    # Own entry is excluded → combined == 0.10 (no other bot position)
    assert combined == pytest.approx(0.10)


def test_handles_zero_equity_gracefully(tmp_path):
    """When equity is 0 or negative, returns this_size_pct without dividing."""
    from src.risk.combined_exposure import compute_combined_exposure_pct
    db = _make_db(tmp_path)
    combined = compute_combined_exposure_pct(db, equity=0.0,
                                             this_provider="mt5_btc",
                                             this_size_pct=0.10)
    assert combined == pytest.approx(0.10)


def test_handles_malformed_json_gracefully(tmp_path):
    """Malformed JSON in KV store is silently skipped; combined = this_size_pct."""
    from src.risk.combined_exposure import compute_combined_exposure_pct
    db = _make_db(tmp_path, {"mt5:btc_position": "NOT_JSON"})
    combined = compute_combined_exposure_pct(db, equity=100_000.0,
                                             this_provider="mt5_btc",
                                             this_size_pct=0.10)
    assert combined == pytest.approx(0.10)


# ---------------------------------------------------------------------------
# check_combined_exposure
# ---------------------------------------------------------------------------


def test_check_allows_when_under_cap(tmp_path):
    """allowed=True when combined is below cap."""
    from src.risk.combined_exposure import check_combined_exposure
    db = _make_db(tmp_path)  # no other positions
    allowed, combined = check_combined_exposure(
        db=db, equity=100_000.0, this_provider="mt5_btc",
        this_size_pct=0.10, cap_pct=0.40,
    )
    assert allowed is True
    assert combined == pytest.approx(0.10)


def test_check_blocks_when_over_cap(tmp_path):
    """allowed=False when combined exceeds cap."""
    from src.risk.combined_exposure import check_combined_exposure
    # Other bot holds 35% → combined 0.10 + 0.35 = 0.45 > 0.40
    db = _make_db(tmp_path, {
        "mt5:btc_position": json.dumps({"entry_price": 5000.0, "lots": 7.0}),
    })
    # 7 * 5000 / 100_000 = 0.35
    allowed, combined = check_combined_exposure(
        db=db, equity=100_000.0, this_provider="mt5_btc",
        this_size_pct=0.10, cap_pct=0.40,
    )
    assert allowed is False
    assert combined > 0.40


def test_check_allows_exactly_at_cap(tmp_path):
    """allowed=True when combined equals the cap exactly."""
    from src.risk.combined_exposure import check_combined_exposure
    # Other bot holds 30% → combined 0.10 + 0.30 = 0.40 (at cap, allowed)
    db = _make_db(tmp_path, {
        "mt5:btc_position": json.dumps({"entry_price": 5000.0, "lots": 6.0}),
    })
    # 6 * 5000 / 100_000 = 0.30
    allowed, combined = check_combined_exposure(
        db=db, equity=100_000.0, this_provider="mt5_btc",
        this_size_pct=0.10, cap_pct=0.40,
    )
    assert allowed is True
    assert combined == pytest.approx(0.40)
