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


def _seed_equity_position(db, size_pct: float, entry_price: float = 5500.0):
    """Insert a row in the SQL ``positions`` table for the equity bot —
    matches what StateManager.save_position(provider='mt5') would write."""
    db.conn.execute(
        "INSERT INTO positions (provider, side, entry_price, entry_bar, "
        "entry_time, size, qty, sl_price, tp_price, atr) VALUES "
        "('mt5','long',?,0,'2026-04-25T10:00:00+00:00',?,?,?,?,?)",
        (entry_price, size_pct, size_pct * 100_000 / entry_price,
         entry_price * 0.98, entry_price * 1.04, 50.0),
    )
    db.conn.commit()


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
    """Reads the equity bot's SQL positions row and adds its size fraction."""
    from src.risk.combined_exposure import compute_combined_exposure_pct

    db = _make_db(tmp_path)
    _seed_equity_position(db, size_pct=0.50)  # equity bot at 50%
    combined = compute_combined_exposure_pct(db, equity=100_000.0,
                                             this_provider="mt5_btc",
                                             this_size_pct=0.10)
    # 0.10 (proposed BTC) + 0.50 (equity bot) = 0.60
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
    db = _make_db(tmp_path)
    _seed_equity_position(db, size_pct=0.35)  # equity at 35%
    # BTC proposes 10%; combined 35 + 10 = 45 > 40 cap.
    allowed, combined = check_combined_exposure(
        db=db, equity=100_000.0, this_provider="mt5_btc",
        this_size_pct=0.10, cap_pct=0.40,
    )
    assert allowed is False
    assert combined > 0.40


def test_check_allows_exactly_at_cap(tmp_path):
    """allowed=True when combined equals the cap exactly."""
    from src.risk.combined_exposure import check_combined_exposure
    db = _make_db(tmp_path)
    _seed_equity_position(db, size_pct=0.30)  # equity at 30%
    # BTC proposes 10%; combined 30 + 10 = 40 at cap.
    allowed, combined = check_combined_exposure(
        db=db, equity=100_000.0, this_provider="mt5_btc",
        this_size_pct=0.10, cap_pct=0.40,
    )
    assert allowed is True
    assert combined == pytest.approx(0.40)


# ---------------------------------------------------------------------------
# Pending-entry intents (audit H1: cross-bot exposure race)
# ---------------------------------------------------------------------------


def test_pending_intent_visible_to_other_providers_exposure_read(tmp_path):
    """When BTC has submitted but not yet persisted its position, a parallel
    forex entry must see the in-flight exposure and count it against the cap.
    Without this, BTC and forex can both pass the cap check on the same poll
    and both open, putting total exposure over the cap."""
    from src.risk.combined_exposure import (
        record_pending_entry,
        compute_combined_exposure_pct,
    )
    db = _make_db(tmp_path)
    # BTC is mid-submit, recorded a 15% pending intent.
    record_pending_entry(db, provider="mt5_btc", size_pct=0.15)

    # Forex's cap-check reads exposure. It should see BTC's pending 15%.
    combined = compute_combined_exposure_pct(
        db, equity=100_000.0,
        this_provider="mt5_forex",
        this_size_pct=0.10,
    )
    # 0.15 (BTC pending) + 0.10 (forex proposed) = 0.25
    assert combined == pytest.approx(0.25)


def test_pending_intent_does_not_double_count_own_pending(tmp_path):
    """A bot must not count its own pending intent against itself — the
    proposed size_pct in the call IS the pending intent. Double-counting
    would block legitimate retries from the same bot."""
    from src.risk.combined_exposure import (
        record_pending_entry,
        compute_combined_exposure_pct,
    )
    db = _make_db(tmp_path)
    record_pending_entry(db, provider="mt5_btc", size_pct=0.15)

    # BTC re-runs its own cap check with its own pending intent already written.
    combined = compute_combined_exposure_pct(
        db, equity=100_000.0,
        this_provider="mt5_btc",
        this_size_pct=0.15,
    )
    # Should be 0.15, not 0.30 — own pending is NOT added on top of own proposal.
    assert combined == pytest.approx(0.15)


def test_expired_pending_intent_ignored(tmp_path):
    """A pending intent with an expired TTL must be ignored — otherwise a
    crashed bot would leave a phantom intent that blocks all entries forever."""
    import json, time
    from src.risk.combined_exposure import compute_combined_exposure_pct
    db = _make_db(tmp_path)
    # Write an intent that expired 1 second ago.
    expired = {
        "size_pct": 0.15,
        "expires_at": time.time() - 1.0,
    }
    db.set_state("pending_entry:mt5_btc", json.dumps(expired))

    combined = compute_combined_exposure_pct(
        db, equity=100_000.0,
        this_provider="mt5_forex",
        this_size_pct=0.10,
    )
    assert combined == pytest.approx(0.10)  # expired BTC intent ignored


def test_clear_pending_entry_removes_intent(tmp_path):
    """After a successful entry, clear_pending_entry removes the intent so
    subsequent cap reads see only the persisted real position (not double)."""
    from src.risk.combined_exposure import (
        record_pending_entry,
        clear_pending_entry,
        compute_combined_exposure_pct,
    )
    db = _make_db(tmp_path)
    record_pending_entry(db, provider="mt5_btc", size_pct=0.15)
    clear_pending_entry(db, provider="mt5_btc")

    combined = compute_combined_exposure_pct(
        db, equity=100_000.0,
        this_provider="mt5_forex",
        this_size_pct=0.10,
    )
    assert combined == pytest.approx(0.10)


def test_pending_intent_combined_with_persisted_positions(tmp_path):
    """The cap-check sees persisted equity positions + pending intents from
    other bots. Realistic concurrent-entry scenario."""
    from src.risk.combined_exposure import (
        record_pending_entry,
        compute_combined_exposure_pct,
    )
    db = _make_db(tmp_path)
    _seed_equity_position(db, size_pct=0.30)  # equity at 30%
    record_pending_entry(db, provider="mt5_btc", size_pct=0.15)

    combined = compute_combined_exposure_pct(
        db, equity=100_000.0,
        this_provider="mt5_forex",
        this_size_pct=0.10,
    )
    # equity 30 + BTC pending 15 + forex proposed 10 = 55
    assert combined == pytest.approx(0.55)
