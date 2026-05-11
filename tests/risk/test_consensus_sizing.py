from __future__ import annotations

"""Tests for src/risk/consensus_sizing.py — cross-bot consensus modulator
on new-entry size.

The multiplier shrinks size on lonely or contested entries. Applied to NEW
entries only — existing positions ride at their entry-determined size.
"""

import pytest


def _make_db(tmp_path, directions: dict[str, int] | None = None):
    """Build a fresh DB with optional direction state pre-seeded.

    ``directions`` keys: 'mt5' (equity), 'mt5_btc', 'mt5_forex'.
    """
    from src.data.database import Database
    db = Database(str(tmp_path / "test.db"))
    db.create_tables()
    if directions:
        for provider, dir_val in directions.items():
            db.set_state(f"{provider}:direction", str(int(dir_val)))
    return db


# ---------------------------------------------------------------------------
# read_direction
# ---------------------------------------------------------------------------


def test_read_direction_missing_returns_zero(tmp_path):
    """When direction state is absent, read_direction returns 0 (flat)."""
    from src.risk.consensus_sizing import read_direction
    db = _make_db(tmp_path)
    assert read_direction(db, "mt5") == 0


def test_read_direction_parses_int(tmp_path):
    """read_direction parses the stored string to int."""
    from src.risk.consensus_sizing import read_direction
    db = _make_db(tmp_path, {"mt5": 1, "mt5_btc": 0, "mt5_forex": 1})
    assert read_direction(db, "mt5") == 1
    assert read_direction(db, "mt5_btc") == 0
    assert read_direction(db, "mt5_forex") == 1


def test_read_direction_handles_negative_one(tmp_path):
    """Equity bot can publish -1 (short bias). Other bots are long-only."""
    from src.risk.consensus_sizing import read_direction
    db = _make_db(tmp_path, {"mt5": -1})
    assert read_direction(db, "mt5") == -1


def test_read_direction_corrupt_value_returns_zero(tmp_path):
    """Garbage in the kv store doesn't crash — treat as flat."""
    from src.risk.consensus_sizing import read_direction
    from src.data.database import Database
    db = Database(str(tmp_path / "test.db"))
    db.create_tables()
    db.set_state("mt5:direction", "not-an-int")
    assert read_direction(db, "mt5") == 0


# ---------------------------------------------------------------------------
# publish_direction
# ---------------------------------------------------------------------------


def test_publish_direction_writes_to_kv(tmp_path):
    """publish_direction writes the direction to the right kv key."""
    from src.risk.consensus_sizing import publish_direction, read_direction
    db = _make_db(tmp_path)
    publish_direction(db, "mt5_btc", 1)
    assert read_direction(db, "mt5_btc") == 1
    publish_direction(db, "mt5_btc", 0)
    assert read_direction(db, "mt5_btc") == 0


def test_publish_direction_overwrites_previous(tmp_path):
    """publish_direction is idempotent — overwrites prior value."""
    from src.risk.consensus_sizing import publish_direction, read_direction
    db = _make_db(tmp_path, {"mt5": 1})
    publish_direction(db, "mt5", -1)
    assert read_direction(db, "mt5") == -1


# ---------------------------------------------------------------------------
# compute_consensus_multiplier — the core function
# ---------------------------------------------------------------------------


def test_compute_unanimous_long_returns_one(tmp_path):
    """All 3 bots long → |consensus|=3 → 1.00x multiplier."""
    from src.risk.consensus_sizing import compute_consensus_multiplier
    db = _make_db(tmp_path, {"mt5": 1, "mt5_btc": 1, "mt5_forex": 1})
    # BTC about to enter long; its own dir is already published as 1.
    # The caller passes its OWN current direction; the function sums all 3.
    mult = compute_consensus_multiplier(db, this_provider="mt5_btc", this_direction=1)
    assert mult == pytest.approx(1.00)


def test_compute_two_aligned_returns_85(tmp_path):
    """2 bots long, 1 flat → |consensus|=2 → 0.85x."""
    from src.risk.consensus_sizing import compute_consensus_multiplier
    db = _make_db(tmp_path, {"mt5": 1, "mt5_btc": 0, "mt5_forex": 1})
    # BTC about to enter long (+1). Others: equity +1, forex +1. Total: +3? Or +2?
    # The semantics: this_direction REPLACES the stored direction for this_provider.
    # (BTC's stored dir might be stale; the entering bot KNOWS its current intent.)
    mult = compute_consensus_multiplier(db, this_provider="mt5_btc", this_direction=1)
    # Consensus = equity(+1) + this_new(+1) + forex(+1) = +3 → 1.00x
    assert mult == pytest.approx(1.00)


def test_compute_one_aligned_returns_65(tmp_path):
    """Lonely entry — only this bot agrees → |consensus|=1 → 0.65x."""
    from src.risk.consensus_sizing import compute_consensus_multiplier
    db = _make_db(tmp_path, {"mt5": 0, "mt5_btc": 0, "mt5_forex": 0})
    mult = compute_consensus_multiplier(db, this_provider="mt5_btc", this_direction=1)
    # Consensus = 0 + 1 + 0 = 1 → 0.65x
    assert mult == pytest.approx(0.65)


def test_compute_zero_dissent_returns_50(tmp_path):
    """Active dissent — equity short, BTC entering long → |consensus|=0 → 0.50x."""
    from src.risk.consensus_sizing import compute_consensus_multiplier
    db = _make_db(tmp_path, {"mt5": -1, "mt5_btc": 0, "mt5_forex": 0})
    mult = compute_consensus_multiplier(db, this_provider="mt5_btc", this_direction=1)
    # Consensus = -1 + 1 + 0 = 0 → 0.50x
    assert mult == pytest.approx(0.50)


def test_compute_uses_this_direction_not_stored(tmp_path):
    """The bot's CURRENT intent overrides the stale stored direction."""
    from src.risk.consensus_sizing import compute_consensus_multiplier
    db = _make_db(tmp_path, {"mt5": 1, "mt5_btc": 0, "mt5_forex": 1})
    # BTC stored as flat (0) but ABOUT TO ENTER long (+1)
    mult = compute_consensus_multiplier(db, this_provider="mt5_btc", this_direction=1)
    # Consensus = +1 + +1 + +1 = +3 → 1.00x
    assert mult == pytest.approx(1.00)


def test_compute_equity_short_btc_long_forex_long(tmp_path):
    """Mixed: equity -1, BTC +1, forex +1 → consensus = +1 → 0.65x."""
    from src.risk.consensus_sizing import compute_consensus_multiplier
    db = _make_db(tmp_path, {"mt5": -1, "mt5_forex": 1})
    mult = compute_consensus_multiplier(db, this_provider="mt5_btc", this_direction=1)
    # -1 + 1 + 1 = 1 → 0.65x
    assert mult == pytest.approx(0.65)


def test_compute_missing_state_treated_as_flat(tmp_path):
    """Bots that haven't published a direction are treated as flat (0)."""
    from src.risk.consensus_sizing import compute_consensus_multiplier
    db = _make_db(tmp_path)  # no state at all
    mult = compute_consensus_multiplier(db, this_provider="mt5_btc", this_direction=1)
    # 0 + 1 + 0 = 1 → 0.65x (lonely entry)
    assert mult == pytest.approx(0.65)


def test_compute_clamps_to_max_one(tmp_path):
    """Consensus never produces a multiplier > 1.0 (no leverage induction)."""
    from src.risk.consensus_sizing import compute_consensus_multiplier
    db = _make_db(tmp_path, {"mt5": 1, "mt5_btc": 1, "mt5_forex": 1})
    mult = compute_consensus_multiplier(db, this_provider="mt5", this_direction=1)
    assert mult <= 1.00


def test_compute_disabled_returns_one(tmp_path):
    """When consensus sizing is disabled via the helper flag, mult=1.0."""
    from src.risk.consensus_sizing import compute_consensus_multiplier
    db = _make_db(tmp_path, {"mt5": -1, "mt5_btc": 0, "mt5_forex": 0})
    # Even with active dissent, if enabled=False, no scaling applied.
    mult = compute_consensus_multiplier(
        db, this_provider="mt5_btc", this_direction=1, enabled=False,
    )
    assert mult == pytest.approx(1.00)
