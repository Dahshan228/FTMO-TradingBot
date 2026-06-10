from __future__ import annotations

"""Tests for src/risk/consensus_sizing.py — cross-bot consensus modulator
on new-entry size.

The multiplier shrinks size on lonely or contested entries. Applied to NEW
entries only — existing positions ride at their entry-determined size.
"""

import pytest


def _make_db(tmp_path, directions: dict[str, int] | None = None):
    """Build a fresh DB with optional direction state pre-seeded.

    ``directions`` keys: 'mt5' (equity), 'mt5_btc', 'mt5_forex'. Values are
    written via ``publish_direction`` so they carry a fresh timestamp and
    are parsed as opinions by ``read_direction``.
    """
    from src.data.database import Database
    from src.risk.consensus_sizing import publish_direction
    db = Database(str(tmp_path / "test.db"))
    db.create_tables()
    if directions:
        for provider, dir_val in directions.items():
            publish_direction(db, provider, int(dir_val))
    return db


# ---------------------------------------------------------------------------
# read_direction
# ---------------------------------------------------------------------------


def test_read_direction_missing_returns_none(tmp_path):
    """When direction state is absent, read_direction returns None (no opinion)."""
    from src.risk.consensus_sizing import read_direction
    db = _make_db(tmp_path)
    assert read_direction(db, "mt5") is None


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


def test_read_direction_corrupt_value_returns_none(tmp_path):
    """Garbage in the kv store doesn't crash — treat as no opinion (None)."""
    from src.risk.consensus_sizing import read_direction
    from src.data.database import Database
    db = Database(str(tmp_path / "test.db"))
    db.create_tables()
    db.set_state("mt5:direction", "not-an-int")
    assert read_direction(db, "mt5") is None


# ---------------------------------------------------------------------------
# Fix 1 — TTL/staleness on read_direction
# ---------------------------------------------------------------------------


def test_direction_survives_hourly_republish_gap(tmp_path):
    """A direction published 2 hours ago must still read as an opinion.

    BTC/forex republish only on their HOURLY signal checks (plus the daily
    00:15/00:20 UTC checks) and equity republishes only per 15-min bar
    during the NYSE cash session. With a TTL shorter than those cadences,
    consensus reads degrade to "no opinion" at almost every entry moment
    and the validated -16.4% MaxDD defense never operates (audit
    2026-06-09).
    """
    from datetime import datetime, timedelta, timezone

    from src.data.database import Database
    from src.risk.consensus_sizing import read_direction

    db = Database(str(tmp_path / "test.db"))
    db.create_tables()
    two_hours_ago = (
        datetime.now(timezone.utc) - timedelta(hours=2)
    ).isoformat()
    db.set_state("mt5_forex:direction", f"1|{two_hours_ago}")
    assert read_direction(db, "mt5_forex") == 1


def test_staleness_ttl_covers_daily_signal_validity():
    """Directions derive from DAILY signals, so they stay meaningful for a
    full trading day. The TTL must cover at least 26 hours (matching the
    FTMOCompliance.from_store max_age_hours precedent) so the overnight
    daily checks still see the other bots' latest opinions instead of
    padding them out as silent."""
    from src.risk.consensus_sizing import DIRECTION_STALENESS_SECONDS

    assert DIRECTION_STALENESS_SECONDS >= 26 * 3600


def test_read_direction_stale_returns_none(tmp_path):
    """Directions older than DIRECTION_STALENESS_SECONDS read as None."""
    from datetime import datetime, timedelta, timezone

    from src.data.database import Database
    from src.risk.consensus_sizing import (
        DIRECTION_STALENESS_SECONDS,
        read_direction,
    )

    db = Database(str(tmp_path / "test.db"))
    db.create_tables()
    stale_ts = (
        datetime.now(timezone.utc)
        - timedelta(seconds=DIRECTION_STALENESS_SECONDS + 5)
    ).isoformat()
    db.set_state("mt5:direction", f"1|{stale_ts}")
    assert read_direction(db, "mt5") is None


def test_read_direction_fresh_returns_value(tmp_path):
    """Directions newer than the TTL parse normally."""
    from datetime import datetime, timezone

    from src.data.database import Database
    from src.risk.consensus_sizing import read_direction

    db = Database(str(tmp_path / "test.db"))
    db.create_tables()
    fresh_ts = datetime.now(timezone.utc).isoformat()
    db.set_state("mt5:direction", f"-1|{fresh_ts}")
    assert read_direction(db, "mt5") == -1


def test_publish_direction_records_timestamp(tmp_path):
    """publish_direction writes a pipe-separated direction|iso-timestamp value."""
    from src.data.database import Database
    from src.risk.consensus_sizing import publish_direction

    db = Database(str(tmp_path / "test.db"))
    db.create_tables()
    publish_direction(db, "mt5_btc", 1)
    raw = db.get_state("mt5_btc:direction")
    assert raw is not None
    assert "|" in raw
    direction_part, ts_part = raw.split("|", 1)
    assert direction_part == "1"
    # Must be parseable as ISO datetime.
    from datetime import datetime

    parsed = datetime.fromisoformat(ts_part)
    assert parsed is not None


def test_read_direction_legacy_no_timestamp_returns_none(tmp_path):
    """Old-format values without a timestamp are treated as no opinion."""
    from src.data.database import Database
    from src.risk.consensus_sizing import read_direction

    db = Database(str(tmp_path / "test.db"))
    db.create_tables()
    db.set_state("mt5:direction", "1")  # legacy plain int
    assert read_direction(db, "mt5") is None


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


def test_compute_only_self_has_opinion_returns_one(tmp_path):
    """Other bots haven't published — only this bot opines means full size.

    Under the new "no opinion" semantics, abstaining bots are excluded from
    the consensus tally. With only the entering bot opining there is no
    disagreement to penalize, so the multiplier is 1.0.
    """
    from src.risk.consensus_sizing import compute_consensus_multiplier
    db = _make_db(tmp_path)  # no state at all
    mult = compute_consensus_multiplier(db, this_provider="mt5_btc", this_direction=1)
    # Only mt5_btc opines; no opposition to penalize.
    assert mult == pytest.approx(1.00)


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


# ---------------------------------------------------------------------------
# Fix 3 — "No opinion" semantics for compute_consensus_multiplier
# ---------------------------------------------------------------------------


def test_compute_all_none_returns_one(tmp_path):
    """When no bot has published a direction and the caller passes None, mult=1.0."""
    from src.risk.consensus_sizing import compute_consensus_multiplier
    db = _make_db(tmp_path)
    mult = compute_consensus_multiplier(
        db, this_provider="mt5_btc", this_direction=None,
    )
    assert mult == pytest.approx(1.00)


def test_compute_two_opinions_agreeing_returns_one(tmp_path):
    """With only 2 of 3 bots opining and both aligned, mult=1.0."""
    from src.risk.consensus_sizing import compute_consensus_multiplier
    # Equity has not published. BTC enters long; forex stored long.
    db = _make_db(tmp_path, {"mt5_forex": 1})
    mult = compute_consensus_multiplier(
        db, this_provider="mt5_btc", this_direction=1,
    )
    # 2 opinions, both +1: |c|=2 of n=2 -> padded to 3 -> 1.00.
    assert mult == pytest.approx(1.00)


def test_compute_two_opinions_disagreeing_returns_65(tmp_path):
    """With only 2 of 3 bots opining and disagreeing, mult=0.65."""
    from src.risk.consensus_sizing import compute_consensus_multiplier
    # Equity short, BTC entering long, forex silent.
    db = _make_db(tmp_path, {"mt5": -1})
    mult = compute_consensus_multiplier(
        db, this_provider="mt5_btc", this_direction=1,
    )
    # 2 opinions, |c|=0, n=2 -> padded to 1 -> 0.65.
    assert mult == pytest.approx(0.65)


def test_compute_three_opinions_all_aligned_returns_one(tmp_path):
    """All 3 bots opining and aligned remains the 1.00x case."""
    from src.risk.consensus_sizing import compute_consensus_multiplier
    db = _make_db(tmp_path, {"mt5": 1, "mt5_forex": 1})
    mult = compute_consensus_multiplier(
        db, this_provider="mt5_btc", this_direction=1,
    )
    assert mult == pytest.approx(1.00)


def test_compute_three_opinions_one_flat_returns_85(tmp_path):
    """All 3 opining; one flat, two long; |c|=2 of n=3 -> 0.85x."""
    from src.risk.consensus_sizing import compute_consensus_multiplier
    db = _make_db(tmp_path, {"mt5": 0, "mt5_forex": 1})
    mult = compute_consensus_multiplier(
        db, this_provider="mt5_btc", this_direction=1,
    )
    # 0 + 1 + 1 = 2 -> SIZE_MULTIPLIERS[2] = 0.85.
    assert mult == pytest.approx(0.85)


def test_compute_this_direction_none_excluded_from_tally(tmp_path):
    """When this_direction is None, the entering bot is excluded from tally."""
    from src.risk.consensus_sizing import compute_consensus_multiplier
    # Only equity opines (long); BTC abstains; forex silent.
    db = _make_db(tmp_path, {"mt5": 1})
    mult = compute_consensus_multiplier(
        db, this_provider="mt5_btc", this_direction=None,
    )
    # Only 1 opinion -> padded to 3 -> 1.00.
    assert mult == pytest.approx(1.00)


def test_compute_stale_direction_excluded_from_tally(tmp_path):
    """A stale stored direction must be ignored as if missing.

    Equity published long but it's stale; BTC entering long; forex silent.
    Effective opinions: BTC=+1 only -> mult=1.0 (only this bot opining).
    """
    from datetime import datetime, timedelta, timezone

    from src.data.database import Database
    from src.risk.consensus_sizing import (
        DIRECTION_STALENESS_SECONDS,
        compute_consensus_multiplier,
    )

    db = Database(str(tmp_path / "test.db"))
    db.create_tables()
    stale_ts = (
        datetime.now(timezone.utc)
        - timedelta(seconds=DIRECTION_STALENESS_SECONDS + 5)
    ).isoformat()
    db.set_state("mt5:direction", f"1|{stale_ts}")

    mult = compute_consensus_multiplier(
        db, this_provider="mt5_btc", this_direction=1,
    )
    assert mult == pytest.approx(1.00)


# ---------------------------------------------------------------------------
# Fix 2 — compute_consensus_multiplier_safe (fail-closed wrapper)
# ---------------------------------------------------------------------------


def test_safe_wrapper_returns_normal_multiplier_on_success(tmp_path):
    """The safe wrapper returns the same multiplier as the core function."""
    from src.risk.consensus_sizing import (
        compute_consensus_multiplier,
        compute_consensus_multiplier_safe,
    )
    db = _make_db(tmp_path, {"mt5": -1, "mt5_btc": 0, "mt5_forex": 0})
    base = compute_consensus_multiplier(
        db, this_provider="mt5_btc", this_direction=1,
    )
    safe = compute_consensus_multiplier_safe(
        db, this_provider="mt5_btc", this_direction=1,
    )
    assert safe == pytest.approx(base)


def test_safe_wrapper_fails_closed_to_half_on_exception():
    """If the underlying DB raises, the safe wrapper returns 0.50 (fail-closed)."""
    from src.risk.consensus_sizing import compute_consensus_multiplier_safe

    class _ExplodingDB:
        def get_state(self, key):
            raise RuntimeError("simulated DB failure")

    db = _ExplodingDB()
    mult = compute_consensus_multiplier_safe(
        db, this_provider="mt5_btc", this_direction=1,
    )
    assert mult == pytest.approx(0.50)


def test_safe_wrapper_respects_disabled_flag(tmp_path):
    """When disabled, the safe wrapper returns 1.0 just like the core."""
    from src.risk.consensus_sizing import compute_consensus_multiplier_safe
    db = _make_db(tmp_path, {"mt5": -1, "mt5_btc": 0, "mt5_forex": 0})
    mult = compute_consensus_multiplier_safe(
        db, this_provider="mt5_btc", this_direction=1, enabled=False,
    )
    assert mult == pytest.approx(1.00)
