from __future__ import annotations

"""Tests for src/broker/control_bus.py."""

import json
import tempfile
import threading

import pytest

from src.broker.control_bus import Command, ControlBus
from src.data.database import Database


@pytest.fixture
def db():
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    d = Database(tmp.name)
    d.create_tables()
    yield d
    d.close()


class TestSchema:
    def test_creates_table_on_init(self, db):
        ControlBus(db)
        cur = db.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='control_commands'"
        )
        assert cur.fetchone() is not None

    def test_idempotent_init(self, db):
        ControlBus(db)
        ControlBus(db)  # second init must not raise


class TestSubmit:
    def test_submit_returns_id(self, db):
        bus = ControlBus(db)
        cid = bus.submit("kill_switch")
        assert isinstance(cid, int)
        assert cid > 0

    def test_submit_persists_command(self, db):
        bus = ControlBus(db)
        cid = bus.submit("pause", args={"reason": "lunch"}, created_by="dashboard")
        cmd = bus.get(cid)
        assert cmd is not None
        assert cmd.command == "pause"
        assert cmd.args == {"reason": "lunch"}
        assert cmd.status == "pending"
        assert cmd.created_by == "dashboard"
        assert cmd.executed_at is None
        assert cmd.result is None

    def test_submit_with_no_args(self, db):
        bus = ControlBus(db)
        cid = bus.submit("resume")
        cmd = bus.get(cid)
        assert cmd.args == {}


class TestClaimPending:
    def test_returns_pending_in_order(self, db):
        bus = ControlBus(db)
        a = bus.submit("pause")
        b = bus.submit("resume")
        claimed = bus.claim_pending()
        assert [c.id for c in claimed] == [a, b]

    def test_marks_claimed_as_executing(self, db):
        bus = ControlBus(db)
        cid = bus.submit("pause")
        bus.claim_pending()
        cmd = bus.get(cid)
        assert cmd.status == "executing"

    def test_does_not_return_already_executing(self, db):
        bus = ControlBus(db)
        bus.submit("pause")
        bus.claim_pending()
        assert bus.claim_pending() == []

    def test_does_not_return_completed(self, db):
        bus = ControlBus(db)
        cid = bus.submit("pause")
        bus.claim_pending()
        bus.mark_completed(cid, "ok")
        assert bus.claim_pending() == []


class TestMarkCompleted:
    def test_sets_status_and_result(self, db):
        bus = ControlBus(db)
        cid = bus.submit("pause")
        bus.claim_pending()
        bus.mark_completed(cid, "paused at 14:30")
        cmd = bus.get(cid)
        assert cmd.status == "completed"
        assert cmd.result == "paused at 14:30"
        assert cmd.executed_at is not None


class TestMarkFailed:
    def test_sets_status_and_error(self, db):
        bus = ControlBus(db)
        cid = bus.submit("close_position")
        bus.claim_pending()
        bus.mark_failed(cid, "no position open")
        cmd = bus.get(cid)
        assert cmd.status == "failed"
        assert cmd.result == "no position open"
        assert cmd.executed_at is not None


class TestRecent:
    def test_returns_newest_first(self, db):
        bus = ControlBus(db)
        a = bus.submit("pause")
        b = bus.submit("resume")
        c = bus.submit("kill_switch")
        recent = bus.recent(limit=10)
        assert [r.id for r in recent] == [c, b, a]

    def test_respects_limit(self, db):
        bus = ControlBus(db)
        for _ in range(5):
            bus.submit("pause")
        assert len(bus.recent(limit=3)) == 3


class TestGet:
    def test_returns_none_for_missing(self, db):
        bus = ControlBus(db)
        assert bus.get(999) is None


class TestClaimPendingAtomicity:
    def test_concurrent_claim_does_not_double_claim(self, tmp_path):
        """Two threads calling claim_pending concurrently must not claim the
        same command twice. The union of claimed IDs must equal the submitted
        set with no duplicates."""
        db_path = str(tmp_path / "test_atomic.db")
        db1 = Database(db_path)
        db1.create_tables()
        bus1 = ControlBus(db1)

        # Submit 5 commands
        submitted_ids = [bus1.submit(f"cmd_{i}") for i in range(5)]

        # Two separate bus instances share the same DB file (simulating two
        # processes or threads each with their own connection).
        db2 = Database(db_path)
        db2.create_tables()
        bus2 = ControlBus(db2)

        results: list[list] = [[], []]
        errors: list[Exception] = []

        def claim(bus: ControlBus, slot: int) -> None:
            try:
                results[slot] = bus.claim_pending()
            except Exception as e:
                errors.append(e)

        t1 = threading.Thread(target=claim, args=(bus1, 0))
        t2 = threading.Thread(target=claim, args=(bus2, 1))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert not errors, f"Threads raised: {errors}"
        all_claimed_ids = [c.id for c in results[0]] + [c.id for c in results[1]]
        # No duplicates
        assert len(all_claimed_ids) == len(set(all_claimed_ids)), "Same command claimed twice"
        # All submitted commands claimed exactly once in total
        assert set(all_claimed_ids) == set(submitted_ids)

        db1.close()
        db2.close()
