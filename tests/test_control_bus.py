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

    def test_migrates_legacy_schema_without_target_column(self, db):
        # Simulate a DB created before the per-bot ``target`` column existed.
        db.conn.executescript(
            """
            CREATE TABLE control_commands (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                command TEXT NOT NULL,
                args TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL,
                created_by TEXT NOT NULL DEFAULT 'dashboard',
                executed_at TEXT,
                result TEXT
            );
            CREATE INDEX idx_control_commands_status
                ON control_commands(status, id);
            """
        )
        db.conn.commit()
        ControlBus(db)  # must not raise — migration adds the missing column
        cols = {row[1] for row in db.conn.execute("PRAGMA table_info(control_commands)").fetchall()}
        assert "target" in cols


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


class TestAutocommitIsolation:
    """ControlBus's dedicated connection must run in autocommit mode.

    The Database connection runs with ``isolation_level=None`` (autocommit) —
    every statement commits immediately and explicit ``BEGIN IMMEDIATE`` /
    ``COMMIT`` blocks are used for atomic batches. If ControlBus's separate
    connection runs in the Python sqlite3 default (``isolation_level=""``),
    its INSERT/UPDATE/DELETE statements open implicit transactions that hold
    the writer lock until the next ``commit()`` — blocking sibling bots'
    ``BEGIN IMMEDIATE`` for up to ``busy_timeout=5000ms`` and risking
    SQLITE_BUSY errors under contention.
    """

    def test_dedicated_connection_is_autocommit(self, tmp_path):
        db_path = str(tmp_path / "autocommit.db")
        db = Database(db_path)
        db.create_tables()
        try:
            bus = ControlBus(db)
            # Force lazy-open of the dedicated connection.
            _ = bus.conn
            assert bus._conn is not None, (
                "Expected ControlBus to open its own connection for a file-backed DB"
            )
            assert bus._conn.isolation_level is None, (
                "ControlBus connection must be in autocommit mode "
                "(isolation_level=None) to match the rest of the codebase. "
                f"Got isolation_level={bus._conn.isolation_level!r}."
            )
        finally:
            db.close()

    def test_writes_do_not_hold_implicit_transaction(self, tmp_path):
        """After a submit() (INSERT), the connection must not have a lingering
        implicit transaction. In autocommit mode ``in_transaction`` returns
        False after each statement."""
        db_path = str(tmp_path / "no_implicit_tx.db")
        db = Database(db_path)
        db.create_tables()
        try:
            bus = ControlBus(db)
            bus.submit("pause")
            # Force the dedicated connection to exist.
            _ = bus.conn
            assert bus._conn is not None
            # Autocommit -> in_transaction must be False after the INSERT.
            assert not bus._conn.in_transaction, (
                "After submit(), ControlBus connection still holds an open "
                "implicit transaction — connection is not in autocommit mode."
            )
        finally:
            db.close()


class TestPerBotTargeting:
    """Multi-bot targeting: each bot only claims commands for its own target."""

    def test_default_target_is_equity(self, db):
        bus = ControlBus(db)
        cid = bus.submit("pause")
        assert bus.get(cid).target == "equity"

    def test_explicit_target_persisted(self, db):
        bus = ControlBus(db)
        cid_btc = bus.submit("kill_switch", target="btc")
        cid_fx = bus.submit("kill_switch", target="forex")
        assert bus.get(cid_btc).target == "btc"
        assert bus.get(cid_fx).target == "forex"

    def test_claim_only_returns_matching_target(self, db):
        bus = ControlBus(db)
        bus.submit("kill_switch", target="equity")
        bus.submit("kill_switch", target="btc")
        bus.submit("kill_switch", target="forex")

        equity = bus.claim_pending(target="equity")
        btc = bus.claim_pending(target="btc")
        forex = bus.claim_pending(target="forex")

        assert len(equity) == 1 and equity[0].target == "equity"
        assert len(btc) == 1 and btc[0].target == "btc"
        assert len(forex) == 1 and forex[0].target == "forex"

    def test_claim_default_target_only_sees_equity(self, db):
        """Backward compatibility: default target='equity' polls equity-only."""
        bus = ControlBus(db)
        bus.submit("kill_switch", target="btc")  # not for equity bot
        bus.submit("kill_switch", target="forex")  # not for equity bot

        equity_pending = bus.claim_pending()  # default target="equity"
        assert equity_pending == []

    def test_one_bot_does_not_steal_anothers_command(self, db):
        """When forex polls, it must NOT claim a command targeted at btc."""
        bus = ControlBus(db)
        cid = bus.submit("close_position", target="btc")

        forex_claim = bus.claim_pending(target="forex")
        assert forex_claim == []

        # Command must still be pending; only the BTC bot can claim it.
        assert bus.get(cid).status == "pending"

        btc_claim = bus.claim_pending(target="btc")
        assert len(btc_claim) == 1
        assert btc_claim[0].id == cid

    def test_broadcast_via_per_bot_submission(self, db):
        """Multi-bot kill switch: dashboard submits one command per target."""
        bus = ControlBus(db)
        ids = [
            bus.submit("kill_switch", target=t)
            for t in ("equity", "btc", "forex")
        ]
        assert len(ids) == 3

        # Each bot claims its own; nothing left for any of them.
        equity = bus.claim_pending(target="equity")
        btc = bus.claim_pending(target="btc")
        forex = bus.claim_pending(target="forex")
        assert len(equity) == 1 and len(btc) == 1 and len(forex) == 1
        assert {c.target for c in (equity[0], btc[0], forex[0])} == {
            "equity", "btc", "forex"
        }
