from __future__ import annotations

import json
import logging
import tempfile

import pytest

from src.broker.intent import build_intent, write_intent
from src.data.database import Database


@pytest.fixture
def db():
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    d = Database(tmp.name)
    d.create_tables()
    yield d
    d.close()


class TestBuildIntent:
    def test_minimum_required_fields(self):
        out = build_intent(direction="flat", reason="cooldown")
        assert out["direction"] == "flat"
        assert out["reason"] == "cooldown"
        assert "ts" in out  # auto-stamped
        assert out["key_metric"] is None
        assert out["threshold"] is None
        assert out["next_check_utc"] is None

    def test_full_intent_round_trips_through_json(self):
        out = build_intent(
            direction="long",
            reason="Signal +0.42 above +0.30 threshold",
            key_metric={"name": "score", "value": 0.42, "fmt": "score"},
            threshold={"name": "min_score", "value": 0.30, "fmt": "score"},
            next_check_utc="market-close",
        )
        round_tripped = json.loads(json.dumps(out))
        assert round_tripped == out

    def test_invalid_direction_raises(self):
        with pytest.raises(ValueError):
            build_intent(direction="sideways", reason="x")


class TestWriteIntent:
    def test_round_trip(self, db):
        intent = build_intent(direction="flat", reason="waiting")
        write_intent(db, "test:last_intent", intent)
        raw = db.get_state("test:last_intent")
        assert json.loads(raw) == intent

    def test_swallows_write_errors(self, db, caplog, monkeypatch):
        def boom(*a, **k):
            raise RuntimeError("disk full")

        monkeypatch.setattr(db, "set_state", boom)
        intent = build_intent(direction="flat", reason="x")
        with caplog.at_level(logging.WARNING):
            write_intent(db, "k", intent)  # must NOT raise
        assert any("intent" in r.message.lower() for r in caplog.records)
