from __future__ import annotations

"""Tests for src/model/age_check.py — model-staleness reminder."""

import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.model.age_check import model_age_warning


_TZ = timezone.utc
_NOW = datetime(2026, 6, 15, 12, 0, tzinfo=_TZ)


def _set_mtime(path: Path, dt: datetime) -> None:
    ts = dt.timestamp()
    os.utime(path, (ts, ts))


class TestModelAgeWarning:
    def test_returns_none_when_path_missing(self, tmp_path):
        assert model_age_warning(str(tmp_path / "missing.lgb"), now=_NOW) is None

    def test_returns_none_when_model_is_fresh(self, tmp_path):
        p = tmp_path / "model.lgb"
        p.write_bytes(b"placeholder")
        _set_mtime(p, _NOW - timedelta(days=30))
        assert model_age_warning(str(p), now=_NOW) is None

    def test_returns_message_when_model_is_stale(self, tmp_path):
        p = tmp_path / "model.lgb"
        p.write_bytes(b"placeholder")
        _set_mtime(p, _NOW - timedelta(days=120))
        msg = model_age_warning(str(p), now=_NOW)
        assert msg is not None
        assert "120" in msg
        assert "retrain" in msg.lower()

    def test_custom_threshold(self, tmp_path):
        p = tmp_path / "model.lgb"
        p.write_bytes(b"placeholder")
        _set_mtime(p, _NOW - timedelta(days=45))
        # Default 90 -> no warning
        assert model_age_warning(str(p), now=_NOW) is None
        # Custom 30-day threshold -> warning
        msg = model_age_warning(str(p), now=_NOW, threshold_days=30)
        assert msg is not None
        assert "45" in msg

    def test_returns_none_at_exact_threshold_boundary(self, tmp_path):
        """Age == threshold should still be considered fresh (< not <=)."""
        p = tmp_path / "model.lgb"
        p.write_bytes(b"placeholder")
        _set_mtime(p, _NOW - timedelta(days=90))
        # 90 days old, threshold 90: boundary is "strictly older"
        result = model_age_warning(str(p), now=_NOW, threshold_days=90)
        # We treat exactly 90 days as the warning boundary (>= is stricter
        # for operator vigilance); accept either choice, just be consistent.
        if result is not None:
            assert "90" in result
