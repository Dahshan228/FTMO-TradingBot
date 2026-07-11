from __future__ import annotations

"""Tests for scripts/retrain_scheduler.py — focus on the safe-promotion
logic and lock semantics. The subprocess-launching paths aren't exercised
here (that's what the full retrain run is for)."""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from scripts import retrain_scheduler as rs


class TestSafePromotion:
    def test_staging_gate_failed_rejects(self):
        staging = {"passed": False, "details": {"median_sharpe": 1.5}}
        current = {"passed": True, "details": {"median_sharpe": 1.2}}
        safe, reason = rs._is_safe_promotion(staging, current)
        assert safe is False
        assert "gate failed" in reason

    def test_first_promotion_accepts_when_gate_passed(self):
        staging = {"passed": True, "details": {"median_sharpe": 1.0}}
        safe, reason = rs._is_safe_promotion(staging, current_gate=None)
        assert safe is True
        assert "first promotion" in reason

    def test_significant_degradation_rejected(self):
        """Current Sharpe 2.0, new Sharpe 1.5 — 25% worse, > 10% cap."""
        current = {"passed": True, "details": {"median_sharpe": 2.0}}
        staging = {"passed": True, "details": {"median_sharpe": 1.5}}
        safe, reason = rs._is_safe_promotion(staging, current)
        assert safe is False
        assert "degrades" in reason

    def test_minor_degradation_accepted(self):
        """5% worse is within the 10% cap."""
        current = {"passed": True, "details": {"median_sharpe": 2.0}}
        staging = {"passed": True, "details": {"median_sharpe": 1.9}}
        safe, _ = rs._is_safe_promotion(staging, current)
        assert safe is True

    def test_improvement_accepted(self):
        current = {"passed": True, "details": {"median_sharpe": 1.0}}
        staging = {"passed": True, "details": {"median_sharpe": 1.5}}
        safe, _ = rs._is_safe_promotion(staging, current)
        assert safe is True

    def test_current_negative_sharpe_always_accepts_passing(self):
        """Already-broken current → any passing new model is an improvement."""
        current = {"passed": True, "details": {"median_sharpe": -0.5}}
        staging = {"passed": True, "details": {"median_sharpe": 0.3}}
        safe, _ = rs._is_safe_promotion(staging, current)
        assert safe is True

    def test_unparseable_staging_sharpe_rejects(self):
        staging = {"passed": True, "details": {}}
        safe, _ = rs._is_safe_promotion(staging, current_gate=None)
        assert safe is False


class TestAtomicPromote:
    def test_moves_only_expected_files(self, tmp_path):
        staging = tmp_path / "staging"
        production = tmp_path / "production"
        staging.mkdir()
        production.mkdir()

        # Files written by run_training._atomic_promote use the production_*
        # prefix; the previous PROMOTE_FILES list referenced fold_7.lgb /
        # sizing_stats.json which never matched, leaving every retrain a
        # silent no-op. This test pins the corrected names.
        (staging / "production.lgb").write_bytes(b"binary model")
        (staging / "promotion.json").write_text("{}")
        (staging / "random_debug.log").write_text("should not move")

        moved = rs._atomic_promote(str(staging), str(production))
        assert "production.lgb" in moved
        assert "promotion.json" in moved
        assert (production / "production.lgb").exists()
        # Unrelated file is untouched
        assert (staging / "random_debug.log").exists()
        assert not (production / "random_debug.log").exists()

    def test_missing_staging_file_skipped(self, tmp_path):
        staging = tmp_path / "staging"
        production = tmp_path / "production"
        staging.mkdir()
        (staging / "production_sizing_stats.json").write_text("{}")
        moved = rs._atomic_promote(str(staging), str(production))
        assert moved == ["production_sizing_stats.json"]

    def test_overwrite_existing(self, tmp_path):
        staging = tmp_path / "staging"
        production = tmp_path / "production"
        staging.mkdir()
        production.mkdir()
        (staging / "production.lgb").write_bytes(b"new")
        (production / "production.lgb").write_bytes(b"old")
        rs._atomic_promote(str(staging), str(production))
        assert (production / "production.lgb").read_bytes() == b"new"


class TestLock:
    def test_fresh_lock_acquires(self, tmp_path):
        path = tmp_path / "lock"
        assert rs._acquire_lock(str(path)) is True
        assert path.exists()

    def test_second_acquire_rejected(self, tmp_path):
        path = tmp_path / "lock"
        assert rs._acquire_lock(str(path)) is True
        assert rs._acquire_lock(str(path)) is False

    def test_stale_lock_reclaimed(self, tmp_path):
        """A lock older than LOCK_STALE_SECONDS is abandoned — reclaim it.

        Write the stale lock file directly instead of racing the wall
        clock with LOCK_STALE_SECONDS=0 — on Windows the clock tick is
        ~15ms, so two back-to-back calls can compute age == 0 exactly
        and the reclaim never fires.
        """
        from datetime import datetime, timedelta, timezone

        path = tmp_path / "lock"
        stale_iso = (
            datetime.now(timezone.utc)
            - timedelta(seconds=rs.LOCK_STALE_SECONDS + 60)
        ).isoformat()
        path.write_text(f"12345,{stale_iso}")
        assert rs._acquire_lock(str(path)) is True

    def test_malformed_lock_reclaimed(self, tmp_path):
        """Garbled lock content should not prevent recovery."""
        path = tmp_path / "lock"
        path.write_text("not-a-valid-lock")
        assert rs._acquire_lock(str(path)) is True

    def test_release_is_idempotent(self, tmp_path):
        path = tmp_path / "lock"
        # Does not raise if missing.
        rs._release_lock(str(path))
        path.write_text("x")
        rs._release_lock(str(path))
        assert not path.exists()
