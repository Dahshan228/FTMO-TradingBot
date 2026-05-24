from __future__ import annotations

"""Tests for src/risk/inactivity.py — FTMO 30-day inactivity rule alerting."""

from datetime import datetime, timedelta, timezone

import pytest

from src.risk.inactivity import InactivityAlert, check_inactivity


_TZ = timezone.utc
_NOW = datetime(2026, 6, 15, 12, 0, tzinfo=_TZ)


class TestCheckInactivity:
    def test_no_trades_ever_and_no_positions_returns_alert_with_unknown(self):
        result = check_inactivity(
            last_activity=None, has_open_positions=False, now=_NOW
        )
        assert isinstance(result, InactivityAlert)
        assert result.severity == "warn"
        assert result.days_idle is None
        assert "no trades" in result.message.lower()

    def test_no_trades_but_open_position_returns_none(self):
        """Open position counts as account activity — no alert needed."""
        result = check_inactivity(
            last_activity=None, has_open_positions=True, now=_NOW
        )
        assert result is None

    def test_last_trade_under_20_days_returns_none(self):
        last = _NOW - timedelta(days=15)
        assert check_inactivity(last_activity=last, has_open_positions=False, now=_NOW) is None

    def test_last_trade_20_to_24_days_warns(self):
        last = _NOW - timedelta(days=22)
        result = check_inactivity(
            last_activity=last, has_open_positions=False, now=_NOW
        )
        assert result is not None
        assert result.severity == "warn"
        assert result.days_idle == 22
        assert "22" in result.message

    def test_last_trade_25_to_28_days_critical(self):
        last = _NOW - timedelta(days=26)
        result = check_inactivity(
            last_activity=last, has_open_positions=False, now=_NOW
        )
        assert result is not None
        assert result.severity == "critical"
        assert result.days_idle == 26

    def test_last_trade_29_plus_days_urgent(self):
        last = _NOW - timedelta(days=29)
        result = check_inactivity(
            last_activity=last, has_open_positions=False, now=_NOW
        )
        assert result is not None
        assert result.severity == "urgent"
        assert result.days_idle == 29
        # Should mention 1 day to termination (30 - 29)
        assert "1 day" in result.message.lower() or "tomorrow" in result.message.lower()

    def test_last_trade_30_plus_days_urgent(self):
        last = _NOW - timedelta(days=35)
        result = check_inactivity(
            last_activity=last, has_open_positions=False, now=_NOW
        )
        assert result is not None
        assert result.severity == "urgent"
        assert result.days_idle == 35

    def test_open_position_overrides_closed_trade_age(self):
        """Even if the last close was 28 days ago, an open position keeps account alive."""
        last = _NOW - timedelta(days=28)
        result = check_inactivity(
            last_activity=last, has_open_positions=True, now=_NOW
        )
        assert result is None

    def test_naive_datetime_treated_as_utc(self):
        """Defensive: bare datetime (no tz) should not crash."""
        last = datetime(2026, 5, 20, 12, 0)  # naive
        # 26 days before _NOW=2026-06-15 (no tz on last; impl must coerce)
        result = check_inactivity(
            last_activity=last, has_open_positions=False, now=_NOW
        )
        assert result is not None
        assert result.severity == "critical"
