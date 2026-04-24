from __future__ import annotations

import pytest

from src.execution.sizing import kelly_size


def test_positive_edge_returns_positive_size():
    """win_rate=0.60, avg_win=0.02, avg_loss=0.01 should return a positive size."""
    result = kelly_size(
        win_rate=0.60,
        avg_win=0.02,
        avg_loss=0.01,
        kelly_fraction=0.25,
        max_position_pct=0.10,
    )
    assert result > 0


def test_no_edge_returns_zero():
    """win_rate=0.50, equal win/loss (R=1) → Kelly f* = 0."""
    result = kelly_size(
        win_rate=0.50,
        avg_win=0.01,
        avg_loss=0.01,
        kelly_fraction=0.25,
        max_position_pct=0.10,
    )
    assert result == 0.0


def test_negative_edge_returns_zero():
    """win_rate=0.30, avg_win=0.01, avg_loss=0.02 → negative Kelly, clamped to 0."""
    result = kelly_size(
        win_rate=0.30,
        avg_win=0.01,
        avg_loss=0.02,
        kelly_fraction=0.25,
        max_position_pct=0.10,
    )
    assert result == 0.0


def test_capped_at_max_position():
    """Huge edge with kelly_fraction=1.0 should be capped at max_position_pct=0.10."""
    result = kelly_size(
        win_rate=0.99,
        avg_win=1.0,
        avg_loss=0.001,
        kelly_fraction=1.0,
        max_position_pct=0.10,
    )
    assert result == pytest.approx(0.10)


def test_kelly_fraction_scales_down():
    """A tenth-Kelly should be exactly 1/10th of full Kelly (before max cap)."""
    full = kelly_size(
        win_rate=0.55,
        avg_win=0.015,
        avg_loss=0.01,
        kelly_fraction=1.0,
        max_position_pct=1.0,
    )
    tenth = kelly_size(
        win_rate=0.55,
        avg_win=0.015,
        avg_loss=0.01,
        kelly_fraction=0.10,
        max_position_pct=1.0,
    )
    assert tenth == pytest.approx(full * 0.10)


def test_zero_avg_loss_returns_zero():
    """avg_loss=0 means no loss history yet → return 0.0, not the cap.

    Early in live life or after a winning streak avg_loss can be 0.  Sizing
    at the cap (10%) in that situation is aggressive and wrong — we have no
    calibrated loss estimate, so the safe fallback is no position.
    """
    result = kelly_size(
        win_rate=1.0,
        avg_win=0.02,
        avg_loss=0.0,
        kelly_fraction=0.25,
        max_position_pct=0.10,
    )
    assert result == pytest.approx(0.0)


def test_zero_win_rate_returns_zero():
    """win_rate=0 should always return 0 regardless of avg_loss."""
    result = kelly_size(
        win_rate=0.0,
        avg_win=0.02,
        avg_loss=0.0,
        kelly_fraction=0.25,
        max_position_pct=0.10,
    )
    assert result == 0.0
