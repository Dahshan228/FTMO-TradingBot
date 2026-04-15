from __future__ import annotations

"""Kelly criterion position sizing."""


def kelly_size(
    win_rate: float,
    avg_win: float,
    avg_loss: float,
    kelly_fraction: float,
    max_position_pct: float,
) -> float:
    """Compute fractional Kelly position size.

    Formula: f* = (W * R - (1 - W)) / R  where R = avg_win / avg_loss
    Applied:  f* * kelly_fraction, clamped to [0, max_position_pct].

    Parameters
    ----------
    win_rate:
        Historical fraction of trades that were winners (0..1).
    avg_win:
        Average gain per winning trade (positive float, e.g. 0.02 = 2%).
    avg_loss:
        Average loss per losing trade (positive float, e.g. 0.01 = 1%).
    kelly_fraction:
        Fractional Kelly multiplier, typically 0.25 (quarter-Kelly).
    max_position_pct:
        Hard cap on position size as a fraction of account (e.g. 0.10 = 10%).

    Returns
    -------
    float
        Position size as a fraction of account equity, in [0, max_position_pct].
    """
    # Edge case: zero win rate — never bet.
    if win_rate <= 0:
        return 0.0

    # Edge case: avg_loss <= 0 means unlimited upside with no defined loss.
    if avg_loss <= 0:
        return max_position_pct

    r = avg_win / avg_loss

    # Degenerate reward ratio.
    if r <= 0:
        return 0.0

    f_star = (win_rate * r - (1.0 - win_rate)) / r

    # Negative Kelly → no bet.
    if f_star <= 0:
        return 0.0

    size = f_star * kelly_fraction

    # Clamp to [0, max_position_pct].
    return min(size, max_position_pct)
