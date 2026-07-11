from __future__ import annotations

"""Kelly criterion position sizing + adaptive threshold calibration."""

import math
from dataclasses import dataclass, field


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
        Returns 0.0 when ``avg_loss <= 0`` (no loss data yet → no position;
        sizing requires both win and loss history).
    """
    import math as _math

    # Reject non-finite inputs first — `nan <= 0` returns False so the
    # downstream guards would let NaN through into f_star, eventually
    # producing a NaN size that the broker silently rejects.
    if not all(_math.isfinite(x) for x in (win_rate, avg_win, avg_loss)):
        return 0.0

    # Edge case: zero win rate — never bet.
    if win_rate <= 0:
        return 0.0

    # Edge case: avg_loss <= 0 means no loss history yet.  Sizing requires
    # both win and loss history — return 0.0 (no position) rather than
    # defaulting to the cap, which is aggressive and wrong early in live life
    # or after a streak of pure winners.
    if avg_loss <= 0:
        return 0.0

    r = avg_win / avg_loss

    # Degenerate reward ratio.
    if not _math.isfinite(r) or r <= 0:
        return 0.0

    f_star = (win_rate * r - (1.0 - win_rate)) / r

    # Negative Kelly or non-finite → no bet.
    if not _math.isfinite(f_star) or f_star <= 0:
        return 0.0

    size = f_star * kelly_fraction

    # Clamp to [0, max_position_pct].
    return min(size, max_position_pct)


@dataclass
class AdaptiveThreshold:
    """Widen the signal_threshold when rolling live Sharpe degrades vs baseline.

    Pairs with ``RollingKelly`` in live_loop — every N exits the loop computes
    the live Sharpe over the last window of trades and feeds it here. If the
    live Sharpe is well below the baseline (training-time or promotion-gate)
    Sharpe, the gate widens by ``widen_multiplier`` so only higher-conviction
    signals enter until edge recovers.

    Hard-capped at ``max_multiplier`` × base so a bad streak can't freeze
    entries entirely. Recovery snaps back to the base threshold immediately
    — no hysteresis — because staying defensive after edge returns leaks
    alpha. If chatter becomes a problem, introduce a minimum-bars-at-widened
    period, but start simple.

    Not thread-safe; caller must serialize updates via the scheduler.
    """

    base_threshold: float
    baseline_sharpe: float = 1.0
    degradation_trigger: float = 0.5  # widen when live < baseline × trigger
    widen_multiplier: float = 1.5
    max_multiplier: float = 2.0
    min_trades: int = 30

    current_multiplier: float = field(default=1.0, init=False)
    last_sharpe: float = field(default=float("nan"), init=False)

    def __post_init__(self) -> None:
        if self.max_multiplier < 1.0:
            raise ValueError("max_multiplier must be >= 1.0")
        if self.widen_multiplier < 1.0:
            raise ValueError("widen_multiplier must be >= 1.0")
        if self.widen_multiplier > self.max_multiplier:
            self.widen_multiplier = self.max_multiplier

    @property
    def threshold(self) -> float:
        """Current effective threshold = base × current_multiplier."""
        return self.base_threshold * self.current_multiplier

    def update(self, pnls: list[float]) -> None:
        """Update the multiplier from the rolling pnl window.

        ``pnls`` are the account-weighted returns of the last N exits (same
        cadence the RollingKelly window uses). Too-few trades → no-op
        (preserves prior multiplier); nan/infinite Sharpe → no-op. Sharpe
        annualization uses sqrt(252) for daily-like cadence — the exact
        constant doesn't matter because we compare to a baseline computed
        the same way.
        """
        if len(pnls) < self.min_trades:
            return
        mean = sum(pnls) / len(pnls)
        var = sum((p - mean) ** 2 for p in pnls) / max(1, len(pnls) - 1)
        std = math.sqrt(var)
        # A constant-pnl window can yield std ~1e-18 instead of exactly 0
        # (float summation error; sum() is only compensated on Python 3.12+).
        # Treat std that is negligible relative to the mean as degenerate
        # rather than dividing by it and producing an astronomical Sharpe.
        if not math.isfinite(std) or std <= abs(mean) * 1e-9:
            return
        sharpe = mean / std * math.sqrt(252.0)
        if not math.isfinite(sharpe):
            return
        self.last_sharpe = sharpe

        if sharpe < self.baseline_sharpe * self.degradation_trigger:
            self.current_multiplier = min(self.widen_multiplier, self.max_multiplier)
        else:
            self.current_multiplier = 1.0

    def reset(self) -> None:
        """Return to the base threshold. Called on model reload."""
        self.current_multiplier = 1.0
        self.last_sharpe = float("nan")
