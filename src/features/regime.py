from __future__ import annotations

import logging

"""Market regime classifier.

Input: current VIX close + SPY close + SPY SMA-200 ratio.
Output: one of ``{"trend_up", "trend_down", "chop", "crisis"}``.

Rules (calibrated on SPY + VIX post-2006):
- ``crisis``: VIX >= 35 — stress regime, correlation breakdowns, large gaps.
- ``trend_up``: VIX <= 25 and close >= SMA200 × 1.02.
- ``trend_down``: VIX <= 25 and close <= SMA200 × 0.98.
- ``chop``: everything else (elevated vol without directional trend, or in the
  ±2% SMA200 no-man's-land).

The execution engine blocks entries in regimes listed in
``config.execution.regime_blocks`` (default: ``["crisis"]``). Keeping the logic
pure and dependency-free lets the backtest, live loop, and tests share one
classifier — training-time labels can adopt the same buckets later if we
regime-stratify the walk-forward CV.
"""

from dataclasses import dataclass

logger = logging.getLogger(__name__)


CRISIS_VIX = 35.0
CALM_VIX_MAX = 25.0
TREND_UP_RATIO = 1.02
TREND_DOWN_RATIO = 0.98

VALID_REGIMES = ("trend_up", "trend_down", "chop", "crisis")


@dataclass(frozen=True)
class RegimeSnapshot:
    """Immutable result of a regime classification at a given moment."""
    regime: str
    vix: float
    sma_ratio: float  # close / SMA200

    @property
    def is_crisis(self) -> bool:
        return self.regime == "crisis"


def classify(
    vix: float,
    close: float,
    sma200: float,
    *,
    crisis_vix: float = CRISIS_VIX,
    calm_vix_max: float = CALM_VIX_MAX,
    trend_up_ratio: float = TREND_UP_RATIO,
    trend_down_ratio: float = TREND_DOWN_RATIO,
) -> RegimeSnapshot:
    """Classify the current regime from scalar inputs.

    ``sma200`` must be > 0; ``vix`` must be > 0. Invalid inputs fall through
    to ``chop`` rather than raising — a missing VIX or SMA bar at live
    runtime should not crash the bot, just disable the regime filter for
    that tick. Log-and-continue is the established fallback pattern.
    """
    if vix <= 0 or sma200 <= 0 or close <= 0:
        # Live runtime can hit this when the VIX feed hasn't reported (cold
        # start, websocket reconnect, etc.). Returning ``chop`` here allowed
        # entries to proceed because ``chop`` is not in the default block
        # list — a degraded feed silently disabled the regime filter
        # exactly when the operator would want it strongest. Returning
        # ``crisis`` instead routes through the existing block list:
        # entries pause until the feed recovers, exits stay armed.
        logger.warning(
            "regime.classify: invalid input (vix=%r close=%r sma200=%r) "
            "— defaulting to crisis (fail-closed)", vix, close, sma200,
        )
        return RegimeSnapshot(regime="crisis", vix=vix, sma_ratio=0.0)

    sma_ratio = close / sma200

    if vix >= crisis_vix:
        return RegimeSnapshot(regime="crisis", vix=vix, sma_ratio=sma_ratio)

    if vix <= calm_vix_max:
        if sma_ratio >= trend_up_ratio:
            return RegimeSnapshot(regime="trend_up", vix=vix, sma_ratio=sma_ratio)
        if sma_ratio <= trend_down_ratio:
            return RegimeSnapshot(regime="trend_down", vix=vix, sma_ratio=sma_ratio)

    return RegimeSnapshot(regime="chop", vix=vix, sma_ratio=sma_ratio)


def is_blocked(regime: str, block_list: list[str] | tuple[str, ...]) -> bool:
    """Return True when ``regime`` appears in ``block_list``.

    Kept as a function (not a set lookup inline) so configs can carry the
    list as-typed and the engine doesn't have to care about case or type."""
    if not block_list:
        return False
    return regime in block_list
