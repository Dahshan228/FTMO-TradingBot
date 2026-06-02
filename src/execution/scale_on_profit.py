from __future__ import annotations

"""Scale-on-profit add-on logic — pure functions reused by all bot runners.

Adds a fraction of the original position size once price moves N ATR in the
trade's favor. The add-on's stop is set at the ORIGINAL position's entry price.

IMPORTANT — "break-even" refers to the MAIN position, NOT the add-on. The add-on
ENTERS at the +N ATR trigger price but its stop sits N ATR lower (at the main's
entry), so a retrace to that stop is a real ~N-ATR LOSS on the add-on leg
(worst case ~= threshold_atr * ATR_at_entry * addon_size). The stop placement
caps how far the add-on can drag the COMBINED position below your original
entry; it does NOT make the add-on itself risk-free. (Live CHFJPY add-on,
2026-06-01: closed at -$77.57 on exactly this retrace.)

This is structurally distinct from the failed pyramiding test (Test #13,
2026-04), which stacked ATR-based stops accumulating drawdown across the stack.
The add-on is net +EV because in-trend continuation pays more than the ~N-ATR
giveback on retraces -- NOT because it can't lose.

NOTE (audit 2026-06-02): the original B6 backtests overstated this edge ~4x by
flooring the add-on's realized loss at zero. Correct accounting
(`scripts/audit_b6_addon_pnl.py`) shows BTC add-on ~+$3.5K/yr but the forex
add-ons near zero AND Sharpe-negative. Trust the audit, not the 2026-05-11
`test_*_b6_*.py` scripts.

Usage from a runner:

    from src.execution.scale_on_profit import (
        should_trigger_addon, addon_size_pct, addon_break_even_stop,
    )

    if should_trigger_addon(side, entry_price, current_price, atr_at_entry):
        size_pct = addon_size_pct(self._position_size_pct, addon_fraction=0.5)
        # ... call combined_exposure.check_combined_exposure(this_size_pct=size_pct) ...
        # ... if allowed, submit order with sl=addon_break_even_stop(side, entry_price)

Each runner is responsible for:
  * Persisting the add-on alongside the main position (so it survives restart).
  * Closing the add-on when the main position closes (separate broker_ref).
  * Refusing to fire a second add-on once one is already open on the same
    main position.
"""


def should_trigger_addon(
    side: str,
    entry_price: float,
    current_price: float,
    atr_at_entry: float,
    threshold_atr: float = 1.0,
) -> bool:
    """Return True when unrealized profit covers ``threshold_atr`` ATR units.

    Args:
        side: ``"long"`` or ``"short"``.
        entry_price: Original position's fill price.
        current_price: Current bar / tick price.
        atr_at_entry: ATR in price terms at the time of entry. Stored on
            the position so the threshold is anchored to the volatility
            regime that prevailed at entry, not whatever ATR is now.
        threshold_atr: Multiplier applied to ``atr_at_entry``. Defaults to
            1.0 (the configuration that passed walk-forward 4/4 on BTC and
            forex). 0.5 was more aggressive but less robust.

    Returns False on degenerate inputs (zero / negative prices or ATR).
    """
    if entry_price <= 0 or current_price <= 0 or atr_at_entry <= 0:
        return False
    if threshold_atr <= 0:
        return False
    profit_threshold_price = threshold_atr * atr_at_entry
    if side == "long":
        return (current_price - entry_price) >= profit_threshold_price
    if side == "short":
        return (entry_price - current_price) >= profit_threshold_price
    return False


def addon_size_pct(
    original_size_pct: float,
    addon_fraction: float = 0.5,
) -> float:
    """Return the add-on's size as a fraction of equity.

    addon_size = original_size * addon_fraction.

    Example: BTC bot at 15% per trade, default 0.5 add-on fraction →
    add-on is 7.5% of equity.
    """
    if original_size_pct <= 0 or addon_fraction <= 0:
        return 0.0
    return original_size_pct * addon_fraction


def addon_break_even_stop(side: str, original_entry_price: float) -> float:
    """Return the add-on's stop price = the ORIGINAL position's entry price.

    "break-even" here means the MAIN position's break-even, not the add-on's.
    The add-on entered ~threshold_atr ATR ABOVE this level (that's the trigger),
    so if price retraces all the way back to the original entry, the add-on is
    stopped at a ~threshold_atr-ATR LOSS (not break-even). What this stop
    guarantees is that the add-on is closed by the time your ORIGINAL position
    is back to flat, so the add-on can't drag the combined trade below your core
    entry; the main's own ATR stop then handles the rest.

    Same value for long and short — the stop is the original entry price;
    side just determines which way ``current_price`` has to move to hit it.
    """
    return original_entry_price
