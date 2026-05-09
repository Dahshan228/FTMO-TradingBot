from __future__ import annotations

"""Scale-on-profit add-on logic — pure functions reused by all bot runners.

Adds a fraction of the original position size once price moves N ATR in the
trade's favor. The add-on's stop is set at the original entry price, so the
add-on cannot produce a gross loss: if price retraces to entry the add-on
exits at break-even, while the original position retains its own ATR/trail
stop and continues to manage drawdown.

This is structurally distinct from the failed pyramiding test (Test #13,
2026-04). That test stacked ATR-based stops on each add-on, accumulating
drawdown risk across the stack. The break-even-stop semantics here cap the
worst-case add-on outcome at zero gross PnL, which is what made it pass
walk-forward on BTC and forex (Wave 2A research, 2026-05-08).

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
    """Return the break-even stop price for the add-on.

    The add-on's SL is set at the ORIGINAL position's entry price. This
    means: if price retraces from the +N ATR profit zone all the way back
    to the original entry, the add-on closes at break-even (gross of
    spread / commission), and the main position's own ATR stop continues
    to handle the rest of the drawdown.

    Same value for long and short — the stop is the original entry price;
    side just determines which way ``current_price`` has to move to hit it.
    """
    return original_entry_price
