from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class StopResult:
    reason: str  # "stop_loss", "take_profit", "trailing_stop", "partial_profit", "time_stop"
    exit_price: float
    close_fraction: float = 1.0  # 1.0 = full close, 0.5 = partial


@dataclass
class StopState:
    side: str
    entry_price: float
    entry_bar: int

    stop_loss_price: float
    take_profit_price: float

    trailing_stop_pct: float
    trailing_active: bool
    trailing_stop_price: float
    highest_price: float   # used for long
    lowest_price: float    # used for short

    partial_profit_pct: float
    partial_profit_threshold: float
    partial_taken: bool

    time_stop_bars: int

    # ATR value used to compute stop/target prices at entry. Stored so the
    # columnar ``atr`` column in the positions table reflects the real ATR
    # (not an entry_price proxy). Defaults to 0.0 for backward-compat with
    # legacy rows and direct StopState() constructions in tests.
    atr: float = 0.0

    @classmethod
    def from_entry(
        cls,
        side: str,
        entry_price: float,
        atr: float,
        atr_stop_loss_mult: float,
        atr_take_profit_mult: float,
        trailing_stop_pct: float,
        partial_profit_pct: float,
        partial_profit_threshold: float,
        time_stop_bars: int,
        entry_bar: int = 0,
    ) -> StopState:
        if side == "long":
            stop_loss_price = entry_price - atr * atr_stop_loss_mult
            take_profit_price = entry_price + atr * atr_take_profit_mult
        else:  # short
            stop_loss_price = entry_price + atr * atr_stop_loss_mult
            take_profit_price = entry_price - atr * atr_take_profit_mult

        return cls(
            side=side,
            entry_price=entry_price,
            entry_bar=entry_bar,
            stop_loss_price=stop_loss_price,
            take_profit_price=take_profit_price,
            trailing_stop_pct=trailing_stop_pct,
            trailing_active=False,
            trailing_stop_price=0.0,
            highest_price=entry_price,
            lowest_price=entry_price,
            partial_profit_pct=partial_profit_pct,
            partial_profit_threshold=partial_profit_threshold,
            partial_taken=False,
            time_stop_bars=time_stop_bars,
            atr=atr,
        )


def check_stops(
    state: StopState,
    bar_idx: int,
    high: float,
    low: float,
    close: float,
    *,
    daily_bar_mode: bool = False,
    open_: float | None = None,
) -> StopResult | None:
    """Check all stop conditions in priority order. Mutates state as needed.

    ``daily_bar_mode`` (default False) tightens trailing-stop accounting for
    daily-bar backtests. When True, the trailing stop cannot both activate AND
    fire in the same bar — deferred to the next bar. Without this, a daily
    bar with a wide intraday range can register a trailing exit that would
    not have triggered on 15-min bars (the bar's high might come AFTER the
    bar's low intraday, in which case the trail never armed at the right
    price). Live execution uses 15-min bars and leaves this False.

    ``open_``: when provided and the bar opens through the stop-loss level,
    the fill price is the open rather than the stop price. Without this,
    backtests credit a clean fill at the stop on gap days the bot would in
    reality have filled at the worse opening print — inflating the stop-loss
    expectation the promotion gate sees.
    """

    # 1. Stop loss (highest priority) — check gap-through first: a bar that
    #    opens past the stop fills at the open, not the stop price.
    if state.side == "long":
        if open_ is not None and open_ <= state.stop_loss_price:
            return StopResult(reason="stop_loss", exit_price=float(open_))
        if low <= state.stop_loss_price:
            return StopResult(reason="stop_loss", exit_price=state.stop_loss_price)
    else:  # short
        if open_ is not None and open_ >= state.stop_loss_price:
            return StopResult(reason="stop_loss", exit_price=float(open_))
        if high >= state.stop_loss_price:
            return StopResult(reason="stop_loss", exit_price=state.stop_loss_price)

    # 2. Take profit
    if state.side == "long":
        if high >= state.take_profit_price:
            return StopResult(reason="take_profit", exit_price=state.take_profit_price)
    else:  # short
        if low <= state.take_profit_price:
            return StopResult(reason="take_profit", exit_price=state.take_profit_price)

    # 3. Trailing stop — update highest/lowest, then check.
    # Mirror the SL gap-through logic: if the bar opens past the trail price
    # the live engine fills at the worse open, not at the trail price.
    # Without this, backtests credit a clean trail-price exit on overnight
    # gap days the live engine would fill below trail at the open print.
    if state.side == "long":
        # Snapshot PRIOR highest_price before this bar's update. The trail
        # check below uses this snapshot to derive the trail level for
        # already-active trailing stops, otherwise the same-bar high-then-low
        # ordering inside an OHLC bar credits a tighter trail than the live
        # engine could have filled (lookahead bias).
        prior_highest = state.highest_price
        if high > state.highest_price:
            state.highest_price = high

        # Activate when unrealized gain >= trailing_stop_pct * 2
        gain_pct = (state.highest_price - state.entry_price) / state.entry_price
        was_active = state.trailing_active
        if not state.trailing_active and gain_pct >= state.trailing_stop_pct * 2:
            state.trailing_active = True

        if state.trailing_active:
            # Already-active trail uses PRIOR high so an intrabar low can't
            # be credited against the bar's own peak. Fresh activation uses
            # the post-update high (state.highest_price) since the trail is
            # being placed for the first time this bar.
            ref_high = state.highest_price if not was_active else prior_highest
            trail_price = ref_high * (1.0 - state.trailing_stop_pct)
            # Persist the SAME level we fire-check against. Computing
            # trailing_stop_price from state.highest_price (the post-update
            # peak) while firing against ref_high (the pre-update peak)
            # would leave the dashboard display and any state-restore round-
            # trip showing a looser level than the engine actually exits at.
            state.trailing_stop_price = trail_price
            # Post-partial: ratchet SL up to track trail. Without this, after
            # partial re-anchors SL to entry, a subsequent retrace that breaks
            # both trail AND entry on the same bar exits at SL=entry rather
            # than at the (higher) trail_price — silent profit leakage of
            # whatever the trail had already locked in. SL is checked first
            # in this function, so it must already be at trail level before
            # the bar that retraces.
            if state.partial_taken and trail_price > state.stop_loss_price:
                state.stop_loss_price = trail_price
            # Daily-bar mode: don't fire on the bar where activation happened.
            same_bar_activation = daily_bar_mode and not was_active
            if not same_bar_activation:
                if open_ is not None and open_ <= trail_price:
                    return StopResult(reason="trailing_stop", exit_price=float(open_))
                if low <= trail_price:
                    return StopResult(reason="trailing_stop", exit_price=trail_price)
    else:  # short
        prior_lowest = state.lowest_price
        if low < state.lowest_price:
            state.lowest_price = low

        gain_pct = (state.entry_price - state.lowest_price) / state.entry_price
        was_active = state.trailing_active
        if not state.trailing_active and gain_pct >= state.trailing_stop_pct * 2:
            state.trailing_active = True

        if state.trailing_active:
            # See long-side comment: use PRIOR lowest for already-active
            # trail to avoid intrabar lookahead.
            ref_low = state.lowest_price if not was_active else prior_lowest
            trail_price = ref_low * (1.0 + state.trailing_stop_pct)
            # Persist same level we fire-check against (see long-side note).
            state.trailing_stop_price = trail_price
            # Post-partial ratchet (short side: SL tightens DOWN to trail).
            if state.partial_taken and trail_price < state.stop_loss_price:
                state.stop_loss_price = trail_price
            same_bar_activation = daily_bar_mode and not was_active
            if not same_bar_activation:
                if open_ is not None and open_ >= trail_price:
                    return StopResult(reason="trailing_stop", exit_price=float(open_))
                if high >= trail_price:
                    return StopResult(reason="trailing_stop", exit_price=trail_price)

    # 4. Partial profit — use intrabar extreme (high for long, low for short)
    # to match SL/TP semantics. Exit price is the threshold itself so reported
    # PnL reflects a realistic scale-out fill, not the bar extreme.
    if not state.partial_taken:
        if state.side == "long":
            threshold_price = state.entry_price * (1.0 + state.partial_profit_threshold)
            if high >= threshold_price:
                state.partial_taken = True
                # Lift SL floor: at least entry (the documented break-even
                # floor) but ALSO at least the current trail price if trail
                # is active. Anchoring only to entry while trail sits at a
                # higher level means a same-bar retrace exits at entry rather
                # than the (better) trail — silent profit leakage.
                floor_candidates = [state.entry_price]
                if state.trailing_active and state.trailing_stop_price is not None:
                    floor_candidates.append(state.trailing_stop_price)
                state.stop_loss_price = max(floor_candidates)
                return StopResult(
                    reason="partial_profit",
                    exit_price=threshold_price,
                    close_fraction=state.partial_profit_pct,
                )
        else:
            threshold_price = state.entry_price * (1.0 - state.partial_profit_threshold)
            if low <= threshold_price:
                state.partial_taken = True
                # Short-side: SL floor is the MIN of entry and current trail
                # (lower price = tighter for short). See long-side comment.
                floor_candidates = [state.entry_price]
                if state.trailing_active and state.trailing_stop_price is not None:
                    floor_candidates.append(state.trailing_stop_price)
                state.stop_loss_price = min(floor_candidates)
                return StopResult(
                    reason="partial_profit",
                    exit_price=threshold_price,
                    close_fraction=state.partial_profit_pct,
                )

    # 5. Time stop (lowest priority)
    bars_held = bar_idx - state.entry_bar
    if bars_held >= state.time_stop_bars:
        return StopResult(reason="time_stop", exit_price=close)

    return None
