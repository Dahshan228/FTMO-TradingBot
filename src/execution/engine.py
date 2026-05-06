from __future__ import annotations

"""Core execution engine — orchestrates entry/exit decisions each bar.

The engine uses a two-phase API:

  * ``decide(...)`` is pure: it inspects current state and returns a list of
    ``TradeProposal`` objects describing intended actions without committing.
  * ``commit(proposal)`` applies the state change (position, trade log, risk
    manager, cooldowns, stop state).

The live trading loop calls ``decide`` then submits each proposal's
``TradeAction`` to the broker; only on a successful broker response does it
call ``commit``. This keeps engine state consistent with broker reality even
when orders fail.

``on_bar(...)`` is a backward-compatible convenience that calls
``decide`` + ``commit`` atomically — used by the backtest harness and tests.
"""

import copy
import math
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from src.execution.sizing import kelly_size
from src.execution.stops import StopState, check_stops
from src.features.regime import is_blocked as _regime_blocked
from src.risk.risk_manager import RiskManager


@dataclass
class TradeAction:
    action: str   # "buy", "sell", "close"
    size: float   # fraction of equity (enter) or fraction of position (close)
    reason: str   # "signal_long", "stop_loss", "signal_reversal", "partial_profit", etc.
    price: float


@dataclass
class Position:
    side: str          # "long" or "short"
    entry_price: float
    entry_bar: int
    entry_time: datetime
    size: float
    stop_state: StopState
    # Actual qty held -- shares (int-valued for Alpaca) or lots (fractional
    # for MT5). Float to support both. Decremented on partial closes.
    # Default 0.0 preserves backwards compat with legacy DB rows / tests that
    # don't populate it; reconcile_startup falls back to the equity formula
    # when qty is 0.
    qty: float = 0.0
    # Broker-side reference for the open position. For MT5, this is the
    # ticket string used by modify_stops. For Alpaca, this stays None --
    # Alpaca doesn't use a per-position handle for stop modification.
    broker_ref: str | None = None


@dataclass
class TradeProposal:
    """A decision returned by ``decide()``. ``commit()`` applies the mutation."""
    action: TradeAction
    kind: str  # "enter_long" | "enter_short" | "full_close" | "partial_close"

    # Enter fields
    new_position: Optional[Position] = None
    # Stop levels for broker-side SL/TP attachment at order time. Mirrors
    # new_position.stop_state.sl_price / tp_price but lifted to TradeProposal
    # so the broker layer doesn't reach into StopState. Both None -> no
    # broker-side SL/TP (Alpaca path).
    sl_price: float | None = None
    tp_price: float | None = None

    # Close fields
    exit_price: float = 0.0
    exit_reason: str = ""
    exit_bar: int = 0
    exit_time: Optional[datetime] = None
    raw_pnl: float = 0.0              # price return (exit-entry)/entry (signed by side)
    close_equity_frac: float = 0.0    # absolute fraction of equity closed
    partial_fraction: float = 0.0     # fraction of current position closed (partial only)
    new_stop_state: Optional[StopState] = None  # updated stop state (partial close only)
    # Actual qty closed -- shares or lots. 0 means "derive from
    # partial_fraction" (engine-only path / backtest).
    close_qty: float = 0.0


class ExecutionEngine:
    """Orchestrates entry/exit decisions on each bar."""

    def __init__(
        self,
        config: dict,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
        *,
        daily_bar_mode: bool = False,
    ) -> None:
        exec_cfg = config["execution"]
        model_cfg = config["model"]
        risk_cfg = config["risk"]

        self._kelly_fraction = exec_cfg["kelly_fraction"]
        self._max_position_pct = exec_cfg["max_position_pct"]
        self._atr_stop_loss_mult = exec_cfg["atr_stop_loss_mult"]
        self._atr_take_profit_mult = exec_cfg["atr_take_profit_mult"]
        self._trailing_stop_pct = exec_cfg["trailing_stop_pct"]
        self._partial_profit_pct = exec_cfg["partial_profit_pct"]
        self._partial_profit_threshold = exec_cfg["partial_profit_threshold"]
        self._cooldown_bars = exec_cfg["cooldown_bars"]
        self._cooldown_minutes = exec_cfg["cooldown_minutes"]
        if self._cooldown_bars == 0 and self._cooldown_minutes == 0:
            # Both cooldowns disabled allows same-bar entry-after-exit, which
            # whipsaws hard on stop-out → flip-direction patterns. Surface as
            # a warning so misconfigurations don't silently ship.
            import logging as _log
            _log.getLogger(__name__).warning(
                "Engine cooldown is fully disabled (cooldown_bars=0, "
                "cooldown_minutes=0) — same-bar reversal is permitted. "
                "Whipsaw risk during volatile sessions; reconsider unless "
                "this is a deliberate research configuration."
            )
        self._time_stop_bars = exec_cfg.get("time_stop_bars", 20)

        self._signal_threshold = model_cfg["signal_threshold"]
        # Mirror the training flat-zone's ATR scaling at execution: higher
        # realized vol widens the effective threshold so entries require
        # proportionally stronger signal conviction. Null / 0 disables.
        ref = model_cfg.get("flat_zone_atr_ref_pct")
        self._flat_zone_atr_ref_pct: float | None = (
            float(ref) if ref is not None and float(ref) > 0 else None
        )
        # Hard cap on the vol-scaled threshold multiplier. Without this, an
        # extreme-vol regime (ATR% 5x reference) pushes required |signal| to
        # 1.5 — unreachable — and the bot silently stops trading. 2x is the
        # empirical ceiling: still demands meaningfully more conviction in
        # stress, but keeps a strong signal above the gate.
        max_scale = model_cfg.get("flat_zone_atr_max_scale", 2.0)
        self._flat_zone_atr_max_scale: float = (
            float(max_scale) if max_scale is not None and float(max_scale) >= 1.0 else 2.0
        )

        # Regime block-list. When the live loop (or backtest) passes a regime
        # name that's in this list, entries are suppressed. Exits still fire
        # — a blocked regime must not strand an open position through stress.
        # Default to blocking crisis only; "chop" and "trend_*" stay tradeable.
        self._regime_blocks: tuple[str, ...] = tuple(
            exec_cfg.get("regime_blocks", ("crisis",))
        )

        self._risk_manager = RiskManager(
            circuit_breaker_count=risk_cfg["circuit_breaker_count"],
            circuit_breaker_window_min=risk_cfg["circuit_breaker_window_min"],
            kill_switch_pct=risk_cfg["kill_switch_pct"],
            daily_loss_limit_pct=risk_cfg["daily_loss_limit_pct"],
        )

        self._win_rate = win_rate
        self._avg_win = avg_win
        self._avg_loss = avg_loss

        # daily_bar_mode tightens trailing-stop accounting in check_stops so
        # backtests on daily OHLC don't credit "activate AND fire same bar"
        # exits that the underlying intraday path may not have hit. Live
        # execution uses 15-min bars and leaves this False.
        self._daily_bar_mode = daily_bar_mode

        # State
        self.position: Optional[Position] = None
        self._last_trade_bar: int = -999999
        self._last_trade_time: Optional[datetime] = None
        self.trade_log: list[dict] = []

    def set_signal_threshold(self, threshold: float) -> None:
        """Replace the signal threshold at runtime.

        Called by the AdaptiveThreshold calibrator in the live loop when
        rolling live Sharpe diverges from the training baseline. Ignored if
        the input is non-finite or non-positive — a zeroed threshold would
        admit every sign flip and a negative one makes no sense.
        """
        try:
            t = float(threshold)
        except (TypeError, ValueError):
            return
        if t <= 0 or t != t:  # NaN check
            return
        self._signal_threshold = t

    def update_sizing_stats(
        self,
        win_rate: float,
        avg_win: float,
        avg_loss: float,
    ) -> None:
        """Replace the Kelly sizing stats used on future entries.

        Live edge can drift away from training-time stats as regime, costs,
        or execution quality change. A rolling recalibration keeps sizing
        tied to realized performance. Invalid inputs (non-positive
        avg_win/avg_loss, out-of-range win_rate) are rejected so a bad
        trade-log snapshot cannot zero out sizing and freeze the bot.
        """
        if not (0.0 < win_rate < 1.0):
            return
        if avg_win <= 0 or avg_loss <= 0:
            return
        self._win_rate = float(win_rate)
        self._avg_win = float(avg_win)
        self._avg_loss = float(avg_loss)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def on_bar(
        self,
        bar_idx: int,
        timestamp: datetime,
        open_: float,
        high: float,
        low: float,
        close: float,
        signal: float,
        atr: float,
        regime: str | None = None,
    ) -> list[TradeAction]:
        """Decide and commit all proposals for this bar — returns the raw actions.

        Convenience wrapper for the backtest harness and tests. The live loop
        should call ``decide`` + ``commit`` separately so broker failures don't
        corrupt engine state.
        """
        proposals = self.decide(
            bar_idx, timestamp, open_, high, low, close, signal, atr, regime=regime,
        )
        for p in proposals:
            self.commit(p)
        return [p.action for p in proposals]

    def decide(
        self,
        bar_idx: int,
        timestamp: datetime,
        open_: float,
        high: float,
        low: float,
        close: float,
        signal: float,
        atr: float,
        regime: str | None = None,
    ) -> list[TradeProposal]:
        """Return the list of proposals for this bar without mutating state.

        May apply benign bookkeeping updates (e.g. trailing-stop highest-price
        tracker) to the current position's ``stop_state`` when no exit fires.
        """
        proposals: list[TradeProposal] = []

        hypothetical_pos = self.position
        hypothetical_last_bar = self._last_trade_bar
        hypothetical_last_time = self._last_trade_time

        if hypothetical_pos is not None:
            exit_prop = self._decide_exit(
                bar_idx, timestamp, open_, high, low, close, signal, atr,
            )
            if exit_prop is not None:
                proposals.append(exit_prop)
                if exit_prop.kind == "full_close":
                    hypothetical_pos = None
                    hypothetical_last_bar = bar_idx
                    hypothetical_last_time = timestamp

        if hypothetical_pos is None:
            entry_prop = self._decide_entry(
                bar_idx, timestamp, close, signal, atr,
                last_trade_bar=hypothetical_last_bar,
                last_trade_time=hypothetical_last_time,
                regime=regime,
            )
            if entry_prop is not None:
                proposals.append(entry_prop)

        return proposals

    def commit(self, p: TradeProposal) -> None:
        """Apply the state change described by a proposal."""
        if p.kind in ("enter_long", "enter_short"):
            self.position = p.new_position
            return

        if p.kind == "full_close":
            self._apply_close(p, full=True)
            return

        if p.kind == "partial_close":
            self._apply_close(p, full=False)
            return

        raise ValueError(f"Unknown proposal kind: {p.kind}")

    # ------------------------------------------------------------------
    # Internal: decision helpers (pure)
    # ------------------------------------------------------------------

    def _decide_exit(
        self,
        bar_idx: int,
        timestamp: datetime,
        open_: float,
        high: float,
        low: float,
        close: float,
        signal: float,
        atr: float,
    ) -> Optional[TradeProposal]:
        pos = self.position
        assert pos is not None

        # 1. Stop checks (intrabar high/low triggers) take priority over signal
        #    reversal so SL/TP/trailing firing within the bar exits at the stop
        #    price, not the bar close. Reversing this order would let a same-bar
        #    signal flip mask a real stop hit and distort realized risk.
        trial_state = copy.copy(pos.stop_state)
        result = check_stops(
            trial_state, bar_idx, high, low, close,
            daily_bar_mode=self._daily_bar_mode,
            open_=open_,
        )

        if result is not None:
            if result.reason == "partial_profit":
                prop = self._make_partial_close_proposal(
                    bar_idx, timestamp, result.exit_price, result.close_fraction
                )
                prop.new_stop_state = trial_state
                return prop
            return self._make_full_close_proposal(
                bar_idx, timestamp, result.exit_price, result.reason
            )

        # No stop fired. The trailing/partial bookkeeping advance is applied
        # in-place to ``pos.stop_state`` here — technically a state mutation
        # inside decide(), but specifically benign:
        #   - An entry proposal on the same bar creates a fresh stop_state,
        #     overwriting whatever advanced here.
        #   - A close proposal on the same bar clears self.position, dropping
        #     the advanced state.
        #   - A retry on broker failure re-runs decide() with the same bar
        #     inputs; trial_state is recomputed from scratch each call.
        # If this contract is ever violated (e.g. a future feature that reads
        # pos.stop_state between decide and commit), move trial_state into a
        # ``_pending_stop_state`` field and apply in commit().
        pos.stop_state = trial_state

        # 2. Signal reversal — threshold flip (not sign flip) to avoid noise churn.
        # Use the same vol-scaled threshold as entry so the asymmetry doesn't
        # whipsaw: in a vol spike entry needs |signal|>2× base but reversal
        # used to fire at -1× base, flipping us out within a bar of entering.
        reversal_threshold = self._effective_signal_threshold(close, atr)
        if pos.side == "long" and signal < -reversal_threshold:
            return self._make_full_close_proposal(bar_idx, timestamp, close, "signal_reversal")
        if pos.side == "short" and signal > reversal_threshold:
            return self._make_full_close_proposal(bar_idx, timestamp, close, "signal_reversal")

        return None

    def _decide_entry(
        self,
        bar_idx: int,
        timestamp: datetime,
        close: float,
        signal: float,
        atr: float,
        *,
        last_trade_bar: int,
        last_trade_time: Optional[datetime],
        regime: str | None = None,
    ) -> Optional[TradeProposal]:
        # Regime block: in crisis-style regimes (default) entries are
        # suppressed while exits still fire. Callers can disable the filter
        # by passing regime=None (e.g. tests or configs without vix/sma
        # context available); any real live/backtest run should supply one.
        if regime is not None and _regime_blocked(regime, self._regime_blocks):
            return None

        # ATR guard first: stops are derived from ATR; ATR<=0 (e.g. live
        # loop's fail-closed branch when no cached daily ATR exists) would
        # set SL/TP at the entry price, causing instant stop-out / churn.
        # Also required for the ATR-scaled threshold below.
        # ``nan <= 0`` returns False, so a NaN ATR (insufficient history,
        # corrupt fetch row) would slip past a plain ``<= 0`` check; the
        # entry would proceed with NaN-derived stops, leaving a naked
        # position that can't be tripped by ``check_stops`` (NaN comparisons
        # all return False). Reject any non-finite ATR explicitly.
        if not math.isfinite(atr) or atr <= 0:
            return None

        # 1. Signal threshold — ATR-scaled to mirror the training flat zone.
        #    When realized vol exceeds the reference, same signal magnitude
        #    represents a smaller relative move, so we require more.
        effective_threshold = self._effective_signal_threshold(close, atr)
        if abs(signal) <= effective_threshold:
            return None

        # 2. Cooldown: bars elapsed
        bars_elapsed = bar_idx - last_trade_bar
        if bars_elapsed < self._cooldown_bars:
            return None

        # Cooldown: minutes elapsed
        if last_trade_time is not None:
            minutes_elapsed = (timestamp - last_trade_time).total_seconds() / 60.0
            if minutes_elapsed < self._cooldown_minutes:
                return None

        # 3. Risk manager
        allowed, _reason = self._risk_manager.can_trade(timestamp)
        if not allowed:
            return None

        # 4. Kelly size
        size = kelly_size(
            self._win_rate,
            self._avg_win,
            self._avg_loss,
            self._kelly_fraction,
            self._max_position_pct,
        )
        if size <= 0:
            return None

        side = "long" if signal > 0 else "short"
        action_str = "buy" if side == "long" else "sell"
        reason = "signal_long" if side == "long" else "signal_short"

        stop_state = StopState.from_entry(
            side=side,
            entry_price=close,
            atr=atr,
            atr_stop_loss_mult=self._atr_stop_loss_mult,
            atr_take_profit_mult=self._atr_take_profit_mult,
            trailing_stop_pct=self._trailing_stop_pct,
            partial_profit_pct=self._partial_profit_pct,
            partial_profit_threshold=self._partial_profit_threshold,
            time_stop_bars=self._time_stop_bars,
            entry_bar=bar_idx,
        )

        new_position = Position(
            side=side,
            entry_price=close,
            entry_bar=bar_idx,
            entry_time=timestamp,
            size=size,
            stop_state=stop_state,
        )

        return TradeProposal(
            action=TradeAction(action=action_str, size=size, reason=reason, price=close),
            kind=f"enter_{side}",
            new_position=new_position,
        )

    def _effective_signal_threshold(self, close: float, atr: float) -> float:
        """Return signal_threshold scaled up by current vol / reference.

        Mirrors the ATR-scaled flat zone used in label generation: in high-vol
        regimes the dead zone widens, so at execution we demand proportionally
        more signal confidence before committing. Scale is floored at 1.0 —
        low-vol regimes do not loosen the threshold, keeping the overall
        trading cadence conservative.
        """
        base = self._signal_threshold
        if self._flat_zone_atr_ref_pct is None or close <= 0 or atr <= 0:
            return base
        atr_pct = atr / close
        scale = atr_pct / self._flat_zone_atr_ref_pct
        # Floor at 1.0 (low-vol never loosens) and cap at max_scale (high-vol
        # never exceeds signal's ±1.0 range so bot can still trade in stress).
        scale = max(1.0, min(scale, self._flat_zone_atr_max_scale))
        return base * scale

    def _make_full_close_proposal(
        self,
        bar_idx: int,
        timestamp: datetime,
        exit_price: float,
        reason: str,
    ) -> TradeProposal:
        pos = self.position
        assert pos is not None
        raw_pnl = self._compute_raw_pnl(pos.side, pos.entry_price, exit_price)
        return TradeProposal(
            action=TradeAction(action="close", size=1.0, reason=reason, price=exit_price),
            kind="full_close",
            exit_price=exit_price,
            exit_reason=reason,
            exit_bar=bar_idx,
            exit_time=timestamp,
            raw_pnl=raw_pnl,
            close_equity_frac=pos.size,
        )

    def _make_partial_close_proposal(
        self,
        bar_idx: int,
        timestamp: datetime,
        exit_price: float,
        fraction: float,
    ) -> TradeProposal:
        pos = self.position
        assert pos is not None
        raw_pnl = self._compute_raw_pnl(pos.side, pos.entry_price, exit_price)
        closed_frac = fraction * pos.size
        return TradeProposal(
            action=TradeAction(action="close", size=fraction, reason="partial_profit", price=exit_price),
            kind="partial_close",
            exit_price=exit_price,
            exit_reason="partial_profit",
            exit_bar=bar_idx,
            exit_time=timestamp,
            raw_pnl=raw_pnl,
            close_equity_frac=closed_frac,
            partial_fraction=fraction,
        )

    @staticmethod
    def _compute_raw_pnl(side: str, entry_price: float, exit_price: float) -> float:
        if side == "long":
            return (exit_price - entry_price) / entry_price
        return (entry_price - exit_price) / entry_price

    # ------------------------------------------------------------------
    # Internal: commit helpers (mutate state)
    # ------------------------------------------------------------------

    def _apply_close(self, p: TradeProposal, *, full: bool) -> None:
        pos = self.position
        assert pos is not None

        self.trade_log.append({
            "side": pos.side,
            "entry_bar": pos.entry_bar,
            "exit_bar": p.exit_bar,
            "entry_price": pos.entry_price,
            "exit_price": p.exit_price,
            "entry_time": pos.entry_time,
            "exit_time": p.exit_time,
            "pnl": p.raw_pnl,
            "size": p.close_equity_frac,
            "exit_reason": p.exit_reason,
        })

        # Risk manager sees account-weighted pnl, not raw price return.
        account_pnl = p.raw_pnl * p.close_equity_frac
        self._risk_manager.record_exit(account_pnl, p.exit_reason, p.exit_time)

        if full:
            self._last_trade_bar = p.exit_bar
            self._last_trade_time = p.exit_time
            self.position = None
        else:
            if p.new_stop_state is not None:
                pos.stop_state = p.new_stop_state
            # Floor pos.size at 0 to mirror pos.qty's guard below. Without
            # this, an oversized close_equity_frac (e.g. from a stale
            # proposal that wasn't fully rescaled by _adjust_proposal_to_fill)
            # would push pos.size negative and propagate to subsequent
            # sizing decisions silently.
            pos.size = max(0.0, pos.size - p.close_equity_frac)
            # Mirror the broker's share-count decrement. Prefer the
            # authoritative close_qty set by the live loop (exact fill count);
            # otherwise derive from partial_fraction using the same rounding
            # the live loop uses (int(fraction * qty)), so backtest and live
            # stay in sync.
            if pos.qty > 0:
                closed = p.close_qty if p.close_qty > 0 else float(p.partial_fraction) * float(pos.qty)
                pos.qty = max(0.0, float(pos.qty) - closed)
            # Also advance the cooldown reference on partial closes. Without
            # this, after a partial-take-profit followed by a residual exit
            # via signal reversal, cooldown_bars/cooldown_minutes is measured
            # from BEFORE this position opened — letting the bot re-enter
            # one bar later despite the configured gap.
            self._last_trade_bar = p.exit_bar
            self._last_trade_time = p.exit_time

    # ------------------------------------------------------------------
    # Back-compat helper used by the live loop's force-close path.
    # ------------------------------------------------------------------

    def _close_position(
        self,
        bar_idx: int,
        timestamp: datetime,
        exit_price: float,
        reason: str,
    ) -> TradeAction:
        """Immediately decide + commit a full close. Used by EOD force-close."""
        prop = self._make_full_close_proposal(bar_idx, timestamp, exit_price, reason)
        self.commit(prop)
        return prop.action
