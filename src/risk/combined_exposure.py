from __future__ import annotations

"""Combined notional exposure checker for multi-bot setups.

When both the equity bot (provider="mt5") and the BTC bot (provider="mt5_btc")
share the same FTMO account, their positions add up against the same equity.
Each bot independently computes its own Kelly size, so without a shared cap
the combined notional exposure can exceed safe levels.

This module reads all open positions from the KV store (written by each bot's
_persist_position call) and computes the combined exposure as a fraction of
current equity.  Each bot's entry path calls compute_combined_exposure_pct()
before submitting an order and backs off if the combined total would breach
``risk.combined_exposure_cap_pct`` (default 0.40 / 40%).

Design notes:
- Pure function operating on the Database and a live equity value — no imports
  of broker-specific classes so it can be used from both bots.
- Reads JSON blobs from the KV store (same format _persist_position writes).
- Providers to read are hard-coded to the two known bots; extend the list if
  more bots are added to the account.
"""

import json
import logging

logger = logging.getLogger(__name__)

# The two known single-key state-provider namespaces for the MT5 account.
# Forex is handled separately because it stores N keys (one per symbol).
_KNOWN_PROVIDERS = ("mt5", "mt5_btc")

# KV key suffix written by _persist_position in btc_runner.py and
# analogous logic in live_loop / engine.  Pattern: "<provider>:btc_position"
# or open_position in the positions table.  We read from the KV store's
# JSON blob for simplicity (avoids coupling to the positions table schema).
_BTC_POSITION_KEY_SUFFIX = ":btc_position"

# Forex bot stores one KV row per open pair under this prefix.  We scan all
# matching keys and sum each pair's notional independently.
_FOREX_POSITION_KEY_PREFIX = "mt5_forex:position:"


def compute_combined_exposure_pct(
    db,
    equity: float,
    this_provider: str,
    this_size_pct: float,
) -> float:
    """Compute projected combined notional exposure as fraction of equity.

    Reads all open positions across all known providers from the KV store.
    Returns combined exposure including the proposed ``this_size_pct`` entry.

    Args:
        db:             Database instance (provides get_state).
        equity:         Current account equity in currency units.
        this_provider:  Provider string of the bot that is about to enter
                        (used to label the proposed size in logs).
        this_size_pct:  Proposed position size as fraction of equity (e.g. 0.10
                        for 10%).

    Returns:
        Combined exposure as a fraction of equity (0.0 to N.0).
        Returns ``this_size_pct`` when no other positions are found.

    Example:
        BTC bot is about to enter 10%.  Equity bot already has a 20% position.
        combined = 0.10 + 0.20 = 0.30 (30%).
    """
    if equity <= 0:
        return this_size_pct

    combined = this_size_pct

    # Check the BTC bot's persisted position.
    for provider in _KNOWN_PROVIDERS:
        if provider == this_provider:
            # Skip our own provider — we're computing what the *other* bots hold.
            continue
        try:
            raw = db.get_state(f"{provider}{_BTC_POSITION_KEY_SUFFIX}")
            if not raw:
                continue
            data = json.loads(raw)
            lots = float(data.get("lots", 0.0))
            entry_price = float(data.get("entry_price", 0.0))
            if lots > 0 and entry_price > 0:
                notional = lots * entry_price
                other_pct = notional / equity
                combined += other_pct
                logger.debug(
                    "combined_exposure: provider=%s lots=%.4f entry=%.2f "
                    "notional=%.2f pct=%.4f",
                    provider, lots, entry_price, notional, other_pct,
                )
        except Exception as exc:
            logger.warning(
                "combined_exposure: could not read position for provider=%s: %s",
                provider, exc,
            )

    # Forex positions are stored per-symbol; sum them all.  Always included —
    # the proposed forex entry is not yet persisted, so the open-pairs scan
    # never double-counts the size_pct passed in by the caller.
    combined += _read_forex_exposure_pct(db, equity)

    return combined


def _read_forex_exposure_pct(db, equity: float) -> float:
    """Sum notional of all open forex positions as a fraction of equity.

    Returns 0.0 if no positions are open or the database is missing the
    list_state_keys helper (older Database instances in legacy tests).
    """
    if not hasattr(db, "list_state_keys"):
        return 0.0
    try:
        keys = db.list_state_keys(_FOREX_POSITION_KEY_PREFIX)
    except Exception as exc:
        logger.warning("combined_exposure: forex key scan failed: %s", exc)
        return 0.0
    total = 0.0
    for key in keys:
        raw = db.get_state(key)
        if not raw:
            continue
        try:
            data = json.loads(raw)
            lots = float(data.get("lots", 0.0))
            entry_price = float(data.get("entry_price", 0.0))
            if lots > 0 and entry_price > 0:
                notional = lots * entry_price
                pair_pct = notional / equity
                total += pair_pct
                logger.debug(
                    "combined_exposure: forex key=%s lots=%.4f entry=%.5f "
                    "notional=%.2f pct=%.4f",
                    key, lots, entry_price, notional, pair_pct,
                )
        except Exception as exc:
            logger.warning(
                "combined_exposure: could not parse forex position %s: %s", key, exc,
            )
    return total


def check_combined_exposure(
    db,
    equity: float,
    this_provider: str,
    this_size_pct: float,
    cap_pct: float,
) -> tuple[bool, float]:
    """Return (allowed, combined_pct).

    ``allowed`` is True when the projected combined exposure is within the cap.
    ``combined_pct`` is always the computed value regardless of allowed status.
    """
    combined = compute_combined_exposure_pct(db, equity, this_provider, this_size_pct)
    allowed = combined <= cap_pct
    if not allowed:
        logger.warning(
            "combined_exposure cap breached: combined=%.2f%% cap=%.2f%% "
            "provider=%s proposed=%.2f%%",
            combined * 100, cap_pct * 100, this_provider, this_size_pct * 100,
        )
    return allowed, combined
