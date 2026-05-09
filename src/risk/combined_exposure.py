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
- Per-provider DB read failures fail-CLOSED: the failed read returns
  +infinity so the caller's cap check ALWAYS rejects the entry. The earlier
  fail-open behavior silently disabled the cap when a single provider's
  positions table happened to be locked.
"""

import json
import logging
import math

logger = logging.getLogger(__name__)

# Each bot persists its open position differently:
#  - Equity bot (provider="mt5"): SQL ``positions`` table via StateManager.save_position;
#    the ``size`` column is the fraction-of-equity sized at entry.
#  - BTC bot   (provider="mt5_btc"): KV row "mt5_btc:btc_position", JSON with
#    {lots, entry_price, ...}; lots*entry_price = notional because BTCUSD
#    contract_size = 1.0.
#  - Forex bot (provider="mt5_forex"): N KV rows "mt5_forex:position:{symbol}",
#    JSON with {lots, entry_price, size_pct, ...}; size_pct is the authoritative
#    exposure fraction since lots*entry_price would undercount by 100,000x
#    (forex contract_size is 100,000 base-currency units per lot).
_BTC_POSITION_KEY_SUFFIX = ":btc_position"
_FOREX_POSITION_KEY_PREFIX = "mt5_forex:position:"
_EQUITY_PROVIDER = "mt5"
_BTC_PROVIDER = "mt5_btc"
_FOREX_PROVIDER = "mt5_forex"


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

    # Equity bot (provider="mt5") stores its position in the SQL ``positions``
    # table, NOT a KV row.  Read it separately when the caller is not the
    # equity bot itself.
    if this_provider != _EQUITY_PROVIDER:
        combined += _read_equity_exposure_pct(db)

    # BTC bot (provider="mt5_btc") stores in a single KV row.
    if this_provider != _BTC_PROVIDER:
        combined += _read_btc_exposure_pct(db, equity)

    # Forex (provider="mt5_forex") stores N rows under a prefix.  Always
    # included because the proposed forex entry is not yet persisted, so
    # scanning all open pairs never double-counts ``this_size_pct``.
    combined += _read_forex_exposure_pct(db, equity)

    return combined


def _read_equity_exposure_pct(db) -> float:
    """Return the equity bot's open-position exposure as a fraction of equity.

    Reads the SQL ``positions`` table (provider='mt5').  ``size`` column is
    fraction-of-equity sized at entry — exactly what we want for the cap
    check.  Returns 0.0 when the equity bot is flat or the positions table
    is missing (legacy DBs).
    """
    try:
        cur = db.conn.execute(
            "SELECT size FROM positions WHERE provider = ? "
            "ORDER BY id DESC LIMIT 1",
            (_EQUITY_PROVIDER,),
        )
        row = cur.fetchone()
    except Exception as exc:
        logger.error(
            "combined_exposure: equity positions read failed: %s — "
            "fail-CLOSED (returning +inf so caller rejects entry)", exc,
        )
        return math.inf
    if row is None:
        return 0.0
    size = float(row[0]) if row[0] is not None else 0.0
    return max(0.0, size)


def _read_btc_exposure_pct(db, equity: float) -> float:
    """Return the BTC bot's open-position exposure as a fraction of equity.

    BTCUSD contract_size = 1.0, so lots * entry_price gives correct notional.

    Also includes the scale-on-profit add-on (separate broker ticket). Without
    summing the add-on, combined exposure reads would understate BTC's true
    notional once the +1 ATR threshold has fired, letting other bots stack
    above the cap while a 7.5%-of-equity add-on is silently uncounted.
    """
    try:
        raw = db.get_state(f"{_BTC_PROVIDER}{_BTC_POSITION_KEY_SUFFIX}")
        if not raw:
            return 0.0
        data = json.loads(raw)
        notional = 0.0
        lots = float(data.get("lots", 0.0))
        entry_price = float(data.get("entry_price", 0.0))
        if lots > 0 and entry_price > 0:
            notional += lots * entry_price
        addon = data.get("addon")
        if isinstance(addon, dict):
            addon_lots = float(addon.get("lots", 0.0))
            addon_entry = float(addon.get("entry_price", 0.0))
            if addon_lots > 0 and addon_entry > 0:
                notional += addon_lots * addon_entry
        if notional <= 0:
            return 0.0
        return notional / equity
    except Exception as exc:
        logger.error(
            "combined_exposure: BTC position read failed: %s — "
            "fail-CLOSED (returning +inf so caller rejects entry)", exc,
        )
        return math.inf


def _read_forex_exposure_pct(db, equity: float) -> float:
    """Sum exposure (fraction of equity) across all open forex positions.

    Forex contract_size is 100,000 base-currency units per lot, so the
    naive ``lots * entry_price`` formula undercounts notional by 100,000x.
    The forex runner stores ``size_pct`` directly in the position dict —
    that's the authoritative exposure fraction at entry time.  Falls back
    to the (incorrect) lots*price formula only for legacy positions written
    before ``size_pct`` was added.

    Returns 0.0 if no positions are open or the database is missing the
    list_state_keys helper (older Database instances in legacy tests).
    """
    if not hasattr(db, "list_state_keys"):
        return 0.0
    try:
        keys = db.list_state_keys(_FOREX_POSITION_KEY_PREFIX)
    except Exception as exc:
        logger.error(
            "combined_exposure: forex key scan failed: %s — "
            "fail-CLOSED (returning +inf so caller rejects entry)", exc,
        )
        return math.inf
    total = 0.0
    for key in keys:
        raw = db.get_state(key)
        if not raw:
            continue
        try:
            data = json.loads(raw)
            # Authoritative path: size_pct stored at entry.
            size_pct_raw = data.get("size_pct")
            if size_pct_raw is not None:
                pair_pct = float(size_pct_raw)
                if pair_pct > 0:
                    total += pair_pct
                    logger.debug(
                        "combined_exposure: forex key=%s size_pct=%.4f",
                        key, pair_pct,
                    )
                # Scale-on-profit add-on: separate broker ticket on the same
                # pair, contributes additional notional. Without this the cap
                # check would understate forex exposure once an addon has
                # fired, letting other bots stack into the missing 5% slice.
                addon = data.get("addon")
                if isinstance(addon, dict):
                    addon_size = addon.get("size_pct")
                    if addon_size is not None:
                        addon_pct = float(addon_size)
                        if addon_pct > 0:
                            total += addon_pct
                            logger.debug(
                                "combined_exposure: forex key=%s addon size_pct=%.4f",
                                key, addon_pct,
                            )
                continue
            # Legacy positions (pre-size_pct field) cannot be measured
            # accurately: ``lots*entry_price/equity`` undercounts forex
            # notional by ~100,000x because forex contract_size is 100,000
            # base-currency units per lot. Permitting the legacy path lets
            # any subsequent entry stack 10%+ over the true cap. Fail-closed
            # by returning +inf so the caller rejects new entries; the
            # operator must close the legacy position or backfill size_pct
            # before forex/BTC/equity can re-enter.
            lots = float(data.get("lots", 0.0))
            entry_price = float(data.get("entry_price", 0.0))
            if lots > 0 and entry_price > 0:
                logger.error(
                    "combined_exposure: forex %s missing size_pct field — "
                    "fail-CLOSED (returning +inf). Legacy position cannot be "
                    "measured accurately. lots=%.4f entry=%.5f. "
                    "Operator: close this position or backfill size_pct.",
                    key, lots, entry_price,
                )
                return math.inf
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
