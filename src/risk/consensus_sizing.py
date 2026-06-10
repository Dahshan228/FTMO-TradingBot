from __future__ import annotations

"""Cross-bot consensus sizing — defensive modulator on new-entry size.

When multiple bots agree on direction, the macro regime is unambiguous and
new entries can ride at full Kelly. When bots dissent or are flat, new
entries shrink to absorb the regime ambiguity. Applied to NEW entries only;
existing positions retain their entry-determined size for their lifetime.

Design verified via backtest 2026-05-11: -1.6% income for -16.4% MaxDD
reduction (12.66% -> 10.58%), Sharpe 1.38 -> 1.44. See
``memory/project_research_finish_everything_2026_05_11.md``.

Each bot publishes its current direction to the SQLite kv store under
``{provider}:direction`` as ``direction|iso_timestamp``:
  - Equity bot (provider="mt5"): -1, 0, or +1 (signal sign)
  - BTC bot (provider="mt5_btc"): 0 or +1 (long-only)
  - Forex bot (provider="mt5_forex"): 0 or +1 (majority of pairs long)

The pipe-separated timestamp lets ``read_direction`` reject stale rows from
long-dead/paused bots (TTL ``DIRECTION_STALENESS_SECONDS`` — sized to the
DAILY validity of the underlying signals, not to the publish loop period;
see the constant's comment). A bot with no fresh publication is treated as
having **no opinion** and is excluded from the consensus tally entirely
(rather than counted as flat=0). This avoids the cold-start failure mode
where every bot looks flat on a fresh DB and every new entry gets the
|c|=0 -> 0.50x penalty.

The entering bot's CURRENT intent overrides its stored direction in the
consensus tally — the function takes ``this_direction`` as the bot's
expected post-entry direction. This avoids stale-state races where a bot
just exited a trade but the entry path is firing the next entry before
the position-close handler has republished direction=0.

|c| in the schedule below is the absolute sum of bot directions among the
**opining** bots, padded by ``(3 - num_opining)`` so the multiplier degrades
gracefully when some bots have no opinion. With only one opining bot,
|c|+(3-1) = |1|+2 = 3, which lands on 1.00 — a single signal isn't
penalized for the silence of others.
"""

import logging
from datetime import datetime, timezone
from typing import Optional

from src.data.database import Database

logger = logging.getLogger(__name__)

# Multiplier schedule from project_consensus_sizing_designed memory. Indexed
# by ``effective_consensus = |sum(opinions including this_direction)| + (3 - n_opining)``
# so abstaining bots neither boost nor penalize the multiplier.
SIZE_MULTIPLIERS = {
    3: 1.00,  # unanimous direction agreement (or only one opinion in play)
    2: 0.85,
    1: 0.65,  # lonely entry among opinions
    0: 0.50,  # active dissent / fully ambiguous
}

ALL_PROVIDERS = ("mt5", "mt5_btc", "mt5_forex")

# Directions are considered stale after this many seconds without a
# republish. Actual republish cadences: BTC and forex publish on their
# HOURLY signal checks (plus the daily 00:15/00:20 UTC checks); equity
# publishes per 15-min bar and ONLY during the NYSE cash session (so its
# freshest possible opinion at the overnight daily checks is hours old,
# and Friday's over a weekend). Directions derive from DAILY signals, so
# they stay meaningful for a full trading day — the TTL is sized to that
# signal validity (26h, matching FTMOCompliance.from_store max_age_hours),
# NOT to the republish loop period. The original 600s TTL was based on a
# wrong cadence premise and expired every opinion before the other bots'
# entry checks could read it, silently disabling the consensus defense
# (audit 2026-06-09). Crash detection is not this TTL's job — a crashed
# bot's day-old direction is still its best-known daily opinion.
DIRECTION_STALENESS_SECONDS = 26 * 3600


def read_direction(db: Database, provider: str) -> Optional[int]:
    """Read a bot's last-published direction from the kv store.

    Returns ``None`` (no opinion) if any of the following hold:
      - The key is missing or empty.
      - The value is not in the new ``direction|iso_timestamp`` format.
      - The timestamp cannot be parsed.
      - The timestamp is older than ``DIRECTION_STALENESS_SECONDS``.
      - The direction part is not parseable as an integer.

    Returning ``None`` here lets ``compute_consensus_multiplier`` exclude
    the silent/stale bot from the consensus tally rather than miscounting
    it as flat=0.

    Args:
        db: Database with the state kv table.
        provider: One of "mt5" (equity), "mt5_btc" (BTC), "mt5_forex"
            (forex).
    """
    raw = db.get_state(f"{provider}:direction")
    if raw is None or raw == "":
        return None
    if "|" not in raw:
        # Legacy plain-int format with no timestamp — treat as no opinion.
        # Each bot will republish on its next signal evaluation, so this
        # transient state clears itself within one loop iteration.
        logger.debug(
            "consensus_sizing: legacy unstamped direction for %s — "
            "ignoring until next publish",
            provider,
        )
        return None
    direction_part, ts_part = raw.split("|", 1)
    try:
        val = int(direction_part)
    except (ValueError, TypeError):
        logger.warning(
            "consensus_sizing: corrupt direction state for %s: %r - "
            "treating as no opinion",
            provider,
            raw,
        )
        return None
    try:
        ts = datetime.fromisoformat(ts_part)
    except (ValueError, TypeError):
        logger.warning(
            "consensus_sizing: unparseable direction timestamp for %s: %r - "
            "treating as no opinion",
            provider,
            ts_part,
        )
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    age = (datetime.now(timezone.utc) - ts).total_seconds()
    if age > DIRECTION_STALENESS_SECONDS:
        logger.debug(
            "consensus_sizing: stale direction for %s (age %.1fs > %ds) - "
            "treating as no opinion",
            provider,
            age,
            DIRECTION_STALENESS_SECONDS,
        )
        return None
    # Clamp to expected range. Equity may be -1, others 0 or +1.
    return max(-1, min(1, val))


def publish_direction(db: Database, provider: str, direction: int) -> None:
    """Publish a bot's current direction with a fresh UTC timestamp.

    Called by each bot's runner after every signal evaluation. Idempotent.
    The persisted value is ``"{direction}|{iso_timestamp}"`` so readers can
    detect stale state from a crashed or paused bot.
    """
    if direction not in (-1, 0, 1):
        direction = max(-1, min(1, int(direction)))
    ts = datetime.now(timezone.utc).isoformat()
    db.set_state(f"{provider}:direction", f"{int(direction)}|{ts}")


def compute_consensus_multiplier(
    db: Database,
    this_provider: str,
    this_direction: Optional[int],
    enabled: bool = True,
) -> float:
    """Compute the size multiplier for a new entry from ``this_provider``.

    Consensus is the sum of directions across the **opining** bots, where
    ``this_direction`` replaces ``this_provider``'s stored value (or
    contributes nothing if it is None). The multiplier is then looked up
    by ``effective = |consensus| + (3 - n_opining)``, which pads silent
    bots out of the penalty:

        all 3 opining, |c|=3 -> 1.00x   (unanimous: full size)
        all 3 opining, |c|=2 -> 0.85x   (one bot dissenting/flat)
        all 3 opining, |c|=1 -> 0.65x   (lonely among 3)
        all 3 opining, |c|=0 -> 0.50x   (active dissent / ambiguous)

        2 opining, |c|=2 -> 1.00x       (both aligned, third silent)
        2 opining, |c|=0 -> 0.65x       (disagree, third silent)

        <=1 opining           -> 1.00x  (no info -> don't penalize)

    Special cases:
      - All bots silent and ``this_direction`` is None: return 1.0. No
        information available; do not artificially shrink size.
      - Only this bot opines (others silent, this_direction not None):
        return 1.0. A lonely signal isn't dissent.

    Args:
        db: Database for reading other bots' directions.
        this_provider: The provider of the bot calling this function.
        this_direction: The bot's intended direction for the new entry
            (typically +1 for a long entry; -1 for a hypothetical short;
            None if the bot has no opinion right now).
        enabled: When False, returns 1.0 (no scaling) — used by the
            entry path when the feature flag is off so callers don't
            need to branch on it.

    Returns:
        Multiplier in [0.50, 1.00] to apply to the entry's size_pct.
    """
    if not enabled:
        return 1.00

    consensus = 0
    n_opining = 0
    for provider in ALL_PROVIDERS:
        if provider == this_provider:
            opinion = this_direction
        else:
            opinion = read_direction(db, provider)
        if opinion is None:
            continue
        consensus += int(opinion)
        n_opining += 1

    if n_opining <= 1:
        # Zero or one opinion in play: no disagreement is possible, so
        # don't penalize. Returns 1.0 even when this_direction is None
        # (no info -> don't shrink).
        return 1.00

    effective = abs(consensus) + (3 - n_opining)
    mult = SIZE_MULTIPLIERS.get(effective, 0.50)
    # Defensive clamp: never above 1.0, never below the schedule's floor.
    return max(0.50, min(1.00, mult))


def compute_consensus_multiplier_safe(
    db: Database,
    this_provider: str,
    this_direction: Optional[int],
    enabled: bool = True,
) -> float:
    """Fail-closed wrapper around :func:`compute_consensus_multiplier`.

    Any exception (DB error, unexpected schema state, etc.) is swallowed
    and the function returns ``0.50`` — the most conservative multiplier
    in the schedule. This is the opposite of the runners' historical
    fail-open behavior; runners that adopt this wrapper trade silently
    missed sizing for safety on the rare path where the kv store is
    unreachable.

    Use this in runner entry paths; use the unwrapped variant in tests or
    diagnostics where the exception itself is the signal you want.
    """
    try:
        return compute_consensus_multiplier(
            db=db,
            this_provider=this_provider,
            this_direction=this_direction,
            enabled=enabled,
        )
    except Exception as exc:  # noqa: BLE001 — fail-closed is the contract
        logger.warning(
            "consensus_sizing: compute_consensus_multiplier raised (%s) - "
            "falling back to conservative 0.50x multiplier",
            exc,
        )
        return 0.50
