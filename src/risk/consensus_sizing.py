from __future__ import annotations

"""Cross-bot consensus sizing — defensive modulator on new-entry size.

When multiple bots agree on direction, the macro regime is unambiguous and
new entries can ride at full Kelly. When bots dissent or are flat, new
entries shrink to absorb the regime ambiguity. Applied to NEW entries only;
existing positions retain their entry-determined size for their lifetime.

Design verified via backtest 2026-05-11: -1.6% income for -16.4% MaxDD
reduction (12.66% → 10.58%), Sharpe 1.38 → 1.44. See
``memory/project_research_finish_everything_2026_05_11.md``.

Each bot publishes its current direction to the SQLite kv store under
``{provider}:direction``:
  - Equity bot (provider="mt5"): -1, 0, or +1 (signal sign)
  - BTC bot (provider="mt5_btc"): 0 or +1 (long-only)
  - Forex bot (provider="mt5_forex"): 0 or +1 (majority of pairs long)

The entering bot's CURRENT intent overrides its stored direction in the
consensus tally — the function takes ``this_direction`` as the bot's
expected post-entry direction. This avoids stale-state races where a bot
just exited a trade but the entry path is firing the next entry before
the position-close handler has republished direction=0.
"""

import logging

from src.data.database import Database

logger = logging.getLogger(__name__)

# Multiplier schedule from project_consensus_sizing_designed memory. Indexed
# by |consensus| where consensus is the sum of bot directions including the
# entering bot's expected direction.
SIZE_MULTIPLIERS = {
    3: 1.00,  # unanimous direction agreement
    2: 0.85,
    1: 0.65,  # lonely entry — only this bot agreeing
    0: 0.50,  # active dissent / fully ambiguous
}

ALL_PROVIDERS = ("mt5", "mt5_btc", "mt5_forex")


def read_direction(db: Database, provider: str) -> int:
    """Read a bot's last-published direction from the kv store.

    Returns 0 (flat) if the key is missing or the stored value cannot be
    parsed as an integer. The flat default is deliberate: a bot that
    hasn't published a direction contributes no opinion to consensus.

    Args:
        db: Database with the state kv table.
        provider: One of "mt5" (equity), "mt5_btc" (BTC), "mt5_forex"
            (forex).
    """
    raw = db.get_state(f"{provider}:direction")
    if raw is None or raw == "":
        return 0
    try:
        val = int(raw)
    except (ValueError, TypeError):
        logger.warning(
            "consensus_sizing: corrupt direction state for %s: %r — "
            "treating as flat", provider, raw,
        )
        return 0
    # Clamp to expected range. Equity may be -1, others 0 or +1.
    return max(-1, min(1, val))


def publish_direction(db: Database, provider: str, direction: int) -> None:
    """Publish a bot's current direction to the kv store.

    Called by each bot's runner after every signal evaluation. Idempotent.
    """
    if direction not in (-1, 0, 1):
        direction = max(-1, min(1, int(direction)))
    db.set_state(f"{provider}:direction", str(direction))


def compute_consensus_multiplier(
    db: Database,
    this_provider: str,
    this_direction: int,
    enabled: bool = True,
) -> float:
    """Compute the size multiplier for a new entry from ``this_provider``.

    Consensus = sum of all 3 bots' directions, where ``this_direction``
    replaces ``this_provider``'s stored value in the tally. The multiplier
    is looked up by |consensus|:

        |c|=3 → 1.00x   (unanimous: full size)
        |c|=2 → 0.85x   (one bot dissenting/flat)
        |c|=1 → 0.65x   (lonely entry)
        |c|=0 → 0.50x   (active dissent / ambiguous)

    Args:
        db: Database for reading other bots' directions.
        this_provider: The provider of the bot calling this function.
        this_direction: The bot's intended direction for the new entry
            (typically +1 for a long entry; -1 for a hypothetical short).
        enabled: When False, returns 1.0 (no scaling) — used by the
            entry path when the feature flag is off so callers don't
            need to branch on it.

    Returns:
        Multiplier in (0, 1] to apply to the entry's size_pct.
    """
    if not enabled:
        return 1.00

    consensus = 0
    for provider in ALL_PROVIDERS:
        if provider == this_provider:
            consensus += int(this_direction)
        else:
            consensus += read_direction(db, provider)

    mult = SIZE_MULTIPLIERS.get(abs(consensus), 0.50)
    # Defensive clamp: never above 1.0, never below the schedule's floor.
    return max(0.50, min(1.00, mult))
