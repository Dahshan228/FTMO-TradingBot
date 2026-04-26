from __future__ import annotations

"""Unified trading-mode taxonomy.

The bot supports two brokers (Alpaca, MT5) and several modes per broker.
This module centralizes mode detection so logs, Discord notifications,
the dashboard, and startup safety prompts all agree on the active mode.

Real-money modes (alpaca-live, mt5-funded) trigger an explicit
confirmation requirement at startup -- never silently launch with real
capital at risk.
"""


_MT5_MODE_DISPLAY = {
    "demo": "FTMO DEMO",
    "challenge": "FTMO CHALLENGE",
    "funded": "FTMO FUNDED",
}

_REAL_MONEY = {("alpaca", "live"), ("mt5", "funded")}


def get_trading_mode(config: dict) -> tuple[str, bool]:
    """Return (display_name, is_real_money) for the active broker config.

    display_name: human-friendly mode label, used in logs / Discord / dashboard.
    is_real_money: True when real capital is at stake; main.py uses this to
        gate the startup safety prompt.

    Raises ValueError on unknown provider or unknown mt5.mode value.
    """
    broker_cfg = config["broker"]
    provider = broker_cfg.get("provider", "alpaca")
    if provider == "alpaca":
        mode = (broker_cfg.get("alpaca", {}).get("mode") or "paper").lower()
        if mode not in ("paper", "live"):
            raise ValueError(f"alpaca.mode must be 'paper' or 'live', got {mode!r}")
        return (
            "ALPACA LIVE" if mode == "live" else "ALPACA PAPER",
            (provider, mode) in _REAL_MONEY,
        )
    if provider == "mt5":
        mode = (broker_cfg.get("mt5", {}).get("mode") or "demo").lower()
        if mode not in _MT5_MODE_DISPLAY:
            raise ValueError(
                f"mt5.mode must be one of {list(_MT5_MODE_DISPLAY)}, got {mode!r}"
            )
        return _MT5_MODE_DISPLAY[mode], (provider, mode) in _REAL_MONEY
    raise ValueError(f"Unknown broker.provider: {provider!r}")
