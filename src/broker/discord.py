from __future__ import annotations

"""Discord webhook notifications — fire-and-forget, never blocks trading."""

import logging

import requests

logger = logging.getLogger(__name__)


class DiscordNotifier:
    """Sends formatted alerts to a Discord channel via webhook."""

    _TIMEOUT = 5

    def __init__(self, webhook_url: str | None) -> None:
        self._url = webhook_url

    def send_trade(self, trade: dict) -> None:
        if trade.get("exit_price") is not None:
            pnl = trade.get("pnl", 0)
            pnl_pct = f"{pnl:+.2%}"
            color = 0x00FF00 if pnl > 0 else 0xFF0000
            title = f"Trade Closed — {trade.get('exit_reason', 'unknown')}"
            desc = (
                f"**Side:** {trade.get('side', '?')}\n"
                f"**Entry:** ${trade.get('entry_price', 0):.2f}\n"
                f"**Exit:** ${trade['exit_price']:.2f}\n"
                f"**Size:** {trade.get('size', 0)}\n"
                f"**P&L:** {pnl_pct}"
            )
        else:
            color = 0x3498DB
            title = f"Trade Opened — {trade.get('reason', 'unknown')}"
            desc = (
                f"**Side:** {trade.get('side', '?')}\n"
                f"**Entry:** ${trade.get('entry_price', 0):.2f}\n"
                f"**Size:** {trade.get('size', 0)}"
            )
        self._send_embed(title, desc, color)

    def send_error(self, error: str, context: str = "") -> None:
        title = "Error"
        desc = f"**Context:** {context}\n**Error:** {error}" if context else f"**Error:** {error}"
        self._send_embed(title, desc, 0xFF0000)

    def send_daily_summary(self, stats: dict) -> None:
        pnl = stats.get("total_pnl", 0)
        color = 0x00FF00 if pnl >= 0 else 0xFF0000
        lines = [
            f"**P&L:** {pnl:+.2%}",
            f"**Trades:** {stats.get('num_trades', 0)}",
            f"**Win Rate:** {stats.get('win_rate', 0):.0%}",
            f"**Equity:** ${stats.get('equity', 0):,.2f}",
        ]
        if "mean_entry_slippage_bps" in stats:
            lines.append(
                f"**Entry slip:** avg {stats['mean_entry_slippage_bps']:+.1f} bps / "
                f"max {stats.get('max_entry_slippage_bps', 0):+.1f} bps"
            )
        if "mean_exit_slippage_bps" in stats:
            lines.append(f"**Exit slip:** avg {stats['mean_exit_slippage_bps']:+.1f} bps")
        self._send_embed("Daily Summary", "\n".join(lines), color)

    def send_startup(self, mode: str) -> None:
        self._send_embed("Bot Started", f"**Mode:** {mode}", 0x3498DB)

    def send_shutdown(self, reason: str) -> None:
        self._send_embed("Bot Stopped", f"**Reason:** {reason}", 0xFFA500)

    def _send_embed(self, title: str, description: str, color: int) -> None:
        if self._url is None:
            return
        payload = {
            "embeds": [
                {
                    "title": title,
                    "description": description,
                    "color": color,
                }
            ]
        }
        try:
            response = requests.post(self._url, json=payload, timeout=self._TIMEOUT)
            if not (200 <= response.status_code < 300):
                logger.warning(
                    f"Discord notification returned HTTP {response.status_code}: {response.text[:200]}"
                )
        except Exception as e:
            logger.warning(f"Discord notification failed: {e}")
