from __future__ import annotations

"""Discord webhook notifications — fire-and-forget, never blocks trading."""

import logging
import queue
import threading

import requests

logger = logging.getLogger(__name__)


class DiscordNotifier:
    """Sends formatted alerts to a Discord channel via webhook.

    All sends go through a bounded queue + daemon worker so the bar handler
    never waits on requests.post. Without this, a Discord outage / 429 rate
    limit / Cloudflare throttle blocks the trading thread for up to TIMEOUT
    seconds per alert — and entries fire two alerts (open + close), so a
    single round-trip can stall the loop for ~10s during a webhook outage.
    """

    _TIMEOUT = 5
    # Bounded queue prevents unbounded memory growth during a sustained
    # outage. 200 items is ~1 trading day of alerts at sane rates; if we
    # ever exceed it we drop newest (back-pressure) and log a warning so
    # the dashboard surfaces the saturation.
    _QUEUE_MAX = 200

    def __init__(self, webhook_url: str | None) -> None:
        self._url = webhook_url
        self._queue: queue.Queue[dict | None] = queue.Queue(maxsize=self._QUEUE_MAX)
        self._worker: threading.Thread | None = None
        if webhook_url:
            self._worker = threading.Thread(
                target=self._run_worker, name="discord-notifier", daemon=True
            )
            self._worker.start()

    def send_trade(self, trade: dict) -> None:
        bot = trade.get("bot", "Equity")
        # Forex prices are quote ratios (1.10500), not dollar amounts. Use 5
        # decimals and drop the "$" prefix for forex; equity / BTC keep the
        # "$" + 2 decimals format.
        is_forex = bot == "FOREX"
        currency = "" if is_forex else "$"
        decimals = 5 if is_forex else 2

        symbol = trade.get("symbol")
        symbol_line = f"\n**Symbol:** {symbol}" if symbol else ""

        prefix = f"[{bot}] "
        if trade.get("exit_price") is not None:
            pnl = trade.get("pnl", 0)
            pnl_pct = f"{pnl:+.2%}"
            color = 0x00FF00 if pnl > 0 else 0xFF0000
            title = f"{prefix}Trade Closed — {trade.get('exit_reason', 'unknown')}"
            desc = (
                f"**Side:** {trade.get('side', '?')}{symbol_line}\n"
                f"**Entry:** {currency}{trade.get('entry_price', 0):.{decimals}f}\n"
                f"**Exit:** {currency}{trade['exit_price']:.{decimals}f}\n"
                f"**Size:** {trade.get('size', 0)}\n"
                f"**P&L:** {pnl_pct}"
            )
        else:
            color = 0x3498DB
            title = f"{prefix}Trade Opened — {trade.get('reason', 'unknown')}"
            desc = (
                f"**Side:** {trade.get('side', '?')}{symbol_line}\n"
                f"**Entry:** {currency}{trade.get('entry_price', 0):.{decimals}f}\n"
                f"**Size:** {trade.get('size', 0)}"
            )
        self._enqueue_embed(title, desc, color)

    def send_error(self, error: str, context: str = "") -> None:
        title = "Error"
        desc = f"**Context:** {context}\n**Error:** {error}" if context else f"**Error:** {error}"
        self._enqueue_embed(title, desc, 0xFF0000)

    def send_weekly_summary(self, stats: dict) -> None:
        pnl = stats.get("total_pnl", 0)
        color = 0x00FF00 if pnl >= 0 else 0xFF0000
        lines = [
            f"**P&L (7d):** {pnl:+.2%}",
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
        self._enqueue_embed("Weekly Summary", "\n".join(lines), color)

    def send_startup(self, mode: str) -> None:
        self._enqueue_embed("Bot Started", f"**Mode:** {mode}", 0x3498DB)

    def send_shutdown(self, reason: str) -> None:
        self._enqueue_embed("Bot Stopped", f"**Reason:** {reason}", 0xFFA500)

    def _enqueue_embed(self, title: str, description: str, color: int) -> None:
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
            self._queue.put_nowait(payload)
        except queue.Full:
            # Drop newest under sustained outage rather than blocking the
            # caller — losing a trade alert is far better than stalling
            # decision logic for seconds.
            logger.warning(
                "Discord notification queue full (%d items); dropping alert: %s",
                self._QUEUE_MAX, title
            )

    def _run_worker(self) -> None:
        """Daemon worker — drains the queue and POSTs synchronously here.

        Synchronous I/O is fine because this thread isn't on the trading
        path. Failures log type-only (no URL) so an exception repr that
        included the request URL can't leak the webhook secret.

        Calls ``task_done()`` after every payload so tests (or future shutdown
        logic) can ``self._queue.join()`` to wait for in-flight notifications
        to complete before asserting.
        """
        while True:
            try:
                payload = self._queue.get()
            except Exception:
                continue
            try:
                if payload is None:
                    # Poison pill — used in tests; daemon thread never exits
                    # in production.
                    return
                try:
                    response = requests.post(self._url, json=payload, timeout=self._TIMEOUT)
                    if not (200 <= response.status_code < 300):
                        logger.warning(
                            f"Discord notification returned HTTP {response.status_code}: "
                            f"{response.text[:200]}"
                        )
                except Exception as e:
                    # Log type only — request exceptions can include the full
                    # URL (with the webhook secret) in their repr.
                    logger.warning(f"Discord notification failed: {type(e).__name__}")
            finally:
                self._queue.task_done()

    def wait_for_drain(self, timeout: float = 5.0) -> bool:
        """Block until the notification queue is empty or ``timeout`` elapses.

        Returns True if the queue drained, False on timeout. Used by tests to
        synchronize with the daemon worker without race conditions; production
        callers should never need this since the daemon runs forever.
        """
        import time as _time
        deadline = _time.monotonic() + timeout
        while not self._queue.empty():
            if _time.monotonic() >= deadline:
                return False
            _time.sleep(0.01)
        # Brief grace period for the in-flight task to finish processing.
        _time.sleep(0.05)
        return True
