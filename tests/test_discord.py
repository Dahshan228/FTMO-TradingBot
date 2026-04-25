from __future__ import annotations

"""Tests for src/broker/discord.py."""

from unittest.mock import patch, MagicMock

import pytest

from src.broker.discord import DiscordNotifier


class TestDiscordDisabled:
    def test_no_webhook_is_noop(self):
        notifier = DiscordNotifier(webhook_url=None)
        notifier.send_trade({"side": "long", "entry_price": 450.0, "size": 10, "reason": "signal_long"})
        notifier.send_error("something broke")
        notifier.send_daily_summary({"total_pnl": 0.01, "trades": 3})
        notifier.send_startup("paper")
        notifier.send_shutdown("user request")


class TestDiscordSending:
    """Notifications are queued and posted from a daemon thread so the bar
    handler is never blocked by webhook latency. Tests use wait_for_drain()
    to synchronize with the worker before asserting on requests.post."""

    @patch("src.broker.discord.requests.post")
    def test_send_trade_calls_webhook(self, mock_post):
        mock_post.return_value = MagicMock(status_code=204)
        notifier = DiscordNotifier(webhook_url="https://discord.com/api/webhooks/test")
        notifier.send_trade({
            "side": "long",
            "entry_price": 450.0,
            "exit_price": 455.0,
            "size": 10,
            "pnl": 0.011,
            "exit_reason": "take_profit",
        })
        assert notifier.wait_for_drain(timeout=2.0)
        mock_post.assert_called_once()
        call_kwargs = mock_post.call_args
        assert "json" in call_kwargs.kwargs or len(call_kwargs.args) > 0

    @patch("src.broker.discord.requests.post")
    def test_send_error_calls_webhook(self, mock_post):
        mock_post.return_value = MagicMock(status_code=204)
        notifier = DiscordNotifier(webhook_url="https://discord.com/api/webhooks/test")
        notifier.send_error("Connection lost to Alpaca", context="live_loop")
        assert notifier.wait_for_drain(timeout=2.0)
        mock_post.assert_called_once()

    @patch("src.broker.discord.requests.post")
    def test_send_daily_summary(self, mock_post):
        mock_post.return_value = MagicMock(status_code=204)
        notifier = DiscordNotifier(webhook_url="https://discord.com/api/webhooks/test")
        notifier.send_daily_summary({
            "total_pnl": 0.015,
            "num_trades": 4,
            "win_rate": 0.75,
            "equity": 101_500.0,
        })
        assert notifier.wait_for_drain(timeout=2.0)
        mock_post.assert_called_once()

    @patch("src.broker.discord.requests.post")
    def test_webhook_failure_does_not_raise(self, mock_post):
        mock_post.side_effect = Exception("network error")
        notifier = DiscordNotifier(webhook_url="https://discord.com/api/webhooks/test")
        notifier.send_trade({"side": "long", "entry_price": 450.0, "size": 10})
        # Drain to confirm the worker handled the exception cleanly.
        notifier.wait_for_drain(timeout=2.0)

    @patch("src.broker.discord.requests.post")
    def test_send_startup(self, mock_post):
        mock_post.return_value = MagicMock(status_code=204)
        notifier = DiscordNotifier(webhook_url="https://discord.com/api/webhooks/test")
        notifier.send_startup("paper")
        assert notifier.wait_for_drain(timeout=2.0)
        mock_post.assert_called_once()

    @patch("src.broker.discord.requests.post")
    def test_send_shutdown(self, mock_post):
        mock_post.return_value = MagicMock(status_code=204)
        notifier = DiscordNotifier(webhook_url="https://discord.com/api/webhooks/test")
        notifier.send_shutdown("SIGINT received")
        assert notifier.wait_for_drain(timeout=2.0)
        mock_post.assert_called_once()

    @patch("src.broker.discord.requests.post")
    def test_rate_limit_429_logs_warning_no_exception(self, mock_post, caplog):
        """HTTP 429 from Discord must log a warning and not raise."""
        import logging
        mock_post.return_value = MagicMock(status_code=429, text="rate limited")
        notifier = DiscordNotifier(webhook_url="https://discord.com/api/webhooks/test")
        with caplog.at_level(logging.WARNING, logger="src.broker.discord"):
            notifier.send_error("something happened")  # must not raise
            notifier.wait_for_drain(timeout=2.0)
        assert any("429" in r.message for r in caplog.records), (
            "Expected a warning log mentioning HTTP 429"
        )

    @patch("src.broker.discord.requests.post")
    def test_400_bad_request_logs_warning_no_exception(self, mock_post, caplog):
        """HTTP 400 from Discord must log a warning and not raise."""
        import logging
        mock_post.return_value = MagicMock(status_code=400, text="bad request")
        notifier = DiscordNotifier(webhook_url="https://discord.com/api/webhooks/test")
        with caplog.at_level(logging.WARNING, logger="src.broker.discord"):
            notifier.send_startup("paper")
            notifier.wait_for_drain(timeout=2.0)
        assert any("400" in r.message for r in caplog.records)
