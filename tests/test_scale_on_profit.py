from __future__ import annotations

"""Tests for the scale-on-profit pure helpers.

The runner-level integration tests (combined-exposure gate, broker order
submission, persistence) live with each bot's runner test file. These
exercise only the pure trigger / sizing / stop-price functions.
"""

import pytest

from src.execution.scale_on_profit import (
    addon_break_even_stop,
    addon_size_pct,
    should_trigger_addon,
)


class TestShouldTriggerAddon:
    def test_long_at_threshold_returns_true(self):
        # entry=100, ATR=2, threshold=1.0 → profit=2 → triggers at price 102
        assert should_trigger_addon("long", 100.0, 102.0, 2.0, 1.0) is True

    def test_long_above_threshold_returns_true(self):
        assert should_trigger_addon("long", 100.0, 105.0, 2.0, 1.0) is True

    def test_long_below_threshold_returns_false(self):
        # profit=1.5 < 2.0 (threshold)
        assert should_trigger_addon("long", 100.0, 101.5, 2.0, 1.0) is False

    def test_long_below_entry_returns_false(self):
        # losing trade — never trigger
        assert should_trigger_addon("long", 100.0, 98.0, 2.0, 1.0) is False

    def test_long_exactly_at_entry_returns_false(self):
        # zero profit — needs to clear threshold
        assert should_trigger_addon("long", 100.0, 100.0, 2.0, 1.0) is False

    def test_short_in_profit_triggers(self):
        # short entry=100, current=98, ATR=2 → profit=2 → triggers
        assert should_trigger_addon("short", 100.0, 98.0, 2.0, 1.0) is True

    def test_short_above_entry_returns_false(self):
        # short losing trade
        assert should_trigger_addon("short", 100.0, 102.0, 2.0, 1.0) is False

    def test_short_in_small_profit_returns_false(self):
        # short profit=1 < 2 (threshold)
        assert should_trigger_addon("short", 100.0, 99.0, 2.0, 1.0) is False

    def test_threshold_half_atr(self):
        # threshold=0.5 → triggers at price 101 (half of 2.0 ATR)
        assert should_trigger_addon("long", 100.0, 101.0, 2.0, 0.5) is True
        assert should_trigger_addon("long", 100.0, 100.5, 2.0, 0.5) is False

    def test_threshold_two_atr(self):
        # threshold=2.0 → needs profit of 4.0 for entry=100 ATR=2
        assert should_trigger_addon("long", 100.0, 104.0, 2.0, 2.0) is True
        assert should_trigger_addon("long", 100.0, 103.0, 2.0, 2.0) is False

    def test_zero_atr_returns_false(self):
        # degenerate ATR: never trigger
        assert should_trigger_addon("long", 100.0, 200.0, 0.0, 1.0) is False

    def test_negative_atr_returns_false(self):
        assert should_trigger_addon("long", 100.0, 200.0, -1.0, 1.0) is False

    def test_zero_threshold_returns_false(self):
        # zero threshold would trigger every winning bar — guard against it
        assert should_trigger_addon("long", 100.0, 105.0, 2.0, 0.0) is False

    def test_negative_threshold_returns_false(self):
        assert should_trigger_addon("long", 100.0, 105.0, 2.0, -1.0) is False

    def test_zero_entry_price_returns_false(self):
        assert should_trigger_addon("long", 0.0, 100.0, 2.0, 1.0) is False

    def test_zero_current_price_returns_false(self):
        assert should_trigger_addon("long", 100.0, 0.0, 2.0, 1.0) is False

    def test_unknown_side_returns_false(self):
        # defensive: anything other than "long" / "short" is rejected
        assert should_trigger_addon("flat", 100.0, 200.0, 2.0, 1.0) is False
        assert should_trigger_addon("", 100.0, 200.0, 2.0, 1.0) is False


class TestAddonSizePct:
    def test_btc_default_size_50pct_addon(self):
        # BTC bot is 15% per trade; default 0.5 add-on → 7.5% of equity
        assert addon_size_pct(0.15, 0.5) == pytest.approx(0.075)

    def test_forex_size_50pct_addon(self):
        # forex pairs are 10% each; 0.5 add-on → 5% of equity per pair
        assert addon_size_pct(0.10, 0.5) == pytest.approx(0.05)

    def test_aggressive_75pct_addon(self):
        # the aggressive variant from the research
        assert addon_size_pct(0.15, 0.75) == pytest.approx(0.1125)

    def test_zero_original_size(self):
        assert addon_size_pct(0.0, 0.5) == 0.0

    def test_zero_addon_fraction(self):
        # disabling via config: setting fraction to 0 produces no addon
        assert addon_size_pct(0.15, 0.0) == 0.0

    def test_negative_inputs(self):
        assert addon_size_pct(-0.10, 0.5) == 0.0
        assert addon_size_pct(0.10, -0.5) == 0.0


class TestAddonBreakEvenStop:
    def test_long_break_even_at_entry(self):
        assert addon_break_even_stop("long", 50_000.0) == 50_000.0

    def test_short_break_even_at_entry(self):
        assert addon_break_even_stop("short", 50_000.0) == 50_000.0

    def test_low_price(self):
        # forex pairs trade at fractional prices
        assert addon_break_even_stop("long", 1.2345) == 1.2345
