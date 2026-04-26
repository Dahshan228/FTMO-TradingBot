"""get_trading_mode -- provider/mode taxonomy + safety classification."""
from __future__ import annotations

import pytest

from src.broker.mode import get_trading_mode


def _cfg(provider, **provider_extra):
    sub_key = provider
    return {
        "broker": {
            "provider": provider,
            sub_key: provider_extra,
        }
    }


def test_alpaca_default_is_paper():
    name, real = get_trading_mode(_cfg("alpaca"))
    assert name == "ALPACA PAPER"
    assert real is False


def test_alpaca_explicit_paper():
    name, real = get_trading_mode(_cfg("alpaca", mode="paper"))
    assert name == "ALPACA PAPER"
    assert real is False


def test_alpaca_live_flags_real_money():
    name, real = get_trading_mode(_cfg("alpaca", mode="live"))
    assert name == "ALPACA LIVE"
    assert real is True


def test_mt5_default_is_demo():
    name, real = get_trading_mode(_cfg("mt5"))
    assert name == "FTMO DEMO"
    assert real is False


def test_mt5_explicit_demo():
    name, real = get_trading_mode(_cfg("mt5", mode="demo"))
    assert name == "FTMO DEMO"
    assert real is False


def test_mt5_challenge_is_not_real_money():
    """During a Challenge attempt, you trade demo capital evaluated for funding."""
    name, real = get_trading_mode(_cfg("mt5", mode="challenge"))
    assert name == "FTMO CHALLENGE"
    assert real is False


def test_mt5_funded_flags_real_money():
    name, real = get_trading_mode(_cfg("mt5", mode="funded"))
    assert name == "FTMO FUNDED"
    assert real is True


def test_unknown_provider_raises():
    with pytest.raises(ValueError, match="Unknown broker.provider"):
        get_trading_mode({"broker": {"provider": "ibkr"}})


def test_invalid_alpaca_mode_raises():
    with pytest.raises(ValueError, match="alpaca.mode"):
        get_trading_mode(_cfg("alpaca", mode="bogus"))


def test_invalid_mt5_mode_raises():
    with pytest.raises(ValueError, match="mt5.mode"):
        get_trading_mode(_cfg("mt5", mode="bogus"))


def test_case_insensitive():
    name, _ = get_trading_mode(_cfg("alpaca", mode="LIVE"))
    assert name == "ALPACA LIVE"
    name, _ = get_trading_mode(_cfg("mt5", mode="Funded"))
    assert name == "FTMO FUNDED"
