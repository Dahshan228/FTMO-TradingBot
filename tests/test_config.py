import os
import tempfile
from pathlib import Path

import pytest


def test_load_config_returns_dict():
    from src.config import load_config
    config = load_config()
    assert isinstance(config, dict)
    assert "broker" in config
    assert "model" in config
    assert "execution" in config
    assert "risk" in config


def test_config_has_expected_values():
    from src.config import load_config
    config = load_config()
    assert config["broker"]["alpaca"]["symbol"] == "SPY"
    # model.type was removed from settings.yaml as dead config — LightGBM is
    # hardcoded in src/model. Replaced with a check that the model section
    # at least exists and has the model_path field readers expect.
    assert "model" in config
    assert "path" in config["model"]
    # Sized to full Kelly for FTMO funded viability (was 0.10 tenth-Kelly).
    assert config["execution"]["kelly_fraction"] == 1.00
    assert config["risk"]["kill_switch_pct"] == 0.06


def test_config_loads_custom_path():
    from src.config import load_config

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write("broker:\n  provider: alpaca\n  alpaca:\n    symbol: QQQ\n    timeframe: 15Min\n    base_url: https://paper-api.alpaca.markets\n")
        f.flush()
        config = load_config(f.name)
        assert config["broker"]["alpaca"]["symbol"] == "QQQ"
    os.unlink(f.name)


def test_get_env_returns_env_var(monkeypatch):
    from src.config import get_env
    monkeypatch.setenv("TEST_KEY_12345", "test_value")
    assert get_env("TEST_KEY_12345") == "test_value"


def test_get_env_raises_on_missing():
    from src.config import get_env
    with pytest.raises(EnvironmentError):
        get_env("DEFINITELY_NOT_SET_EVER_12345")
