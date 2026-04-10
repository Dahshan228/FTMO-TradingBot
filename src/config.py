from pathlib import Path
import os

import yaml
from dotenv import load_dotenv

load_dotenv()

_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config" / "settings.yaml"


def load_config(path: str | None = None) -> dict:
    """Load YAML config file. Defaults to config/settings.yaml."""
    config_path = Path(path) if path else _DEFAULT_CONFIG_PATH
    with open(config_path) as f:
        return yaml.safe_load(f)


def get_env(key: str) -> str:
    """Get required environment variable. Raises if missing."""
    value = os.environ.get(key)
    if value is None:
        raise EnvironmentError(f"Required environment variable {key} is not set")
    return value
