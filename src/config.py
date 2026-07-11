from pathlib import Path
import os

import yaml
from dotenv import load_dotenv

load_dotenv()

_DEFAULT_CONFIG_PATH = Path(__file__).parent.parent / "config" / "settings.yaml"


def _deep_merge(base: dict, override: dict) -> dict:
    """Return ``base`` with ``override`` merged in (override wins).

    Dicts merge key-by-key; scalars and lists replace wholesale — a list
    like ``broker.forex.pairs`` cannot be merged element-wise sanely, so an
    override must restate the full list.
    """
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str | None = None) -> dict:
    """Load YAML config file. Defaults to config/settings.yaml.

    If a sibling ``<name>.local.yaml`` exists (e.g. ``settings.local.yaml``
    next to ``settings.yaml``), it is deep-merged over the base file. The
    local file is gitignored — keep machine- and account-specific values
    (and any private parameter retunes you don't want in the public repo)
    there, restating only the keys that differ.
    """
    config_path = Path(path) if path else _DEFAULT_CONFIG_PATH
    with open(config_path) as f:
        config = yaml.safe_load(f)
    local_path = config_path.with_name(f"{config_path.stem}.local{config_path.suffix}")
    if local_path.exists():
        with open(local_path) as f:
            local = yaml.safe_load(f)
        if local is not None:
            if not isinstance(local, dict):
                raise TypeError(f"{local_path} must contain a YAML mapping")
            config = _deep_merge(config, local)
    return config


def get_env(key: str) -> str:
    """Get required environment variable. Raises if missing."""
    value = os.environ.get(key)
    if value is None:
        raise EnvironmentError(f"Required environment variable {key} is not set")
    return value
