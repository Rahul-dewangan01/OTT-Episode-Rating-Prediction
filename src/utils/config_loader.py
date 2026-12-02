"""
Load project configuration from config/config.yaml.
"""
from __future__ import annotations

from pathlib import Path
from functools import lru_cache

import yaml

_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_PATH = _ROOT / "config" / "config.yaml"


@lru_cache(maxsize=1)
def load_config() -> dict:
    """Load and cache the project configuration YAML."""
    with open(_CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def get(key_path: str, default=None):
    """Dot-separated key path getter, e.g. 'models.test_size'."""
    cfg = load_config()
    keys = key_path.split(".")
    val = cfg
    for k in keys:
        if not isinstance(val, dict):
            return default
        val = val.get(k, default)
        if val is None:
            return default
    return val


ROOT = _ROOT
