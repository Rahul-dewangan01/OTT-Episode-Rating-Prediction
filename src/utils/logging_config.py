"""
Centralised logging configuration for the OTT Episode Rating project.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional

import yaml


_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "config.yaml"


def _load_log_config() -> dict:
    try:
        with open(_CONFIG_PATH) as f:
            cfg = yaml.safe_load(f)
        return cfg.get("logging", {})
    except Exception:
        return {}


def get_logger(name: str, log_file: Optional[Path] = None) -> logging.Logger:
    """Return a configured logger.

    Parameters
    ----------
    name:
        Module name, typically ``__name__``.
    log_file:
        Optional path to write log output to disk as well.
    """
    log_cfg = _load_log_config()
    level_str = log_cfg.get("level", "INFO")
    fmt = log_cfg.get(
        "format",
        "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    )
    level = getattr(logging, level_str.upper(), logging.INFO)

    logger = logging.getLogger(name)
    if logger.handlers:  # avoid duplicate handlers on re-import
        return logger

    logger.setLevel(level)
    formatter = logging.Formatter(fmt)

    # Console handler
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(level)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # Optional file handler
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    logger.propagate = False
    return logger
