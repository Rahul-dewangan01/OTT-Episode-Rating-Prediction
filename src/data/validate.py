"""
Dataset validation utilities.

Runs schema and integrity checks on the processed episode dataset.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.config_loader import load_config, ROOT
from src.utils.logging_config import get_logger

log = get_logger(__name__)

REQUIRED_COLS = [
    "episode_id",
    "series_id",
    "episode_rating",
    "vote_count",
    "genre_primary",
    "duration_category",
    "rating_category",
    "source",
    "runtime_missing",
]


class ValidationError(Exception):
    pass


def load_processed() -> pd.DataFrame:
    """Load the processed Parquet dataset."""
    cfg = load_config()
    path = ROOT / cfg["data"]["processed_dir"] / cfg["data"]["processed_filename"]
    if not path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {path}\n"
            "Run: python -m src.data.build_dataset"
        )
    return pd.read_parquet(path)


def validate_schema(df: pd.DataFrame) -> list[str]:
    """Check required columns are present."""
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    return [f"Missing column: {c}" for c in missing]


def validate_ratings(df: pd.DataFrame) -> list[str]:
    """Check rating values are in [1, 10]."""
    errors = []
    if "episode_rating" in df.columns:
        out = df["episode_rating"].dropna()
        bad = out[(out < 1) | (out > 10)]
        if len(bad):
            errors.append(f"{len(bad)} ratings outside [1, 10]")
    return errors


def validate_votes(df: pd.DataFrame) -> list[str]:
    """Check vote counts are positive."""
    errors = []
    if "vote_count" in df.columns:
        bad = df[df["vote_count"] < 1]
        if len(bad):
            errors.append(f"{len(bad)} rows with vote_count < 1")
    return errors


def validate_no_duplicates(df: pd.DataFrame) -> list[str]:
    """Check no duplicate episode_ids."""
    if "episode_id" in df.columns:
        dups = df["episode_id"].duplicated().sum()
        if dups:
            return [f"{dups} duplicate episode_id values"]
    return []


def validate_target_not_in_features(df: pd.DataFrame) -> list[str]:
    """Check rating_category does not trivially encode episode_rating."""
    errors = []
    if {"episode_rating", "rating_category"}.issubset(df.columns):
        # They CAN co-exist in the dataframe; this just verifies the mapping is correct
        cfg = load_config()
        low_max = cfg["features"]["rating_bins"]["low_max"]
        high_min = cfg["features"]["rating_bins"]["high_min"]
        sub = df[["episode_rating", "rating_category"]].dropna()
        # Low category must have rating < low_max
        low = sub[sub["rating_category"] == "Low"]
        if (low["episode_rating"] >= low_max).any():
            errors.append("'Low' rating category contains episodes with rating >= low_max")
        # Highly Rated must have rating >= high_min
        high = sub[sub["rating_category"] == "Highly Rated"]
        if (high["episode_rating"] < high_min).any():
            errors.append("'Highly Rated' category contains episodes with rating < high_min")
    return errors


def validate_runtimes(df: pd.DataFrame) -> list[str]:
    """Check runtimes are within configured bounds (for non-missing rows)."""
    cfg = load_config()
    min_rt = cfg["data"]["min_runtime"]
    max_rt = cfg["data"]["max_runtime"]
    errors = []
    if "episode_runtime_minutes" in df.columns:
        rt = df["episode_runtime_minutes"].dropna()
        bad = rt[(rt < min_rt) | (rt > max_rt)]
        if len(bad):
            errors.append(f"{len(bad)} runtimes outside [{min_rt}, {max_rt}] minutes")
    return errors


def run_all_validations(df: pd.DataFrame, raise_on_error: bool = True) -> dict[str, list[str]]:
    """Run all validation checks and return results."""
    results = {
        "schema": validate_schema(df),
        "ratings": validate_ratings(df),
        "votes": validate_votes(df),
        "duplicates": validate_no_duplicates(df),
        "target_integrity": validate_target_not_in_features(df),
        "runtimes": validate_runtimes(df),
    }
    all_errors = [e for errs in results.values() for e in errs]
    if all_errors:
        msg = "Dataset validation failed:\n" + "\n".join(f"  - {e}" for e in all_errors)
        log.error(msg)
        if raise_on_error:
            raise ValidationError(msg)
    else:
        log.info("All dataset validations passed. (%d rows)", len(df))
    return results


if __name__ == "__main__":
    df = load_processed()
    run_all_validations(df)
