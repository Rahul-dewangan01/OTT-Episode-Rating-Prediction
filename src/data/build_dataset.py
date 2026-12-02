"""
Build the cleaned, analysis-ready episode-level dataset from IMDb files.

Usage (from project root)::

    python -m src.data.build_dataset
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.config_loader import load_config, ROOT
from src.utils.logging_config import get_logger

log = get_logger(__name__)

NULL_MARKER = r"\N"
CHUNK_SIZE = 200_000


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _raw(filename: str) -> Path:
    cfg = load_config()
    return ROOT / cfg["data"]["raw_dir"] / filename


def _read_tsv_chunked(
    path: Path,
    usecols: list[str],
    dtype: dict | None = None,
) -> pd.DataFrame:
    """Read a large TSV.GZ file in chunks, replacing '\\N' with NaN."""
    log.info("Reading %s ...", path.name)
    chunks: list[pd.DataFrame] = []
    reader = pd.read_csv(
        path,
        sep="\t",
        usecols=usecols,
        dtype=dtype or str,
        na_values=[NULL_MARKER],
        keep_default_na=False,
        chunksize=CHUNK_SIZE,
        low_memory=False,
    )
    for chunk in reader:
        chunks.append(chunk)
    df = pd.concat(chunks, ignore_index=True)
    log.info("  -> %d rows loaded from %s", len(df), path.name)
    return df


# ---------------------------------------------------------------------------
# Stage 1: Load raw tables
# ---------------------------------------------------------------------------

def load_episodes() -> pd.DataFrame:
    """Load title.episode: episode <-> series mapping + season/episode numbers."""
    cfg = load_config()
    path = _raw(cfg["data"]["files"]["episode"])
    df = _read_tsv_chunked(
        path,
        usecols=["tconst", "parentTconst", "seasonNumber", "episodeNumber"],
    )
    df = df.rename(
        columns={
            "tconst": "episode_id",
            "parentTconst": "series_id",
            "seasonNumber": "season_number",
            "episodeNumber": "episode_number",
        }
    )
    df["season_number"] = pd.to_numeric(df["season_number"], errors="coerce")
    df["episode_number"] = pd.to_numeric(df["episode_number"], errors="coerce")
    # Filter out rows without valid episode/series IDs
    before = len(df)
    df = df.dropna(subset=["episode_id", "series_id"])
    log.info("  Episodes after dropping null IDs: %d (removed %d)", len(df), before - len(df))
    return df


def load_basics() -> pd.DataFrame:
    """Load title.basics for both episodes and series."""
    cfg = load_config()
    path = _raw(cfg["data"]["files"]["basics"])
    df = _read_tsv_chunked(
        path,
        usecols=[
            "tconst",
            "titleType",
            "primaryTitle",
            "startYear",
            "runtimeMinutes",
            "genres",
        ],
    )
    df["startYear"] = pd.to_numeric(df["startYear"], errors="coerce")
    df["runtimeMinutes"] = pd.to_numeric(df["runtimeMinutes"], errors="coerce")
    return df


def load_ratings() -> pd.DataFrame:
    """Load title.ratings."""
    cfg = load_config()
    path = _raw(cfg["data"]["files"]["ratings"])
    df = _read_tsv_chunked(
        path,
        usecols=["tconst", "averageRating", "numVotes"],
    )
    df["averageRating"] = pd.to_numeric(df["averageRating"], errors="coerce")
    df["numVotes"] = pd.to_numeric(df["numVotes"], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# Stage 2: Join
# ---------------------------------------------------------------------------

def build_raw_episodes(
    episodes: pd.DataFrame,
    basics: pd.DataFrame,
    ratings: pd.DataFrame,
) -> pd.DataFrame:
    """Join the three tables into a single episode-level DataFrame."""
    log.info("Joining tables...")

    # Episode basics (title type = tvEpisode)
    ep_basics = basics[basics["titleType"] == "tvEpisode"].copy()
    ep_basics = ep_basics.rename(
        columns={
            "tconst": "episode_id",
            "primaryTitle": "episode_title",
            "startYear": "episode_release_year",
            "runtimeMinutes": "episode_runtime_minutes",
            "genres": "genres",
        }
    ).drop(columns=["titleType"])
    log.info("  tvEpisode rows in basics: %d", len(ep_basics))

    # Series basics
    series_basics = basics[
        basics["titleType"].isin(["tvSeries", "tvMiniSeries"])
    ].copy()
    series_basics = series_basics.rename(
        columns={
            "tconst": "series_id",
            "primaryTitle": "series_title",
            "startYear": "series_start_year",
        }
    )[["series_id", "series_title", "series_start_year"]]
    log.info("  TV series rows in basics: %d", len(series_basics))

    # Join: episodes <-> episode_basics
    df = episodes.merge(ep_basics, on="episode_id", how="inner")
    log.info("  After joining episode table with episode basics: %d rows", len(df))

    # Join: <-> series_basics
    df = df.merge(series_basics, on="series_id", how="left")
    log.info("  After joining series metadata: %d rows", len(df))

    # Join: <-> ratings
    ep_ratings = ratings.rename(
        columns={
            "tconst": "episode_id",
            "averageRating": "episode_rating",
            "numVotes": "vote_count",
        }
    )
    df = df.merge(ep_ratings, on="episode_id", how="inner")
    log.info("  After joining ratings (inner): %d rows", len(df))

    return df


# ---------------------------------------------------------------------------
# Stage 3: Clean
# ---------------------------------------------------------------------------

def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Apply cleaning rules and feature engineering."""
    cfg = load_config()
    min_votes = cfg["data"]["min_votes"]
    min_runtime = cfg["data"]["min_runtime"]
    max_runtime = cfg["data"]["max_runtime"]
    short_max = cfg["features"]["runtime_bins"]["short_max"]
    medium_max = cfg["features"]["runtime_bins"]["medium_max"]
    low_max = cfg["features"]["rating_bins"]["low_max"]
    high_min = cfg["features"]["rating_bins"]["high_min"]

    exclusions: list[tuple[str, int]] = []
    n0 = len(df)

    # Validate ratings
    mask = df["episode_rating"].between(1.0, 10.0, inclusive="both")
    removed = (~mask).sum()
    if removed:
        exclusions.append(("invalid_rating", int(removed)))
        log.info("  Removing %d rows with rating outside [1, 10]", removed)
    df = df[mask].copy()

    # Minimum vote filter
    mask = df["vote_count"] >= min_votes
    removed = (~mask).sum()
    exclusions.append((f"votes_lt_{min_votes}", int(removed)))
    log.info("  Removing %d rows with fewer than %d votes", removed, min_votes)
    df = df[mask].copy()

    # Runtime missing indicator BEFORE filtering
    df["runtime_missing"] = df["episode_runtime_minutes"].isna()

    # Runtime bounds (only filter rows where runtime IS present)
    has_runtime = df["episode_runtime_minutes"].notna()
    bad_runtime = has_runtime & ~df["episode_runtime_minutes"].between(
        min_runtime, max_runtime, inclusive="both"
    )
    removed = bad_runtime.sum()
    if removed:
        exclusions.append(("runtime_out_of_bounds", int(removed)))
        log.info("  Removing %d rows with runtime outside [%d, %d]", removed, min_runtime, max_runtime)
    df = df[~bad_runtime].copy()

    # Duplicates
    before = len(df)
    df = df.drop_duplicates(subset=["episode_id"])
    removed = before - len(df)
    if removed:
        exclusions.append(("duplicate_episode_id", int(removed)))
        log.info("  Removing %d duplicate episode_id rows", removed)

    # Genre processing
    df["genres"] = df["genres"].fillna("").str.strip()
    df["genre_primary"] = df["genres"].str.split(",").str[0].str.strip()
    df["genre_primary"] = df["genre_primary"].replace("", "Unknown")
    # Standardise IMDb comma separator to pipe for storage
    df["genres"] = df["genres"].str.replace(",", "|", regex=False)

    # Duration categories
    def _dur_cat(rt):
        if pd.isna(rt):
            return "Unknown"
        if rt < short_max:
            return "Short"
        if rt <= medium_max:
            return "Medium"
        return "Long"

    df["duration_category"] = df["episode_runtime_minutes"].apply(_dur_cat)

    # Rating categories
    def _rat_cat(r):
        if pd.isna(r):
            return "Unknown"
        if r < low_max:
            return "Low"
        if r < high_min:
            return "Average"
        return "Highly Rated"

    df["rating_category"] = df["episode_rating"].apply(_rat_cat)

    # Source tag
    df["source"] = "imdb"

    # Log exclusion summary
    log.info("Exclusion summary:")
    for reason, count in exclusions:
        log.info("  %s: %d rows removed", reason, count)
    log.info("Total rows removed: %d / %d (%.1f%%)", n0 - len(df), n0, 100 * (n0 - len(df)) / max(n0, 1))
    log.info("Final dataset size: %d rows", len(df))

    # Column order
    cols = [
        "episode_id", "series_id", "episode_title", "series_title",
        "season_number", "episode_number",
        "episode_runtime_minutes", "episode_rating", "vote_count",
        "episode_release_year", "series_start_year",
        "genre_primary", "genres",
        "duration_category", "rating_category",
        "source", "runtime_missing",
    ]
    existing = [c for c in cols if c in df.columns]
    df = df[existing].reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Stage 4: Save
# ---------------------------------------------------------------------------

def save_dataset(df: pd.DataFrame) -> tuple[Path, Path]:
    """Save cleaned dataset as Parquet and CSV."""
    cfg = load_config()
    out_dir = ROOT / cfg["data"]["processed_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = out_dir / cfg["data"]["processed_filename"]
    csv_path = out_dir / cfg["data"]["processed_csv"]

    df.to_parquet(parquet_path, index=False)
    df.to_csv(csv_path, index=False)
    log.info("Saved Parquet: %s", parquet_path)
    log.info("Saved CSV: %s", csv_path)
    return parquet_path, csv_path


# ---------------------------------------------------------------------------
# Stage 5: Summary
# ---------------------------------------------------------------------------

def print_summary(df: pd.DataFrame) -> None:
    log.info("=== Dataset Summary ===")
    log.info("Shape: %s", df.shape)
    log.info("Columns: %s", list(df.columns))
    log.info("Rating stats:\n%s", df["episode_rating"].describe().to_string())
    log.info("Runtime stats:\n%s", df["episode_runtime_minutes"].describe().to_string())
    log.info("Duration category counts:\n%s", df["duration_category"].value_counts().to_string())
    log.info("Rating category counts:\n%s", df["rating_category"].value_counts().to_string())
    log.info("Top genres:\n%s", df["genre_primary"].value_counts().head(15).to_string())
    log.info("Missing values:\n%s", df.isna().sum().to_string())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_dataset() -> pd.DataFrame:
    """Run the full data pipeline and return the cleaned DataFrame."""
    log.info("=== Building Dataset ===")

    episodes = load_episodes()
    basics = load_basics()
    ratings = load_ratings()

    df = build_raw_episodes(episodes, basics, ratings)
    df = clean_dataset(df)
    print_summary(df)
    save_dataset(df)
    return df


if __name__ == "__main__":
    build_dataset()
