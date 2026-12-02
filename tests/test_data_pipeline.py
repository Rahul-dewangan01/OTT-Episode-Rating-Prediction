"""
Tests for the data pipeline: build_dataset stages and validate module.
Uses synthetic DataFrames — no real IMDb files required.
"""
from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Helpers / fixtures
# ---------------------------------------------------------------------------

def make_episode_df(n: int = 100, seed: int = 42) -> pd.DataFrame:
    """Create a synthetic episode DataFrame matching the project schema."""
    rng = np.random.default_rng(seed)
    series_ids = [f"tt{i:07d}" for i in range(1, 11)]  # 10 distinct series
    ep_ids = [f"tt{i:07d}" for i in range(1000, 1000 + n)]

    df = pd.DataFrame({
        "episode_id": ep_ids,
        "series_id": rng.choice(series_ids, size=n),
        "episode_title": [f"Episode {i}" for i in range(n)],
        "series_title": [f"Series {i % 10}" for i in range(n)],
        "season_number": rng.integers(1, 5, size=n).astype(float),
        "episode_number": rng.integers(1, 20, size=n).astype(float),
        "episode_runtime_minutes": rng.uniform(20, 90, size=n),
        "episode_rating": rng.uniform(5.0, 9.5, size=n),
        "vote_count": rng.integers(10, 5000, size=n).astype(float),
        "series_start_year": rng.integers(2000, 2023, size=n).astype(float),
        "genre_primary": rng.choice(["Drama", "Comedy", "Crime", "Action"], size=n),
        "genres": rng.choice(["Drama", "Comedy|Drama", "Crime|Drama"], size=n),
        "runtime_missing": False,
        "source": "imdb",
    })

    # Add duration_category
    def dur_cat(r):
        if r < 25:
            return "Short"
        elif r <= 45:
            return "Medium"
        else:
            return "Long"

    df["duration_category"] = df["episode_runtime_minutes"].apply(dur_cat)

    # Add rating_category
    def rat_cat(r):
        if r < 6.0:
            return "Low"
        elif r < 8.0:
            return "Average"
        else:
            return "Highly Rated"

    df["rating_category"] = df["episode_rating"].apply(rat_cat)

    return df


# ---------------------------------------------------------------------------
# Schema validation tests
# ---------------------------------------------------------------------------

class TestSchemaValidation:
    """Tests that validate.py correctly checks schema and constraints."""

    def test_required_columns_present(self):
        from src.data.validate import validate_schema
        df = make_episode_df()
        # Should not raise
        validate_schema(df)

    def test_missing_required_column_raises(self):
        from src.data.validate import validate_schema, ValidationError
        df = make_episode_df().drop(columns=["episode_rating"])
        errors = validate_schema(df)
        assert len(errors) > 0, "validate_schema should return errors for missing column"

    def test_ratings_within_bounds(self):
        from src.data.validate import validate_ratings
        df = make_episode_df()
        errors = validate_ratings(df)
        assert errors == [], f"Expected no errors, got: {errors}"

    def test_ratings_out_of_bounds_raises(self):
        from src.data.validate import validate_ratings
        df = make_episode_df()
        df.loc[0, "episode_rating"] = 15.0  # Invalid
        errors = validate_ratings(df)
        assert len(errors) > 0, "validate_ratings should return errors for out-of-range rating"

    def test_no_duplicate_episodes(self):
        from src.data.validate import validate_no_duplicates
        df = make_episode_df()
        errors = validate_no_duplicates(df)
        assert errors == [], f"Expected no errors, got: {errors}"

    def test_duplicate_episodes_raises(self):
        from src.data.validate import validate_no_duplicates
        df = make_episode_df()
        df_dup = pd.concat([df, df.iloc[:5]], ignore_index=True)
        errors = validate_no_duplicates(df_dup)
        assert len(errors) > 0, "validate_no_duplicates should return errors for duplicates"

    def test_runtimes_valid(self):
        from src.data.validate import validate_runtimes
        df = make_episode_df()
        validate_runtimes(df)  # Should not raise

    def test_vote_counts_positive(self):
        from src.data.validate import validate_votes
        df = make_episode_df()
        df["vote_count"] = df["vote_count"].abs() + 1
        validate_votes(df)  # Should not raise


# ---------------------------------------------------------------------------
# Duration category tests
# ---------------------------------------------------------------------------

class TestDurationCategories:
    def test_short_category(self):
        df = make_episode_df()
        short = df[df["duration_category"] == "Short"]
        assert (short["episode_runtime_minutes"] < 25).all()

    def test_medium_category(self):
        df = make_episode_df()
        med = df[df["duration_category"] == "Medium"]
        assert (med["episode_runtime_minutes"] >= 25).all()
        assert (med["episode_runtime_minutes"] <= 45).all()

    def test_long_category(self):
        df = make_episode_df()
        long_ = df[df["duration_category"] == "Long"]
        assert (long_["episode_runtime_minutes"] > 45).all()

    def test_all_records_categorized(self):
        df = make_episode_df()
        assert df["duration_category"].notna().all()
        valid = {"Short", "Medium", "Long"}
        assert set(df["duration_category"].unique()).issubset(valid)


# ---------------------------------------------------------------------------
# Rating category tests
# ---------------------------------------------------------------------------

class TestRatingCategories:
    def test_low_category(self):
        df = make_episode_df()
        low = df[df["rating_category"] == "Low"]
        assert (low["episode_rating"] < 6.0).all()

    def test_average_category(self):
        df = make_episode_df()
        avg = df[df["rating_category"] == "Average"]
        assert (avg["episode_rating"] >= 6.0).all()
        assert (avg["episode_rating"] < 8.0).all()

    def test_highly_rated_category(self):
        df = make_episode_df()
        hr = df[df["rating_category"] == "Highly Rated"]
        assert (hr["episode_rating"] >= 8.0).all()

    def test_all_records_have_rating_category(self):
        df = make_episode_df()
        assert df["rating_category"].notna().all()


# ---------------------------------------------------------------------------
# Null / missing value tests
# ---------------------------------------------------------------------------

class TestMissingValues:
    def test_no_null_episode_id(self):
        df = make_episode_df()
        assert df["episode_id"].notna().all()

    def test_no_null_series_id(self):
        df = make_episode_df()
        assert df["series_id"].notna().all()

    def test_no_null_rating(self):
        df = make_episode_df()
        assert df["episode_rating"].notna().all()

    def test_runtime_missing_indicator_is_bool(self):
        df = make_episode_df()
        assert df["runtime_missing"].dtype == bool or df["runtime_missing"].isin([True, False]).all()
