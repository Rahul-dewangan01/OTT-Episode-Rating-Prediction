"""
Feature preprocessing for the OTT Episode Rating project.

Builds scikit-learn Pipeline-compatible transformers and
provides a function to create the full preprocessing pipeline.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.config_loader import load_config, ROOT
from src.utils.logging_config import get_logger

log = get_logger(__name__)

# Columns that must NEVER appear as predictors (prevent leakage)
LEAKAGE_COLUMNS = {
    "episode_rating",  # target itself
    "rating_category",  # derived from target
    "episode_id",
    "series_id",
    "episode_title",
    "series_title",
    "source",
}


def get_feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (numeric_cols, categorical_cols) for use in a ColumnTransformer.

    Excludes leakage columns and the target.
    """
    numeric_candidates = [
        "episode_runtime_minutes",
        "vote_count",
        "season_number",
        "episode_number",
        "series_start_year",
        "episode_release_year",
    ]
    categorical_candidates = [
        "genre_primary",
        "duration_category",
    ]

    numeric_cols = [
        c for c in numeric_candidates
        if c in df.columns and c not in LEAKAGE_COLUMNS
    ]
    categorical_cols = [
        c for c in categorical_candidates
        if c in df.columns and c not in LEAKAGE_COLUMNS
    ]

    # Only include duration_category for non-runtime models
    # (duration_category is directly derived from runtime;
    # if runtime is also in numeric_cols, drop duration_category
    # to avoid multicollinearity in linear models)
    if "episode_runtime_minutes" in numeric_cols and "duration_category" in categorical_cols:
        categorical_cols.remove("duration_category")
        log.debug("Removed duration_category from features (collinear with runtime)")

    return numeric_cols, categorical_cols


def build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    log_transform_votes: bool = True,
) -> ColumnTransformer:
    """Create a ColumnTransformer for numeric + categorical features.

    Parameters
    ----------
    numeric_cols:
        Names of numeric feature columns.
    categorical_cols:
        Names of categorical feature columns.
    log_transform_votes:
        If True, apply log1p to vote_count before scaling.
    """
    numeric_steps: list = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    if log_transform_votes and "vote_count" in numeric_cols:
        # Log-transform vote_count only
        # We'll handle this via a custom pipeline per column
        pass  # handled below via split

    transformers = []

    if log_transform_votes and "vote_count" in numeric_cols:
        vote_cols = ["vote_count"]
        other_num = [c for c in numeric_cols if c != "vote_count"]

        vote_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(np.log1p, validate=True)),
            ("scaler", StandardScaler()),
        ])
        if vote_cols:
            transformers.append(("votes", vote_pipeline, vote_cols))
        if other_num:
            other_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ])
            transformers.append(("numeric", other_pipeline, other_num))
    else:
        if numeric_cols:
            num_pipeline = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ])
            transformers.append(("numeric", num_pipeline, numeric_cols))

    if categorical_cols:
        cat_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            (
                "ohe",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    drop="if_binary",
                ),
            ),
        ])
        transformers.append(("categorical", cat_pipeline, categorical_cols))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def prepare_modeling_data(
    df: pd.DataFrame,
    target_col: str = "episode_rating",
    exclude_runtime_missing: bool = True,
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Prepare X and y for modeling.

    Parameters
    ----------
    df:
        Cleaned episode DataFrame.
    target_col:
        Name of the target column.
    exclude_runtime_missing:
        If True, exclude rows where runtime is missing.
        (Required for runtime-based analyses.)

    Returns
    -------
    X, y, numeric_cols, categorical_cols
    """
    cfg = load_config()

    df = df.copy()
    # Drop rows with missing target
    df = df.dropna(subset=[target_col])
    log.info("Rows after dropping missing target: %d", len(df))

    if exclude_runtime_missing:
        n_before = len(df)
        df = df[df["episode_runtime_minutes"].notna()]
        log.info(
            "Rows after excluding missing runtime: %d (dropped %d)",
            len(df), n_before - len(df),
        )

    y = df[target_col].copy()
    numeric_cols, categorical_cols = get_feature_columns(df)
    X = df[numeric_cols + categorical_cols].copy()

    log.info(
        "Feature matrix: %d rows x %d cols (%d numeric, %d categorical)",
        len(X), len(numeric_cols) + len(categorical_cols),
        len(numeric_cols), len(categorical_cols),
    )
    return X, y, numeric_cols, categorical_cols


def prepare_classification_data(
    df: pd.DataFrame,
    target_col: str = "rating_category",
    rating_col: str = "episode_rating",
    exclude_runtime_missing: bool = True,
) -> tuple[pd.DataFrame, pd.Series, list[str], list[str]]:
    """Prepare X and y for classification.

    This ensures the target (rating_category) and the raw rating
    are both excluded from the feature matrix.
    """
    df = df.copy()
    df = df.dropna(subset=[target_col, rating_col])
    if exclude_runtime_missing:
        df = df[df["episode_runtime_minutes"].notna()]

    y = df[target_col].copy()
    numeric_cols, categorical_cols = get_feature_columns(df)

    # Ensure we do NOT include rating_col in features (leakage guard)
    numeric_cols = [c for c in numeric_cols if c != rating_col]
    X = df[numeric_cols + categorical_cols].copy()

    log.info(
        "Classification feature matrix: %d rows x %d cols",
        len(X), len(numeric_cols) + len(categorical_cols),
    )
    return X, y, numeric_cols, categorical_cols
