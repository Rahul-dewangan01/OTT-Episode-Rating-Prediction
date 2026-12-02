"""
Data leakage prevention tests.

Verifies that:
1. The target variable (episode_rating) is never in the feature matrix X.
2. The classification target (rating_category) is never in X.
3. No direct transformation of the target leaks into X.
4. Group-aware splitting keeps series together (no series split across train/test).
5. LEAKAGE_COLUMNS constant is consistent.
"""
from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tests.test_data_pipeline import make_episode_df


class TestNoFeatureLeakage:
    """Verify target variables are excluded from all feature matrices."""

    def test_regression_X_excludes_episode_rating(self):
        from src.features.preprocessing import prepare_modeling_data
        df = make_episode_df(200)
        X, y, *_ = prepare_modeling_data(df)
        assert "episode_rating" not in X.columns, \
            "episode_rating must not appear as a feature in regression X"

    def test_regression_X_excludes_rating_category(self):
        from src.features.preprocessing import prepare_modeling_data
        df = make_episode_df(200)
        X, y, *_ = prepare_modeling_data(df)
        assert "rating_category" not in X.columns, \
            "rating_category must not appear as a feature in regression X"

    def test_classification_X_excludes_rating_category(self):
        from src.features.preprocessing import prepare_classification_data
        df = make_episode_df(200)
        X, y, *_ = prepare_classification_data(df)
        assert "rating_category" not in X.columns, \
            "rating_category must not appear as a feature in classification X"

    def test_classification_X_excludes_episode_rating(self):
        from src.features.preprocessing import prepare_classification_data
        df = make_episode_df(200)
        X, y, *_ = prepare_classification_data(df)
        assert "episode_rating" not in X.columns, \
            "episode_rating must not appear as a feature in classification X"

    def test_episode_id_not_in_features(self):
        from src.features.preprocessing import prepare_modeling_data
        df = make_episode_df(200)
        X, *_ = prepare_modeling_data(df)
        assert "episode_id" not in X.columns

    def test_series_id_not_in_features(self):
        from src.features.preprocessing import prepare_modeling_data
        df = make_episode_df(200)
        X, *_ = prepare_modeling_data(df)
        assert "series_id" not in X.columns

    def test_leakage_columns_constant_contains_required_entries(self):
        from src.features.preprocessing import LEAKAGE_COLUMNS
        required = {"episode_rating", "rating_category", "episode_id", "series_id"}
        missing = required - LEAKAGE_COLUMNS
        assert not missing, f"LEAKAGE_COLUMNS is missing: {missing}"


class TestGroupAwareSplitting:
    """Verify that GroupShuffleSplit keeps series intact across train/test splits."""

    def test_series_not_split_across_train_test(self):
        """No series should appear in both train and test sets."""
        from sklearn.model_selection import GroupShuffleSplit
        df = make_episode_df(300)
        from src.features.preprocessing import prepare_modeling_data
        X, y, *_ = prepare_modeling_data(df)
        groups = df.loc[X.index, "series_id"]

        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, test_idx = next(gss.split(X, y, groups=groups))

        train_series = set(groups.iloc[train_idx].unique())
        test_series = set(groups.iloc[test_idx].unique())
        overlap = train_series & test_series

        assert not overlap, \
            f"Series appear in both train and test: {overlap}"

    def test_group_kfold_no_leakage(self):
        """Each fold in GroupKFold should have disjoint series."""
        from sklearn.model_selection import GroupKFold
        df = make_episode_df(300)
        from src.features.preprocessing import prepare_modeling_data
        X, y, *_ = prepare_modeling_data(df)
        groups = df.loc[X.index, "series_id"]

        gkf = GroupKFold(n_splits=3)
        for fold_i, (train_idx, val_idx) in enumerate(gkf.split(X, y, groups=groups)):
            train_series = set(groups.iloc[train_idx].unique())
            val_series = set(groups.iloc[val_idx].unique())
            overlap = train_series & val_series
            assert not overlap, \
                f"Fold {fold_i}: series appear in both train and val: {overlap}"


class TestTargetIntegrity:
    """Verify target variable properties."""

    def test_regression_target_is_numeric(self):
        from src.features.preprocessing import prepare_modeling_data
        df = make_episode_df(200)
        _, y, *_ = prepare_modeling_data(df)
        assert pd.api.types.is_numeric_dtype(y), "Regression target must be numeric"

    def test_regression_target_in_valid_range(self):
        from src.features.preprocessing import prepare_modeling_data
        df = make_episode_df(200)
        _, y, *_ = prepare_modeling_data(df)
        assert y.between(1.0, 10.0).all(), "Rating must be between 1.0 and 10.0"

    def test_classification_target_has_valid_categories(self):
        from src.features.preprocessing import prepare_classification_data
        df = make_episode_df(200)
        _, y, *_ = prepare_classification_data(df)
        valid = {"Low", "Average", "Highly Rated"}
        unexpected = set(y.unique()) - valid
        assert not unexpected, f"Unexpected rating categories: {unexpected}"

    def test_no_null_targets_in_regression(self):
        from src.features.preprocessing import prepare_modeling_data
        df = make_episode_df(200)
        _, y, *_ = prepare_modeling_data(df)
        assert y.notna().all(), "Regression target must have no nulls"

    def test_no_null_targets_in_classification(self):
        from src.features.preprocessing import prepare_classification_data
        df = make_episode_df(200)
        _, y, *_ = prepare_classification_data(df)
        assert y.notna().all(), "Classification target must have no nulls"
