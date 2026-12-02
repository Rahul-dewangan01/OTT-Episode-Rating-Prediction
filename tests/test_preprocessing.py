"""
Tests for src/features/preprocessing.py.
Verifies feature matrix construction, leakage guards, and preprocessor shape.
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


class TestGetFeatureColumns:
    def test_returns_numeric_and_categorical(self):
        from src.features.preprocessing import get_feature_columns
        df = make_episode_df()
        numeric, categorical = get_feature_columns(df)
        assert isinstance(numeric, list)
        assert isinstance(categorical, list)
        assert len(numeric) > 0

    def test_no_leakage_columns_in_features(self):
        from src.features.preprocessing import get_feature_columns, LEAKAGE_COLUMNS
        df = make_episode_df()
        numeric, categorical = get_feature_columns(df)
        all_features = set(numeric) | set(categorical)
        leaked = all_features & LEAKAGE_COLUMNS
        assert not leaked, f"Leakage columns found in features: {leaked}"

    def test_episode_rating_not_in_features(self):
        from src.features.preprocessing import get_feature_columns
        df = make_episode_df()
        numeric, categorical = get_feature_columns(df)
        all_features = set(numeric) | set(categorical)
        assert "episode_rating" not in all_features

    def test_rating_category_not_in_features(self):
        from src.features.preprocessing import get_feature_columns
        df = make_episode_df()
        numeric, categorical = get_feature_columns(df)
        all_features = set(numeric) | set(categorical)
        assert "rating_category" not in all_features


class TestPrepareModelingData:
    def test_returns_at_least_2(self):
        from src.features.preprocessing import prepare_modeling_data
        df = make_episode_df(200)
        result = prepare_modeling_data(df)
        assert len(result) >= 2

    def test_X_is_dataframe(self):
        from src.features.preprocessing import prepare_modeling_data
        df = make_episode_df(200)
        X, y, *_ = prepare_modeling_data(df)
        assert isinstance(X, pd.DataFrame)

    def test_y_is_series(self):
        from src.features.preprocessing import prepare_modeling_data
        df = make_episode_df(200)
        X, y, *_ = prepare_modeling_data(df)
        assert isinstance(y, pd.Series)

    def test_X_and_y_same_length(self):
        from src.features.preprocessing import prepare_modeling_data
        df = make_episode_df(200)
        X, y, *_ = prepare_modeling_data(df)
        assert len(X) == len(y)

    def test_series_id_not_in_X(self):
        from src.features.preprocessing import prepare_modeling_data
        df = make_episode_df(200)
        X, y, *_ = prepare_modeling_data(df)
        assert "series_id" not in X.columns

    def test_episode_rating_not_in_X(self):
        from src.features.preprocessing import prepare_modeling_data
        df = make_episode_df(200)
        X, y, *_ = prepare_modeling_data(df)
        assert "episode_rating" not in X.columns

    def test_y_target_is_episode_rating(self):
        from src.features.preprocessing import prepare_modeling_data
        df = make_episode_df(200)
        X, y, *_ = prepare_modeling_data(df)
        assert y.name == "episode_rating"
        assert y.between(1.0, 10.0).all()


class TestPrepareClassificationData:
    def test_returns_at_least_2(self):
        from src.features.preprocessing import prepare_classification_data
        df = make_episode_df(200)
        result = prepare_classification_data(df)
        assert len(result) >= 2

    def test_y_target_is_rating_category(self):
        from src.features.preprocessing import prepare_classification_data
        df = make_episode_df(200)
        X, y, *_ = prepare_classification_data(df)
        assert y.name == "rating_category"
        valid = {"Low", "Average", "Highly Rated"}
        assert set(y.unique()).issubset(valid)

    def test_episode_rating_not_in_classification_X(self):
        from src.features.preprocessing import prepare_classification_data
        df = make_episode_df(200)
        X, y, *_ = prepare_classification_data(df)
        assert "episode_rating" not in X.columns

    def test_rating_category_not_in_classification_X(self):
        from src.features.preprocessing import prepare_classification_data
        df = make_episode_df(200)
        X, y, *_ = prepare_classification_data(df)
        assert "rating_category" not in X.columns


class TestBuildPreprocessor:
    def test_preprocessor_fits_and_transforms(self):
        from src.features.preprocessing import get_feature_columns, build_preprocessor
        df = make_episode_df(200)
        numeric, categorical = get_feature_columns(df)
        prep = build_preprocessor(numeric, categorical)
        X = df[numeric + categorical]
        X_transformed = prep.fit_transform(X)
        assert X_transformed.shape[0] == len(df)
        assert X_transformed.shape[1] > 0
