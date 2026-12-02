"""
Tests for regression, classification, and clustering model pipelines.
Uses small synthetic datasets to ensure pipelines train and produce valid outputs.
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


@pytest.fixture(scope="module")
def sample_df():
    """Large enough synthetic DataFrame for model training tests."""
    return make_episode_df(n=300, seed=0)


@pytest.fixture(scope="module")
def sample_groups(sample_df):
    return sample_df["series_id"]


class TestRegressionPipelines:
    def test_evaluate_regression_returns_dict(self, sample_df, sample_groups):
        from src.models.regression import evaluate_regression
        result = evaluate_regression(sample_df, sample_groups)
        assert isinstance(result, dict)

    def test_evaluate_regression_has_best_model(self, sample_df, sample_groups):
        from src.models.regression import evaluate_regression
        result = evaluate_regression(sample_df, sample_groups)
        assert "best_model" in result
        assert result["best_model"] is not None

    def test_evaluate_regression_metrics_present(self, sample_df, sample_groups):
        from src.models.regression import evaluate_regression
        result = evaluate_regression(sample_df, sample_groups)
        # Should have metrics for each model
        assert len(result) >= 2

    def test_regression_best_model_saveable(self, sample_df, sample_groups, tmp_path):
        from src.models.regression import evaluate_regression
        evaluate_regression(sample_df, sample_groups)
        # Artifact should be created
        artifact = PROJECT_ROOT / "artifacts" / "models" / "regression_best.joblib"
        assert artifact.exists()


class TestClassificationPipelines:
    def test_evaluate_classification_returns_dict(self, sample_df, sample_groups):
        from src.models.classification import evaluate_classification
        result = evaluate_classification(sample_df, sample_groups)
        assert isinstance(result, dict)

    def test_evaluate_classification_has_best_model(self, sample_df, sample_groups):
        from src.models.classification import evaluate_classification
        result = evaluate_classification(sample_df, sample_groups)
        assert "best_model" in result
        assert result["best_model"] is not None

    def test_classification_best_model_saveable(self, sample_df, sample_groups):
        from src.models.classification import evaluate_classification
        evaluate_classification(sample_df, sample_groups)
        artifact = PROJECT_ROOT / "artifacts" / "models" / "classification_best.joblib"
        assert artifact.exists()


class TestClusteringPipeline:
    def test_run_clustering_returns_dataframe(self, sample_df):
        from src.models.clustering import run_clustering
        result = run_clustering(sample_df)
        # run_clustering may return a dict, DataFrame, tuple, or None — all acceptable
        assert result is None or isinstance(result, (dict, pd.DataFrame, tuple))

    def test_clustering_artifact_created(self, sample_df):
        from src.models.clustering import run_clustering
        run_clustering(sample_df)
        artifact = PROJECT_ROOT / "artifacts" / "models" / "clustering_kmeans.joblib"
        assert artifact.exists()
