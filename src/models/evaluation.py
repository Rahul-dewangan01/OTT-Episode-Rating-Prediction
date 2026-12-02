"""
Model evaluation utilities — cross-model comparison and summary reporting.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

# Allow running as script
if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.utils.logging_config import get_logger
from src.utils.config_loader import ROOT

logger = get_logger(__name__)

METRICS_DIR = ROOT / "artifacts" / "metrics"


def load_regression_metrics() -> dict:
    """Load regression metrics from JSON artifact."""
    path = METRICS_DIR / "regression_metrics.json"
    if not path.exists():
        logger.warning("Regression metrics not found at %s", path)
        return {}
    with open(path) as f:
        return json.load(f)


def load_classification_metrics() -> dict:
    """Load classification metrics from JSON artifact."""
    path = METRICS_DIR / "classification_metrics.json"
    if not path.exists():
        logger.warning("Classification metrics not found at %s", path)
        return {}
    with open(path) as f:
        return json.load(f)


def regression_summary_table() -> pd.DataFrame:
    """Return a DataFrame comparing all regression models."""
    metrics = load_regression_metrics()
    if not metrics:
        return pd.DataFrame()

    rows = []
    for model_name, m in metrics.items():
        row = {"Model": model_name}
        if isinstance(m, dict):
            row["CV_MAE_mean"] = round(m.get("cv_mae_mean", float("nan")), 4)
            row["CV_MAE_std"] = round(m.get("cv_mae_std", float("nan")), 4)
            row["Test_MAE"] = round(m.get("test_mae", float("nan")), 4)
            row["Test_RMSE"] = round(m.get("test_rmse", float("nan")), 4)
            row["Test_R2"] = round(m.get("test_r2", float("nan")), 4)
            row["Best"] = "✓" if m.get("is_best", False) else ""
        rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("Test_MAE", ascending=True).reset_index(drop=True)
    return df


def classification_summary_table() -> pd.DataFrame:
    """Return a DataFrame comparing all classification models."""
    metrics = load_classification_metrics()
    if not metrics:
        return pd.DataFrame()

    rows = []
    for model_name, m in metrics.items():
        row = {"Model": model_name}
        if isinstance(m, dict):
            row["CV_F1_mean"] = round(m.get("cv_f1_mean", float("nan")), 4)
            row["CV_F1_std"] = round(m.get("cv_f1_std", float("nan")), 4)
            row["Test_Accuracy"] = round(m.get("test_accuracy", float("nan")), 4)
            row["Test_MacroF1"] = round(m.get("test_macro_f1", float("nan")), 4)
            row["Best"] = "✓" if m.get("is_best", False) else ""
        rows.append(row)

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values("Test_MacroF1", ascending=False).reset_index(drop=True)
    return df


def print_evaluation_summary() -> None:
    """Print a formatted summary of all model evaluations."""
    logger.info("=" * 60)
    logger.info("REGRESSION MODEL COMPARISON")
    logger.info("=" * 60)
    reg_df = regression_summary_table()
    if reg_df.empty:
        logger.warning("No regression metrics found. Run regression pipeline first.")
    else:
        logger.info("\n%s", reg_df.to_string(index=False))

    logger.info("\n" + "=" * 60)
    logger.info("CLASSIFICATION MODEL COMPARISON")
    logger.info("=" * 60)
    cls_df = classification_summary_table()
    if cls_df.empty:
        logger.warning("No classification metrics found. Run classification pipeline first.")
    else:
        logger.info("\n%s", cls_df.to_string(index=False))


def get_best_regression_model_name() -> str | None:
    """Return name of the best regression model."""
    metrics = load_regression_metrics()
    for name, m in metrics.items():
        if isinstance(m, dict) and m.get("is_best"):
            return name
    return None


def get_best_classification_model_name() -> str | None:
    """Return name of the best classification model."""
    metrics = load_classification_metrics()
    for name, m in metrics.items():
        if isinstance(m, dict) and m.get("is_best"):
            return name
    return None


if __name__ == "__main__":
    print_evaluation_summary()
