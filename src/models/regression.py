"""
Regression models for predicting episode_rating.

Uses group-aware cross-validation with series_id as group variable.
"""
from __future__ import annotations

import sys
import json
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, cross_val_score, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.config_loader import load_config, ROOT
from src.utils.logging_config import get_logger
from src.features.preprocessing import build_preprocessor, prepare_modeling_data

log = get_logger(__name__)

MODEL_DIR = ROOT / "artifacts" / "models"
METRICS_DIR = ROOT / "artifacts" / "metrics"
FIG_DIR = ROOT / "artifacts" / "figures"
for d in [MODEL_DIR, METRICS_DIR, FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)


def build_regression_pipelines(
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> dict[str, Pipeline]:
    """Build all regression pipelines."""
    cfg = load_config()
    seed = cfg["project"]["random_seed"]
    rf_cfg = cfg["models"]["regression"]

    preprocessor = build_preprocessor(numeric_cols, categorical_cols)

    return {
        "Dummy": Pipeline([
            ("preprocessor", preprocessor),
            ("model", DummyRegressor(strategy="mean")),
        ]),
        "LinearRegression": Pipeline([
            ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
            ("model", LinearRegression()),
        ]),
        "Ridge": Pipeline([
            ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
            ("model", Ridge(alpha=10.0)),
        ]),
        "RandomForest": Pipeline([
            ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
            ("model", RandomForestRegressor(
                n_estimators=rf_cfg["rf_n_estimators"],
                max_depth=rf_cfg["rf_max_depth"],
                random_state=seed,
                n_jobs=-1,
            )),
        ]),
        "HistGradientBoosting": Pipeline([
            ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
            ("model", HistGradientBoostingRegressor(
                max_iter=rf_cfg["hgb_max_iter"],
                learning_rate=rf_cfg["hgb_learning_rate"],
                random_state=seed,
            )),
        ]),
    }


def evaluate_regression(
    df: pd.DataFrame,
    groups: pd.Series,
) -> dict:
    """Train, cross-validate, and evaluate all regression models."""
    cfg = load_config()
    seed = cfg["project"]["random_seed"]
    n_splits = cfg["models"]["cv_folds"]
    test_size = cfg["models"]["test_size"]

    X, y, num_cols, cat_cols = prepare_modeling_data(df)
    # Align groups
    groups = groups.loc[X.index]

    # Group-aware train/test split
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]

    pipelines = build_regression_pipelines(num_cols, cat_cols)
    cv = GroupKFold(n_splits=n_splits)

    all_results = {}
    best_name = None
    best_mae = float("inf")

    for name, pipe in pipelines.items():
        log.info("Training %s ...", name)
        # Cross-validate on train set
        cv_scores = cross_val_score(
            pipe, X_train, y_train,
            cv=cv, groups=groups_train,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        cv_mae = -cv_scores.mean()

        # Fit on full train, evaluate on test
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        mae = mean_absolute_error(y_test, y_pred)
        rmse = mean_squared_error(y_test, y_pred, squared=False)
        r2 = r2_score(y_test, y_pred)

        all_results[name] = {
            "cv_mae_mean": float(cv_mae),
            "cv_mae_std": float(cv_scores.std()),
            "test_mae": float(mae),
            "test_rmse": float(rmse),
            "test_r2": float(r2),
        }
        log.info(
            "  %s: CV MAE=%.4f | Test MAE=%.4f RMSE=%.4f R2=%.4f",
            name, cv_mae, mae, rmse, r2
        )
        if mae < best_mae:
            best_mae = mae
            best_name = name

    log.info("Best model by test MAE: %s (%.4f)", best_name, best_mae)

    # Save best model
    best_pipe = pipelines[best_name]
    best_pipe.fit(X_train, y_train)  # already fitted, save again for clarity
    model_path = MODEL_DIR / "regression_best.joblib"
    joblib.dump({"pipeline": best_pipe, "feature_cols": num_cols + cat_cols,
                 "model_name": best_name}, model_path)
    log.info("Saved best regression model: %s", model_path)

    # Plots
    y_pred_best = best_pipe.predict(X_test)
    _plot_actual_vs_predicted(y_test.values, y_pred_best, best_name)
    _plot_residuals(y_test.values, y_pred_best, best_name)

    results_out = {
        "best_model": best_name,
        "models": all_results,
        "train_size": len(X_train),
        "test_size": len(X_test),
    }
    metrics_path = METRICS_DIR / "regression_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(results_out, f, indent=2)

    return results_out


def _plot_actual_vs_predicted(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_true, y_pred, alpha=0.3, s=10, color="steelblue")
    mn, mx = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    ax.plot([mn, mx], [mn, mx], "r--", linewidth=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual Rating")
    ax.set_ylabel("Predicted Rating")
    ax.set_title(f"Actual vs Predicted — {model_name}")
    ax.legend()
    fig.savefig(FIG_DIR / "12_actual_vs_predicted.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def _plot_residuals(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> None:
    residuals = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(y_pred, residuals, alpha=0.3, s=8, color="teal")
    axes[0].axhline(0, color="red", linestyle="--")
    axes[0].set_xlabel("Predicted Rating")
    axes[0].set_ylabel("Residual")
    axes[0].set_title(f"Residuals vs Fitted — {model_name}")
    axes[1].hist(residuals, bins=50, color="teal", alpha=0.8)
    axes[1].set_xlabel("Residual")
    axes[1].set_title("Residual Distribution")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "13_residuals.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def load_best_regression_model() -> dict:
    """Load the saved best regression model."""
    path = MODEL_DIR / "regression_best.joblib"
    if not path.exists():
        raise FileNotFoundError(f"No saved regression model at {path}")
    return joblib.load(path)
