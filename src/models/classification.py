"""
Classification models for predicting rating_category.

Uses group-aware cross-validation with series_id as group variable.
Rating categories: Low (<6.0), Average (6.0-7.9), Highly Rated (>=8.0)
"""
from __future__ import annotations

import sys
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold, cross_val_score, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, f1_score, balanced_accuracy_score,
    classification_report, confusion_matrix,
)

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.config_loader import load_config, ROOT
from src.utils.logging_config import get_logger
from src.features.preprocessing import build_preprocessor, prepare_classification_data

log = get_logger(__name__)

MODEL_DIR = ROOT / "artifacts" / "models"
METRICS_DIR = ROOT / "artifacts" / "metrics"
FIG_DIR = ROOT / "artifacts" / "figures"
for d in [MODEL_DIR, METRICS_DIR, FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CLASS_ORDER = ["Low", "Average", "Highly Rated"]


def build_classification_pipelines(
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> dict[str, Pipeline]:
    cfg = load_config()
    seed = cfg["project"]["random_seed"]
    rf_cfg = cfg["models"]["classification"]

    return {
        "Dummy": Pipeline([
            ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
            ("model", DummyClassifier(strategy="most_frequent", random_state=seed)),
        ]),
        "LogisticRegression": Pipeline([
            ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
            ("model", LogisticRegression(
                max_iter=1000, random_state=seed,
                class_weight="balanced",
                solver="lbfgs", multi_class="multinomial",
            )),
        ]),
        "RandomForest": Pipeline([
            ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
            ("model", RandomForestClassifier(
                n_estimators=rf_cfg["rf_n_estimators"],
                max_depth=rf_cfg["rf_max_depth"],
                class_weight="balanced",
                random_state=seed, n_jobs=-1,
            )),
        ]),
        "HistGradientBoosting": Pipeline([
            ("preprocessor", build_preprocessor(numeric_cols, categorical_cols)),
            ("model", HistGradientBoostingClassifier(
                max_iter=rf_cfg["hgb_max_iter"],
                random_state=seed,
                class_weight="balanced",
            )),
        ]),
    }


def evaluate_classification(
    df: pd.DataFrame,
    groups: pd.Series,
) -> dict:
    cfg = load_config()
    seed = cfg["project"]["random_seed"]
    n_splits = cfg["models"]["cv_folds"]
    test_size = cfg["models"]["test_size"]

    X, y, num_cols, cat_cols = prepare_classification_data(df)
    groups = groups.loc[X.index]

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(X, y, groups=groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]

    pipelines = build_classification_pipelines(num_cols, cat_cols)
    cv = GroupKFold(n_splits=n_splits)

    all_results = {}
    best_name = None
    best_f1 = -float("inf")

    for name, pipe in pipelines.items():
        log.info("Training classifier: %s", name)
        cv_scores = cross_val_score(
            pipe, X_train, y_train,
            cv=cv, groups=groups_train,
            scoring="f1_macro", n_jobs=-1,
        )
        cv_f1 = cv_scores.mean()

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
        weighted_f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, zero_division=0)

        all_results[name] = {
            "cv_f1_macro_mean": float(cv_f1),
            "cv_f1_macro_std": float(cv_scores.std()),
            "test_accuracy": float(acc),
            "test_macro_f1": float(macro_f1),
            "test_weighted_f1": float(weighted_f1),
            "test_balanced_accuracy": float(bal_acc),
            "classification_report": report,
        }
        log.info(
            "  %s: CV F1=%.4f | Test Acc=%.4f MacroF1=%.4f",
            name, cv_f1, acc, macro_f1
        )
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            best_name = name

    log.info("Best classifier by macro F1: %s (%.4f)", best_name, best_f1)

    # Save best model
    best_pipe = pipelines[best_name]
    model_path = MODEL_DIR / "classification_best.joblib"
    joblib.dump({
        "pipeline": best_pipe,
        "feature_cols": num_cols + cat_cols,
        "model_name": best_name,
        "class_labels": CLASS_ORDER,
    }, model_path)

    # Confusion matrix plot
    y_pred_best = best_pipe.predict(X_test)
    _plot_confusion_matrix(y_test, y_pred_best, best_name)

    results_out = {
        "best_model": best_name,
        "models": all_results,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
    }
    with open(METRICS_DIR / "classification_metrics.json", "w") as f:
        json.dump(results_out, f, indent=2)

    return results_out


def _plot_confusion_matrix(
    y_true: pd.Series,
    y_pred: np.ndarray,
    model_name: str,
) -> None:
    labels = [c for c in CLASS_ORDER if c in y_true.unique()]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels, ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")
    fig.savefig(FIG_DIR / "14_confusion_matrix.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def load_best_classification_model() -> dict:
    path = MODEL_DIR / "classification_best.joblib"
    if not path.exists():
        raise FileNotFoundError(f"No saved classification model at {path}")
    return joblib.load(path)
