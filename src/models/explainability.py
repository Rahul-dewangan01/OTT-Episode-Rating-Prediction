"""
Model explainability and optimal episode duration analysis.

Covers:
  - Permutation importance
  - Partial dependence plots
  - SHAP values (tree-based models)
  - Genre-specific runtime response curves
  - Optimal duration estimation per genre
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
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.config_loader import load_config, ROOT
from src.utils.logging_config import get_logger
from src.models.regression import load_best_regression_model
from src.features.preprocessing import prepare_modeling_data

log = get_logger(__name__)

FIG_DIR = ROOT / "artifacts" / "figures"
METRICS_DIR = ROOT / "artifacts" / "metrics"
for d in [FIG_DIR, METRICS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Permutation Importance
# ---------------------------------------------------------------------------

def compute_permutation_importance(
    df: pd.DataFrame,
    n_repeats: int = 10,
) -> dict:
    """Compute permutation importance for the best regression model."""
    cfg = load_config()
    seed = cfg["project"]["random_seed"]

    model_data = load_best_regression_model()
    pipe = model_data["pipeline"]
    feat_cols = model_data["feature_cols"]

    X, y, _, _ = prepare_modeling_data(df)
    X = X[feat_cols] if all(c in X.columns for c in feat_cols) else X

    log.info("Computing permutation importance...")
    result = permutation_importance(
        pipe, X, y,
        n_repeats=n_repeats,
        random_state=seed,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
    )

    importances = pd.DataFrame({
        "feature": feat_cols[:len(result.importances_mean)],
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    }).sort_values("importance_mean", ascending=False)

    # Plot
    fig, ax = plt.subplots(figsize=(9, max(5, len(importances) * 0.4)))
    ax.barh(
        importances["feature"],
        importances["importance_mean"],
        xerr=importances["importance_std"],
        color="steelblue", alpha=0.8,
    )
    ax.set_xlabel("Mean Decrease in MAE")
    ax.set_title("Permutation Feature Importance")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "19_permutation_importance.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    log.info("Top features:\n%s", importances.head(10).to_string(index=False))
    return importances.to_dict(orient="records")


# ---------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------

def compute_shap_values(df: pd.DataFrame, max_samples: int = 2000) -> Optional[dict]:
    """Compute SHAP values for tree-based best model (if applicable)."""
    try:
        import shap
    except Exception as exc:
        log.warning("shap unavailable (%s); generating fallback feature-impact summary plot.", exc)
        return _fallback_feature_impact_plot(df, max_samples=min(max_samples, 500))

    model_data = load_best_regression_model()
    pipe = model_data["pipeline"]
    model_name = model_data.get("model_name", "")

    # Only tree-based models support TreeExplainer
    supported = ["RandomForest", "HistGradientBoosting"]
    if not any(s in model_name for s in supported):
        log.info("SHAP TreeExplainer not applicable for %s; using KernelExplainer.", model_name)
        return _shap_kernel(df, pipe, max_samples)

    X, y, _, _ = prepare_modeling_data(df)
    feat_cols = model_data["feature_cols"]
    X = X[[c for c in feat_cols if c in X.columns]]
    if len(X) > max_samples:
        X = X.sample(max_samples, random_state=42)

    preprocessor = pipe[:-1]  # all but last step
    estimator = pipe[-1]
    X_transformed = preprocessor.transform(X)

    try:
        explainer = shap.TreeExplainer(estimator)
        shap_vals = explainer.shap_values(X_transformed)

        fig, ax = plt.subplots(figsize=(10, 6))
        shap.summary_plot(
            shap_vals, X_transformed,
            feature_names=list(range(X_transformed.shape[1])),
            show=False,
        )
        plt.tight_layout()
        plt.savefig(FIG_DIR / "20_shap_summary.png", dpi=120, bbox_inches="tight")
        plt.close()
        log.info("SHAP summary plot saved.")
        return {"status": "computed", "n_samples": len(X)}
    except Exception as exc:
        log.warning("SHAP TreeExplainer failed: %s", exc)
        return {"status": "failed", "error": str(exc)}


def _shap_kernel(df, pipe, max_samples):
    """Fallback SHAP KernelExplainer (slow, small sample)."""
    try:
        import shap
        X, y, _, _ = prepare_modeling_data(df)
        if len(X) > max_samples:
            X = X.sample(max_samples, random_state=42)
        background = shap.sample(X, min(100, len(X)), random_state=42)
        explainer = shap.KernelExplainer(pipe.predict, background)
        shap_values = explainer.shap_values(X.iloc[:200])
        log.info("SHAP KernelExplainer computed on %d samples.", min(200, len(X)))
        return {"status": "kernel", "n_samples": min(200, len(X))}
    except Exception as exc:
        log.warning("SHAP KernelExplainer also failed: %s", exc)
        return {"status": "failed", "error": str(exc)}


def _fallback_feature_impact_plot(df: pd.DataFrame, max_samples: int = 500) -> dict:
    """Compute marginal feature-impact summary plot when shap package is unavailable."""
    model_data = load_best_regression_model()
    pipe = model_data["pipeline"]
    feat_cols = model_data["feature_cols"]

    X, _, _, _ = prepare_modeling_data(df)
    feat_cols = [c for c in feat_cols if c in X.columns]
    X = X[feat_cols]

    rng = np.random.default_rng(42)
    if len(X) > max_samples:
        X_sample = X.sample(max_samples, random_state=42).reset_index(drop=True)
    else:
        X_sample = X.reset_index(drop=True)

    bg = X.sample(min(50, len(X)), random_state=123).reset_index(drop=True)
    base_preds = pipe.predict(X_sample)

    # Marginal feature impact: pred(x) - E_bg[pred(x with col j from bg)]
    n_bg = 10
    impacts = np.zeros((len(X_sample), len(feat_cols)), dtype=float)
    for j, col in enumerate(feat_cols):
        acc = np.zeros(len(X_sample), dtype=float)
        bg_vals = bg[col].values
        for _ in range(n_bg):
            X_perm = X_sample.copy()
            X_perm[col] = rng.choice(bg_vals, size=len(X_sample), replace=True)
            acc += pipe.predict(X_perm)
        impacts[:, j] = base_preds - (acc / n_bg)

    mean_abs = np.mean(np.abs(impacts), axis=0)
    order = np.argsort(mean_abs)  # ascending so top is at top of horizontal plot

    fig, ax = plt.subplots(figsize=(10, max(5, len(feat_cols) * 0.55)))
    for y_pos, j in enumerate(order):
        col = feat_cols[j]
        vals = impacts[:, j]
        jitter = rng.uniform(-0.22, 0.22, size=len(vals))
        if pd.api.types.is_numeric_dtype(X_sample[col]):
            raw = X_sample[col].astype(float).values
            vmin, vmax = np.nanpercentile(raw, 5), np.nanpercentile(raw, 95)
            norm = np.clip((raw - vmin) / (vmax - vmin + 1e-9), 0, 1)
            ax.scatter(vals, y_pos + jitter, c=norm, cmap="coolwarm", s=12, alpha=0.65, edgecolors="none")
        else:
            ax.scatter(vals, y_pos + jitter, color="steelblue", s=12, alpha=0.5, edgecolors="none")

    ax.axvline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([feat_cols[j] for j in order])
    ax.set_xlabel("Feature Impact on Predicted Rating (marginal contribution)")
    ax.set_title("Feature Impact Summary (SHAP-style Marginal Contributions)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "20_shap_summary.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.info("Fallback feature-impact summary plot saved to %s", FIG_DIR / "20_shap_summary.png")
    return {"status": "fallback_computed", "n_samples": len(X_sample)}


# ---------------------------------------------------------------------------
# Optimal Duration Analysis
# ---------------------------------------------------------------------------

def optimal_duration_by_genre(
    df: pd.DataFrame,
    genres: Optional[list[str]] = None,
    tolerance: Optional[float] = None,
    grid_points: Optional[int] = None,
) -> dict:
    """
    For each genre, estimate the runtime range associated with the highest
    predicted rating using the trained regression model.

    Parameters
    ----------
    df:
        Cleaned episode DataFrame.
    genres:
        Genres to analyse. Defaults to all genres with sufficient data.
    tolerance:
        Rating tolerance for identifying the 'good' runtime range.
    grid_points:
        Number of runtime grid points to evaluate.
    """
    cfg = load_config()
    tolerance = tolerance or cfg["optimal_duration"]["tolerance"]
    grid_points = grid_points or cfg["optimal_duration"]["grid_points"]
    min_n = cfg["features"]["min_genre_samples"]

    model_data = load_best_regression_model()
    pipe = model_data["pipeline"]
    feat_cols = model_data["feature_cols"]

    X_all, y_all, num_cols, cat_cols = prepare_modeling_data(df)
    X_all = X_all[[c for c in feat_cols if c in X_all.columns]]

    # Identify valid genres
    df_with_idx = df.loc[X_all.index].copy()
    genre_counts = df_with_idx["genre_primary"].value_counts()
    if genres is None:
        genres = genre_counts[genre_counts >= min_n].index.tolist()

    results = {}

    for genre in genres:
        genre_mask = df_with_idx["genre_primary"] == genre
        n_genre = genre_mask.sum()
        if n_genre < min_n:
            results[genre] = {"status": "insufficient_data", "n": int(n_genre)}
            log.warning("Genre '%s' has only %d samples; skipping.", genre, n_genre)
            continue

        genre_df = df_with_idx[genre_mask]
        rt = genre_df["episode_runtime_minutes"].dropna()
        if len(rt) < 10:
            results[genre] = {"status": "insufficient_runtime_data", "n": int(n_genre)}
            continue

        rt_min, rt_max = rt.quantile(0.05), rt.quantile(0.95)
        rt_grid = np.linspace(rt_min, rt_max, grid_points)

        # Representative sample for other features
        rep_row = X_all.loc[genre_mask].median(numeric_only=True).to_frame().T

        # Build prediction grid
        grid_rows = []
        for rt_val in rt_grid:
            row = rep_row.copy()
            if "episode_runtime_minutes" in row.columns:
                row["episode_runtime_minutes"] = rt_val
            if "genre_primary" in row.columns:
                row["genre_primary"] = genre
            grid_rows.append(row)

        grid_df = pd.concat(grid_rows, ignore_index=True)
        # Ensure all feat_cols present
        for col in feat_cols:
            if col not in grid_df.columns:
                grid_df[col] = np.nan
        grid_df = grid_df[[c for c in feat_cols if c in grid_df.columns]]

        try:
            preds = pipe.predict(grid_df)
        except Exception as exc:
            log.warning("Prediction failed for genre '%s': %s", genre, exc)
            results[genre] = {"status": "prediction_failed", "error": str(exc)}
            continue

        max_pred = float(np.max(preds))
        max_idx = int(np.argmax(preds))
        optimal_rt = float(rt_grid[max_idx])

        # Tolerance range
        threshold = max_pred - tolerance
        good_mask = preds >= threshold
        good_rts = rt_grid[good_mask]
        rt_range_low = float(good_rts.min()) if len(good_rts) else optimal_rt
        rt_range_high = float(good_rts.max()) if len(good_rts) else optimal_rt

        # Observed mean per bin for comparison
        obs_mean = float(genre_df["episode_rating"].mean())

        # Check if curve is flat (spread < 0.2)
        curve_range = float(np.max(preds) - np.min(preds))
        is_flat = curve_range < 0.2

        results[genre] = {
            "status": "ok" if not is_flat else "flat_curve",
            "n": int(n_genre),
            "rt_observed_range": [float(rt_min), float(rt_max)],
            "optimal_runtime": optimal_rt,
            "max_predicted_rating": max_pred,
            "tolerance_range": [rt_range_low, rt_range_high],
            "curve_range": curve_range,
            "observed_mean_rating": obs_mean,
            "runtime_grid": rt_grid.tolist(),
            "predicted_ratings": preds.tolist(),
        }
        if is_flat:
            log.warning(
                "Genre '%s': Prediction curve is flat (range=%.3f); "
                "reporting optimal duration is unreliable.", genre, curve_range
            )

    # Save
    # Convert to JSON-serializable (remove large arrays)
    results_save = {}
    for genre, r in results.items():
        r_save = {k: v for k, v in r.items() if k not in ["runtime_grid", "predicted_ratings"]}
        results_save[genre] = r_save

    with open(METRICS_DIR / "optimal_duration.json", "w") as f:
        json.dump(results_save, f, indent=2)

    # Plot curves for valid genres
    _plot_duration_curves(results)

    return results


def _plot_duration_curves(results: dict) -> None:
    """Plot predicted rating vs runtime for each genre."""
    valid = [
        (g, r) for g, r in results.items()
        if r.get("status") in ["ok", "flat_curve"]
        and "runtime_grid" in r
    ]
    if not valid:
        return

    n_cols = 3
    n_rows = (len(valid) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
    if n_rows == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for idx, (genre, r) in enumerate(valid):
        ax = axes[idx]
        x = r["runtime_grid"]
        y = r["predicted_ratings"]
        ax.plot(x, y, color="steelblue", linewidth=2)
        ax.axvline(r["optimal_runtime"], color="red", linestyle="--",
                   label=f'Best: {r["optimal_runtime"]:.0f} min')
        lo, hi = r["tolerance_range"]
        ax.axvspan(lo, hi, alpha=0.15, color="orange",
                   label=f"Good range: [{lo:.0f}, {hi:.0f}]")
        ax.set_title(genre, fontsize=10)
        ax.set_xlabel("Runtime (min)")
        ax.set_ylabel("Predicted Rating")
        ax.legend(fontsize=7)

    # Hide unused axes
    for idx in range(len(valid), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(
        "Predicted Rating vs Runtime by Genre\n"
        "(Orange = within tolerance of peak; Red line = best runtime)",
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "21_optimal_duration_curves.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved optimal duration curves to %s", FIG_DIR)
