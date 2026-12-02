"""
K-Means clustering to identify episode profiles.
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
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.config_loader import load_config, ROOT
from src.utils.logging_config import get_logger

log = get_logger(__name__)

MODEL_DIR = ROOT / "artifacts" / "models"
METRICS_DIR = ROOT / "artifacts" / "metrics"
FIG_DIR = ROOT / "artifacts" / "figures"
for d in [MODEL_DIR, METRICS_DIR, FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

CLUSTER_FEATURES = [
    "episode_runtime_minutes",
    "episode_rating",
    "vote_count",
    "season_number",
    "episode_number",
]


def prepare_cluster_data(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare numeric features for clustering.

    Parameters
    ----------
    df:
        Raw episode DataFrame containing at least some of the
        ``CLUSTER_FEATURES`` columns.

    Returns
    -------
    pd.DataFrame
        Cleaned sub-DataFrame ready for the preprocessing pipeline.
        ``vote_count`` is replaced by ``log_vote_count`` (log1p transform).
    """
    avail = [c for c in CLUSTER_FEATURES if c in df.columns]
    sub = df[avail].copy()
    sub = sub.dropna(subset=["episode_runtime_minutes", "episode_rating"])
    # Log-transform right-skewed count/position features to prevent extreme outliers
    # (e.g. year-based season numbers or daily soap episode numbers) from collapsing clusters
    if "vote_count" in sub.columns:
        sub["log_vote_count"] = np.log1p(sub["vote_count"].clip(lower=0))
        sub = sub.drop(columns=["vote_count"])
    if "season_number" in sub.columns:
        sub["log_season_number"] = np.log1p(sub["season_number"].clip(lower=0))
        sub = sub.drop(columns=["season_number"])
    if "episode_number" in sub.columns:
        sub["log_episode_number"] = np.log1p(sub["episode_number"].clip(lower=0))
        sub = sub.drop(columns=["episode_number"])
    return sub


def run_clustering(
    df: pd.DataFrame,
    k: Optional[int] = None,
) -> dict:
    """Run K-Means clustering on episode data.

    Steps
    -----
    1. Prepare features via :func:`prepare_cluster_data`.
    2. Build a median-impute + standard-scale preprocessing pipeline.
    3. Sweep ``k_range`` to build elbow and silhouette curves.
    4. Fit the final model with the chosen *k*.
    5. Save plots, the fitted pipeline + model, and a JSON metrics file.

    Parameters
    ----------
    df:
        Episode-level DataFrame (e.g. from the feature-engineering stage).
    k:
        Number of clusters to use for the final model.  If ``None`` the
        value from ``config.yaml`` (``models.clustering.default_k``) is used.

    Returns
    -------
    dict
        Dictionary containing ``k``, ``silhouette_score``, ``inertia``,
        elbow data, silhouette data, and per-cluster profiles.
    """
    cfg = load_config()
    seed = cfg["project"]["random_seed"]
    k_range = cfg["models"]["clustering"]["k_range"]
    default_k = cfg["models"]["clustering"]["default_k"]
    if k is None:
        k = default_k

    sub = prepare_cluster_data(df)
    if sub.empty:
        raise ValueError(
            "prepare_cluster_data returned an empty DataFrame. "
            "Check that 'episode_runtime_minutes' and 'episode_rating' "
            "columns are present and not all-NaN."
        )

    feat_cols = list(sub.columns)
    log.info("Cluster features: %s", feat_cols)

    # ------------------------------------------------------------------
    # Preprocessing pipeline
    # ------------------------------------------------------------------
    preprocess = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    X = preprocess.fit_transform(sub)

    # ------------------------------------------------------------------
    # Elbow + silhouette sweep
    # ------------------------------------------------------------------
    inertias: list[float] = []
    silhouettes: list[tuple[int, float]] = []
    k_vals = list(range(int(k_range[0]), int(k_range[1]) + 1))
    log.info("Computing elbow curve for k=%s ...", k_vals)

    for ki in k_vals:
        km = KMeans(n_clusters=ki, random_state=seed, n_init=10)
        labels = km.fit_predict(X)
        inertias.append(float(km.inertia_))
        if ki > 1:
            sil = _safe_silhouette(X, labels, seed)
            silhouettes.append((ki, float(sil)))

    _plot_elbow(k_vals, inertias)
    _plot_silhouette(silhouettes)

    # ------------------------------------------------------------------
    # Fit final model
    # ------------------------------------------------------------------
    log.info("Fitting K-Means with k=%d ...", k)
    final_km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = final_km.fit_predict(X)
    sil_final = _safe_silhouette(X, labels, seed)

    sub = sub.copy()
    sub["cluster"] = labels

    # ------------------------------------------------------------------
    # Cluster profiles
    # ------------------------------------------------------------------
    profiles: list[dict] = []
    for ci in range(k):
        mask = sub["cluster"] == ci
        cluster_df = sub[mask]
        profile: dict = {"cluster": int(ci), "n": int(mask.sum())}
        for col in feat_cols:
            if col in cluster_df.columns:
                profile[f"mean_{col}"] = float(cluster_df[col].mean())
            else:
                profile[f"mean_{col}"] = None
        profiles.append(profile)

    _plot_pca(X, labels, k)
    _plot_cluster_sizes(labels, k)
    _plot_cluster_heatmap(sub, feat_cols, k)

    # ------------------------------------------------------------------
    # Persist artifacts
    # ------------------------------------------------------------------
    model_path = MODEL_DIR / "clustering_kmeans.joblib"
    joblib.dump(
        {
            "pipeline": preprocess,
            "kmeans": final_km,
            "feature_cols": feat_cols,
            "k": k,
        },
        model_path,
    )
    log.info("Clustering model saved → %s", model_path)

    result = {
        "k": k,
        "silhouette_score": float(sil_final),
        "inertia": float(final_km.inertia_),
        "elbow_data": {"k": k_vals, "inertia": inertias},
        "silhouette_data": silhouettes,
        "cluster_profiles": profiles,
    }
    metrics_path = METRICS_DIR / "clustering_metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(result, f, indent=2)
    log.info("Clustering metrics saved → %s", metrics_path)

    log.info(
        "Clustering done: k=%d, silhouette=%.4f, inertia=%.1f",
        k,
        sil_final,
        final_km.inertia_,
    )
    return result


# ---------------------------------------------------------------------------
# Private plotting helpers
# ---------------------------------------------------------------------------

def _safe_silhouette(X: np.ndarray, labels: np.ndarray, seed: int) -> float:
    """Compute silhouette score on a sample, falling back safely if a sample has <2 labels."""
    if len(np.unique(labels)) < 2:
        return 0.0
    sample_size = min(5000, len(X))
    try:
        return float(silhouette_score(X, labels, sample_size=sample_size, random_state=seed))
    except ValueError:
        try:
            return float(silhouette_score(X, labels, sample_size=min(20000, len(X)), random_state=seed))
        except ValueError:
            return 0.0


def _plot_elbow(k_vals: list[int], inertias: list[float]) -> None:
    """Save the K-Means elbow curve to *figures/15_kmeans_elbow.png*."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(k_vals, inertias, marker="o", color="steelblue", linewidth=2)
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Inertia (Within-cluster SSE)")
    ax.set_title("Elbow Curve for K-Means Clustering")
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "15_kmeans_elbow.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.debug("Elbow curve saved.")


def _plot_silhouette(silhouettes: list[tuple[int, float]]) -> None:
    """Save the silhouette score curve to *figures/16_silhouette_scores.png*."""
    if not silhouettes:
        log.warning("No silhouette data to plot (k_range too small?).")
        return
    ks = [s[0] for s in silhouettes]
    sils = [s[1] for s in silhouettes]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ks, sils, marker="s", color="teal", linewidth=2)
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Silhouette Score")
    ax.set_title("Silhouette Scores by k")
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "16_silhouette_scores.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.debug("Silhouette plot saved.")


def _plot_pca(X: np.ndarray, labels: np.ndarray, k: int) -> None:
    """Save a 2-D PCA scatter of clusters to *figures/17_pca_clusters.png*."""
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    fig, ax = plt.subplots(figsize=(9, 7))
    scatter = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=labels,
        cmap="tab10",
        alpha=0.4,
        s=10,
    )
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} var)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} var)")
    ax.set_title(f"PCA Projection of {k} Clusters")
    plt.colorbar(scatter, ax=ax, label="Cluster")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "17_pca_clusters.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.debug("PCA cluster plot saved.")


def _plot_cluster_sizes(labels: np.ndarray, k: int) -> None:
    """Save a bar chart of cluster sizes to *figures/18_cluster_sizes.png*."""
    unique, counts = np.unique(labels, return_counts=True)
    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(
        [f"Cluster {i}" for i in unique],
        counts,
        color="mediumpurple",
        alpha=0.8,
        edgecolor="black",
        linewidth=0.6,
    )
    # Annotate bars with count
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(counts) * 0.01,
            str(count),
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Episode Count")
    ax.set_title("Cluster Sizes")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "18_cluster_sizes.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.debug("Cluster size bar chart saved.")


def _plot_cluster_heatmap(
    sub: pd.DataFrame,
    feat_cols: list[str],
    k: int,
) -> None:
    """Save a heatmap of mean feature values per cluster to *figures/19_cluster_heatmap.png*.

    Each cell shows the standardised mean so columns with different
    magnitudes can be compared on the same colour scale.
    """
    # Build a (k × n_features) matrix of cluster means
    means = (
        sub.groupby("cluster")[feat_cols]
        .mean()
        .reindex(range(k))
    )
    # Z-score across clusters so features are comparable
    means_z = (means - means.mean()) / means.std().replace(0, 1)

    fig, ax = plt.subplots(figsize=(max(8, len(feat_cols) * 1.5), max(5, k)))
    sns.heatmap(
        means_z,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        ax=ax,
        linewidths=0.5,
        cbar_kws={"label": "Z-score of mean"},
    )
    ax.set_title("Cluster Feature Profiles (Z-scored means)")
    ax.set_xlabel("Feature")
    ax.set_ylabel("Cluster")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "19_cluster_heatmap.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    log.debug("Cluster heatmap saved.")


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def load_clustering_model() -> dict:
    """Load the persisted K-Means artefact from disk.

    Returns
    -------
    dict
        Dictionary with keys ``pipeline``, ``kmeans``, ``feature_cols``,
        and ``k``.

    Raises
    ------
    FileNotFoundError
        If the model has not been trained yet.
    """
    path = MODEL_DIR / "clustering_kmeans.joblib"
    if not path.exists():
        raise FileNotFoundError(
            f"No saved clustering model found at {path}. "
            "Run run_clustering() first to train and save the model."
        )
    return joblib.load(path)


def predict_clusters(df: pd.DataFrame) -> np.ndarray:
    """Assign cluster labels to new episode data using the saved model.

    Parameters
    ----------
    df:
        Episode DataFrame containing the same feature columns used during
        training (missing columns are tolerated via the median imputer).

    Returns
    -------
    np.ndarray
        Integer cluster label for each row in *df* (after dropping rows
        that lack both ``episode_runtime_minutes`` and ``episode_rating``).
    """
    artefact = load_clustering_model()
    pipeline: Pipeline = artefact["pipeline"]
    kmeans: KMeans = artefact["kmeans"]
    feat_cols: list[str] = artefact["feature_cols"]

    sub = prepare_cluster_data(df)
    # Align columns to what the model was trained on
    for col in feat_cols:
        if col not in sub.columns:
            sub[col] = np.nan
    sub = sub[feat_cols]

    X = pipeline.transform(sub)
    return kmeans.predict(X)
