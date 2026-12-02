"""
Exploratory Data Analysis functions.

All plotting functions save figures to artifacts/figures/
and return the matplotlib Figure object.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.config_loader import ROOT
from src.utils.logging_config import get_logger

log = get_logger(__name__)

FIG_DIR = ROOT / "artifacts" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

SNS_STYLE = "darkgrid"
PALETTE = "teal"
FIG_DPI = 120


def _save(fig: plt.Figure, name: str) -> Path:
    path = FIG_DIR / name
    fig.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    log.info("Saved figure: %s", path)
    return path


def plot_rating_distribution(df: pd.DataFrame) -> plt.Figure:
    """Histogram of episode ratings."""
    sns.set_style(SNS_STYLE)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df["episode_rating"].dropna(), bins=40, color="steelblue", ax=ax)
    ax.set_xlabel("IMDb Rating", fontsize=12)
    ax.set_ylabel("Episode Count", fontsize=12)
    ax.set_title("Distribution of Episode Ratings", fontsize=14)
    ax.axvline(df["episode_rating"].mean(), color="orange", linestyle="--",
               label=f'Mean: {df["episode_rating"].mean():.2f}')
    ax.axvline(df["episode_rating"].median(), color="red", linestyle=":",
               label=f'Median: {df["episode_rating"].median():.2f}')
    ax.legend()
    _save(fig, "01_rating_distribution.png")
    return fig


def plot_runtime_distribution(df: pd.DataFrame) -> plt.Figure:
    """Histogram of episode runtimes."""
    rt = df["episode_runtime_minutes"].dropna()
    sns.set_style(SNS_STYLE)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(rt, bins=60, color="teal", ax=ax)
    ax.set_xlabel("Runtime (minutes)", fontsize=12)
    ax.set_ylabel("Episode Count", fontsize=12)
    ax.set_title("Distribution of Episode Runtimes", fontsize=14)
    ax.axvline(rt.mean(), color="orange", linestyle="--",
               label=f"Mean: {rt.mean():.1f} min")
    ax.axvline(rt.median(), color="red", linestyle=":",
               label=f"Median: {rt.median():.1f} min")
    ax.legend()
    _save(fig, "02_runtime_distribution.png")
    return fig


def plot_runtime_vs_rating_scatter(df: pd.DataFrame) -> plt.Figure:
    """Scatter plot of runtime vs rating with LOWESS smoothing."""
    sub = df[["episode_runtime_minutes", "episode_rating"]].dropna()
    # Sample for performance if large
    if len(sub) > 8000:
        sub = sub.sample(8000, random_state=42)

    sns.set_style(SNS_STYLE)
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.scatter(
        sub["episode_runtime_minutes"],
        sub["episode_rating"],
        alpha=0.15, s=8, color="steelblue", label="Episodes"
    )
    # LOWESS trend
    from statsmodels.nonparametric.smoothers_lowess import lowess
    smoothed = lowess(
        sub["episode_rating"].values,
        sub["episode_runtime_minutes"].values,
        frac=0.3,
    )
    ax.plot(smoothed[:, 0], smoothed[:, 1], color="crimson",
            linewidth=2.5, label="LOWESS trend")
    ax.set_xlabel("Episode Runtime (minutes)", fontsize=12)
    ax.set_ylabel("IMDb Rating", fontsize=12)
    ax.set_title("Episode Runtime vs. IMDb Rating", fontsize=14)
    ax.legend()
    _save(fig, "03_runtime_vs_rating_scatter.png")
    return fig


def plot_runtime_vs_rating_by_genre(df: pd.DataFrame, top_n: int = 6) -> plt.Figure:
    """Facet scatter by top genres."""
    top_genres = (
        df["genre_primary"]
        .value_counts()
        .head(top_n)
        .index.tolist()
    )
    sub = df[df["genre_primary"].isin(top_genres)]
    sub = sub[["episode_runtime_minutes", "episode_rating", "genre_primary"]].dropna()

    g = sns.FacetGrid(
        sub, col="genre_primary", col_wrap=3,
        height=3.5, aspect=1.2, sharey=True,
    )
    g.map_dataframe(
        sns.scatterplot,
        x="episode_runtime_minutes",
        y="episode_rating",
        alpha=0.2, s=10, color="steelblue",
    )
    g.set_axis_labels("Runtime (min)", "Rating")
    g.set_titles(col_template="{col_name}")
    g.figure.suptitle("Runtime vs Rating by Genre", y=1.02, fontsize=13)
    path = FIG_DIR / "04_runtime_rating_by_genre.png"
    g.figure.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    log.info("Saved figure: %s", path)
    return g.figure


def plot_rating_by_duration_category(df: pd.DataFrame) -> plt.Figure:
    """Box plots of rating for each duration category."""
    order = ["Short", "Medium", "Long"]
    order = [o for o in order if o in df["duration_category"].values]
    sns.set_style(SNS_STYLE)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.boxplot(
        data=df, x="duration_category", y="episode_rating",
        order=order, palette="Set2", ax=ax
    )
    ax.set_xlabel("Duration Category", fontsize=12)
    ax.set_ylabel("IMDb Rating", fontsize=12)
    ax.set_title("Rating Distribution by Duration Category", fontsize=14)
    _save(fig, "05_rating_by_duration_category.png")
    return fig


def plot_ratings_by_year(df: pd.DataFrame) -> plt.Figure:
    """Median rating over series start year."""
    col = "series_start_year" if "series_start_year" in df.columns else None
    if col is None:
        fig, ax = plt.subplots()
        ax.text(0.5, 0.5, "No year data available", ha="center", va="center")
        return fig
    sub = df[[col, "episode_rating"]].dropna()
    sub = sub[sub[col].between(1980, 2025)]
    yearly = sub.groupby(col)["episode_rating"].agg(["median", "count"]).reset_index()
    yearly.columns = [col, "median_rating", "count"]

    sns.set_style(SNS_STYLE)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(yearly[col], yearly["median_rating"], color="teal", alpha=0.7)
    ax.set_xlabel("Series Start Year", fontsize=12)
    ax.set_ylabel("Median Rating", fontsize=12)
    ax.set_title("Median Episode Rating by Series Start Year", fontsize=14)
    _save(fig, "06_ratings_by_year.png")
    return fig


def plot_missing_values(df: pd.DataFrame) -> plt.Figure:
    """Bar chart of missing value percentages."""
    miss_pct = (df.isna().mean() * 100).sort_values(ascending=True)
    miss_pct = miss_pct[miss_pct > 0]
    sns.set_style(SNS_STYLE)
    fig, ax = plt.subplots(figsize=(8, max(4, len(miss_pct) * 0.5)))
    miss_pct.plot(kind="barh", color="salmon", ax=ax)
    ax.set_xlabel("Missing (%)", fontsize=12)
    ax.set_title("Missing Value Percentages", fontsize=14)
    for i, v in enumerate(miss_pct):
        ax.text(v + 0.3, i, f"{v:.1f}%", va="center", fontsize=9)
    _save(fig, "07_missing_values.png")
    return fig


def plot_vote_count_distribution(df: pd.DataFrame) -> plt.Figure:
    """Log-scaled vote count distribution."""
    votes = df["vote_count"].dropna()
    sns.set_style(SNS_STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(votes, bins=50, color="purple", ax=axes[0])
    axes[0].set_xlabel("Vote Count")
    axes[0].set_title("Vote Count (Linear Scale)")

    sns.histplot(np.log1p(votes), bins=50, color="purple", ax=axes[1])
    axes[1].set_xlabel("log(1 + Vote Count)")
    axes[1].set_title("Vote Count (Log Scale)")
    fig.suptitle("Distribution of Vote Counts", fontsize=14)
    _save(fig, "08_vote_count_distribution.png")
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Heatmap of numeric feature correlations."""
    num_cols = [
        c for c in [
            "episode_runtime_minutes", "episode_rating", "vote_count",
            "season_number", "episode_number", "series_start_year",
        ] if c in df.columns
    ]
    corr = df[num_cols].corr()
    sns.set_style("white")
    fig, ax = plt.subplots(figsize=(8, 6))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f",
        cmap="coolwarm", center=0, ax=ax,
        square=True, linewidths=0.5,
    )
    ax.set_title("Correlation Heatmap", fontsize=14)
    _save(fig, "09_correlation_heatmap.png")
    return fig


def plot_genre_sample_sizes(df: pd.DataFrame, top_n: int = 15) -> plt.Figure:
    """Bar chart of genre sample sizes."""
    counts = df["genre_primary"].value_counts().head(top_n)
    sns.set_style(SNS_STYLE)
    fig, ax = plt.subplots(figsize=(10, 5))
    counts.plot(kind="bar", color="steelblue", ax=ax)
    ax.set_xlabel("Genre", fontsize=12)
    ax.set_ylabel("Episode Count", fontsize=12)
    ax.set_title(f"Sample Sizes by Genre (Top {top_n})", fontsize=14)
    ax.tick_params(axis="x", rotation=45)
    _save(fig, "10_genre_sample_sizes.png")
    return fig


def run_full_eda(df: pd.DataFrame) -> None:
    """Run all EDA plots and log a summary."""
    log.info("Running full EDA on %d rows...", len(df))
    plot_rating_distribution(df)
    plot_runtime_distribution(df)
    plot_runtime_vs_rating_scatter(df)
    plot_runtime_vs_rating_by_genre(df)
    plot_rating_by_duration_category(df)
    plot_ratings_by_year(df)
    plot_missing_values(df)
    plot_vote_count_distribution(df)
    plot_correlation_heatmap(df)
    plot_genre_sample_sizes(df)
    log.info("EDA complete. Figures saved to %s", FIG_DIR)
