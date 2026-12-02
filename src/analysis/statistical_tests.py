"""
Statistical analyses for the OTT Episode Rating project.

Covers:
  A. Pearson & Spearman correlations
  B. ANOVA / Kruskal-Wallis for duration groups
  C. Polynomial regression (OLS)
  D. Genre interaction model
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

if __package__ is None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.config_loader import load_config, ROOT
from src.utils.logging_config import get_logger

log = get_logger(__name__)

FIG_DIR = ROOT / "artifacts" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR = ROOT / "artifacts" / "metrics"
METRICS_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# A. Correlations
# ---------------------------------------------------------------------------

def compute_correlations(df: pd.DataFrame) -> dict:
    """Compute Pearson and Spearman correlations between runtime and rating."""
    sub = df[["episode_runtime_minutes", "episode_rating"]].dropna()
    n = len(sub)
    pearson_r, pearson_p = stats.pearsonr(sub["episode_runtime_minutes"], sub["episode_rating"])
    spearman_r, spearman_p = stats.spearmanr(sub["episode_runtime_minutes"], sub["episode_rating"])

    result = {
        "n": n,
        "pearson_r": float(pearson_r),
        "pearson_p": float(pearson_p),
        "spearman_r": float(spearman_r),
        "spearman_p": float(spearman_p),
    }
    log.info(
        "Correlations (n=%d): Pearson r=%.4f p=%.4g | Spearman r=%.4f p=%.4g",
        n, pearson_r, pearson_p, spearman_r, spearman_p
    )
    return result


# ---------------------------------------------------------------------------
# B. Duration group comparison
# ---------------------------------------------------------------------------

def duration_group_comparison(df: pd.DataFrame) -> dict:
    """ANOVA and Kruskal-Wallis across duration categories."""
    sub = df[["duration_category", "episode_rating"]].dropna()
    groups = {}
    for cat in ["Short", "Medium", "Long"]:
        g = sub[sub["duration_category"] == cat]["episode_rating"].values
        if len(g) > 0:
            groups[cat] = g

    if len(groups) < 2:
        log.warning("Fewer than 2 duration groups with data; skipping group comparison.")
        return {"error": "insufficient_groups"}

    group_vals = list(groups.values())
    f_stat, anova_p = stats.f_oneway(*group_vals)
    h_stat, kw_p = stats.kruskal(*group_vals)

    # Effect size: eta-squared for ANOVA
    all_vals = np.concatenate(group_vals)
    grand_mean = all_vals.mean()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in group_vals)
    ss_total = sum((v - grand_mean) ** 2 for v in all_vals)
    eta_sq = float(ss_between / ss_total) if ss_total > 0 else 0.0

    # Group descriptive stats
    group_stats = {
        cat: {
            "n": len(g),
            "mean": float(g.mean()),
            "median": float(np.median(g)),
            "std": float(g.std()),
        }
        for cat, g in groups.items()
    }

    result = {
        "groups": group_stats,
        "anova_f": float(f_stat),
        "anova_p": float(anova_p),
        "kruskal_h": float(h_stat),
        "kruskal_p": float(kw_p),
        "eta_squared": eta_sq,
    }

    # Pairwise Dunn-like: Mann-Whitney with Bonferroni correction
    from itertools import combinations
    cats = list(groups.keys())
    pairwise = {}
    n_pairs = len(list(combinations(cats, 2)))
    for c1, c2 in combinations(cats, 2):
        u_stat, p_val = stats.mannwhitneyu(groups[c1], groups[c2], alternative="two-sided")
        p_corrected = min(p_val * n_pairs, 1.0)  # Bonferroni
        pairwise[f"{c1}_vs_{c2}"] = {
            "u_stat": float(u_stat),
            "p_value": float(p_val),
            "p_bonferroni": float(p_corrected),
        }
    result["pairwise"] = pairwise

    log.info(
        "Duration groups: ANOVA F=%.3f p=%.4g | KW H=%.3f p=%.4g | eta2=%.4f",
        f_stat, anova_p, h_stat, kw_p, eta_sq
    )
    return result


# ---------------------------------------------------------------------------
# C. Polynomial regression
# ---------------------------------------------------------------------------

def polynomial_regression(df: pd.DataFrame) -> dict:
    """Fit linear and quadratic OLS models for runtime -> rating."""
    sub = df[["episode_runtime_minutes", "episode_rating"]].dropna()
    x = sub["episode_runtime_minutes"].values
    y = sub["episode_rating"].values

    # Linear
    X_lin = sm.add_constant(x)
    mod_lin = sm.OLS(y, X_lin).fit()

    # Quadratic
    X_quad = sm.add_constant(np.column_stack([x, x**2]))
    mod_quad = sm.OLS(y, X_quad).fit()

    result = {
        "n": len(sub),
        "linear": {
            "r2": float(mod_lin.rsquared),
            "aic": float(mod_lin.aic),
            "bic": float(mod_lin.bic),
            "coef_intercept": float(mod_lin.params[0]),
            "coef_runtime": float(mod_lin.params[1]),
            "pvalue_runtime": float(mod_lin.pvalues[1]),
        },
        "quadratic": {
            "r2": float(mod_quad.rsquared),
            "aic": float(mod_quad.aic),
            "bic": float(mod_quad.bic),
            "coef_intercept": float(mod_quad.params[0]),
            "coef_runtime": float(mod_quad.params[1]),
            "coef_runtime2": float(mod_quad.params[2]),
            "pvalue_runtime2": float(mod_quad.pvalues[2]),
        },
    }

    # LRT-style: compare AIC
    result["preferred_model"] = (
        "quadratic" if mod_quad.aic < mod_lin.aic - 2 else "linear"
    )

    log.info(
        "Poly regression: Linear R2=%.4f AIC=%.1f | Quad R2=%.4f AIC=%.1f",
        mod_lin.rsquared, mod_lin.aic,
        mod_quad.rsquared, mod_quad.aic,
    )

    # Plot
    fig, ax = plt.subplots(figsize=(9, 5))
    x_grid = np.linspace(x.min(), x.max(), 300)
    ax.scatter(x, y, alpha=0.1, s=8, color="steelblue", label="Data")
    ax.plot(x_grid,
            mod_lin.params[0] + mod_lin.params[1] * x_grid,
            "orange", linewidth=2, label="Linear fit")
    ax.plot(x_grid,
            mod_quad.params[0] + mod_quad.params[1] * x_grid + mod_quad.params[2] * x_grid**2,
            "crimson", linewidth=2.5, linestyle="--", label="Quadratic fit")
    ax.set_xlabel("Runtime (minutes)")
    ax.set_ylabel("Rating")
    ax.set_title("Polynomial Regression: Runtime vs Rating")
    ax.legend()
    path = FIG_DIR / "11_polynomial_regression.png"
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    result["figure_path"] = str(path)
    return result


# ---------------------------------------------------------------------------
# D. Genre interaction model
# ---------------------------------------------------------------------------

def genre_interaction_model(df: pd.DataFrame, min_genre_n: int = 100) -> dict:
    """OLS with runtime, runtime^2, genre, and runtime*genre interactions."""
    cfg = load_config()
    min_n = cfg["features"].get("min_genre_samples", min_genre_n)

    sub = df[["episode_runtime_minutes", "episode_rating", "genre_primary",
               "season_number", "episode_number", "series_start_year"]].dropna(
        subset=["episode_runtime_minutes", "episode_rating", "genre_primary"]
    ).copy()

    # Keep only genres with enough data
    genre_counts = sub["genre_primary"].value_counts()
    valid_genres = genre_counts[genre_counts >= min_n].index
    sub = sub[sub["genre_primary"].isin(valid_genres)].copy()
    sub["runtime2"] = sub["episode_runtime_minutes"] ** 2
    sub["genre_primary"] = sub["genre_primary"].astype("category")
    sub = sub.fillna({
        "season_number": sub["season_number"].median(),
        "episode_number": sub["episode_number"].median(),
        "series_start_year": sub["series_start_year"].median(),
    })

    formula = (
        "episode_rating ~ episode_runtime_minutes + runtime2 "
        "+ C(genre_primary) "
        "+ episode_runtime_minutes:C(genre_primary) "
        "+ season_number + episode_number + series_start_year"
    )
    try:
        mod = smf.ols(formula, data=sub).fit(cov_type="HC3")
        result = {
            "n": len(sub),
            "n_genres": len(valid_genres),
            "r2": float(mod.rsquared),
            "r2_adj": float(mod.rsquared_adj),
            "aic": float(mod.aic),
            "f_pvalue": float(mod.f_pvalue),
            "summary_text": mod.summary().as_text(),
        }
        log.info(
            "Genre interaction model: n=%d genres=%d R2=%.4f R2_adj=%.4f",
            len(sub), len(valid_genres), mod.rsquared, mod.rsquared_adj,
        )
        # Save summary
        summary_path = METRICS_DIR / "genre_interaction_model_summary.txt"
        summary_path.write_text(mod.summary().as_text(), encoding="utf-8")
        result["summary_path"] = str(summary_path)
    except Exception as exc:
        log.error("Genre interaction model failed: %s", exc)
        result = {"error": str(exc)}

    return result


def run_all_statistical_tests(df: pd.DataFrame) -> dict:
    """Run all statistical analyses and return results dict."""
    results = {}
    log.info("Running correlation analysis...")
    results["correlations"] = compute_correlations(df)
    log.info("Running duration group comparison...")
    results["duration_groups"] = duration_group_comparison(df)
    log.info("Running polynomial regression...")
    results["polynomial"] = polynomial_regression(df)
    log.info("Running genre interaction model...")
    results["genre_interaction"] = genre_interaction_model(df)
    return results
