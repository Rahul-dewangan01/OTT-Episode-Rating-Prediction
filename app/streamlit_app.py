"""
Streamlit Dashboard — OTT Episode Rating: Optimal Episode Length Study
7-page interactive dashboard with dark navy/teal theme.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="OTT Episode Rating Study",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS — dark navy / teal theme
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    /* Main background */
    .stApp { background-color: #0a1628; color: #e0e6f0; }
    /* Sidebar */
    section[data-testid="stSidebar"] { background-color: #0d1f3c; }
    section[data-testid="stSidebar"] * { color: #c8d8f0 !important; }
    /* Cards / metric boxes */
    div[data-testid="metric-container"] {
        background-color: #132040;
        border: 1px solid #1e6b8c;
        border-radius: 8px;
        padding: 12px;
    }
    /* DataFrames */
    .dataframe { background-color: #0d1f3c !important; color: #e0e6f0 !important; }
    /* Headers */
    h1, h2, h3 { color: #00c8b4 !important; }
    /* Tabs */
    .stTabs [data-baseweb="tab"] { color: #9db8d0; }
    .stTabs [aria-selected="true"] { color: #00c8b4 !important; border-bottom-color: #00c8b4 !important; }
    /* Buttons */
    .stButton button { background-color: #1e6b8c; color: white; border: none; border-radius: 6px; }
    .stButton button:hover { background-color: #00c8b4; color: #0a1628; }
    /* Info boxes */
    .stAlert { background-color: #132040; border-color: #1e6b8c; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Loading dataset…")
def load_data() -> pd.DataFrame | None:
    path = PROJECT_ROOT / "data" / "processed" / "episodes_clean.parquet"
    if not path.exists():
        return None
    return pd.read_parquet(path)


@st.cache_data
def load_regression_metrics() -> dict:
    path = PROJECT_ROOT / "artifacts" / "metrics" / "regression_metrics.json"
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


@st.cache_data
def load_classification_metrics() -> dict:
    path = PROJECT_ROOT / "artifacts" / "metrics" / "classification_metrics.json"
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


@st.cache_data
def load_optimal_duration() -> dict:
    path = PROJECT_ROOT / "artifacts" / "metrics" / "optimal_duration.json"
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


@st.cache_resource
def load_regression_model():
    try:
        import joblib
        path = PROJECT_ROOT / "artifacts" / "models" / "regression_best.joblib"
        if path.exists():
            return joblib.load(path)
    except Exception:
        pass
    return None


@st.cache_resource
def load_classification_model():
    try:
        import joblib
        path = PROJECT_ROOT / "artifacts" / "models" / "classification_best.joblib"
        if path.exists():
            return joblib.load(path)
    except Exception:
        pass
    return None


def show_figure(filename: str, caption: str = "") -> None:
    """Display a saved artifact figure if it exists."""
    fig_path = PROJECT_ROOT / "artifacts" / "figures" / filename
    if fig_path.exists():
        st.image(str(fig_path), caption=caption, use_column_width=True)
    else:
        st.info(f"Figure not yet generated: {filename}. Run the pipeline first.")


def data_not_ready_message():
    st.warning(
        "⚠️ Processed dataset not found. "
        "Please run the data pipeline first:\n\n"
        "```powershell\n"
        "cd ott-episode-rating\n"
        "python -m src.data.download\n"
        "python -m src.data.build_dataset\n"
        "```"
    )


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
st.sidebar.image("https://img.shields.io/badge/OTT%20Episode-Rating%20Study-00c8b4?style=for-the-badge", use_column_width=True)
st.sidebar.title("🎬 Navigation")

PAGES = [
    "🏠 Overview",
    "📊 Explore Data",
    "🔬 Statistical Analysis",
    "🤖 Model Performance",
    "⏱️ Optimal Episode Length",
    "🗂️ Clustering",
    "🎯 Prediction Playground",
]
page = st.sidebar.radio("Go to", PAGES)

st.sidebar.markdown("---")
st.sidebar.markdown("""
**Project:** OTT Episode Rating Study  
**Data:** IMDb Non-Commercial Datasets  
**Target:** Episode Rating (1–10)  
**Task:** Regression + Classification + Clustering  
""")

# Load data (used by most pages)
df = load_data()

# ===========================================================================
# PAGE 1: Overview
# ===========================================================================
if page == "🏠 Overview":
    st.title("🎬 OTT Episode Rating Study")
    st.subheader("Optimal Episode Length: A Statistical and ML Study")

    st.markdown("""
    > **Research Question:** Is there an episode-length range associated with higher ratings,
    > after controlling for genre, release year, season, episode position, and other metadata?

    This dashboard presents findings from a complete machine learning and statistical study
    of IMDb television episode ratings. We investigate whether runtime duration is meaningfully
    associated with viewer ratings, and if so, what range is optimal for different genres.
    """)

    col1, col2, col3, col4 = st.columns(4)

    if df is not None:
        with col1:
            st.metric("📺 Total Episodes", f"{len(df):,}")
        with col2:
            st.metric("📡 Unique Series", f"{df['series_id'].nunique():,}")
        with col3:
            st.metric("⭐ Avg Rating", f"{df['episode_rating'].mean():.2f}")
        with col4:
            st.metric("⏱️ Avg Runtime (min)", f"{df['episode_runtime_minutes'].mean():.1f}")
    else:
        data_not_ready_message()

    st.markdown("---")

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("🎯 Research Objectives")
        st.markdown("""
        1. Determine the relationship between episode runtime and rating
        2. Identify whether the relationship is linear or nonlinear
        3. Compare short, medium, and long episodes statistically
        4. Assess whether the relationship differs by genre
        5. Predict numerical episode ratings using supervised learning
        6. Classify episodes into rating categories
        7. Discover episode/show profiles using clustering
        8. Interpret model predictions and identify promising runtime ranges
        """)

    with col_right:
        st.subheader("📐 Methodology")
        st.markdown("""
        | Task | Approach |
        |------|----------|
        | **Correlation** | Pearson + Spearman |
        | **Group comparison** | ANOVA + Kruskal-Wallis + post-hoc |
        | **Nonlinearity** | Polynomial regression, AIC comparison |
        | **Genre interaction** | OLS with interaction terms (HC3 robust) |
        | **Regression** | Ridge, RandomForest, HistGradientBoosting |
        | **Classification** | Logistic, RandomForest, HistGradientBoosting |
        | **Clustering** | K-Means + PCA |
        | **Explainability** | SHAP + Permutation Importance |
        """)

    st.subheader("⚠️ Important Caveats")
    st.info("""
    - IMDb ratings are observational. Associations do not imply causation.
    - IMDb does not consistently supply runtime for all episodes.
    - Ratings may be affected by selection bias and vote counts.
    - Platform metadata is unavailable from IMDb; platform analysis is omitted.
    """)

# ===========================================================================
# PAGE 2: Explore Data
# ===========================================================================
elif page == "📊 Explore Data":
    st.title("📊 Explore Data")

    if df is None:
        data_not_ready_message()
        st.stop()

    # Summary statistics
    st.subheader("Dataset Summary")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Episodes", f"{len(df):,}")
    col2.metric("Series", f"{df['series_id'].nunique():,}")
    col3.metric("Genres", f"{df['genre_primary'].nunique()}")
    col4.metric("Missing Runtime", f"{df['episode_runtime_minutes'].isna().sum():,}")

    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs(["Ratings", "Runtime", "Genres", "Data Sample"])

    with tab1:
        st.subheader("Rating Distribution")
        show_figure("01_rating_distribution.png", "Distribution of IMDb episode ratings")

        st.subheader("Ratings by Duration Category")
        show_figure("05_rating_by_duration_category.png", "Rating distributions across Short / Medium / Long episodes")

        st.subheader("Ratings by Release Year")
        show_figure("06_ratings_by_year.png", "Average episode ratings over release years")

        # Quick stats
        if "episode_rating" in df.columns:
            st.markdown("**Rating Statistics**")
            st.dataframe(df["episode_rating"].describe().rename("episode_rating").to_frame().T.round(3))

            if "rating_category" in df.columns:
                st.markdown("**Rating Category Counts**")
                rc = df["rating_category"].value_counts()
                st.bar_chart(rc)

    with tab2:
        st.subheader("Runtime Distribution")
        show_figure("02_runtime_distribution.png", "Distribution of episode runtimes (minutes)")

        st.subheader("Runtime vs Rating")
        show_figure("03_runtime_vs_rating_scatter.png", "Scatter plot of runtime vs rating with smoothed trend")

        if "episode_runtime_minutes" in df.columns:
            st.markdown("**Runtime Statistics**")
            st.dataframe(df["episode_runtime_minutes"].describe().rename("runtime_min").to_frame().T.round(2))

            if "duration_category" in df.columns:
                st.markdown("**Duration Category Counts**")
                dc = df["duration_category"].value_counts()
                st.bar_chart(dc)

    with tab3:
        st.subheader("Genre Distribution")
        show_figure("10_genre_sample_sizes.png", "Number of episodes per primary genre")

        st.subheader("Runtime vs Rating by Genre")
        show_figure("04_runtime_rating_by_genre.png", "Runtime-rating relationship per genre")

        if "genre_primary" in df.columns:
            st.subheader("Filter by Genre")
            genres = ["All"] + sorted(df["genre_primary"].dropna().unique().tolist())
            selected = st.selectbox("Select a genre:", genres)
            if selected != "All":
                sub = df[df["genre_primary"] == selected]
            else:
                sub = df
            st.write(f"**{len(sub):,} episodes** for genre: *{selected}*")
            if "episode_rating" in sub.columns:
                st.dataframe(sub["episode_rating"].describe().rename("rating").to_frame().T.round(3))

    with tab4:
        st.subheader("Data Sample")
        display_cols = [c for c in [
            "episode_id", "series_title", "season_number", "episode_number",
            "episode_runtime_minutes", "episode_rating", "vote_count",
            "genre_primary", "duration_category", "rating_category"
        ] if c in df.columns]
        st.dataframe(df[display_cols].head(50), use_container_width=True)

        st.subheader("Missing Values")
        show_figure("07_missing_values.png", "Missing value heatmap")
        st.subheader("Vote Count Distribution")
        show_figure("08_vote_count_distribution.png", "Distribution of IMDb episode vote counts")
        missing = df.isnull().sum()
        missing = missing[missing > 0].sort_values(ascending=False)
        if missing.empty:
            st.success("No missing values in the processed dataset!")
        else:
            st.dataframe(missing.rename("missing_count").to_frame())

# ===========================================================================
# PAGE 3: Statistical Analysis
# ===========================================================================
elif page == "🔬 Statistical Analysis":
    st.title("🔬 Statistical Analysis")

    if df is None:
        data_not_ready_message()
        st.stop()

    st.markdown("""
    This section presents the results of statistical tests investigating the association
    between episode runtime and rating.
    """)

    tab1, tab2, tab3, tab4 = st.tabs([
        "Correlations", "Group Comparison", "Nonlinearity", "Genre Interaction"
    ])

    with tab1:
        st.subheader("Pearson and Spearman Correlations")
        st.markdown("""
        We compute both Pearson (linear) and Spearman (rank-based) correlations
        between episode runtime (minutes) and IMDb rating.
        """)

        # Try to load from saved results
        stats_path = PROJECT_ROOT / "artifacts" / "metrics" / "statistical_tests.json"
        if stats_path.exists():
            with open(stats_path) as f:
                stats = json.load(f)
            if "correlations" in stats:
                c = stats["correlations"]
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Pearson r", f"{c.get('pearson_r', 'N/A'):.4f}" if isinstance(c.get('pearson_r'), float) else "N/A")
                    st.metric("Pearson p-value", f"{c.get('pearson_p', 'N/A'):.4e}" if isinstance(c.get('pearson_p'), float) else "N/A")
                with col2:
                    st.metric("Spearman ρ", f"{c.get('spearman_r', 'N/A'):.4f}" if isinstance(c.get('spearman_r'), float) else "N/A")
                    st.metric("Spearman p-value", f"{c.get('spearman_p', 'N/A'):.4e}" if isinstance(c.get('spearman_p'), float) else "N/A")
        else:
            st.info("Statistical test results not yet computed. Run `python scripts/run_pipeline.py` to generate.")

        show_figure("03_runtime_vs_rating_scatter.png", "Runtime vs Rating scatter with smoothed trend")
        show_figure("09_correlation_heatmap.png", "Correlation heatmap of numeric features")

    with tab2:
        st.subheader("Runtime Group Comparison")
        st.markdown("""
        Episodes are grouped into **Short** (< 25 min), **Medium** (25–45 min), and **Long** (> 45 min).
        We test whether ratings differ significantly across groups using ANOVA and Kruskal-Wallis.
        """)

        if stats_path.exists():
            with open(stats_path) as f:
                stats = json.load(f)
            if "group_comparison" in stats:
                gc = stats["group_comparison"]
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**ANOVA**")
                    st.write(f"F-statistic: `{gc.get('anova_f', 'N/A')}`")
                    st.write(f"p-value: `{gc.get('anova_p', 'N/A')}`")
                with col2:
                    st.markdown("**Kruskal-Wallis**")
                    st.write(f"H-statistic: `{gc.get('kruskal_h', 'N/A')}`")
                    st.write(f"p-value: `{gc.get('kruskal_p', 'N/A')}`")
        else:
            st.info("Run the pipeline to see group comparison results.")

        show_figure("05_rating_by_duration_category.png", "Rating distributions by runtime category")

    with tab3:
        st.subheader("Polynomial Regression — Linear vs Quadratic Fit")
        st.markdown("""
        We compare linear and quadratic (degree-2 polynomial) OLS regression of rating on runtime.
        AIC comparison helps determine whether a nonlinear term significantly improves fit.
        """)

        if stats_path.exists():
            with open(stats_path) as f:
                stats = json.load(f)
            if "polynomial_regression" in stats:
                poly = stats["polynomial_regression"]
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Linear Model**")
                    st.write(f"R²: `{poly.get('linear_r2', 'N/A')}`")
                    st.write(f"AIC: `{poly.get('linear_aic', 'N/A')}`")
                with col2:
                    st.markdown("**Quadratic Model**")
                    st.write(f"R²: `{poly.get('quadratic_r2', 'N/A')}`")
                    st.write(f"AIC: `{poly.get('quadratic_aic', 'N/A')}`")
        else:
            st.info("Run the pipeline to see polynomial regression results.")

        show_figure("11_polynomial_regression.png", "Linear vs Quadratic polynomial regression fit")

    with tab4:
        st.subheader("Genre × Runtime Interaction Model")
        st.markdown("""
        OLS regression with robust standard errors (HC3) including runtime × genre interaction terms.
        Significant interactions would indicate that the runtime-rating relationship differs by genre.
        """)

        if stats_path.exists():
            with open(stats_path) as f:
                stats = json.load(f)
            if "genre_interaction" in stats:
                gi = stats["genre_interaction"]
                st.write(f"**Model R²:** `{gi.get('r2', 'N/A')}`")
                st.write(f"**Overall F-test p-value:** `{gi.get('f_pvalue', 'N/A')}`")
                if "interaction_pvalues" in gi:
                    st.markdown("**Significant Interaction Terms (p < 0.05):**")
                    ip = {k: v for k, v in gi["interaction_pvalues"].items() if isinstance(v, float) and v < 0.05}
                    if ip:
                        st.dataframe(pd.Series(ip).rename("p-value").to_frame().round(4))
                    else:
                        st.write("No significant interaction terms at α = 0.05.")
        else:
            st.info("Run the pipeline to see genre interaction model results.")

# ===========================================================================
# PAGE 4: Model Performance
# ===========================================================================
elif page == "🤖 Model Performance":
    st.title("🤖 Model Performance")

    reg_metrics = load_regression_metrics()
    cls_metrics = load_classification_metrics()

    tab1, tab2 = st.tabs(["Regression", "Classification"])

    with tab1:
        st.subheader("Regression — Predicting Episode Rating")
        st.markdown("""
        Target: **episode_rating** (continuous, 1–10).
        Evaluation: Group-aware train/test split (series kept together), GroupKFold CV.
        """)

        if not reg_metrics:
            st.info("No regression metrics found. Run the pipeline first.")
        else:
            best_reg = reg_metrics.get("best_model")
            models_dict = reg_metrics.get("models", reg_metrics)
            rows = []
            for name, m in models_dict.items():
                if isinstance(m, dict):
                    rows.append({
                        "Model": name,
                        "CV MAE (mean)": round(m.get("cv_mae_mean", float("nan")), 4),
                        "CV MAE (±std)": round(m.get("cv_mae_std", float("nan")), 4),
                        "Test MAE": round(m.get("test_mae", float("nan")), 4),
                        "Test RMSE": round(m.get("test_rmse", float("nan")), 4),
                        "Test R²": round(m.get("test_r2", float("nan")), 4),
                        "Best": "✓" if (m.get("is_best") or name == best_reg) else "",
                    })
            if rows:
                reg_df = pd.DataFrame(rows).sort_values("Test MAE")
                st.dataframe(reg_df, use_container_width=True)

        show_figure("12_actual_vs_predicted.png", "Actual vs Predicted ratings (best model)")
        show_figure("13_residuals.png", "Residual plot (best model)")
        show_figure("19_permutation_importance.png", "Feature permutation importance")
        show_figure("20_shap_summary.png", "SHAP summary plot (feature impact)")

    with tab2:
        st.subheader("Classification — Predicting Rating Category")
        st.markdown("""
        Target: **rating_category** — Low (< 6.0), Average (6.0–7.9), Highly Rated (≥ 8.0).
        Evaluation: Group-aware train/test split, class_weight='balanced'.
        """)

        if not cls_metrics:
            st.info("No classification metrics found. Run the pipeline first.")
        else:
            best_cls = cls_metrics.get("best_model")
            models_dict = cls_metrics.get("models", cls_metrics)
            rows = []
            for name, m in models_dict.items():
                if isinstance(m, dict):
                    cv_mean = m.get("cv_f1_mean", m.get("cv_f1_macro_mean", float("nan")))
                    cv_std = m.get("cv_f1_std", m.get("cv_f1_macro_std", float("nan")))
                    rows.append({
                        "Model": name,
                        "CV Macro-F1 (mean)": round(cv_mean, 4),
                        "CV Macro-F1 (±std)": round(cv_std, 4),
                        "Test Accuracy": round(m.get("test_accuracy", float("nan")), 4),
                        "Test Macro-F1": round(m.get("test_macro_f1", float("nan")), 4),
                        "Best": "✓" if (m.get("is_best") or name == best_cls) else "",
                    })
            if rows:
                cls_df = pd.DataFrame(rows).sort_values("Test Macro-F1", ascending=False)
                st.dataframe(cls_df, use_container_width=True)

        show_figure("14_confusion_matrix.png", "Confusion matrix (best classification model)")

# ===========================================================================
# PAGE 5: Optimal Episode Length
# ===========================================================================
elif page == "⏱️ Optimal Episode Length":
    st.title("⏱️ Optimal Episode Length by Genre")

    st.markdown("""
    Using the best regression model, we sweep episode runtimes across a grid
    (holding all other features at median values) and identify the runtime peak per genre.
    This is an **associative, not causal** finding.
    """)

    optimal = load_optimal_duration()

    if not optimal:
        st.info("""
        Optimal duration results not yet computed.
        Run the full pipeline first:
        ```powershell
        python scripts/run_pipeline.py
        ```
        """)
    else:
        show_figure("21_optimal_duration_curves.png", "Predicted rating vs runtime curves by genre")

        st.subheader("Optimal Runtime Ranges by Genre")

        rows = []
        for genre, info in optimal.items():
            if not isinstance(info, dict) or "optimal_runtime" not in info:
                continue
            tol_range = info.get("tolerance_range")
            if isinstance(tol_range, (list, tuple)) and len(tol_range) == 2:
                range_str = f"{tol_range[0]:.0f}–{tol_range[1]:.0f}"
            elif isinstance(info.get("range_low"), float):
                range_str = f"{info.get('range_low'):.0f}–{info.get('range_high'):.0f}"
            else:
                range_str = "N/A"
            peak = info.get("max_predicted_rating", info.get("peak_rating", float("nan")))
            is_flat = info.get("flat_curve", info.get("status") == "flat_curve")
            n_eps = info.get("n", info.get("n_episodes", "N/A"))
            rows.append({
                "Genre": genre,
                "Optimal Runtime (min)": round(info.get("optimal_runtime", float("nan")), 1),
                "Runtime Range (min)": range_str,
                "Peak Predicted Rating": round(peak, 3),
                "Flat Curve": "Yes" if is_flat else "No",
                "Sample Size": n_eps,
            })

        if rows:
            result_df = pd.DataFrame(rows)
            st.dataframe(result_df, use_container_width=True)

            st.warning("""
            **Interpretation note:** These curves reflect the model's learned associations,
            not guaranteed optima. The flat-curve flag indicates genres where runtime
            has little predicted effect on rating.
            """)

# ===========================================================================
# PAGE 6: Clustering
# ===========================================================================
elif page == "🗂️ Clustering":
    st.title("🗂️ Episode Clustering")

    st.markdown("""
    K-Means clustering groups episodes into profiles based on runtime, rating,
    vote count, season/episode position, and genre. PCA is used for 2D visualization.
    """)

    show_figure("15_kmeans_elbow.png", "Elbow curve — selecting number of clusters (K)")
    show_figure("16_silhouette_scores.png", "Silhouette scores per K")
    show_figure("17_pca_clusters.png", "PCA projection of episode clusters")
    show_figure("18_cluster_sizes.png", "Number of episodes per cluster")
    show_figure("19_cluster_heatmap.png", "Cluster feature profile heatmap")

    cluster_metrics_path = PROJECT_ROOT / "artifacts" / "metrics" / "clustering_metrics.json"
    if df is not None and "cluster" in df.columns:
        st.subheader("Cluster Profiles")
        profile_cols = [c for c in [
            "cluster", "episode_runtime_minutes", "episode_rating",
            "vote_count", "season_number", "episode_number"
        ] if c in df.columns]
        profile = df[profile_cols].groupby("cluster").mean().round(2)
        st.dataframe(profile, use_container_width=True)
    elif cluster_metrics_path.exists():
        with open(cluster_metrics_path) as f:
            cm = json.load(f)
        profiles = cm.get("cluster_profiles", [])
        if profiles:
            st.subheader("Cluster Profiles")
            st.dataframe(pd.DataFrame(profiles).set_index("cluster").round(2), use_container_width=True)
    elif df is None:
        data_not_ready_message()
    else:
        st.info("Cluster labels not found in dataset. Re-run the clustering step.")

# ===========================================================================
# PAGE 7: Prediction Playground
# ===========================================================================
elif page == "🎯 Prediction Playground":
    st.title("🎯 Prediction Playground")

    st.markdown("""
    Enter episode metadata and get a predicted rating and rating category from the trained models.
    Both models must be trained before predictions are available.
    """)

    reg_model = load_regression_model()
    cls_model = load_classification_model()

    if reg_model is None and cls_model is None:
        st.warning("No trained models found. Run `python scripts/run_pipeline.py` first.")
        st.stop()

    st.subheader("Episode Details")

    col1, col2, col3 = st.columns(3)
    with col1:
        runtime = st.slider("Episode Runtime (minutes)", 5, 200, 45, step=1)
        season = st.number_input("Season Number", min_value=1, max_value=20, value=1, step=1)
    with col2:
        episode_num = st.number_input("Episode Number", min_value=1, max_value=50, value=5, step=1)
        vote_count = st.number_input("Vote Count", min_value=10, max_value=100000, value=500, step=10)
    with col3:
        genre_options = ["Drama", "Comedy", "Crime", "Action", "Thriller", "Documentary", "Romance", "Horror", "Animation", "Adventure"]
        genre = st.selectbox("Primary Genre", genre_options)
        series_start_year = st.number_input("Series Start Year", min_value=1990, max_value=2024, value=2015, step=1)

    # Build input DataFrame
    input_dict = {
        "episode_runtime_minutes": [float(runtime)],
        "season_number": [float(season)],
        "episode_number": [float(episode_num)],
        "vote_count": [float(vote_count)],
        "genre_primary": [genre],
        "series_start_year": [float(series_start_year)],
    }

    # Add any other columns the model might need, with NaN as defaults
    extra_cols = ["episode_release_year", "series_age_at_episode_release", "runtime_missing"]
    for c in extra_cols:
        input_dict[c] = [np.nan]

    input_df = pd.DataFrame(input_dict)
    input_df["runtime_missing"] = False

    if st.button("🔮 Predict", use_container_width=True):
        col1, col2 = st.columns(2)

        # Regression prediction
        with col1:
            st.subheader("📈 Predicted Rating")
            if reg_model is not None:
                try:
                    pipeline = reg_model.get("pipeline") if isinstance(reg_model, dict) else reg_model
                    if pipeline is not None:
                        pred_rating = pipeline.predict(input_df)[0]
                        pred_rating = max(1.0, min(10.0, pred_rating))
                        st.metric("Predicted Rating", f"{pred_rating:.2f} / 10")
                        # Color code
                        if pred_rating >= 8.0:
                            st.success("🌟 Highly Rated — Top tier prediction!")
                        elif pred_rating >= 6.0:
                            st.info("👍 Average — Solid episode predicted.")
                        else:
                            st.warning("📉 Low — Below average prediction.")
                    else:
                        st.error("Could not extract pipeline from saved model.")
                except Exception as e:
                    st.error(f"Regression prediction failed: {e}")
            else:
                st.info("Regression model not trained yet.")

        # Classification prediction
        with col2:
            st.subheader("🏷️ Predicted Category")
            if cls_model is not None:
                try:
                    pipeline = cls_model.get("pipeline") if isinstance(cls_model, dict) else cls_model
                    if pipeline is not None:
                        pred_class = pipeline.predict(input_df)[0]
                        proba = None
                        if hasattr(pipeline, "predict_proba"):
                            try:
                                proba = pipeline.predict_proba(input_df)[0]
                                classes = pipeline.classes_
                            except Exception:
                                pass

                        st.metric("Predicted Category", pred_class)
                        if proba is not None:
                            st.markdown("**Class Probabilities:**")
                            for cls_name, prob in zip(classes, proba):
                                st.progress(float(prob), text=f"{cls_name}: {prob:.1%}")
                    else:
                        st.error("Could not extract pipeline from saved model.")
                except Exception as e:
                    st.error(f"Classification prediction failed: {e}")
            else:
                st.info("Classification model not trained yet.")

        # Duration category
        st.markdown("---")
        if runtime < 25:
            dur_cat = "Short (< 25 min)"
        elif runtime <= 45:
            dur_cat = "Medium (25–45 min)"
        else:
            dur_cat = "Long (> 45 min)"
        st.info(f"**Duration Category:** {dur_cat}")
        st.caption("⚠️ These are model predictions based on observed associations, not causal estimates.")
