# Model Card

## Project: OTT Episode Rating — Optimal Episode Length Study

**Data source:** IMDb Non-Commercial Datasets (https://developer.imdb.com/non-commercial-datasets/)  
**License:** IMDb Non-Commercial Use Only  
**Intended use:** Educational / MLDS course project

---

## Models

### 1. Episode Rating Regressor

| Property | Value |
|----------|-------|
| **Task** | Regression — predict IMDb episode rating (1.0–10.0) |
| **Target** | `episode_rating` (continuous) |
| **Best model** | **HistGradientBoostingRegressor** (`CV MAE = 0.6914`, `Test MAE = 0.6827`, `Test RMSE = 0.9638`, `Test R² = 0.1125`) |
| **Candidate models** | Dummy (median baseline), Ridge, LinearRegression, RandomForest, HistGradientBoosting |
| **Primary metric** | Mean Absolute Error (MAE) |
| **Secondary metrics** | RMSE, R² |
| **CV strategy** | GroupKFold (groups = `series_id`, 5 folds) |
| **Train/Test split** | GroupShuffleSplit (80/20, groups = `series_id`) |
| **Artifact** | `artifacts/models/regression_best.joblib` |
| **Metrics file** | `artifacts/metrics/regression_metrics.json` |

---

### 2. Episode Rating Classifier

| Property | Value |
|----------|-------|
| **Task** | Multi-class classification — Low / Average / Highly Rated |
| **Target** | `rating_category` (3 classes) |
| **Class boundaries** | Low < 6.0 · Average 6.0–7.9 · Highly Rated ≥ 8.0 |
| **Best model** | **HistGradientBoostingClassifier** (`CV Macro-F1 = 0.4311`, `Test Accuracy = 0.5128`, `Test Macro-F1 = 0.4283`) |
| **Candidate models** | Dummy, LogisticRegression, RandomForest, HistGradientBoosting |
| **Class imbalance** | `class_weight='balanced'` |
| **Primary metric** | Macro F1-score |
| **Secondary metrics** | Accuracy, per-class precision/recall |
| **CV strategy** | GroupKFold (groups = `series_id`, 5 folds) |
| **Train/Test split** | GroupShuffleSplit (80/20, groups = `series_id`) |
| **Artifact** | `artifacts/models/classification_best.joblib` |
| **Metrics file** | `artifacts/metrics/classification_metrics.json` |

---

### 3. Episode Clusterer

| Property | Value |
|----------|-------|
| **Task** | Unsupervised clustering — episode profile discovery |
| **Algorithm** | K-Means (`k = 4`, `Silhouette = 0.1930`, `Inertia = 1,655,362.6` on `n = 525,985`) |
| **Features** | `episode_runtime_minutes`, `episode_rating`, `log_vote_count`, `log_season_number`, `log_episode_number` (StandardScaled) |
| **K selection** | Elbow method + silhouette score (`k = 2..10`) |
| **Visualization** | PCA 2-component projection |
| **Artifact** | `artifacts/models/clustering_kmeans.joblib` (`artifacts/metrics/clustering_metrics.json`) |

---

## Features Used

| Feature | Type | Processing |
|---------|------|-----------|
| `episode_runtime_minutes` | Numeric | StandardScaler |
| `season_number` | Numeric | StandardScaler |
| `episode_number` | Numeric | StandardScaler |
| `vote_count` | Numeric | log1p → StandardScaler |
| `series_start_year` | Numeric | StandardScaler |
| `genre_primary` | Categorical | OneHotEncoder |

### Leakage Prevention

These columns are **never** used as model features:

| Column | Reason Excluded |
|--------|----------------|
| `episode_rating` | Regression target |
| `rating_category` | Classification target / derived from target |
| `episode_id` | Identifier — no predictive signal |
| `series_id` | Used as group variable only |
| `episode_title` | Free text identifier |
| `series_title` | Free text identifier |
| `source` | Data provenance, not predictive |

---

## Explainability

| Method | Implementation |
|--------|---------------|
| Permutation Importance | `sklearn.inspection.permutation_importance` on test set |
| SHAP | `shap.TreeExplainer` (RandomForest/HGB) or `KernelExplainer` fallback |
| Optimal Duration Curves | Grid sweep of `episode_runtime_minutes` (5–120 min, 100 points) per genre, holding other features at median |

---

## Known Limitations

1. Models are trained on observational IMDb data — **predictions are associative, not causal**
2. Runtime data is missing for a subset of episodes — these are excluded from training
3. Rating distribution is skewed (concentrated 6–9); models may struggle with extreme ratings
4. Group-aware splits prevent episode-level leakage but cannot prevent confounding by unmeasured show-level factors
5. SHAP values for HistGradientBoosting use the KernelExplainer fallback, which is approximate

---

## Evaluation Figures

| Figure | Description |
|--------|-------------|
| `12_actual_vs_predicted.png` | Regression: actual vs predicted scatter |
| `13_residuals.png` | Regression: residual plot |
| `14_confusion_matrix.png` | Classification: confusion matrix |
| `19_permutation_importance.png` | Feature importance ranking |
| `20_shap_summary.png` | SHAP beeswarm summary |
| `21_optimal_duration_curves.png` | Genre-specific runtime-rating curves |

---

## How to Reproduce

```powershell
cd ott-episode-rating
python -m src.data.download        # Download IMDb data
python -m src.data.build_dataset   # Build processed dataset
python scripts/run_pipeline.py     # Full pipeline: EDA + stats + models + explainability
```
