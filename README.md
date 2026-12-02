# 🎬 OTT Episode Rating — Optimal Episode Length Study

> **Research Question:** Is there an episode-length range associated with higher ratings, after controlling for genre, release year, season and episode position, and other available metadata?

A complete, reproducible Machine Learning and Data Science course project using IMDb television episode data.

---

## 📐 Architecture

```mermaid
flowchart LR
    A["IMDb Datasets\n(TSV.GZ)"] -->|download.py| B["Raw Data\ndata/raw/"]
    B -->|build_dataset.py| C["Processed Data\ndata/processed/\n.parquet + .csv"]
    C -->|validate.py| D["Validated Dataset"]
    D -->|eda.py| E["EDA Figures\nartifacts/figures/"]
    D -->|statistical_tests.py| F["Statistical Results\nartifacts/metrics/"]
    D -->|preprocessing.py| G["Feature Matrix X\n+ Target y"]
    G -->|regression.py| H["Regression Models\nartifacts/models/"]
    G -->|classification.py| I["Classification Models\nartifacts/models/"]
    G -->|clustering.py| J["Cluster Labels\nartifacts/models/"]
    H -->|explainability.py| K["SHAP + Optimal Duration\nartifacts/metrics/"]
    H & I & J & K -->|streamlit_app.py| L["Interactive Dashboard"]
```

---

## 📁 Repository Structure

```
ott-episode-rating/
├── README.md                       ← You are here
├── requirements.txt                ← Python dependencies
├── .env.example                    ← TMDB API key placeholder
├── .gitignore
│
├── config/
│   └── config.yaml                 ← All configurable parameters
│
├── data/
│   ├── raw/                        ← Downloaded IMDb .tsv.gz files (git-ignored)
│   ├── interim/                    ← Intermediate joins (git-ignored)
│   ├── processed/                  ← episodes_clean.parquet + .csv
│   └── README.md                   ← Data schema documentation
│
├── src/
│   ├── data/
│   │   ├── download.py             ← IMDb file downloader
│   │   ├── build_dataset.py        ← 5-stage data pipeline
│   │   └── validate.py             ← Schema + integrity checks
│   ├── features/
│   │   └── preprocessing.py        ← ColumnTransformer, leakage guard
│   ├── analysis/
│   │   ├── eda.py                  ← 10+ EDA plot functions
│   │   └── statistical_tests.py    ← Pearson/Spearman/ANOVA/KW/OLS
│   ├── models/
│   │   ├── regression.py           ← 5 regression pipelines
│   │   ├── classification.py       ← 4 classification pipelines
│   │   ├── clustering.py           ← K-Means + PCA
│   │   ├── evaluation.py           ← Cross-model comparison utilities
│   │   └── explainability.py       ← SHAP + permutation importance + optimal duration
│   └── utils/
│       ├── config_loader.py        ← YAML config loader
│       └── logging_config.py       ← Logging factory
│
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_statistical_analysis.ipynb
│   ├── 04_regression.ipynb
│   ├── 05_classification.ipynb
│   └── 06_clustering_and_explainability.ipynb
│
├── app/
│   └── streamlit_app.py            ← 7-page interactive dashboard
│
├── scripts/
│   ├── run_pipeline.py             ← Full pipeline runner
│   └── run_all.py                  ← Convenience wrapper
│
├── tests/
│   ├── test_data_pipeline.py
│   ├── test_preprocessing.py
│   ├── test_models.py
│   └── test_no_data_leakage.py
│
├── artifacts/
│   ├── figures/                    ← All generated plots (git-ignored)
│   ├── metrics/                    ← JSON metrics files (git-ignored)
│   └── models/                     ← Saved model artifacts (git-ignored)
│
└── reports/
    ├── findings.md                 ← Research findings
    ├── limitations.md              ← Study limitations
    └── model_card.md               ← Model documentation
```

---

## 🚀 Quick Start (Windows / PowerShell)

### Prerequisites

- Python 3.11+ (64-bit) — [Download](https://python.org)
- Git (optional, for cloning)

### 1. Set up environment

```powershell
cd "e:\COLLEGE STUFFS\Subjects\3rd Year\sem 5\ML\project\ott-episode-rating"

# Create virtual environment (recommended)
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### 2. (Optional) Configure TMDB API

```powershell
# Copy the example env file
Copy-Item .env.example .env
# Edit .env and add your TMDB_API_KEY
notepad .env
```

### 3. Download IMDb data

```powershell
python -m src.data.download
```

This downloads ~600 MB from `https://datasets.imdbws.com/` and reuses files on re-run.

### 4. Build the dataset

```powershell
python -m src.data.build_dataset
```

### 5. Run the full pipeline

```powershell
python scripts/run_pipeline.py
```

Or skip individual steps:

```powershell
python scripts/run_pipeline.py --skip-download --skip-build
```

### 6. Run the dashboard

```powershell
streamlit run app/streamlit_app.py
```

Open `http://localhost:8501` in your browser.

### 7. Run tests

```powershell
python -m pytest tests/ -v
```

---

## 📊 Research Design

### Data Source

| File | Description |
|------|-------------|
| `title.basics.tsv.gz` | Episode/series metadata (title, genres, year, runtime) |
| `title.episode.tsv.gz` | Episode → series mapping (season, episode numbers) |
| `title.ratings.tsv.gz` | IMDb rating and vote count per title |

**Join key:** `episode.tconst` → `basics.tconst` → `ratings.tconst`

### Feature Engineering

| Feature | Description |
|---------|-------------|
| `episode_runtime_minutes` | Episode length in minutes (primary variable of interest) |
| `duration_category` | Short (< 25), Medium (25–45), Long (> 45) |
| `season_number` | Season position |
| `episode_number` | Episode position in season |
| `vote_count` | Number of IMDb votes (log-scaled in models) |
| `series_start_year` | Year series premiered |
| `genre_primary` | Primary genre |

### Leakage Prevention

The following columns are **never** used as model features:
- `episode_rating` (regression target)
- `rating_category` (classification target / derived from target)
- `episode_id`, `series_id`, `episode_title`, `series_title`, `source`

All train/test splits use **GroupShuffleSplit** with `groups=series_id` to ensure no series appears in both train and test.

### Rating Categories

| Category | Range |
|----------|-------|
| Low | < 6.0 |
| Average | 6.0 – 7.9 |
| Highly Rated | ≥ 8.0 |

---

## 🔬 Statistical Analyses

| Analysis | Method |
|----------|--------|
| Linear association | Pearson correlation |
| Monotonic association | Spearman correlation |
| Group comparison | One-way ANOVA + Kruskal-Wallis + post-hoc Bonferroni |
| Nonlinearity | Linear vs quadratic OLS (AIC comparison) |
| Genre moderation | OLS with runtime × genre interaction (HC3 robust SEs) |

---

## 🤖 ML Models

### Regression (target: `episode_rating`)

| Model | Notes |
|-------|-------|
| Dummy | Median baseline |
| LinearRegression | L2-regularized (Ridge) |
| Ridge | Explicit alpha tuning |
| RandomForest | 200 estimators |
| HistGradientBoosting | Best expected performer |

### Classification (target: `rating_category`)

| Model | Notes |
|-------|-------|
| Dummy | Most-frequent baseline |
| LogisticRegression | Multinomial, balanced |
| RandomForest | Balanced |
| HistGradientBoosting | Best expected performer |

---

## 🎛️ Dashboard Pages

| Page | Description |
|------|-------------|
| 🏠 Overview | Research question, objectives, caveats |
| 📊 Explore Data | Ratings, runtimes, genres, missing values |
| 🔬 Statistical Analysis | Correlations, ANOVA, polynomial fit, genre interaction |
| 🤖 Model Performance | Regression and classification metrics comparison |
| ⏱️ Optimal Episode Length | Genre-specific runtime-rating curves |
| 🗂️ Clustering | K-Means profiles, PCA visualization |
| 🎯 Prediction Playground | Interactive episode rating prediction |

---

## ⚠️ Important Limitations

1. **Observational data** — associations, not causal effects
2. **Missing runtime** — not all episodes have runtime; excluded from runtime analysis
3. **No platform metadata** — IMDb does not supply streaming platform; platform analysis omitted
4. **Vote count bias** — highly-voted episodes may have more stable ratings
5. **Series year vs episode year** — `series_start_year` used; episode-level air date often missing

---

## 📈 Key Results & Conclusion

- **Dataset:** `710,711` total episodes (`525,985` with non-missing runtime) across IMDb television series.
- **Statistical Tests:** Weak global linear correlation (`Pearson r = -0.0078`, `Spearman ρ = 0.0171`), significant group differences across Short/Medium/Long (`ANOVA F = 142.30, p = 1.64e-62`), nonlinear curvature (`Quadratic AIC = 1,513,793` vs. `Linear AIC = 1,514,716`), and significant `runtime × genre` interactions (`R² = 0.039`, `p < 0.001`).
- **Best Supervised Models (`HistGradientBoosting`):**
  - **Regression:** `Test MAE = 0.6827`, `Test RMSE = 0.9638`, `Test R² = 0.1125`
  - **Classification:** `Test Accuracy = 0.5128`, `Test Macro-F1 = 0.4283`
- **Optimal Duration by Genre:** Scripted genres (`Drama`, `Action`, `Comedy`, `Crime`) peak around `~60–61 min`, `Documentary` at `~46.6 min`, `Reality-TV` at `~30.6 min`, and `Animation` at `~23.6 min`.
- **Clustering (`K-Means, k = 4`):** `Silhouette = 0.1930`, separating standard early-season (`44.2%`), high-episode-count lower-rated (`14.9%`), popular high-vote hits (`24.2%`), and long-form late-season episodes (`16.7%`).
- **Conclusion:** Episode runtime has a modest, nonlinear, genre-dependent association with IMDb ratings, secondary to `series_start_year`, `genre_primary`, and `vote_count`. See [reports/findings.md](reports/findings.md) for full tables.

---

## 📜 License

Data: IMDb Non-Commercial License — https://developer.imdb.com/non-commercial-datasets/  
Code: For educational use — MLDS Course Project

---

## 👤 Author

MLDS Course Project — 3rd Year, Semester 5
Team-Rahul Dewangan, Omkar Kendre, Govind Das, Ajinkya
