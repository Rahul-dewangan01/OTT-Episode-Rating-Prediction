# Research Findings

## Project: OTT Episode Rating — Optimal Episode Length Study

### Research Question
> Is there an episode-length range associated with higher ratings after controlling for genre, release year, season and episode position, and other available metadata?

### Final Conclusion
**Yes — there is a modest, nonlinear, and genre-dependent association between episode runtime and IMDb rating, rather than a single universal optimal length.** Runtime alone explains very little variance (`R² < 0.002`), whereas release era, genre, and audience engagement (`vote_count`) are stronger predictors. Overall, medium-to-hour-long episodes (`~35–61 min`) for scripted genres (`Drama`, `Crime`, `Action`, `Comedy`) and shorter runtimes (`~24 min`) for `Animation` align with higher predicted ratings. All findings are **associative, not causal**.

---

## 1. Correlation Analysis (Runtime vs Rating)

Evaluated on `n = 525,985` episodes with non-missing runtime and rating:

| Measure | Value | p-value | Interpretation |
|---------|-------|---------|----------------|
| Pearson `r` | `-0.0078` | `1.40e-08` | Negligible linear association |
| Spearman `ρ` | `+0.0171` | `1.98e-35` | Very weak positive rank-based association |

**Interpretation:** Global linear correlation is near zero because optimal runtimes differ across genres (e.g., 24-minute animation vs. 60-minute drama). With `n = 525,985`, even tiny correlations are statistically significant (`p < 1e-7`), so effect size matters more than p-value.

> ⚠️ Correlation does not imply causation. Confounders (genre, production budget, fan bases) affect ratings independently of runtime.

---

## 2. Runtime Group Comparison

Episodes are categorized as **Short** (`< 25 min`), **Medium** (`25–45 min`), and **Long** (`> 45 min`).

| Test | Statistic | p-value | Conclusion |
|------|-----------|---------|-----------|
| One-way ANOVA | `F = 142.30` | `1.64e-62` | Significant rating difference across groups |
| Kruskal-Wallis H | `H = 196.04` | `2.70e-43` | Significant non-parametric difference across groups |

---

## 3. Nonlinearity Assessment

Linear vs. Quadratic (degree-2) OLS regression of `episode_rating` on `episode_runtime_minutes` (`n = 525,985`):

| Model | R² | AIC | Verdict |
|-------|-----|-----|---------|
| Linear | `0.000061` | `1,514,715.86` | Negligible linear fit |
| Quadratic | `0.001817` | `1,513,793.41` | **Preferred** (`ΔAIC = -922.45`); statistically significant curvature |

The substantially lower AIC confirms a **nonlinear** relationship between runtime and rating, though runtime alone accounts for less than `0.2%` of rating variance.

---

## 4. Genre × Runtime Interaction

OLS regression with HC3-robust standard errors (`n = 525,803`, `53` model degrees of freedom, `R² = 0.039`, `Adj. R² = 0.039`, `F = 307.8`, `p < 0.001`) including `runtime`, `runtime²`, `genre_primary`, `runtime × genre_primary` interactions, `season_number`, `episode_number`, and `series_start_year`:

- **Significant `runtime × genre` interactions (`p < 0.05`):** `Adult` (`0.002`), `Adventure` (`<0.001`), `Animation` (`<0.001`), `Biography` (`<0.001`), `Comedy` (`<0.001`), `Crime` (`<0.001`), `Documentary` (`<0.001`), `Game-Show` (`<0.001`), `Music` (`<0.001`), `Mystery` (`0.012`), `News` (`<0.001`), `Reality-TV` (`0.032`), `Sci-Fi` (`<0.001`), `Sport` (`0.001`), `Talk-Show` (`<0.001`), `Unknown` (`0.001`), `Western` (`0.004`).
- **Non-significant interaction slope vs. baseline (`p ≥ 0.05`):** `Drama` (`0.895`), `Family` (`0.937`), `Fantasy` (`0.068`), `History` (`0.270`), `Horror` (`0.407`), `Romance` (`0.679`), `Thriller` (`0.770`).

This confirms that the runtime–rating slope **differs by genre**.

---

## 5. Predictive Model Performance

Evaluated with group-aware splits (`GroupShuffleSplit` 80/20 on `series_id`, `train = 423,760`, `test = 102,225`) and 5-fold `GroupKFold` CV.

### Regression (target: `episode_rating`)

| Model | CV MAE (±std) | Test MAE | Test RMSE | Test R² | Best |
|-------|---------------|----------|-----------|---------|------|
| Dummy (median) | `0.7376 (±0.0146)` | `0.7343` | `1.0232` | `-0.0003` | |
| LinearRegression | `0.7157 (±0.0123)` | `0.7032` | `0.9811` | `0.0803` | |
| Ridge | `0.7157 (±0.0124)` | `0.7032` | `0.9812` | `0.0800` | |
| RandomForest | `0.7004 (±0.0108)` | `0.6990` | `0.9854` | `0.0722` | |
| **HistGradientBoosting** | **`0.6914 (±0.0089)`** | **`0.6827`** | **`0.9638`** | **`0.1125`** | **✓** |

**Top Permutation Importances (HistGradientBoosting, MAE decrease):**
1. `series_start_year` (`0.0672`)
2. `genre_primary` (`0.0645`)
3. `vote_count` (`0.0622`)
4. `episode_runtime_minutes` (`0.0533`)
5. `episode_number` (`0.0272`)
6. `episode_release_year` (`0.0262`)
7. `season_number` (`0.0218`)

### Classification (target: `rating_category` — Low `<6.0`, Average `6.0–7.9`, Highly Rated `≥8.0`)

| Model | CV Macro-F1 (±std) | Test Accuracy | Test Macro-F1 | Best |
|-------|--------------------|---------------|---------------|------|
| Dummy | `0.2589 (±0.0011)` | `0.6427` | `0.2608` | |
| LogisticRegression | `0.3476 (±0.0056)` | `0.3693` | `0.3494` | |
| RandomForest | `0.3932 (±0.0095)` | `0.4339` | `0.3981` | |
| **HistGradientBoosting** | **`0.4311 (±0.0111)`** | **`0.5128`** | **`0.4283`** | **✓** |

---

## 6. Optimal Episode Duration by Genre

Using `HistGradientBoosting` predictions across a 200-point runtime grid (holding other features at genre medians; tolerance `0.2` rating points):

| Genre | Episodes (`n`) | Optimal Runtime | Tolerance Range | Peak Predicted Rating | Flat Curve? |
|-------|---------------:|----------------:|----------------:|----------------------:|-------------|
| **Drama** | 57,575 | 60.8 min | 22.7–84.4 min | 7.749 | No |
| **Action** | 101,000 | 60.6 min | 11.7–83.0 min | 7.833 | No |
| **Comedy** | 136,762 | 60.6 min | 19.7–62.0 min | 7.668 | No |
| **Crime** | 59,478 | 60.6 min | 25.0–84.4 min | 7.705 | No |
| **Adventure** | 43,593 | 60.7 min | 19.7–63.0 min | 7.648 | No |
| **Game-Show** | 13,801 | 60.5 min | 29.0–84.4 min | 7.597 | No |
| **Documentary** | 29,981 | 46.6 min | 22.6–66.0 min | 7.452 | No |
| **Reality-TV** | 20,229 | 30.6 min | 21.0–69.0 min | 7.477 | No |
| **Animation** | 32,618 | 23.6 min | 10.6–30.0 min | 7.588 | No |

*(Full 25-genre results are stored in `artifacts/metrics/optimal_duration.json` and plotted in `artifacts/figures/21_optimal_duration_curves.png`. Note: `Western` exhibited a flat curve with range `0.183 < 0.2`.)*

---

## 7. Episode Clustering (K-Means, `k = 4`)

K-Means on `525,985` episodes using standardized `episode_runtime_minutes`, `episode_rating`, `log_vote_count`, `log_season_number`, and `log_episode_number` achieved **Silhouette Score = `0.1930`** (`inertia = 1,655,362.6`):

| Cluster | Episodes | Avg Runtime | Avg Rating | Profile |
|---------|---------:|------------:|-----------:|---------|
| **0** | 232,625 (44.2%) | 34.8 min | 7.73 | Standard early-season niche episodes (~32 votes) |
| **1** | 78,152 (14.9%) | 31.0 min | 6.04 | High-episode-count / lower-rated shows (~25+ episodes/season) |
| **2** | 127,261 (24.2%) | 38.3 min | 7.78 | Popular high-engagement hit episodes (~584 votes) |
| **3** | 87,947 (16.7%) | 56.6 min | 7.33 | Long-form / late-season multi-season episodes (~Season 11) |

---

## 8. Key Takeaways

1. Runtime has a **statistically detectable but practically modest** association with IMDb rating (`R² < 0.002` alone).
2. The relationship is **nonlinear** (`Quadratic AIC` improves by `922.45` over linear).
3. The runtime–rating association **differs by genre** — scripted genres peak around ~60 min, documentaries around ~47 min, reality TV around ~31 min, and animation around ~24 min.
4. `HistGradientBoosting` outperforms linear and Random Forest baselines (`Test MAE = 0.6827`, `Test R² = 0.1125` for regression; `Macro-F1 = 0.4283` for classification), with `series_start_year`, `genre_primary`, and `vote_count` ranking ahead of runtime.
5. These are **associative findings** from observational IMDb data, not causal claims.
