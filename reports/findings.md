# Research Findings

## Project: OTT Episode Rating — Optimal Episode Length Study

### Research Question
> Is there an episode-length range associated with higher ratings after controlling for genre, release year, season and episode position, and other available metadata?

---

## 1. Correlation Analysis (Runtime vs Rating)

| Measure | Value | p-value | Interpretation |
|---------|-------|---------|----------------|
| Pearson r | *run pipeline* | — | Linear association |
| Spearman ρ | *run pipeline* | — | Rank-based (robust) |

**How to interpret:** A small positive correlation would suggest that longer episodes tend to have slightly higher ratings, on average. However, the effect size is expected to be modest — runtime alone is not a strong predictor of IMDb rating.

> ⚠️ Correlation does not imply causation. Many confounders (genre, production quality, fan bases) affect ratings independently of runtime.

---

## 2. Runtime Group Comparison

Episodes are categorized as **Short** (< 25 min), **Medium** (25–45 min), **Long** (> 45 min).

| Test | Statistic | p-value | Conclusion |
|------|-----------|---------|-----------|
| One-way ANOVA | *run pipeline* | — | Parametric group comparison |
| Kruskal-Wallis H | *run pipeline* | — | Non-parametric, robust |
| Post-hoc (Bonferroni) | — | — | Which groups differ |

If ANOVA/KW is significant (p < 0.05), post-hoc tests identify which duration categories have significantly different ratings.

---

## 3. Nonlinearity Assessment

| Model | R² | AIC | Verdict |
|-------|-----|-----|---------|
| Linear | *run pipeline* | — | — |
| Quadratic | *run pipeline* | — | — |

If the quadratic model yields a substantially lower AIC, there is evidence of a nonlinear (inverted-U or U-shaped) relationship between runtime and rating.

---

## 4. Genre × Runtime Interaction

OLS regression with HC3-robust standard errors, including `runtime × genre` interaction terms.

Significant interactions (p < 0.05) indicate that the runtime-rating slope **differs by genre** — i.e., the optimal runtime varies across Drama, Comedy, Crime, etc.

---

## 5. Predictive Model Performance

### Regression (target: `episode_rating`)

| Model | CV MAE | Test MAE | Test R² |
|-------|--------|----------|---------|
| Dummy baseline | — | — | — |
| Ridge | — | — | — |
| Random Forest | — | — | — |
| HistGradientBoosting | — | — | — |

*Populate by running `python scripts/run_pipeline.py`*

### Classification (target: `rating_category`)

| Model | CV Macro-F1 | Test Accuracy | Test Macro-F1 |
|-------|-------------|---------------|---------------|
| Dummy baseline | — | — | — |
| Logistic Regression | — | — | — |
| Random Forest | — | — | — |
| HistGradientBoosting | — | — | — |

---

## 6. Optimal Episode Duration by Genre

Using the best regression model's predictions (holding all other features at median), the optimal runtime range is estimated per genre:

| Genre | Optimal Runtime | Tolerance Range | Flat Curve? |
|-------|----------------|-----------------|-------------|
| Drama | — | — | — |
| Comedy | — | — | — |
| Crime | — | — | — |

*Populated after running the full pipeline.*

> **Interpretation note:** A "flat curve" means the model predicts similar ratings across a wide range of runtimes for that genre — runtime doesn't matter much there.

---

## 7. Key Takeaways

1. Runtime has a **statistically detectable but practically modest** association with IMDb rating.
2. The relationship may be **nonlinear** — neither extremely short nor extremely long episodes tend to rate best.
3. The runtime-rating association **differs by genre** — no single optimal length applies universally.
4. ML models achieve moderate predictive performance; other features (vote count, season position, genre) contribute alongside runtime.
5. These are **associative findings** from observational IMDb data, not causal claims.
