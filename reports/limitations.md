# Limitations

## Project: OTT Episode Rating — Optimal Episode Length Study

---

## 1. Observational Design — No Causal Claims

IMDb ratings are collected from voluntary users, not a controlled experiment. We cannot manipulate episode length and observe the effect. All findings describe **associations** found in historical data, not causal relationships.

Confounders that affect both runtime choice and rating (and are not fully controlled):
- Production budget
- Show reputation / franchise value
- Cast and creative team
- Network or streaming platform (unavailable in IMDb data)
- Fan communities and review-bombing

---

## 2. Missing Runtime Data

IMDb does not consistently report episode runtime for all titles. Episodes with missing runtime are:
- Excluded from runtime-specific analyses (correlations, group comparisons, optimal duration)
- Tracked via the `runtime_missing` indicator column

If missingness is correlated with show quality (e.g., older or lower-profile shows are more likely to have missing runtimes), this may introduce **selection bias**.

---

## 3. Vote Count Bias

IMDb ratings with very few votes are unreliable. A minimum threshold of **10 votes** is applied. However:
- Popular shows have thousands of votes per episode; niche shows may barely meet the threshold
- This unequal representation may skew findings toward highly-engaged fan communities
- Low-vote ratings near the threshold may still be noisy

---

## 4. No Streaming Platform Metadata

IMDb's non-commercial datasets do not include reliable streaming platform labels. Therefore:
- **No platform-specific analysis** is performed
- Claims about Netflix vs. cable vs. premium cable runtimes cannot be supported from this data

---

## 5. Episode-Level vs Series-Level Year

IMDb's `startYear` field at the episode level is frequently missing. The project uses `series_start_year` (the premiere year of the parent series) as a proxy temporal feature. This:
- Does not capture the actual air year of the individual episode
- Conflates a multi-year series into a single year
- May reduce the usefulness of this feature for long-running shows

---

## 6. Rating Scale and Distribution

IMDb ratings theoretically range 1–10, but in practice:
- Most episode ratings cluster between **6.0 and 9.0**
- The distribution is **left-skewed** (few truly bad episodes have enough votes to survive the threshold)
- This limits the discriminative power of regression models and inflates accuracy for "Average" category in classification

---

## 7. Genre Simplification

IMDb assigns multiple genres per title. This project uses the **first listed genre** as `genre_primary`. This:
- Loses information from multi-genre episodes
- The ordering of genres in IMDb may not reflect importance
- Genre definitions are broad (e.g., "Drama" covers thousands of diverse shows)

---

## 8. Non-Representative Sample

IMDb users who rate episodes skew toward:
- English-language content
- More popular platforms and shows
- Highly-engaged fan communities

The dataset may not represent the full global OTT/television landscape.

---

## 9. Temporal Stability

Viewer ratings can change over time as new users discover older shows. The ratings captured represent a **point-in-time snapshot**, not a stable ground truth.
