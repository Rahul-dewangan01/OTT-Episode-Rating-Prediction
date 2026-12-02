# Data Directory

This directory holds data at three stages of processing.

## raw/
Original downloaded IMDb `.tsv.gz` files. **Never commit these.**

## interim/
Merged episode-level data before cleaning. Intermediate artifact.

## processed/
Clean, analysis-ready dataset (`episodes_clean.parquet` and `.csv`).

## Data Sources
- **IMDb Non-Commercial Datasets**: https://developer.imdb.com/non-commercial-datasets/
- Files: `title.basics.tsv.gz`, `title.episode.tsv.gz`, `title.ratings.tsv.gz`
- License: For non-commercial use only.

## Schema (processed dataset)
| Column | Type | Description |
|---|---|---|
| episode_id | str | IMDb tconst for episode |
| series_id | str | IMDb tconst for parent series |
| episode_title | str | Episode title |
| series_title | str | Series primary title |
| season_number | float | Season number (may be missing) |
| episode_number | float | Episode number within season |
| episode_runtime_minutes | float | Episode duration in minutes |
| episode_rating | float | IMDb user rating (1–10) |
| vote_count | int | Number of IMDb votes |
| series_start_year | float | Year series premiered |
| genre_primary | str | First listed genre |
| genres | str | Pipe-separated genre list |
| duration_category | str | Short / Medium / Long |
| rating_category | str | Low / Average / Highly Rated |
| source | str | Data provenance tag |
| runtime_missing | bool | True if runtime was originally missing |
