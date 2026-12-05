# Data

Reddit's Developer Terms do not allow redistribution of comment text, so this repository holds **identifiers only**.

| File | Contents | Shared? |
|---|---|---|
| `comment_ids.csv` | `comment_id`, `post_id`, `subreddit`, `world`, `retrieval_query`, `created_utc` for every comment in the final analysis corpus | yes |
| `raw/gender_MASTER_clean.csv` | raw pull 1 (identity-related keyword queries) | no (local only) |
| `raw/products_MASTER_clean.csv` | raw pull 2 (menstrual-product keyword queries) | no (local only) |
| `raw/authors.csv` | optional salted-hash author IDs from `src/s00_hydrate_authors.py` | no |
| `processed/` | intermediate parquet files written by the pipeline | no |

## How the raw data were collected

> **Authors: please complete and check this section.** It also needs to go into the Methods (reviewer comment C3).

- **Tool:** the official Reddit API, accessed through PRAW (version ___).
- **Procedure:** keyword search (`subreddit.search(query, sort=___, time_filter="all", limit=None)`) in each subreddit. For every submission returned, the **full comment tree** was downloaded (`submission.comments.replace_more(limit=___)`).
  - Reddit's ~1,000-item cap applies to each search listing, not to the comments inside a thread. That is how 6,199 threads produced about 100k comments.
- **Query families:**
  - *Product queries* (file `products_MASTER_clean.csv`): ___
  - *Identity queries* (file `gender_MASTER_clean.csv`): ___
- **Subreddits searched:** see `results/tables/corpus_by_subreddit.csv`.
- **Pull date:** both raw files were written on 26 October 2025. The newest comment is dated 2025-10-26 and the oldest 2011-01-09.

## Rebuilding the corpus from IDs

1. Look up the IDs in `comment_ids.csv` through the Reddit API, 100 per call: `reddit.info(fullnames=["t1_<id>", ...])`.
2. Save the result as `data/raw/*.csv` with the columns listed in `src/s01_build_corpus.py`.
3. Run `python run_all.py`.

Comments that have since been deleted cannot be recovered. So expect small differences from the published numbers.
