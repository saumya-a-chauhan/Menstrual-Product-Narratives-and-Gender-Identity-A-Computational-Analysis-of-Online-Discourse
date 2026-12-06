# Data

Reddit's Developer Terms do not allow redistribution of comment text, so this repository holds **identifiers only**.

| File | Contents | Shared? |
|---|---|---|
| `comment_ids.csv` | `comment_id`, `post_id`, `subreddit`, `world`, `retrieval_query`, `created_utc` for every comment in the final analysis corpus | yes |
| `raw/gender_MASTER_clean.csv` | raw pull 1 (identity-related keyword queries) | no (local only) |
| `raw/products_MASTER_clean.csv` | raw pull 2 (menstrual-product keyword queries) | no (local only) |
| `processed/` | intermediate parquet files written by the pipeline | no |

## How the raw data were collected

Script: `src/collection/reddit_scraper.py`. It is a credential-free copy of the team's scraper notebook; the logic, API calls, keyword lists and output columns are unchanged.

- **Tool:** the official Reddit API, accessed through PRAW 7.8.1 (run in Google Colab).
- **Procedure:** for every subreddit × sort order (`relevance`, `top`, `new`) × keyword, the script ran `subreddit.search('<keyword>', sort=<sort>, time_filter="all", limit=1000)`. Multi-word keywords were searched as quoted phrases.
  - Each submission was kept once (deduplicated on post ID within a pull).
  - For every submission it downloaded the **full comment tree** with `submission.comments.replace_more(limit=None)`.
  - Reddit's ~1,000-item cap applies to each search listing, not to the comments inside a thread. That is how ~6,200 threads produced about 100k comments.
- **Product keywords (23)**, in file `products_MASTER_clean.csv`: menstrual cup, period panty, period underwear, sustainable period, eco-friendly period, tampons, sanitary napkins, pads, menstrual cup fear, menstrual cup and virginity, messy cup, cup unhygienic, period underwear unhygienic, tampon virgin, cup stigma, period cup messy, reusable pad, cloth pads, TSS, toxic shock, pads unhygienic, menstrual disc, cup leaking.
- **Identity keywords (28)**, in file `gender_MASTER_clean.csv`: non-binary menstruation, trans menstruation, menstruators not woman, gender inclusive menstruation, period gender dysphoria, they bleed, non-binary menstruation terms, she bleeds, periods=womanhood, girls who bleed, queer menstruation, gender neutral menstrual products, non binary periods help, woman's issue, female problem, aunt flo, lady time, feminine hygiene, trans man period, ftm period, period shame, bleeding while trans, genderfluid period, period dysphoria, person who menstruates, people who bleed, man who menstruates, menstruator.
- **Subreddits searched:**
  - Product subreddits: menstruation, Periods, menstrualcups, PeriodUnderwear, WomensHealth, MenstrualHealth, PeriodTalk, SustainableLiving, PeriodPanties, sustainablePeriods.
  - Identity subreddits: ftm, MtF, trans, transgender, asktransgender, NonBinary, genderfluid, lgbt, LGBTQ, AskLGBT, LGBTeens (+ Periods, menstruation, MenstrualHealth, PeriodTalk).
  - The product file contains comments from all 16 subreddits that returned results, so the product keywords were searched in both lists. The identity file covers the identity list plus r/Periods and r/menstruation.
  - Five listed subreddits returned no threads: MenstrualHealth, PeriodTalk, SustainableLiving, PeriodPanties, sustainablePeriods. Counts per subreddit are in `results/tables/corpus_by_subreddit.csv`.
- **Analytic worlds** are defined by **subreddit**, not by keyword pull (see `src/config.py`). Product World: Periods, menstruation, menstrualcups, PeriodUnderwear, WomensHealth. Identity World: the 11 LGBTQ+/trans subreddits.
- **Pull date:** both raw files were written on 26 October 2025. The newest comment is dated 2025-10-26 and the oldest 2011-01-09.
- **No personal data:** usernames/author IDs were not collected (no PII). Statistical inference is therefore clustered by thread.
- **Lexicons:** the scraper contains no analysis lexicon. Its keywords only decided *which threads were retrieved*. Inclusive/exclusive classification uses `lexicons/lexicons.json` on all comments in those threads.

## Rebuilding the corpus from IDs

1. Look up the IDs in `comment_ids.csv` through the Reddit API, 100 per call: `reddit.info(fullnames=["t1_<id>", ...])`.
2. Save the result as `data/raw/*.csv` with the columns listed in `src/s01_build_corpus.py`.
3. Run `python run_all.py`.

Comments that have since been deleted cannot be recovered. So expect small differences from the published numbers.
