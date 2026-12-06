# Menstrual Product Narratives and Gender Identity: A Computational Analysis of Online Discourse

This repository contains the code, lexicons, annotation materials and result tables for the manuscript *"Menstrual Product Narratives and Gender Identity: A Computational Analysis of Online Discourse."* Running one command reproduces every number, table and figure in the paper from the raw Reddit pull.

> **Archival.** On acceptance this repository will be archived on Zenodo, and the DOI will be added here and to the manuscript. Until then, cite the commit hash you used.

---

## 1. Quick start

```bash
# Python 3.11
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu

# put the two raw files in data/raw/ (see data/README.md), then
python run_all.py                                   # full pipeline, about 1–2 h on a laptop CPU
python run_all.py --skip-topics --skip-benchmark    # fast path, about 10 min
```

Every random process takes its seed from `src/config.py`:

- primary seed: `SEED = 42`
- BERTopic seed-stability seeds: `STABILITY_SEEDS`
- number of 80% subsample refits: `N_SUBSAMPLE_RUNS`
- bootstrap replicates: `N_BOOT`

## 2. Pipeline

| Step | Script | What it does | Main outputs |
|---|---|---|---|
| – (reference) | `src/collection/reddit_scraper.py` | Original Reddit collection logic (keywords, subreddits, PRAW calls), credentials removed. Not run by `run_all.py`: the corpus is rebuilt from IDs | raw CSVs |
| 1 | `src/s01_build_corpus.py` | Merges the two pulls, removes duplicate comment IDs, removes bot, moderator, AutoModerator, deleted and template text, and assigns each comment to a world by its **subreddit** | `data/comment_ids.csv`, `results/tables/corpus_*.csv` |
| 2a | `src/s02a_lexicon_expansion.py` | Expands the inclusive lexicon with embedding nearest neighbours | `lexicons/candidates_embedding_nn.csv` |
| 2 | `src/s02_features.py` | Applies the lexicons, separates self-reference from generic reference (spaCy rules in `src/reference_classifier.py`), and scores VADER sentiment | `data/processed/features.parquet` |
| 3 | `src/s03_statistics.py` | Computes prevalence with Wilson CIs, comment- and thread-level association tests, sentiment distributions and tests, and within-corpus comparisons. All CIs are thread-cluster bootstraps and all SEs are cluster-robust | `results/tables/*.csv`, `results/stats_summary.json`, Fig. 4 |
| 3b | `src/s03b_retrieval_robustness.py` | Re-estimates the Identity vs Product inclusive-language contrast inside the neutral product-keyword pull only, because identity queries included some inclusive phrases | `results/tables/retrieval_robustness.csv` |
| 4 | `src/s04_topics.py` | Fits BERTopic with an explicit, seeded configuration. Runs 10 seeds plus 5 refits on 80% subsamples, and reports topic recurrence, coherence (NPMI, c_v) and outlier share | `results/tables/topic_*.csv` |
| 5 | `src/s05_sentiment_benchmark.py` | Benchmarks VADER against `cardiffnlp/twitter-roberta-base-sentiment-latest` | `results/tables/sentiment_benchmark_*.csv` |
| 6 | `src/s06_validation.py` | `sample`: draws the enriched, stratified validation sample and blinded coding sheets. `score`: computes Cohen's κ and reweighted P/R/F1 with CIs | `annotation/*`, `results/tables/validation_*.csv` |
| 7 | `src/s07_figures.py` | Draws the manuscript and supplementary figures | `results/figures/` |
| 8 | `src/s08_lancet_figures.py` | Builds the submission figures (Figures 1–4, S1–S2): no in-image titles, panel letters, 95% CIs, colour-blind-checked palette, 160 mm wide | `results/figures/lancet/*.png, *.tiff, *.pdf` |

## 3. Model configuration (as used in the paper)

| Component | Setting |
|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| UMAP | `n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine", random_state=<seed>` |
| HDBSCAN | `min_cluster_size=10, min_samples=10, metric="euclidean", cluster_selection_method="eom"` |
| CountVectorizer (c-TF-IDF only) | `stop_words="english", min_df=2, max_df=0.95, ngram_range=(1,1)` |
| BERTopic | `nr_topics="auto", top_n_words=15` |
| Topic text | raw comment text (no stemming or lemmatisation). Stop words are removed only in the c-TF-IDF representation, not before embedding |
| VADER | `vaderSentiment==3.3.2`, compound score. Neutral band \|c\| < 0.05 |
| Transformer benchmark | `cardiffnlp/twitter-roberta-base-sentiment-latest`, max 256 tokens |

The full pinned environment is in `requirements.txt`.

## 4. Repository map

```
lexicons/       lexicons.json (all patterns), README (how they were derived), embedding-NN candidates
annotation/     codebook.md, validation and topic-label sample IDs; coded/ holds the coders' label files
data/           comment_ids.csv (IDs only) + README on collection and rehydration; raw/ and processed/ stay local
src/            pipeline (see table above)
results/        tables/, figures/, stats_summary.json
notebooks/original_analysis/   notebooks from the first submission, kept for provenance (superseded by src/)
```

## 5. Data and ethics

- **No comment text is redistributed.** This follows Reddit's Developer Terms. `data/comment_ids.csv` lets others rebuild the corpus.
- **No personal data.** Usernames and author IDs were never collected; inference is clustered by thread.
- **Examples in the paper are paraphrased**, not quoted.

## 6. Differences from the first submission

All differences are documented in the response to reviewers.

- Worlds are defined by subreddit. In the first submission they were defined by the retrieval-query file, which mixed the two worlds.
- 1,862 duplicate comments and 340 bot or template comments were removed. The analytic N is 98,673.
- The "dysphoria" pattern bug was fixed. `ads` had been matching inside "pads".
- The inclusive lexicon was expanded, and exclusive language was split into self-reference and generic reference.
- Statistics are now computed at the comment and thread level with clustered uncertainty, instead of on term counts.
- BERTopic is now seeded, and its stability is reported.

## 7. Citation

See `CITATION.cff`.

## 8. License

Code is released under the MIT License (`LICENSE`). Lexicons, codebook and result tables are released under CC BY 4.0.
