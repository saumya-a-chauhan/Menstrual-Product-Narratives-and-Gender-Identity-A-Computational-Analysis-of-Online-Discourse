"""Central configuration: paths, seeds, community mapping and model settings.

Every random process in the pipeline reads its seed from this file so that a
single edit here changes (and documents) the whole analysis.
"""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = Path(os.environ.get("MPN_RAW_DIR", ROOT / "data" / "raw"))
PROC_DIR = ROOT / "data" / "processed"
LEX_DIR = ROOT / "lexicons"
ANN_DIR = ROOT / "annotation"
TAB_DIR = ROOT / "results" / "tables"
FIG_DIR = ROOT / "results" / "figures"
MODEL_DIR = ROOT / "results" / "models"
for d in (PROC_DIR, TAB_DIR, FIG_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)

RAW_FILES = {
    # file name -> label of the keyword-query family that retrieved it
    "gender_MASTER_clean.csv": "gender_query",
    "products_MASTER_clean.csv": "product_query",
}

# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------
SEED = 42                                   # primary seed (sampling, UMAP, bootstrap)
STABILITY_SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 42]   # BERTopic seed-stability runs
N_SUBSAMPLE_RUNS = 5                         # bootstrap-style 80% subsample refits
SUBSAMPLE_FRAC = 0.80
N_BOOT = 2000                                # cluster-bootstrap replicates for CIs

# ---------------------------------------------------------------------------
# Community ("world") assignment is by SUBREDDIT, not by retrieval query.
# ---------------------------------------------------------------------------
PRODUCT_WORLD = ["Periods", "menstrualcups", "WomensHealth", "PeriodUnderwear", "menstruation"]
IDENTITY_WORLD = ["ftm", "NonBinary", "asktransgender", "MtF", "trans", "transgender",
                  "lgbt", "LGBTeens", "AskLGBT", "genderfluid", "LGBTQ"]
CORE_SIX = ["Periods", "menstrualcups", "WomensHealth", "ftm", "NonBinary", "asktransgender"]

# ---------------------------------------------------------------------------
# Bot / moderator / boilerplate filters (applied to comment text, case-insensitive)
# ---------------------------------------------------------------------------
BOT_PATTERNS = [
    r"i am a bot",
    r"this action was performed automatically",
    r"performed automatically",
    r"contact the moderators of this subreddit",
    r"you are a new user with less than",
    r"has been temporarily sent to the moderators",
    r"^\s*\[(deleted|removed)\]\s*$",
]
BOT_AUTHORS = ["AutoModerator"]               # used only if an `author` column is present
TEMPLATE_MIN_CHARS = 120                      # identical long texts posted >= TEMPLATE_MIN_REPEATS
TEMPLATE_MIN_REPEATS = 5                      # times are treated as copy-paste templates

# ---------------------------------------------------------------------------
# BERTopic pipeline (all values written explicitly, none left to library defaults)
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
UMAP_PARAMS = dict(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine")
HDBSCAN_PARAMS = dict(min_cluster_size=10, min_samples=10, metric="euclidean",
                      cluster_selection_method="eom", prediction_data=True)
VECTORIZER_PARAMS = dict(stop_words="english", min_df=2, max_df=0.95, ngram_range=(1, 1))
BERTOPIC_PARAMS = dict(nr_topics="auto", top_n_words=15, calculate_probabilities=False)
TOPIC_CORPORA = ["ftm", "menstrualcups"]

ROBERTA_MODEL = "cardiffnlp/twitter-roberta-base-sentiment-latest"
VADER_NEUTRAL_BAND = 0.05                     # |compound| < 0.05 -> neutral (Hutto & Gilbert)
