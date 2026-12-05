"""Step 2a - data-driven expansion of the inclusive lexicon (run before s02).

1. Harvest candidate phrases from the corpus with broad templates around
   menstrual nouns/verbs ("<x> who/that/with ... menstruate/period/uterus",
   "<x>-havers", "menstruating <x>").
2. Embed candidates and literature seed phrases with all-MiniLM-L6-v2 and rank
   candidates by cosine similarity to the seed centroid (nearest neighbours).
3. Write lexicons/candidates_embedding_nn.csv with frequency, similarity and
   whether the current lexicon already covers the phrase. Two authors screen
   the top candidates (column `screening_decision`), and retained phrases are
   added to lexicons/lexicons.json with source code "E".
"""
import json
import re
from collections import Counter
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
import config as C

SEEDS = ["menstruators", "people who menstruate", "people with periods", "people with a uterus",
         "menstruating people", "anyone who menstruates", "people who bleed", "individuals who menstruate"]
TEMPLATES = [
    r"\b(?:\w+ ){0,1}\w+ (?:who|that|with) (?:\w+ ){0,2}(?:menstruat\w*|bleed\w*|periods?|uterus\w*|uteri|"
    r"menstrual cycles?|ovaries|cervix\w*|vaginas?)\b",
    r"\b\w+[- ](?:havers?|owners?)\b",
    r"\bmenstruating \w+\b",
    r"\b(?:afab|amab) \w+\b",
]


def main():
    df = pd.read_parquet(C.PROC_DIR / "corpus.parquet", columns=["text"])
    cnt = Counter()
    for t in df.text.str.lower():
        for p in TEMPLATES:
            cnt.update(m.group(0) for m in re.finditer(p, t))
    cand = pd.DataFrame([(k, v) for k, v in cnt.items() if v >= 2], columns=["phrase", "freq"])
    model = SentenceTransformer(C.EMBEDDING_MODEL)
    seed = model.encode(SEEDS, normalize_embeddings=True).mean(0)
    seed /= np.linalg.norm(seed)
    emb = model.encode(cand.phrase.tolist(), normalize_embeddings=True, batch_size=256)
    cand["cosine_to_seed_centroid"] = emb @ seed
    lex = json.loads((C.LEX_DIR / "lexicons.json").read_text(encoding="utf-8"))["inclusive_reference"]
    pats = [re.compile(v["pattern"], re.I) for k, v in lex.items() if not k.startswith("_")]
    cand["covered_by_lexicon_v2"] = [any(p.search(x) for p in pats) for x in cand.phrase]
    cand = cand.sort_values("cosine_to_seed_centroid", ascending=False).head(300)
    cand["screening_decision"] = ""
    cand.to_csv(C.LEX_DIR / "candidates_embedding_nn.csv", index=False)
    print(cand.head(60).to_string(index=False))


if __name__ == "__main__":
    main()
