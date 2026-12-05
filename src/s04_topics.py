"""Step 4 - BERTopic models with fixed seeds, seed/subsample stability, coherence.

Input : data/processed/corpus.parquet
Output: results/models/emb_<corpus>.npy             cached sentence embeddings
        results/tables/topic_info_<corpus>_seed42.csv  all topics, top-15 c-TF-IDF terms
        results/tables/topic_stability_<corpus>.csv    one row per run (seeds + subsamples)
        results/tables/topic_stability_summary.csv
        data/processed/topic_assignments_<corpus>.parquet (comment_id -> topic, seed 42)
        data/processed/representative_docs_<corpus>.csv   (text; local only)

Target topics are located in every run by a transparent keyword rule on the
top-10 c-TF-IDF terms AND by document overlap (Jaccard) with the seed-42 topic.
"""
import json
import numpy as np
import pandas as pd
from umap import UMAP
from hdbscan import HDBSCAN
from bertopic import BERTopic
from sklearn.feature_extraction.text import CountVectorizer
from sentence_transformers import SentenceTransformer
import config as C

TARGETS = {
    "pads_boxers": dict(any_a={"boxers", "boxer", "briefs"}, any_b={"pad", "pads"}),
    "bathroom": dict(any_a={"bathroom", "bathrooms", "restroom", "restrooms", "stall", "stalls", "toilet"},
                     any_b=None),
}


def embed(name, docs):
    f = C.MODEL_DIR / f"emb_{name}.npy"
    if f.exists():
        e = np.load(f)
        if len(e) == len(docs):
            return e
    model = SentenceTransformer(C.EMBEDDING_MODEL)
    e = model.encode(docs, batch_size=64, show_progress_bar=True)
    np.save(f, e)
    return e


def fit(docs, emb, seed):
    umap = UMAP(random_state=seed, **C.UMAP_PARAMS)
    hdb = HDBSCAN(**C.HDBSCAN_PARAMS)
    vec = CountVectorizer(**C.VECTORIZER_PARAMS)
    tm = BERTopic(umap_model=umap, hdbscan_model=hdb, vectorizer_model=vec,
                  embedding_model=None, verbose=False, **C.BERTOPIC_PARAMS)
    topics, _ = tm.fit_transform(docs, embeddings=emb)
    n_initial = int(hdb.labels_.max() + 1)
    return tm, np.asarray(topics), n_initial


def top_words(tm, t, k=10):
    return [w for w, _ in (tm.get_topic(t) or [])][:k]


def find_target(tm, rule):
    best = None
    for t in tm.get_topic_info().Topic:
        if t == -1:
            continue
        w = set(top_words(tm, t, 10))
        if w & rule["any_a"] and (rule["any_b"] is None or w & rule["any_b"]):
            size = tm.get_topic_freq(t)
            if best is None or size > best[1]:
                best = (t, size)
    return None if best is None else best[0]


def coherence(tm, docs, n_words=10):
    from gensim.corpora import Dictionary
    from gensim.models.coherencemodel import CoherenceModel
    analyzer = CountVectorizer(**C.VECTORIZER_PARAMS).build_analyzer()
    tokens = [analyzer(d) for d in docs]
    dictionary = Dictionary(tokens)
    topics = []
    for t in tm.get_topic_info().Topic:
        if t == -1:
            continue
        w = [x for x in top_words(tm, t, n_words) if x in dictionary.token2id]
        if len(w) >= 3:
            topics.append(w)
    out = {}
    for measure in ("c_npmi", "c_v"):
        cm = CoherenceModel(topics=topics, texts=tokens, dictionary=dictionary, coherence=measure,
                            processes=1)
        out[measure] = cm.get_coherence()
    return out


def run_corpus(name, corpus):
    sub = corpus[corpus.subreddit == name].reset_index(drop=True)
    docs = sub["text"].tolist()
    ids = sub["comment_id"].values
    emb = embed(name, docs)
    print(f"\n### r/{name}: {len(docs):,} documents")

    ref, ref_topics, n_init = fit(docs, emb, C.SEED)
    info = ref.get_topic_info()
    info["top15_terms"] = [", ".join(top_words(ref, t, 15)) for t in info.Topic]
    info["share_of_corpus_pct"] = 100 * info.Count / len(docs)
    info.drop(columns=[c for c in ("Representation", "Representative_Docs") if c in info]) \
        .to_csv(C.TAB_DIR / f"topic_info_{name}_seed{C.SEED}.csv", index=False)
    pd.DataFrame({"comment_id": ids, "topic": ref_topics}) \
        .to_parquet(C.PROC_DIR / f"topic_assignments_{name}.parquet", index=False)

    ref_target = {k: find_target(ref, r) for k, r in TARGETS.items()}
    ref_docs = {k: set(ids[ref_topics == t]) if t is not None else set() for k, t in ref_target.items()}

    # representative docs for paraphrasing (local only; contains text)
    rep = []
    for k, t in ref_target.items():
        if t is None:
            continue
        m = ref_topics == t
        for cid, txt in zip(ids[m][:200], np.array(docs, dtype=object)[m][:200]):
            rep.append(dict(target=k, topic=t, comment_id=cid, text=txt))
    pd.DataFrame(rep).to_csv(C.PROC_DIR / f"representative_docs_{name}.csv", index=False)

    runs = []
    rng = np.random.default_rng(C.SEED)
    plan = [("seed", s, None) for s in C.STABILITY_SEEDS]
    plan += [("subsample80", C.SEED, rng.choice(len(docs), int(C.SUBSAMPLE_FRAC * len(docs)), replace=False))
             for _ in range(C.N_SUBSAMPLE_RUNS)]
    for i, (kind, seed, idx) in enumerate(plan):
        if kind == "seed" and seed == C.SEED:
            tm, topics, ni = ref, ref_topics, n_init
            d_ids = ids
            d_docs = docs
        else:
            sel = np.arange(len(docs)) if idx is None else np.sort(idx)
            d_docs = [docs[j] for j in sel]
            d_ids = ids[sel]
            tm, topics, ni = fit(d_docs, emb[sel], seed if kind == "seed" else C.SEED + 100 + i)
        row = dict(corpus=name, run=i, kind=kind, seed=seed, n_docs=len(d_docs),
                   n_initial_clusters=ni, n_topics_final=int(len(set(topics)) - (1 if -1 in topics else 0)),
                   outlier_pct=100 * np.mean(topics == -1))
        row.update(coherence(tm, d_docs))
        for k, rule in TARGETS.items():
            # (a) document-overlap match: topic holding most of the seed-42 target documents
            ref_in = ref_docs[k] & set(d_ids)
            if ref_in:
                lab = pd.Series(topics, index=d_ids)
                hits = lab[lab.index.isin(ref_in)]
                hits = hits[hits != -1]
                if len(hits):
                    tb = int(hits.value_counts().idxmax())
                    size_b = int((topics == tb).sum())
                    row[f"{k}_overlap_containment"] = hits.value_counts().max() / len(ref_in)
                    row[f"{k}_overlap_topic_size"] = size_b
                    row[f"{k}_overlap_distinct"] = size_b <= 2 * len(ref_in)
                    row[f"{k}_overlap_top10"] = ", ".join(top_words(tm, tb, 10))
            # (b) keyword rule on top-10 terms
            t = find_target(tm, rule)
            row[f"{k}_found"] = t is not None
            if t is not None:
                docs_t = set(d_ids[topics == t])
                row[f"{k}_topic_id"] = t
                row[f"{k}_n"] = len(docs_t)
                row[f"{k}_pct"] = 100 * len(docs_t) / len(d_docs)
                row[f"{k}_jaccard_vs_seed42"] = (len(docs_t & ref_in) / len(docs_t | ref_in)) if ref_in else np.nan
                row[f"{k}_top10"] = ", ".join(top_words(tm, t, 10))
        runs.append(row)
        print({k: v for k, v in row.items() if not str(k).endswith("top10")})
    runs = pd.DataFrame(runs)
    runs.to_csv(C.TAB_DIR / f"topic_stability_{name}.csv", index=False)
    return runs, ref_target, len(docs)


def main():
    corpus = pd.read_parquet(C.PROC_DIR / "corpus.parquet")
    summ = []
    for name in C.TOPIC_CORPORA:
        runs, ref_target, n = run_corpus(name, corpus)
        s = dict(corpus=name, n_docs=n, n_runs=len(runs),
                 topics_final_median=runs.n_topics_final.median(),
                 topics_final_range=f"{runs.n_topics_final.min()}-{runs.n_topics_final.max()}",
                 initial_clusters_range=f"{runs.n_initial_clusters.min()}-{runs.n_initial_clusters.max()}",
                 outlier_pct_mean=runs.outlier_pct.mean(),
                 outlier_pct_range=f"{runs.outlier_pct.min():.1f}-{runs.outlier_pct.max():.1f}",
                 c_npmi_mean=runs.c_npmi.mean(), c_npmi_sd=runs.c_npmi.std(),
                 c_v_mean=runs.c_v.mean(), c_v_sd=runs.c_v.std())
        for k in TARGETS:
            s[f"{k}_recurrence"] = f"{int(runs[f'{k}_found'].sum())}/{len(runs)}"
            if f"{k}_n" in runs:
                s[f"{k}_seed42_n"] = runs.loc[(runs.kind == 'seed') & (runs.seed == C.SEED), f"{k}_n"].iloc[0] \
                    if ref_target[k] is not None else np.nan
                s[f"{k}_pct_range"] = f"{runs[f'{k}_pct'].min():.2f}-{runs[f'{k}_pct'].max():.2f}"
                s[f"{k}_jaccard_median"] = runs[f"{k}_jaccard_vs_seed42"].median()
            if f"{k}_overlap_containment" in runs:
                s[f"{k}_containment_median"] = runs[f"{k}_overlap_containment"].median()
                s[f"{k}_distinct_topic_runs"] = f"{int(runs[f'{k}_overlap_distinct'].fillna(False).sum())}/{len(runs)}"
        summ.append(s)
    summ = pd.DataFrame(summ)
    summ.to_csv(C.TAB_DIR / "topic_stability_summary.csv", index=False)
    print(summ.T)


if __name__ == "__main__":
    main()
