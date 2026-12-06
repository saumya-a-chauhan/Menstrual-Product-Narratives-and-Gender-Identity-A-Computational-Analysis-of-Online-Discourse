"""Step 6 - enriched (stratified) lexicon validation and topic-label agreement.

    python src/s06_validation.py sample   # draw samples + blinded coding sheets
    python src/s06_validation.py score    # after two coders have filled the sheets

Design (see annotation/codebook.md)
  Strata over the FULL corpus:
    S1 inclusive-flagged           all (capped at 300)
    S2 exclusive-generic flagged   random 150
    S3 self-reference only         random 100
    S4 gendered term, other uses   random 100
    S5 no gendered/inclusive term  random 150 (75 per world)
  Each sampled comment carries weight = N_stratum / n_stratum, so precision,
  recall and F1 are re-weighted to corpus proportions (Horvitz-Thompson).
  CIs: stratified bootstrap (resampling within strata), 2,000 replicates.
  Agreement: Cohen's kappa between coder A and coder B on every label.
"""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
import config as C
from reference_classifier import GENDER_RE

LABELS = {  # coder label -> lexicon prediction column(s)
    "inclusive_generic": ["inc_any", "v1_inclusive"],
    "exclusive_generic": ["exc_generic_menstrual", "v1_exclusive"],
    "self_reference": ["self_ref_any"],
}
CODED = C.ANN_DIR / "coded"


def draw_sample():
    f = pd.read_parquet(C.PROC_DIR / "features.parquet")
    t = pd.read_parquet(C.PROC_DIR / "corpus.parquet", columns=["comment_id", "text"])
    df = f.merge(t, on="comment_id")
    has_g = df.text.str.contains(GENDER_RE)
    strata = {
        "S1_inclusive": df.inc_any == 1,
        "S2_exclusive_generic": (df.inc_any == 0) & (df.exc_generic_menstrual == 1),
        "S3_self_only": (df.inc_any == 0) & (df.exc_generic_menstrual == 0) & (df.self_ref_any == 1),
        "S4_gendered_other": (df.inc_any == 0) & (df.exc_generic_menstrual == 0) & (df.self_ref_any == 0) & has_g,
        "S5_none": (df.inc_any == 0) & ~has_g,
    }
    size = {"S1_inclusive": 300, "S2_exclusive_generic": 150, "S3_self_only": 100,
            "S4_gendered_other": 100, "S5_none": 150}
    parts = []
    for s, m in strata.items():
        pool = df[m]
        if s == "S5_none":
            take = pd.concat([pool[pool.world == w].sample(min(75, (pool.world == w).sum()),
                                                           random_state=C.SEED) for w in pool.world.unique()])
            w_map = pool.world.value_counts() / take.world.value_counts()
            take = take.assign(weight=take.world.map(w_map))
        else:
            take = pool.sample(min(size[s], len(pool)), random_state=C.SEED)
            take = take.assign(weight=len(pool) / len(take))
        parts.append(take.assign(stratum=s, stratum_N=len(pool)))
    smp = pd.concat(parts).sample(frac=1, random_state=C.SEED).reset_index(drop=True)
    smp["item"] = np.arange(1, len(smp) + 1)
    smp[["item", "comment_id", "subreddit", "world", "stratum", "stratum_N", "weight"]] \
        .to_csv(C.ANN_DIR / "validation_sample_ids.csv", index=False)
    sheet = smp[["item", "comment_id", "text"]].assign(inclusive_generic="", exclusive_generic="",
                                                       self_reference="", notes="")
    for coder in ("A", "B"):   # blinded: no subreddit, world, stratum or lexicon output shown
        sheet.to_csv(C.PROC_DIR / f"validation_coding_sheet_coder{coder}.csv", index=False)
    print(smp.groupby("stratum").agg(n=("item", "size"), N=("stratum_N", "first")))

    # topic-label check: 50 random documents per discussed topic, coded on/off topic
    rows = []
    for corpus in C.TOPIC_CORPORA:
        fa = C.PROC_DIR / f"topic_assignments_{corpus}.parquet"
        fi = C.TAB_DIR / f"topic_info_{corpus}_seed{C.SEED}.csv"
        if not fa.exists():
            continue
        a = pd.read_parquet(fa).merge(t, on="comment_id")
        info = pd.read_csv(fi)
        discussed = info[info.Topic != -1].head(10)
        for _, r in discussed.iterrows():
            d = a[a.topic == r.Topic]
            for _, x in d.sample(min(50, len(d)), random_state=C.SEED).iterrows():
                rows.append(dict(corpus=corpus, topic=r.Topic, top15_terms=r.top15_terms,
                                 comment_id=x.comment_id, text=x.text,
                                 proposed_label_A="", on_topic_A="", proposed_label_B="", on_topic_B=""))
    if rows:
        tl = pd.DataFrame(rows)
        tl.to_csv(C.PROC_DIR / "topic_label_coding_sheet.csv", index=False)
        tl.drop(columns=["text"]).to_csv(C.ANN_DIR / "topic_label_sample_ids.csv", index=False)


def prf(y, p, w):
    tp = np.sum(w * ((y == 1) & (p == 1)))
    fp = np.sum(w * ((y == 0) & (p == 1)))
    fn = np.sum(w * ((y == 1) & (p == 0)))
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else np.nan
    return prec, rec, f1


def strat_boot(d, n_boot, seed):
    """Yield index arrays resampling items within strata."""
    rng = np.random.default_rng(seed)
    groups = [np.where(d.stratum.values == s)[0] for s in d.stratum.unique()]
    for _ in range(n_boot):
        yield np.concatenate([rng.choice(g, len(g)) for g in groups])


def metrics_table(ids, gold, gold_name, feats):
    rows = []
    for lab, preds in LABELS.items():
        g = gold[["comment_id", lab]].rename(columns={lab: "y"})
        d = ids.merge(g, on="comment_id").merge(feats[["comment_id"] + preds], on="comment_id").reset_index(drop=True)
        for pcol in preds:
            est = prf(d.y.values, d[pcol].values, d.weight.values)
            unw = prf(d.y.values, d[pcol].values, np.ones(len(d)))
            boots = np.array([prf(d.y.values[bi], d[pcol].values[bi], d.weight.values[bi])
                              for bi in strat_boot(d, C.N_BOOT, C.SEED)], float)
            lo, hi = np.nanquantile(boots, 0.025, axis=0), np.nanquantile(boots, 0.975, axis=0)
            rows.append(dict(gold=gold_name, label=lab, lexicon=pcol, n_items=len(d),
                             n_true_pos_items=int(d.y.sum()),
                             precision=est[0], precision_lo=lo[0], precision_hi=hi[0],
                             recall=est[1], recall_lo=lo[1], recall_hi=hi[1],
                             f1=est[2], f1_lo=lo[2], f1_hi=hi[2],
                             unweighted_precision=unw[0], unweighted_recall=unw[1], unweighted_f1=unw[2]))
    return rows


def corrected_prevalence(ids, gold, gold_name):
    """Design-weighted (Horvitz-Thompson) estimate of the TRUE inclusive share of generic
    references, by world, from human labels only (no lexicon output), with stratified-bootstrap CIs."""
    d = ids.merge(gold, on="comment_id").reset_index(drop=True)
    d["generic"] = ((d.inclusive_generic + d.exclusive_generic) > 0).astype(int)

    def est(x):
        out = {}
        for w in ("Product World", "Identity World"):
            m = (x.world == w).values
            wt = x.weight.values[m]
            inc = np.sum(wt * x.inclusive_generic.values[m])
            exc_only = np.sum(wt * ((x.exclusive_generic.values[m] == 1) & (x.inclusive_generic.values[m] == 0)))
            gen = np.sum(wt * x.generic.values[m])
            out[w] = dict(inclusive=inc, generic=gen, share=inc / gen if gen else np.nan,
                          odds=inc / exc_only if exc_only else np.nan)
        return out

    e = est(d)
    boots = [est(d.iloc[bi]) for bi in strat_boot(d, C.N_BOOT, C.SEED)]
    rows = []
    for w in ("Product World", "Identity World"):
        sh = np.array([b[w]["share"] for b in boots])
        rows.append(dict(gold=gold_name, world=w, est_true_inclusive_comments=e[w]["inclusive"],
                         est_true_generic_reference_comments=e[w]["generic"],
                         value=100 * e[w]["share"], lo=100 * np.nanquantile(sh, .025),
                         hi=100 * np.nanquantile(sh, .975), metric="% inclusive among generic references"))
    orr = np.array([b["Identity World"]["odds"] / b["Product World"]["odds"] for b in boots])
    rows.append(dict(gold=gold_name, world="Identity vs Product",
                     value=e["Identity World"]["odds"] / e["Product World"]["odds"],
                     lo=np.nanquantile(orr, .025), hi=np.nanquantile(orr, .975),
                     metric="odds ratio (inclusive vs exclusive-only)"))
    return rows


def score():
    ids = pd.read_csv(C.ANN_DIR / "validation_sample_ids.csv")
    A = pd.read_csv(CODED / "validation_coderA.csv")
    B = pd.read_csv(CODED / "validation_coderB.csv")
    gold_f = CODED / "validation_adjudicated.csv"
    feats = pd.read_parquet(C.PROC_DIR / "features.parquet")

    kap = []
    for lab in LABELS:
        m = A[["comment_id", lab]].merge(B[["comment_id", lab]], on="comment_id", suffixes=("_A", "_B"))
        kap.append(dict(label=lab, n=len(m), pct_agreement=100 * np.mean(m[f"{lab}_A"] == m[f"{lab}_B"]),
                        n_disagreements=int((m[f"{lab}_A"] != m[f"{lab}_B"]).sum()),
                        positives_A=int(m[f"{lab}_A"].sum()), positives_B=int(m[f"{lab}_B"].sum()),
                        cohen_kappa=cohen_kappa_score(m[f"{lab}_A"], m[f"{lab}_B"])))
    pd.DataFrame(kap).to_csv(C.TAB_DIR / "validation_interrater.csv", index=False)
    print(pd.DataFrame(kap).round(3).to_string(index=False))

    golds = [("coder A", A), ("coder B", B)]
    if gold_f.exists():
        golds.insert(0, ("adjudicated", pd.read_csv(gold_f)))
    else:
        # adjudication sheet: every item where the coders disagree on any label
        txt = pd.read_parquet(C.PROC_DIR / "corpus.parquet", columns=["comment_id", "text"])
        m = A.merge(B, on="comment_id", suffixes=("_A", "_B"))
        dis = np.zeros(len(m), bool)
        for lab in LABELS:
            dis |= (m[f"{lab}_A"] != m[f"{lab}_B"]).values
        adj = m.copy()
        for lab in LABELS:   # agreed labels pre-filled; disagreements left blank to resolve
            adj[lab] = np.where(adj[f"{lab}_A"] == adj[f"{lab}_B"], adj[f"{lab}_A"], np.nan)
        adj["notes"] = ""
        adj[["comment_id"] + list(LABELS) + ["notes"]].to_csv(
            CODED / "validation_adjudicated_TEMPLATE.csv", index=False)
        cols = ["comment_id", "text"] + [f"{l}_{c}" for l in LABELS for c in "AB"] + list(LABELS) + ["notes"]
        adj[dis].merge(txt, on="comment_id")[cols].to_csv(C.PROC_DIR / "adjudication_sheet.csv", index=False)
        print(f"\n{dis.sum()} items need adjudication -> data/processed/adjudication_sheet.csv")

    rows, prev = [], []
    for name, g in golds:
        rows += metrics_table(ids, g, name, feats)
        prev += corrected_prevalence(ids, g, name)
    met = pd.DataFrame(rows)
    met.to_csv(C.TAB_DIR / "validation_metrics.csv", index=False)
    pd.DataFrame(prev).to_csv(C.TAB_DIR / "validation_corrected_prevalence.csv", index=False)
    print(met.round(3).to_string(index=False))
    print(pd.DataFrame(prev).round(3).to_string(index=False))

    tl_f = CODED / "topic_label_coded.csv"
    if tl_f.exists():
        tl = pd.read_csv(tl_f)
        out = []
        for (c, t), d in tl.groupby(["corpus", "topic"]):
            varied = d.on_topic_A.nunique() > 1 or d.on_topic_B.nunique() > 1
            out.append(dict(corpus=c, topic=t, n=len(d),
                            pct_agreement=100 * np.mean(d.on_topic_A == d.on_topic_B),
                            on_topic_pct_A=100 * d.on_topic_A.mean(), on_topic_pct_B=100 * d.on_topic_B.mean(),
                            kappa=cohen_kappa_score(d.on_topic_A, d.on_topic_B) if varied else np.nan,
                            label_A=d.proposed_label_A.dropna().iloc[0] if d.proposed_label_A.notna().any() else "",
                            label_B=d.proposed_label_B.dropna().iloc[0] if d.proposed_label_B.notna().any() else ""))
        out = pd.DataFrame(out)
        out.to_csv(C.TAB_DIR / "topic_label_agreement.csv", index=False)
        print(out.round(2).to_string(index=False))
        print(f"pooled on-topic agreement {100 * np.mean(tl.on_topic_A == tl.on_topic_B):.1f}%, "
              f"pooled kappa {cohen_kappa_score(tl.on_topic_A, tl.on_topic_B):.3f}")


if __name__ == "__main__":
    {"sample": draw_sample, "score": score}[sys.argv[1] if len(sys.argv) > 1 else "sample"]()
