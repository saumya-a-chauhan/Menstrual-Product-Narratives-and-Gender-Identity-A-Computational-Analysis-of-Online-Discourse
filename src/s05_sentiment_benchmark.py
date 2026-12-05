"""Step 5 - benchmark VADER against a transformer sentiment classifier.

Model : cardiffnlp/twitter-roberta-base-sentiment-latest (3-class, social-media trained)
Sample: every dysphoria-related and sustainability-related comment (the groups
        compared in the paper) + a random 1,000 comments from each world.
Output: results/tables/sentiment_benchmark_agreement.csv
        results/tables/sentiment_benchmark_group_tests.csv
"""
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import cohen_kappa_score, confusion_matrix
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import config as C
from stats_utils import rank_biserial, describe_scores

torch.manual_seed(C.SEED)


def vader_label(x, band=C.VADER_NEUTRAL_BAND):
    return np.where(x >= band, "positive", np.where(x <= -band, "negative", "neutral"))


def main():
    feats = pd.read_parquet(C.PROC_DIR / "features.parquet")
    text = pd.read_parquet(C.PROC_DIR / "corpus.parquet", columns=["comment_id", "text"])
    df = feats.merge(text, on="comment_id")
    dys = (df.narrative_dysphoria == 1) & (df.narrative_sustainability == 0)
    sus = (df.narrative_sustainability == 1) & (df.narrative_dysphoria == 0)
    rand = pd.concat([df[df.world == w].sample(1000, random_state=C.SEED) for w in ("Product World", "Identity World")])
    sample = pd.concat([df[dys].assign(set="dysphoria"), df[sus].assign(set="sustainability"),
                        rand.assign(set="random_" + rand.world.str.split().str[0].str.lower())])
    print(sample.set.value_counts())

    tok = AutoTokenizer.from_pretrained(C.ROBERTA_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(C.ROBERTA_MODEL).eval()
    labels = [model.config.id2label[i].lower() for i in range(3)]
    probs = []
    texts = sample.text.tolist()
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            enc = tok(texts[i:i + 32], truncation=True, max_length=256, padding=True, return_tensors="pt")
            probs.append(torch.softmax(model(**enc).logits, -1).numpy())
            if i % 640 == 0:
                print(f"{i}/{len(texts)}")
    P = np.vstack(probs)
    sample["roberta_label"] = np.array(labels)[P.argmax(1)]
    sample["roberta_score"] = P[:, labels.index("positive")] - P[:, labels.index("negative")]
    sample["vader_label"] = vader_label(sample.vader.values)
    sample[["comment_id", "set", "vader", "vader_label", "roberta_score", "roberta_label"]] \
        .to_csv(C.PROC_DIR / "sentiment_benchmark_scores.csv", index=False)

    rows = []
    for s, d in list(sample.groupby("set")) + [("all", sample.drop_duplicates("comment_id"))]:
        rho, rp = stats.spearmanr(d.vader, d.roberta_score)
        rows.append(dict(set=s, n=len(d), pct_agreement=100 * np.mean(d.vader_label == d.roberta_label),
                         cohen_kappa=cohen_kappa_score(d.vader_label, d.roberta_label),
                         spearman_rho=rho, spearman_p=rp,
                         vader_pct_pos=100 * np.mean(d.vader_label == "positive"),
                         roberta_pct_pos=100 * np.mean(d.roberta_label == "positive"),
                         vader_pct_neg=100 * np.mean(d.vader_label == "negative"),
                         roberta_pct_neg=100 * np.mean(d.roberta_label == "negative")))
    agr = pd.DataFrame(rows)
    agr.to_csv(C.TAB_DIR / "sentiment_benchmark_agreement.csv", index=False)
    print(agr.to_string(index=False))
    cm = pd.DataFrame(confusion_matrix(sample.vader_label, sample.roberta_label,
                                       labels=["negative", "neutral", "positive"]),
                      index=["VADER neg", "VADER neu", "VADER pos"], columns=["RoBERTa neg", "RoBERTa neu", "RoBERTa pos"])
    cm.to_csv(C.TAB_DIR / "sentiment_benchmark_confusion.csv")
    print(cm)

    out = []
    a = sample[sample.set == "dysphoria"]
    b = sample[sample.set == "sustainability"]
    for score in ("vader", "roberta_score"):
        u, p, r = rank_biserial(a[score], b[score])
        out.append(dict(score=score, n_dysphoria=len(a), n_sustainability=len(b),
                        mean_dys=a[score].mean(), mean_sus=b[score].mean(),
                        median_dys=a[score].median(), median_sus=b[score].median(),
                        U=u, p=p, rank_biserial_r=r,
                        pct_neg_dys=100 * np.mean((a.roberta_label if score != "vader" else a.vader_label) == "negative"),
                        pct_neg_sus=100 * np.mean((b.roberta_label if score != "vader" else b.vader_label) == "negative")))
    gt = pd.DataFrame(out)
    gt.to_csv(C.TAB_DIR / "sentiment_benchmark_group_tests.csv", index=False)
    print(gt.to_string(index=False))


if __name__ == "__main__":
    main()
