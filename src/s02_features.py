"""Step 2 - lexicon features, self- vs generic-reference coding, VADER sentiment.

Input : data/processed/corpus.parquet
Output: data/processed/features.parquet
        results/tables/reference_category_counts.csv
        results/tables/lexicon_term_counts.csv
"""
import json
import re
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import config as C
from reference_classifier import classify_docs, GENDER_RE, GENERIC_CATS

LEX = json.loads((C.LEX_DIR / "lexicons.json").read_text(encoding="utf-8"))


def rx(p):
    return re.compile(p, re.I)


def main():
    df = pd.read_parquet(C.PROC_DIR / "corpus.parquet")
    text = df["text"]

    # ---- inclusive (generic, gender-neutral) references
    inc_cols = []
    for name, spec in LEX["inclusive_reference"].items():
        if name.startswith("_"):
            continue
        col = f"inc_{name}"
        df[col] = text.str.count(rx(spec["pattern"]))
        inc_cols.append(col)
    df["inc_any"] = (df[inc_cols].sum(axis=1) > 0).astype(int)

    # ---- product naming
    df["prodname_gendered"] = text.str.contains(rx(LEX["product_naming"]["gendered"]["pattern"])).astype(int)
    df["prodname_neutral"] = text.str.contains(rx(LEX["product_naming"]["neutral"]["pattern"])).astype(int)

    # ---- products and narratives
    for grp in ("products", "narratives"):
        for name, spec in LEX[grp].items():
            df[f"{grp[:-1]}_{name}"] = text.str.contains(rx(spec["pattern"])).astype(int)
    df["product_any"] = ((df["product_disposable"] + df["product_sustainable"]) > 0).astype(int)

    # ---- v1 lexicon reproduced (for comparison with first submission)
    v1 = LEX["v1_original"]
    low = text.str.lower()
    df["v1_inclusive"] = (sum(low.str.count(p) for p in v1["inclusive"]) > 0).astype(int)
    df["v1_exclusive"] = (sum(low.str.count(p) for p in v1["exclusive"]) > 0).astype(int)
    df["v1_identity_stigma"] = (sum(low.str.count(p) for p in v1["identity_stigma"]) > 0).astype(int)
    df["v1_sustainability"] = low.str.contains(
        r"sustainable|sustainability|eco-friendly|eco friendly|environment(al)?|\bwaste\b|landfill(s)?|reusable"
    ).astype(int)

    # ---- context classification of gendered terms (only comments that contain one)
    has_g = text.str.contains(GENDER_RE)
    print(f"classifying gendered-term contexts in {has_g.sum():,} comments ...")
    cats = ["SELF", "SPECIFIC_OTHER", "IDENTITY_QUALIFIED", "GENDERED_PRODUCT_NAMING",
            "GENERIC_BIOLOGICAL", "GENERIC", "OTHER"]
    for c in cats:
        df[f"ref_{c}"] = 0
    df["ref_generic_menstrual"] = 0
    idx = df.index[has_g]
    mention_rows = []
    for i, mentions in zip(idx, classify_docs(text[has_g].tolist())):
        for term, cat, mens in mentions:
            df.at[i, f"ref_{cat}"] += 1
            if cat in GENERIC_CATS and mens:
                df.at[i, "ref_generic_menstrual"] += 1
            mention_rows.append((df.at[i, "world"], term, cat, mens))

    df["self_ref_any"] = (df["ref_SELF"] > 0).astype(int)
    df["exc_generic_any"] = (df[[f"ref_{c}" for c in GENERIC_CATS]].sum(axis=1) > 0).astype(int)
    df["exc_generic_menstrual"] = (df["ref_generic_menstrual"] > 0).astype(int)
    # denominator for the corrected prevalence: comments with >=1 generic reference to menstruators
    df["generic_reference"] = ((df["inc_any"] + df["exc_generic_menstrual"]) > 0).astype(int)

    m = pd.DataFrame(mention_rows, columns=["world", "term", "category", "menstrual_context"])
    m.groupby(["world", "category", "menstrual_context"]).size().unstack(fill_value=0) \
        .to_csv(C.TAB_DIR / "reference_category_counts.csv")

    # ---- VADER
    sia = SentimentIntensityAnalyzer()
    df["vader"] = [sia.polarity_scores(t)["compound"] for t in text]

    terms = df[inc_cols + ["prodname_gendered", "prodname_neutral"]].gt(0).groupby(df["world"]).sum().T
    terms.to_csv(C.TAB_DIR / "lexicon_term_counts.csv")
    df.drop(columns=["text"]).to_parquet(C.PROC_DIR / "features.parquet", index=False)
    print(terms)
    print(m.groupby("category").size())


if __name__ == "__main__":
    main()
