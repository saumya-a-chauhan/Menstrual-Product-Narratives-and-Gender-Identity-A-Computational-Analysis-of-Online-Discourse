"""Step 1 - build the analysis corpus.

Input : data/raw/gender_MASTER_clean.csv, data/raw/products_MASTER_clean.csv
Output: data/processed/corpus.parquet       (full text, NOT redistributed)
        data/comment_ids.csv                (IDs only, safe to share; used to rehydrate)
        results/tables/corpus_filtering.csv (row counts after each filter step)
        results/tables/corpus_by_subreddit.csv

What happens here
  1. Concatenate the two raw pulls and remember which keyword-query family
     retrieved each comment (a comment can be retrieved by both).
  2. Drop duplicate comment IDs (the same comment retrieved by both pulls).
  3. Drop bot / moderator / AutoModerator / [deleted] / [removed] text and
     copy-paste templates.
  4. Assign each comment to a community "world" by its SUBREDDIT.
"""
import re
import pandas as pd
import config as C


def main():
    frames = []
    for fname, label in C.RAW_FILES.items():
        df = pd.read_csv(C.RAW_DIR / fname, low_memory=False)
        df["retrieval_query"] = label
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    steps = [("raw rows (both pulls)", len(raw))]

    raw["text"] = raw["comment_body"].fillna("").astype(str)
    raw = raw[raw["text"].str.strip() != ""]
    steps.append(("non-empty comment text", len(raw)))

    # 2. de-duplicate on comment_id, keep track of both query families
    q = raw.groupby("comment_id")["retrieval_query"].agg(lambda s: "+".join(sorted(set(s))))
    df = raw.drop_duplicates("comment_id").copy()
    df["retrieval_query"] = df["comment_id"].map(q)
    steps.append(("unique comment_id", len(df)))

    auth_f = C.RAW_DIR / "authors.csv"            # not collected in this study; branch kept inert
    if auth_f.exists():
        a = pd.read_csv(auth_f)
        df = df.merge(a[["comment_id", "author"]], on="comment_id", how="left")
        df.loc[a.set_index("comment_id").reindex(df.comment_id)["is_automoderator"].fillna(False).values,
               "author"] = "AutoModerator"

    # 3. bots, moderators, deleted/removed, templates
    bot_re = re.compile("|".join(C.BOT_PATTERNS), flags=re.I | re.M)
    is_bot = df["text"].str.contains(bot_re)
    if "author" in df.columns:
        is_bot |= df["author"].isin(C.BOT_AUTHORS)
    df = df[~is_bot]
    steps.append(("after bot/moderator/deleted filter", len(df)))

    norm = df["text"].str.strip().str.lower()
    rep = norm.map(norm.value_counts())
    is_template = (norm.str.len() >= C.TEMPLATE_MIN_CHARS) & (rep >= C.TEMPLATE_MIN_REPEATS)
    df = df[~is_template]
    steps.append(("after copy-paste template filter", len(df)))

    # 4. world assignment by subreddit
    world = {s: "Product World" for s in C.PRODUCT_WORLD}
    world.update({s: "Identity World" for s in C.IDENTITY_WORLD})
    df["world"] = df["subreddit"].map(world)
    df["core_six"] = df["subreddit"].isin(C.CORE_SIX)
    assert df["world"].notna().all(), set(df.loc[df.world.isna(), "subreddit"])

    df["created_utc"] = df["comment_created_utc"].astype(float)
    df["year"] = pd.to_datetime(df["created_utc"], unit="s").dt.year
    keep = ["comment_id", "post_id", "subreddit", "world", "core_six", "retrieval_query",
            "created_utc", "year", "post_created_utc", "post_title", "comment_score", "text"]
    if "author" in df.columns:
        keep.append("author")
    df = df[keep].reset_index(drop=True)
    df.to_parquet(C.PROC_DIR / "corpus.parquet", index=False)

    df[["comment_id", "post_id", "subreddit", "world", "retrieval_query", "created_utc"]] \
        .to_csv(C.ROOT / "data" / "comment_ids.csv", index=False)
    pd.DataFrame(steps, columns=["step", "n_comments"]).to_csv(C.TAB_DIR / "corpus_filtering.csv", index=False)

    by_sub = df.groupby(["world", "subreddit"]).agg(
        n_comments=("comment_id", "size"), n_threads=("post_id", "nunique"),
        first=("year", "min"), last=("year", "max")).reset_index() \
        .sort_values(["world", "n_comments"], ascending=[True, False])
    by_sub.to_csv(C.TAB_DIR / "corpus_by_subreddit.csv", index=False)

    for s, n in steps:
        print(f"{s:40s} {n:>8,d}")
    print(df.groupby("world").agg(comments=("comment_id", "size"), threads=("post_id", "nunique")))
    print("date range:", pd.to_datetime(df.created_utc.min(), unit="s"), "->",
          pd.to_datetime(df.created_utc.max(), unit="s"))


if __name__ == "__main__":
    main()
