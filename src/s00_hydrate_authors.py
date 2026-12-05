"""Optional step 0 - add (hashed) author IDs so user-level analyses can run.

The original pull did not store comment authors. This script looks up each
comment ID in data/comment_ids.csv through the official Reddit API (PRAW,
100 IDs per request) and writes data/raw/authors.csv with a SALTED SHA-256
hash of the username (usernames themselves are never written to disk).

    set REDDIT_CLIENT_ID=...  REDDIT_CLIENT_SECRET=...  REDDIT_USER_AGENT=...
    set AUTHOR_HASH_SALT=<any secret string>
    python src/s00_hydrate_authors.py

Afterwards re-run s01..s03: s01 merges authors.csv when present, s03 then
reports unique users, comments-per-user, user-level tests and user-clustered SEs.
Deleted accounts come back as "[deleted]" and are kept as missing.
"""
import hashlib
import os
import pandas as pd
import config as C


def main():
    import praw
    reddit = praw.Reddit(client_id=os.environ["REDDIT_CLIENT_ID"],
                         client_secret=os.environ["REDDIT_CLIENT_SECRET"],
                         user_agent=os.environ.get("REDDIT_USER_AGENT", "research-replication/1.0"))
    salt = os.environ["AUTHOR_HASH_SALT"]
    ids = pd.read_csv(C.ROOT / "data" / "comment_ids.csv")["comment_id"].astype(str).tolist()
    out = []
    for c in reddit.info(fullnames=[f"t1_{i}" for i in ids]):
        name = getattr(c.author, "name", None)
        h = hashlib.sha256((salt + name).encode()).hexdigest()[:16] if name else None
        out.append((c.id, h, name == "AutoModerator"))
        if len(out) % 5000 == 0:
            print(len(out))
    pd.DataFrame(out, columns=["comment_id", "author", "is_automoderator"]) \
        .to_csv(C.RAW_DIR / "authors.csv", index=False)


if __name__ == "__main__":
    main()
