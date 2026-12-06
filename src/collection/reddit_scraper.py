"""Reference copy of the Reddit collection script (credentials removed).

Reconstructed from the team's scraper notebook ("Reddit Data Scraper (Advanced)").
The logic, API calls, keyword lists and output columns are the ones used for the
study. Two things differ from the notebook and are documented in data/README.md:

* Credentials come from environment variables (never hard-code them). Search and
  comment retrieval need only an app's client id/secret (read-only mode).
* Subreddit coverage follows what the raw files actually contain: product keywords
  were searched in both the product and the identity subreddits (16 that returned
  results); identity keywords in the identity subreddits plus r/Periods and
  r/menstruation. Listed subreddits that returned nothing (r/MenstrualHealth,
  r/PeriodTalk, r/SustainableLiving, r/PeriodPanties, r/sustainablePeriods) are kept
  so the search frame is reported honestly.

Running this today will NOT reproduce the corpus exactly (Reddit search results
change and deleted content disappears). Use data/comment_ids.csv to rebuild the
analysed corpus instead.

Env: REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET, REDDIT_USER_AGENT
"""
import csv
import os
import time

import praw

SORT_METHODS = ["relevance", "top", "new"]
POST_LIMIT_PER_QUERY = 1000          # Reddit's listing cap per search
COLUMNS = ["subreddit", "post_id", "post_created_utc", "post_title", "post_body",
           "post_score", "post_url", "comment_id", "comment_body", "comment_score",
           "comment_created_utc"]

SUBS_PRODUCT = ["menstruation", "periods", "MenstrualCups", "PeriodUnderwear",
                "MenstrualHealth", "PeriodTalk", "SustainableLiving", "WomensHealth",
                "PeriodPanties", "sustainablePeriods"]
SUBS_IDENTITY = ["menstruation", "periods", "asktransgender", "trans", "NonBinary", "ftm",
                 "MenstrualHealth", "PeriodTalk", "transgender", "lgbtq", "lgbt",
                 "AskLGBT", "MtF", "LGBTeens", "genderfluid"]

KEYWORDS_PRODUCT = [
    "menstrual cup", "period panty", "period underwear", "sustainable period",
    "eco-friendly period", "tampons", "sanitary napkins", "pads", "menstrual cup fear",
    "menstrual cup and virginity", "messy cup", "cup unhygienic",
    "period underwear unhygienic", "tampon virgin", "cup stigma", "period cup messy",
    "reusable pad", "cloth pads", "TSS", "toxic shock", "pads unhygienic",
    "menstrual disc", "cup leaking"]
KEYWORDS_IDENTITY = [
    "non-binary menstruation", "trans menstruation", "menstruators not woman",
    "gender inclusive menstruation", "period gender dysphoria", "they bleed",
    "non-binary menstruation terms", "she bleeds", "periods=womanhood", "girls who bleed",
    "queer menstruation", "gender neutral menstrual products", "non binary periods help",
    "woman's issue", "female problem", "aunt flo", "lady time", "feminine hygiene",
    "trans man period", "ftm period", "period shame", "bleeding while trans",
    "genderfluid period", "period dysphoria", "person who menstruates",
    "people who bleed", "man who menstruates", "menstruator"]


def unique_lower(subs):
    seen, out = set(), []
    for s in subs:
        if s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)
    return out


def search_term(keyword):
    return f'"{keyword}"' if " " in keyword else keyword


def write_comments(post, writer):
    post.comments.replace_more(limit=None)          # full comment tree
    n = 0
    for c in post.comments.list():
        if not hasattr(c, "body"):
            continue
        writer.writerow([post.subreddit.display_name, post.id, post.created_utc, post.title,
                         post.selftext, post.score, post.permalink, c.id, c.body, c.score,
                         c.created_utc])
        n += 1
    return n


def scrape(reddit, subreddits, keywords, out_path):
    seen_posts, n_comments = set(), 0
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for sub in subreddits:
            for sort in SORT_METHODS:
                for kw in keywords:
                    try:
                        for post in reddit.subreddit(sub).search(
                                search_term(kw), sort=sort, time_filter="all",
                                limit=POST_LIMIT_PER_QUERY):
                            if post.id in seen_posts:
                                continue
                            seen_posts.add(post.id)
                            try:
                                n_comments += write_comments(post, w)
                            except Exception as e:  # skip a thread whose tree fails
                                print(f"comments failed for {post.id}: {e}")
                    except Exception as e:
                        print(f"search failed r/{sub} {sort} {kw!r}: {e}")
                        time.sleep(5)
    print(f"{out_path}: {len(seen_posts)} posts, {n_comments} comments")


def main():
    reddit = praw.Reddit(client_id=os.environ["REDDIT_CLIENT_ID"],
                         client_secret=os.environ["REDDIT_CLIENT_SECRET"],
                         user_agent=os.environ["REDDIT_USER_AGENT"])
    reddit.read_only = True
    scrape(reddit, unique_lower(SUBS_PRODUCT + SUBS_IDENTITY), KEYWORDS_PRODUCT,
           "products_raw.csv")
    scrape(reddit, unique_lower(SUBS_IDENTITY), KEYWORDS_IDENTITY, "gender_raw.csv")


if __name__ == "__main__":
    main()
