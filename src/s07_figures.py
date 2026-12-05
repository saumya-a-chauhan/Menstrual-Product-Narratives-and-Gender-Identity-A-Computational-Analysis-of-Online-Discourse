"""Step 7 - manuscript figures (Figure 4 is written by s03_statistics.py).

Output: results/figures/fig1_corpus.png, fig2_reference_types.png, fig3_yearly_trends.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C

COL = {"Product World": "#2e7d32", "Identity World": "#6a1b9a"}


def main():
    df = pd.read_parquet(C.PROC_DIR / "features.parquet")

    # Figure 1 - comments per subreddit, coloured by world
    s = df.groupby(["subreddit", "world"]).size().reset_index(name="n").sort_values("n")
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([f"r/{x}" for x in s.subreddit], s.n, color=s.world.map(COL))
    for y, n in enumerate(s.n):
        ax.text(n, y, f" {n:,}", va="center", fontsize=8)
    ax.set_xlabel("Comments")
    ax.set_title(f"Figure 1. Comments per subreddit (N = {len(df):,})")
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in COL.values()], labels=list(COL),
              frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "fig1_corpus.png", dpi=300); plt.close(fig)

    # Figure 2 - type of reference among comments that mention gendered/inclusive terms
    cats = {"Inclusive generic": "inc_any", "Exclusive generic (menstrual context)": "exc_generic_menstrual",
            "First-person self-reference": "self_ref_any"}
    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(cats)); wbar = 0.38
    for i, w in enumerate(COL):
        d = df[df.world == w]
        vals = [100 * d[c].mean() for c in cats.values()]
        ns = [int(d[c].sum()) for c in cats.values()]
        b = ax.bar(x + (i - 0.5) * wbar, vals, wbar, color=COL[w], label=f"{w} (N={len(d):,})")
        for rect, n in zip(b, ns):
            ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height(), f"n={n:,}", ha="center",
                    va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(cats.keys())
    ax.set_ylabel("% of comments in world")
    ax.set_title("Figure 2. Generic inclusive, generic exclusive and self-referential language")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "fig2_reference_types.png", dpi=300); plt.close(fig)

    # Figure 3 - yearly share of comments by theme and world (years with >=200 comments in world)
    themes = {"Sustainability": "narrative_sustainability", "Dysphoria": "narrative_dysphoria",
              "Inclusive generic": "inc_any", "Exclusive generic": "exc_generic_menstrual"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for ax, (name, col) in zip(axes.flat, themes.items()):
        for w in COL:
            g = df[df.world == w].groupby("year")[col].agg(["mean", "size"])
            g = g[g["size"] >= 200]
            ax.plot(g.index, 100 * g["mean"], marker="o", ms=3, color=COL[w], label=w)
        ax.set_title(name); ax.set_ylabel("% of comments")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Figure 3. Yearly share of comments by theme (years with >= 200 comments per world)")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "fig3_yearly_trends.png", dpi=300); plt.close(fig)

    # Supplementary - topic stability
    for corpus in C.TOPIC_CORPORA:
        f = C.TAB_DIR / f"topic_stability_{corpus}.csv"
        if not f.exists():
            continue
        r = pd.read_csv(f)
        fig, ax = plt.subplots(figsize=(7, 3.5))
        for k, c in (("pads_boxers", "#c2185b"), ("bathroom", "#1565c0")):
            if f"{k}_pct" in r:
                ax.plot(r.run, r[f"{k}_pct"], "o-", color=c, label=k.replace("_", "/"))
        ax.set_xlabel("Run (0-9 seeds, 10-14 80% subsamples)"); ax.set_ylabel("% of documents in topic")
        ax.set_title(f"Topic recurrence across runs, r/{corpus}"); ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(C.FIG_DIR / f"figS_topic_stability_{corpus}.png", dpi=300); plt.close(fig)


if __name__ == "__main__":
    main()
