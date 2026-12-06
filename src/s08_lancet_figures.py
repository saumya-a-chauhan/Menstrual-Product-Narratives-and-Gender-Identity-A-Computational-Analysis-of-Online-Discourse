"""Step 8 - submission-ready figures (Lancet style).

Reads the tables written by s03/s03b/s05/s06 plus features.parquet. Figures carry no
in-image titles (titles live in the captions), use panel letters, 95% CIs, a
colour-blind-checked palette and double-column width (160 mm).

Output (results/figures/lancet/): Figure1..Figure4 and FigureS1..S2, each as
600-dpi PNG, 600-dpi TIFF and vector PDF.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from statsmodels.stats.proportion import proportion_confint
import config as C

OUT = C.FIG_DIR / "lancet"
OUT.mkdir(parents=True, exist_ok=True)
T = C.TAB_DIR

# validated (scripts/validate_palette.js): worlds pair and sentiment-group pair both pass CVD checks
WORLD = {"Product World": "#257de0", "Identity World": "#f47230"}
GROUP = {"Sustainability": "#008a17", "Dysphoria": "#ee7fac"}
INK, INK2, GRID = "#1a1a1a", "#5c5c5c", "#e6e6e6"
MM = 1 / 25.4
W2 = 160 * MM                                   # double-column width

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "hatch.linewidth": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600})


def save(fig, name):
    for ext in ("png", "pdf", "tiff"):
        kw = {"pil_kwargs": {"compression": "tiff_lzw"}} if ext == "tiff" else {}
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", facecolor="white", **kw)
    plt.close(fig)


def panel(ax, letter):
    ax.text(-0.02, 1.04, letter, transform=ax.transAxes, fontsize=10, fontweight="bold",
            ha="right", va="bottom")


def ygrid(ax):
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)


def wilson(k, n):
    lo, hi = proportion_confint(k, n, method="wilson")
    return 100 * k / n, 100 * lo, 100 * hi


def errbar(ax, x, v, lo, hi):
    ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2.5)


# ---------------------------------------------------------------- Figure 1: study flow
def figure1():
    filt = pd.read_csv(T / "corpus_filtering.csv").set_index("step").n_comments
    uoa = pd.read_csv(T / "unit_of_analysis.csv").set_index("world")
    prev = pd.read_csv(T / "inclusive_prevalence.csv").set_index("world")
    raw, uniq = int(filt["raw rows (both pulls)"]), int(filt["unique comment_id"])
    nobot = int(filt["after bot/moderator/deleted filter"]); final = int(filt["after copy-paste template filter"])

    fig, ax = plt.subplots(figsize=(W2, 110 * MM)); ax.set_xlim(0, 100); ax.set_ylim(12, 100); ax.axis("off")
    FS = 6.6

    def box(x, y, w, h, text, ec=INK2, fc="white", bold=False, head=None):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.0",
                                    fc=fc, ec=ec, lw=0.8))
        if head:
            ax.text(x, y + h / 2 - 2.2, head, ha="center", va="top", fontsize=FS, fontweight="bold")
            ax.text(x, y - 2.6, text, ha="center", va="center", fontsize=FS, linespacing=1.35)
        else:
            ax.text(x, y, text, ha="center", va="center", fontsize=FS, linespacing=1.35,
                    fontweight="bold" if bold else "normal")

    def line(xs, ys):
        ax.plot(xs, ys, color=INK2, lw=0.8, solid_capstyle="butt")

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=INK2,
                                                            mutation_scale=7, shrinkA=0, shrinkB=0))

    box(38, 93, 60, 13, f"Reddit API keyword searches (PRAW 7.8.1)\n16 subreddits, January 2011 to October 2025\n"
                        f"Comments retrieved: {raw:,}\n(product-keyword pull 73,379; identity-keyword pull 27,496)")
    arrow(38, 86.5, 38, 72.5)
    box(81, 78, 36, 14, f"Duplicate comment IDs: {raw - uniq:,}\nDeleted, removed, bot or moderator: {uniq - nobot:,}\n"
                          f"Copy-paste templates: {nobot - final:,}", fc="#f7f7f7", head="Excluded")
    arrow(38, 78, 63, 78)
    box(38, 69, 50, 7, f"Analytic corpus: {final:,} comments in {int(uoa.threads.sum()):,} threads", bold=True)
    line([38, 38], [65.5, 63]); line([20, 56], [63, 63]); arrow(20, 63, 20, 60.5); arrow(56, 63, 56, 60.5)
    for x, w in ((20, "Product World"), (56, "Identity World")):
        sub = "5 subreddits" if w == "Product World" else "11 subreddits"
        box(x, 55.5, 32, 10, f"{w} ({sub})\n{int(uoa.loc[w, 'comments']):,} comments; {int(uoa.loc[w, 'threads']):,} threads",
            ec=WORLD[w])
    line([20, 20], [50.5, 47]); line([56, 56], [50.5, 47]); line([20, 56], [47, 47]); line([38, 38], [47, 44])
    line([12.5, 87.5], [44, 44])
    items = [
        (12.5, "Language", f"Generic references to\npeople who menstruate:\n{int(prev.loc['All', 'generic_reference_comments']):,} comments\n"
                           f"(Product {int(prev.loc['Product World', 'generic_reference_comments']):,};\nIdentity {int(prev.loc['Identity World', 'generic_reference_comments']):,})"),
        (37.5, "Validation", "Stratified sample of\n800 comments;\ntwo independent coders;\n83 items adjudicated"),
        (62.5, "Topics", "BERTopic, 15 runs per\ncorpus: r/ftm (13,035)\nand r/menstrualcups\n(11,486 comments)"),
        (87.5, "Sentiment", "VADER and RoBERTa:\ndysphoria (n=2,153) vs\nsustainability\n(n=2,432) comments")]
    for x, head, t in items:
        arrow(x, 44, x, 39.5)
        box(x, 27, 23.5, 25, t, head=head)
    save(fig, "Figure1")


# ------------------------------------------- Figure 2: inclusive share + robustness forest
def figure2():
    prev = pd.read_csv(T / "inclusive_prevalence.csv").set_index("world")
    hum = pd.read_csv(T / "validation_corrected_prevalence.csv")
    hum = hum[hum.gold == "adjudicated"].set_index("world")
    rob = pd.read_csv(T / "retrieval_robustness.csv").set_index("subset")

    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 68 * MM), gridspec_kw={"width_ratios": [1, 1.0], "wspace": 1.05})
    worlds = ["Product World", "Identity World"]
    x = np.arange(2); bw = 0.36
    for i, w in enumerate(worlds):
        v, lo, hi = prev.loc[w, ["pct_of_generic", "pct_of_generic_lo", "pct_of_generic_hi"]]
        a.bar(i - bw / 2 - 0.01, v, bw, color=WORLD[w], ec="white", lw=0)
        errbar(a, i - bw / 2 - 0.01, v, lo, hi)
        a.text(i - bw / 2 - 0.01, hi + 1.5, f"{v:.1f}%", ha="center", fontsize=7)
        hv, hlo, hhi = hum.loc[w, ["value", "lo", "hi"]]
        a.bar(i + bw / 2 + 0.01, hv, bw, color="white", ec=WORLD[w], lw=1.0, hatch="////")
        errbar(a, i + bw / 2 + 0.01, hv, hlo, hhi)
        a.text(i + bw / 2 + 0.01, hhi + 1.5, f"{hv:.1f}%", ha="center", fontsize=7)
    a.set_xticks(x); a.set_xticklabels(["Product World", "Identity World"])
    a.set_ylabel("Inclusive phrasing (% of generic\nreferences to people who menstruate)")
    a.set_ylim(0, 65); ygrid(a)
    a.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=INK2, ec=INK2),
                      plt.Rectangle((0, 0), 1, 1, fc="white", ec=INK2, hatch="////")],
             labels=["Lexicon (all comments)", "Human labels (weighted sample)"],
             frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1)
    panel(a, "A")

    rows = [("All comments, lexicon", rob.loc["all comments", ["OR_identity_vs_product", "OR_lo", "OR_hi"]].values,
             f"{int(rob.loc['all comments', 'n_generic_threads']):,} threads"),
            ("Human labels (adjudicated)", hum.loc["Identity vs Product", ["value", "lo", "hi"]].values.astype(float),
             "800 coded comments"),
            ("Product-keyword pull only", rob.loc["product-keyword pull only", ["OR_identity_vs_product", "OR_lo", "OR_hi"]].values,
             f"{int(rob.loc['product-keyword pull only', 'n_generic_threads']):,} threads"),
            ("Identity-keyword pull only", rob.loc["identity-keyword pull", ["OR_identity_vs_product", "OR_lo", "OR_hi"]].values,
             f"{int(rob.loc['identity-keyword pull', 'n_generic_threads']):,} threads")]
    ys = np.arange(len(rows))[::-1]
    for y, (lab, (v, lo, hi), note) in zip(ys, rows):
        b.plot([lo, hi], [y, y], color=INK, lw=1.0)
        b.plot(v, y, "s", color=INK, ms=5)
        b.text(40, y, f"{v:.2f} ({lo:.2f}–{hi:.2f})", va="center", fontsize=7)
    b.axvline(1, color=INK2, lw=0.7, ls="--")
    b.set_xscale("log"); b.set_xlim(0.8, 30); b.set_xticks([1, 2, 5, 10, 20]); b.set_xticklabels(["1", "2", "5", "10", "20"])
    b.set_yticks(ys); b.set_yticklabels([r[0] + f"\n({r[2]})" for r in rows], fontsize=7)
    b.set_ylim(-0.6, len(rows) - 0.4)
    b.set_xlabel("Odds ratio, Identity vs Product World (95% CI)")
    b.text(40, len(rows) - 0.45, "OR (95% CI)", fontsize=7, fontweight="bold", va="bottom")
    b.spines["left"].set_visible(False); b.tick_params(axis="y", length=0)
    panel(b, "B")
    save(fig, "Figure2")


# ------------------------------------------------- Figure 3: material barriers
def figure3():
    pf = pd.read_csv(T / "pad_fit_prevalence.csv").set_index("world")
    wc = pd.read_csv(T / "within_corpus_sustainability.csv")
    wc = wc[(wc.measure == "narrative_sustainability") & wc.world.isin(WORLD)]

    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 66 * MM), gridspec_kw={"width_ratios": [0.8, 1.4], "wspace": 0.4})
    for i, w in enumerate(["Product World", "Identity World"]):
        v, lo, hi = pf.loc[w, ["pct_of_disposable", "lo", "hi"]]
        a.bar(i, v, 0.6, color=WORLD[w])
        errbar(a, i, v, lo, hi)
        a.text(i, hi + 0.8, f"{v:.1f}%\n({int(pf.loc[w, 'with_masculine_underwear']):,}/{int(pf.loc[w, 'disposable_product_comments']):,})",
               ha="center", fontsize=7)
    a.set_xticks([0, 1]); a.set_xticklabels(["Product\nWorld", "Identity\nWorld"])
    a.set_ylabel("Disposable-product comments mentioning\nfit with masculine underwear (%)")
    a.set_ylim(0, 30); ygrid(a); panel(a, "A")

    dens = [("product-related comments", "Product-related\ncomments"),
            ("menstrual-cup/disc/underwear comments", "Cup, disc and\nperiod-underwear\ncomments"),
            ("all comments", "All\ncomments")]
    bw = 0.36
    for j, (d, lab) in enumerate(dens):
        for i, w in enumerate(["Product World", "Identity World"]):
            r = wc[(wc.denominator == d) & (wc.world == w)].iloc[0]
            xx = j + (i - 0.5) * (bw + 0.02)
            b.bar(xx, r.pct, bw, color=WORLD[w])
            errbar(b, xx, r.pct, r.lo, r.hi)
            b.text(xx, r.hi + 0.5, f"{r.pct:.1f}", ha="center", fontsize=7)
    b.set_xticks(range(len(dens))); b.set_xticklabels([d[1] for d in dens])
    b.set_ylabel("Comments mentioning sustainability (%)")
    b.set_ylim(0, 20); b.set_yticks([0, 5, 10, 15, 20]); ygrid(b)
    b.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in WORLD.values()], labels=list(WORLD),
             frameon=False, loc="upper left")
    panel(b, "B")
    save(fig, "Figure3")


# ------------------------------------------------- Figure 4: sentiment
def figure4():
    f = pd.read_parquet(C.PROC_DIR / "features.parquet", columns=["narrative_dysphoria", "narrative_sustainability", "vader"])
    dys = f.loc[(f.narrative_dysphoria == 1) & (f.narrative_sustainability == 0), "vader"]
    sus = f.loc[(f.narrative_sustainability == 1) & (f.narrative_dysphoria == 0), "vader"]
    bt = pd.read_csv(T / "sentiment_benchmark_group_tests.csv").set_index("score")

    fig, (a, b) = plt.subplots(1, 2, figsize=(W2, 66 * MM), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.35})
    bins = np.linspace(-1, 1, 41)
    for name, s in (("Sustainability", sus), ("Dysphoria", dys)):
        h, e = np.histogram(s, bins=bins, density=True)
        a.stairs(h, e, color=GROUP[name], lw=1.6,
                 label=f"{name}\n(n={len(s):,}; median {s.median():.2f})")
        a.axvline(s.median(), color=GROUP[name], lw=0.9, ls=":")
    a.set_xlabel("VADER compound score"); a.set_ylabel("Density")
    a.set_xlim(-1, 1); ygrid(a)
    a.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.92), labelspacing=0.9)
    panel(a, "A")

    bw = 0.36
    for j, (model, lab) in enumerate((("vader", "VADER"), ("roberta_score", "RoBERTa"))):
        for i, (g, ncol, pcol) in enumerate((("Sustainability", "n_sustainability", "pct_neg_sus"),
                                              ("Dysphoria", "n_dysphoria", "pct_neg_dys"))):
            n = int(bt.loc[model, ncol]); k = round(bt.loc[model, pcol] / 100 * n)
            v, lo, hi = wilson(k, n)
            xx = j + (i - 0.5) * (bw + 0.02)
            b.bar(xx, v, bw, color=GROUP[g])
            errbar(b, xx, v, lo, hi)
            b.text(xx, hi + 1.2, f"{v:.0f}%", ha="center", fontsize=7)
    b.set_xticks([0, 1]); b.set_xticklabels(["VADER", "RoBERTa"])
    b.set_ylabel("Comments classified negative (%)"); b.set_ylim(0, 65); ygrid(b)
    b.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in GROUP.values()], labels=list(GROUP),
             frameon=False, loc="upper left")
    panel(b, "B")
    save(fig, "Figure4")


# ------------------------------------------------- Supplementary
def figure_s1_s2():
    df = pd.read_parquet(C.PROC_DIR / "features.parquet", columns=["subreddit", "world", "year", "inc_any",
                                                                    "exc_generic_menstrual", "narrative_sustainability",
                                                                    "narrative_dysphoria", "generic_reference"])
    s = df.groupby(["subreddit", "world"]).size().reset_index(name="n").sort_values("n")
    fig, ax = plt.subplots(figsize=(W2 * 0.8, 105 * MM))
    ax.barh([f"r/{x}" for x in s.subreddit], s.n, color=s.world.map(WORLD), height=0.7)
    for y, n in enumerate(s.n):
        ax.text(n + 200, y, f"{n:,}", va="center", fontsize=6.8)
    ax.set_xlabel("Comments"); ax.set_xlim(0, s.n.max() * 1.15)
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in WORLD.values()], labels=list(WORLD),
              frameon=False, loc="lower right")
    save(fig, "FigureS1")

    themes = [("A", "Sustainability mentions", "narrative_sustainability", None),
              ("B", "Dysphoria mentions", "narrative_dysphoria", None),
              ("C", "Inclusive phrasing (% of generic references)", "inc_any", "generic_reference"),
              ("D", "Exclusive generic references", "exc_generic_menstrual", None)]
    fig, axes = plt.subplots(2, 2, figsize=(W2, 110 * MM), sharex=True)
    for ax, (letter, name, col, denom) in zip(axes.flat, themes):
        for w in WORLD:
            d = df[df.world == w]
            if denom:
                d = d[d[denom] == 1]
            g = d.groupby("year")[col].agg(["mean", "size"])
            g = g[g["size"] >= (30 if denom else 200)]
            ax.plot(g.index, 100 * g["mean"], marker="o", ms=3, lw=1.4, color=WORLD[w], label=w)
        ax.set_ylabel("%"); ax.set_title(name, loc="left", fontsize=7.5); ygrid(ax); panel(ax, letter)
        ax.set_xlim(2011.5, 2025.5)
    axes[0, 0].legend(frameon=False)
    fig.tight_layout()
    save(fig, "FigureS2")


def main():
    figure1(); figure2(); figure3(); figure4(); figure_s1_s2()
    print("written to", OUT)


if __name__ == "__main__":
    main()
