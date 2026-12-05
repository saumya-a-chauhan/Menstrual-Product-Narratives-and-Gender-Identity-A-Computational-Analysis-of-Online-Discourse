"""Step 3 - all inferential statistics reported in the paper.

Input : data/processed/features.parquet
Output: results/tables/*.csv, results/figures/fig_sentiment_density.png,
        results/stats_summary.json (every number quoted in the manuscript)

Unit of analysis
----------------
Comments are nested in threads (post_id). All CIs are cluster-bootstrap CIs
(resampling whole threads) and regression SEs are cluster-robust by thread.
The raw data do not contain author names; if an `author` column is added
(src/s00_hydrate_authors.py), user-level robustness checks run automatically.
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C
from stats_utils import (wilson, rank_biserial, cramers_v, odds_ratio, cluster_weights,
                         cluster_boot_indices, pct_ci, describe_scores)

OUT = {}


def save(name, df):
    df.to_csv(C.TAB_DIR / f"{name}.csv", index=False)
    print(f"\n== {name}\n{df.to_string(index=False)}")


def boot_prop_diff(df, flag, denom_mask, n_boot=C.N_BOOT, seed=C.SEED):
    """Cluster-bootstrap CI of P(flag | denom, Identity) - P(flag | denom, Product)."""
    d = df[denom_mask]
    g = d.groupby("post_id").agg(world=("world", "first"), n=(flag, "size"), k=(flag, "sum"))
    W = cluster_weights(len(g), n_boot, seed)
    out = {}
    for w in ("Identity World", "Product World"):
        m = (g["world"] == w).values
        out[w] = (W[:, m] @ g["k"].values[m]) / np.maximum(W[:, m] @ g["n"].values[m], 1)
    diff = out["Identity World"] - out["Product World"]
    return pct_ci(diff)


def cluster_logit(df, y, x, groups):
    model = smf.glm(f"{y} ~ {x}", data=df, family=sm.families.Binomial())
    res = model.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(df[groups])[0]})
    term = [t for t in res.params.index if t != "Intercept"][0]
    ci = res.conf_int().loc[term]
    return dict(OR=np.exp(res.params[term]), OR_lo=np.exp(ci[0]), OR_hi=np.exp(ci[1]), p=res.pvalues[term])


# ---------------------------------------------------------------------------
def corpus_description(df):
    per_thread = df.groupby("post_id").size()
    OUT["n_comments"] = len(df)
    OUT["n_threads"] = int(df.post_id.nunique())
    OUT["comments_per_thread"] = per_thread.describe().round(2).to_dict()
    OUT["top1pct_threads_share_of_comments"] = float(
        per_thread.sort_values(ascending=False).head(max(1, len(per_thread) // 100)).sum() / len(df))
    OUT["has_author_column"] = "author" in df.columns
    if "author" in df.columns:
        per_user = df.groupby("author").size()
        OUT["n_users"] = int(per_user.size)
        OUT["comments_per_user"] = per_user.describe().round(2).to_dict()
        OUT["top1pct_users_share_of_comments"] = float(
            per_user.sort_values(ascending=False).head(max(1, len(per_user) // 100)).sum() / len(df))
    rows = []
    for w, d in df.groupby("world"):
        pt = d.groupby("post_id").size()
        rows.append(dict(world=w, comments=len(d), threads=d.post_id.nunique(),
                         median_comments_per_thread=pt.median(), max_comments_per_thread=pt.max()))
    save("unit_of_analysis", pd.DataFrame(rows))


def prevalence(df):
    rows = []
    for w, d in list(df.groupby("world")) + [("All", df)]:
        N, G = len(d), int(d.generic_reference.sum())
        k = int(d.inc_any.sum())
        p_all, lo_all, hi_all = wilson(k, N)
        p_g, lo_g, hi_g = wilson(k, G)
        k_v1 = int(d.v1_inclusive.sum())
        rows.append(dict(world=w, n_comments=N, inclusive_comments=k,
                         pct_of_all=100 * p_all, pct_of_all_lo=100 * lo_all, pct_of_all_hi=100 * hi_all,
                         generic_reference_comments=G,
                         pct_of_generic=100 * p_g, pct_of_generic_lo=100 * lo_g, pct_of_generic_hi=100 * hi_g,
                         exclusive_generic_menstrual=int(d.exc_generic_menstrual.sum()),
                         self_reference_comments=int(d.self_ref_any.sum()),
                         v1_inclusive_comments=k_v1, v1_pct_of_all=100 * k_v1 / N,
                         v1_exclusive_comments=int(d.v1_exclusive.sum()),
                         gendered_product_naming=int(d.prodname_gendered.sum()),
                         neutral_product_naming=int(d.prodname_neutral.sum())))
    t = pd.DataFrame(rows)
    save("inclusive_prevalence", t)
    OUT["prevalence"] = t.set_index("world").to_dict(orient="index")

    by_sub = df.groupby(["world", "subreddit"]).agg(
        comments=("comment_id", "size"), inclusive=("inc_any", "sum"),
        generic_reference=("generic_reference", "sum"), exclusive_generic=("exc_generic_menstrual", "sum"),
        self_reference=("self_ref_any", "sum")).reset_index()
    by_sub["pct_inclusive_of_generic"] = 100 * by_sub.inclusive / by_sub.generic_reference.replace(0, np.nan)
    save("inclusive_by_subreddit", by_sub.sort_values(["world", "comments"], ascending=[True, False]))


def language_association(df):
    """World x (inclusive vs exclusive-only) among comments with a generic reference."""
    d = df[df.generic_reference == 1].copy()
    d["is_inclusive"] = d.inc_any
    d["identity"] = (d.world == "Identity World").astype(int)
    tab = pd.crosstab(d.world, d.is_inclusive).reindex(index=["Product World", "Identity World"], columns=[0, 1])
    chi2, p, dof, v = cramers_v(tab.values)
    or_, or_lo, or_hi = odds_ratio(tab.values[:, ::-1])
    # thread-cluster bootstrap for V
    g = d.groupby("post_id").agg(world=("world", "first"), n=("is_inclusive", "size"), k=("is_inclusive", "sum"))
    W = cluster_weights(len(g), C.N_BOOT, C.SEED)
    vs = []
    for w in W:
        ip = g.world.values == "Identity World"
        a = w[~ip] @ g.k.values[~ip]; b = w[~ip] @ g.n.values[~ip] - a
        c = w[ip] @ g.k.values[ip]; e = w[ip] @ g.n.values[ip] - c
        t = np.array([[b, a], [e, c]], float)
        if (t.sum(0) == 0).any() or (t.sum(1) == 0).any():
            continue
        vs.append(cramers_v(t)[3])
    v_lo, v_hi = pct_ci(vs)
    logit = cluster_logit(d, "is_inclusive", "identity", "post_id")
    # thread-level aggregation: one observation per thread
    th = d.groupby("post_id").agg(world=("world", "first"), any_inc=("is_inclusive", "max"))
    th_tab = pd.crosstab(th.world, th.any_inc)
    th_chi2, th_p, _, th_v = cramers_v(th_tab.values)
    res = dict(n_generic_comments=len(d), table=tab.values.tolist(), chi2=chi2, p=p, cramers_v=v,
               cramers_v_ci=[v_lo, v_hi], odds_ratio_identity_vs_product=or_, or_ci=[or_lo, or_hi],
               cluster_robust_logit=logit,
               thread_level=dict(n_threads=len(th), table=th_tab.values.tolist(), chi2=th_chi2, p=th_p,
                                 cramers_v=th_v))
    if "author" in d.columns:
        u = d.groupby("author").agg(world=("world", lambda s: s.mode()[0]), any_inc=("is_inclusive", "max"))
        u_tab = pd.crosstab(u.world, u.any_inc)
        uc, up, _, uv = cramers_v(u_tab.values)
        res["user_level"] = dict(n_users=len(u), table=u_tab.values.tolist(), chi2=uc, p=up, cramers_v=uv)
        res["user_cluster_logit"] = cluster_logit(d, "is_inclusive", "identity", "author")
    # v1 replication (term counts, as in the first submission)
    v1 = df.groupby("world")[["v1_inclusive", "v1_exclusive"]].sum().reindex(["Product World", "Identity World"])
    c1, p1, _, vv1 = cramers_v(v1.values)
    res["v1_comment_level_replication"] = dict(table=v1.values.tolist(), chi2=c1, p=p1, cramers_v=vv1)
    OUT["language_association"] = res
    print("\n== language association\n", json.dumps(res, indent=1, default=float))


def sentiment(df):
    groups = {
        "Dysphoria (keyword, excl. sustainability)": (df.narrative_dysphoria == 1) & (df.narrative_sustainability == 0),
        "Sustainability (keyword, excl. dysphoria)": (df.narrative_sustainability == 1) & (df.narrative_dysphoria == 0),
        "v1 'dysphoria/identity stigma' definition": df.v1_identity_stigma == 1,
        "v1 sustainability definition": df.v1_sustainability == 1,
        "Product World": df.world == "Product World",
        "Identity World": df.world == "Identity World",
    }
    rows = [dict(group=k, **describe_scores(df.loc[m, "vader"], C.VADER_NEUTRAL_BAND)) for k, m in groups.items()]
    save("sentiment_distributions", pd.DataFrame(rows).round(4))

    comps = [("Dysphoria (keyword, excl. sustainability)", "Sustainability (keyword, excl. dysphoria)", True),
             ("v1 'dysphoria/identity stigma' definition", "v1 sustainability definition", False),
             ("Identity World", "Product World", True)]
    out = []
    for a, b, do_boot in comps:
        ma, mb = groups[a], groups[b]
        u, p, r = rank_biserial(df.loc[ma, "vader"], df.loc[mb, "vader"])
        row = dict(group_a=a, group_b=b, n_a=int(ma.sum()), n_b=int(mb.sum()), U=u, p=p, rank_biserial_r=r,
                   median_a=df.loc[ma, "vader"].median(), median_b=df.loc[mb, "vader"].median())
        if do_boot:
            sub = df[ma | mb]
            is_a = ma[ma | mb].values
            vals = sub["vader"].values
            rs = []
            nb = C.N_BOOT if len(sub) < 20000 else 500
            for idx in cluster_boot_indices(sub["post_id"].values, nb, C.SEED):
                ia = is_a[idx]
                if ia.all() or (~ia).all():
                    continue
                rs.append(rank_biserial(vals[idx][ia], vals[idx][~ia])[2])
            row["r_ci_lo"], row["r_ci_hi"] = pct_ci(rs)
            # cluster-robust OLS on the raw score as a parametric robustness check
            sub = sub.assign(grp_a=is_a.astype(int))
            ols = smf.ols("vader ~ grp_a", data=sub).fit(
                cov_type="cluster", cov_kwds={"groups": pd.factorize(sub.post_id)[0]})
            row["ols_diff"] = ols.params["grp_a"]
            row["ols_diff_lo"], row["ols_diff_hi"] = ols.conf_int().loc["grp_a"].tolist()
            row["ols_cluster_p"] = ols.pvalues["grp_a"]
        out.append(row)
    t = pd.DataFrame(out)
    save("sentiment_tests", t)
    OUT["sentiment_tests"] = t.to_dict(orient="records")
    OUT["sentiment_distributions"] = rows

    # density figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=False)
    bins = np.linspace(-1, 1, 81)
    for ax, (a, b) in zip(axes, [comps[0][:2], comps[2][:2]]):
        for name, col in ((a, "#c2185b"), (b, "#2e7d32")):
            x = df.loc[groups[name], "vader"]
            ax.hist(x, bins=bins, density=True, alpha=0.45, color=col,
                    label=f"{name.split(' (')[0]} (n={len(x):,}; median={x.median():.2f}; "
                          f"{100 * np.mean(x == 0):.0f}% = 0)")
        ax.axvline(0, color="k", lw=0.6, ls="--")
        ax.set_xlabel("VADER compound score")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8, frameon=False, loc="upper left")
    axes[0].set_title("Dysphoria- vs sustainability-related comments")
    axes[1].set_title("Identity World vs Product World")
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "fig_sentiment_density.png", dpi=300)
    plt.close(fig)


def within_corpus_sustainability(df):
    """C15: among PRODUCT-RELATED comments, how often is sustainability mentioned, by world?"""
    rows = []
    for denom_name, denom in [("product-related comments", df.product_any == 1),
                              ("menstrual-cup/disc/underwear comments", df.product_sustainable == 1),
                              ("all comments", df.comment_id.notna())]:
        for flag in ("narrative_sustainability", "narrative_environmental_framing"):
            for w in ("Product World", "Identity World"):
                d = df[denom & (df.world == w)]
                p, lo, hi = wilson(int(d[flag].sum()), len(d))
                rows.append(dict(denominator=denom_name, measure=flag, world=w, n=len(d), k=int(d[flag].sum()),
                                 pct=100 * p, lo=100 * lo, hi=100 * hi))
            dlo, dhi = boot_prop_diff(df, flag, denom)
            dd = df[denom].assign(identity=lambda x: (x.world == "Identity World").astype(int))
            lg = cluster_logit(dd, flag, "identity", "post_id")
            rows.append(dict(denominator=denom_name, measure=flag, world="Identity - Product (pp, thread-bootstrap CI)",
                             pct=np.nan, lo=100 * dlo, hi=100 * dhi, n=np.nan, k=np.nan,
                             **{f"logit_{k}": v for k, v in lg.items()}))
    t = pd.DataFrame(rows)
    save("within_corpus_sustainability", t)
    OUT["within_corpus_sustainability"] = t.to_dict(orient="records")

    # pad-fit discussion (pads + masculine underwear) by world
    rows = []
    for w in ("Product World", "Identity World"):
        d = df[df.world == w]
        dp = d[d.product_disposable == 1]
        k = int((dp.narrative_pad_fit_underwear == 1).sum())
        p, lo, hi = wilson(k, len(dp))
        pa, loa, hia = wilson(k, len(d))
        rows.append(dict(world=w, disposable_product_comments=len(dp), with_masculine_underwear=k,
                         pct_of_disposable=100 * p, lo=100 * lo, hi=100 * hi,
                         pct_of_all=100 * pa, all_lo=100 * loa, all_hi=100 * hia))
    save("pad_fit_prevalence", pd.DataFrame(rows))
    OUT["pad_fit_prevalence"] = rows


def main():
    df = pd.read_parquet(C.PROC_DIR / "features.parquet")
    corpus_description(df)
    prevalence(df)
    language_association(df)
    sentiment(df)
    within_corpus_sustainability(df)
    (C.ROOT / "results" / "stats_summary.json").write_text(json.dumps(OUT, indent=2, default=float))


if __name__ == "__main__":
    main()
