"""Robustness of the inclusive-language contrast to the retrieval design.

The identity keyword pull searched for some inclusive phrases ('menstruator',
'person who menstruates', 'people who bleed'), which could inflate inclusive
prevalence among threads it retrieved. This re-estimates the Identity vs Product
contrast inside the product-keyword pull only (neutral product keywords searched
in both worlds' subreddits), with thread-clustered logistic regression.
Output: results/tables/retrieval_robustness.csv

Also tests whether generic references in sustainable-product comments are more often
inclusive than in disposable-product comments, adjusting for world (thread-clustered).
Output: results/tables/inclusive_by_product_type.csv
"""
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
import config as C


def contrast(d, label):
    g = d[d.generic_reference == 1].copy()
    g["identity"] = (g.world == "Identity World").astype(int)
    m = smf.glm("inc_any ~ identity", g, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(g.post_id)[0]})
    lo, hi = np.exp(m.conf_int().loc["identity"])
    row = dict(subset=label, n_generic_threads=g.post_id.nunique(),
               OR_identity_vs_product=np.exp(m.params.identity), OR_lo=lo, OR_hi=hi,
               p=m.pvalues.identity)
    for w, s in g.groupby("world"):
        k = "identity" if w == "Identity World" else "product"
        row[f"{k}_generic_n"] = len(s)
        row[f"{k}_inclusive_n"] = int(s.inc_any.sum())
        row[f"{k}_pct_inclusive"] = 100 * s.inc_any.mean()
    return row


def main():
    f = pd.read_parquet(C.PROC_DIR / "features.parquet")
    rows = [contrast(f, "all comments"),
            contrast(f[f.retrieval_query == "product_query"], "product-keyword pull only"),
            contrast(f[f.retrieval_query != "product_query"], "identity-keyword pull")]
    out = pd.DataFrame(rows)
    out.to_csv(C.TAB_DIR / "retrieval_robustness.csv", index=False)
    print(out.round(3).to_string(index=False))

    g = f[(f.generic_reference == 1) & (f.product_any == 1)].copy()
    g = g[(g.product_sustainable + g.product_disposable) == 1]      # exactly one type
    g["sustainable"] = g.product_sustainable.astype(int)
    g["identity"] = (g.world == "Identity World").astype(int)
    m = smf.glm("inc_any ~ sustainable + identity", g, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(g.post_id)[0]})
    ci = np.exp(m.conf_int())
    rows = [dict(group=k, n_generic=len(s), inclusive_n=int(s.inc_any.sum()),
                 pct_inclusive=100 * s.inc_any.mean())
            for k, s in g.groupby(g.sustainable.map({1: "sustainable only", 0: "disposable only"}))]
    rows.append(dict(group="adjusted OR sustainable vs disposable (world-adjusted)",
                     OR=np.exp(m.params.sustainable), OR_lo=ci.loc["sustainable", 0],
                     OR_hi=ci.loc["sustainable", 1], p=m.pvalues.sustainable))
    pt = pd.DataFrame(rows)
    pt.to_csv(C.TAB_DIR / "inclusive_by_product_type.csv", index=False)
    print(pt.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
