"""Small, dependency-light statistical helpers used across the pipeline."""
import numpy as np
from scipy import stats


def wilson(k, n, z=1.959964):
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return np.nan, np.nan, np.nan
    p = k / n
    den = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return p, max(0.0, centre - half), min(1.0, centre + half)


def rank_biserial(a, b):
    """Mann-Whitney U and rank-biserial r = 2*U_a/(n_a n_b) - 1.

    r > 0  -> values in `a` tend to be HIGHER than in `b`.
    Equivalent to Cliff's delta. |r| ~ .1 small, .3 medium, .5 large.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    r = 2 * u / (len(a) * len(b)) - 1
    return u, p, r


def cramers_v(table):
    table = np.asarray(table, float)
    chi2, p, dof, _ = stats.chi2_contingency(table, correction=False)
    n = table.sum()
    v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
    return chi2, p, dof, v


def odds_ratio(table):
    (a, b), (c, d) = np.asarray(table, float) + 0.5   # Haldane correction
    or_ = (a * d) / (b * c)
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return or_, np.exp(np.log(or_) - 1.96 * se), np.exp(np.log(or_) + 1.96 * se)


def cluster_weights(n_clusters, n_boot, seed):
    """Multinomial resampling weights: each row is one bootstrap replicate."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), size=n_boot)


def cluster_boot_indices(cluster_codes, n_boot, seed):
    """Yield row-index arrays for a cluster (thread/user) bootstrap."""
    rng = np.random.default_rng(seed)
    codes = np.asarray(cluster_codes)
    uniq = np.unique(codes)
    order = np.argsort(codes, kind="stable")
    sorted_codes = codes[order]
    starts = np.searchsorted(sorted_codes, uniq, side="left")
    ends = np.searchsorted(sorted_codes, uniq, side="right")
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        yield np.concatenate([order[starts[j]:ends[j]] for j in pick])


def pct_ci(x, alpha=0.05):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return np.quantile(x, alpha / 2), np.quantile(x, 1 - alpha / 2)


def describe_scores(x, neutral_band=0.05):
    x = np.asarray(x, float)
    q1, med, q3 = np.quantile(x, [0.25, 0.5, 0.75])
    return dict(n=len(x), mean=x.mean(), sd=x.std(ddof=1), median=med, q1=q1, q3=q3, iqr=q3 - q1,
                pct_exact_zero=100 * np.mean(x == 0),
                pct_neutral_band=100 * np.mean(np.abs(x) < neutral_band),
                pct_positive=100 * np.mean(x >= neutral_band),
                pct_negative=100 * np.mean(x <= -neutral_band))
