"""Statistics for Step 4 (Result Analysis) that hold up in peer review.

Every function uses only numpy and scipy and returns a plain, JSON-serialisable
dict (``json.dumps(result, allow_nan=False)`` works), so the result can be stored
in ``analysis.json`` as it is.  Test results share these keys:

``test``            human-readable name of the test
``method``          short machine key of the test (e.g. ``"corrected_resampled_t"``)
``statistic``       test statistic (``None`` when undefined)
``statistic_name``  symbol used in the manuscript (``"t"``, ``"F"``, ``"W"``, ``"U"``, ``"chi2"``)
``df``              degrees of freedom (number, ``[df1, df2]`` or ``None``)
``p_value``         p-value (``None`` when undefined)
``estimate``        point estimate (mean difference, median difference ...), if any
``ci``              ``[low, high]`` confidence interval for ``estimate`` (or ``None``)
``confidence``      confidence level of ``ci``
``effect_size``     ``{"name", "symbol", "value", "ci"}`` matching the test
``n``               sample size (number of folds, pairs, units ...)
``alternative``     ``"two-sided"``, ``"greater"`` or ``"less"``
``notes``           list of caveats worth reporting

:func:`format_apa` turns a result into an APA-like sentence fragment, e.g.
``"t(9) = 2.31, p = .046, difference = 0.06, 95% CI [0.00, 0.12], d_z = 0.73"``.

Model comparison with cross-validation
--------------------------------------
Scores from the folds of a (repeated) k-fold cross-validation are **not**
independent: the training sets overlap, so a plain paired t-test or a
repeated-measures ANOVA on fold scores rejects a true null hypothesis far more
often than the nominal 5% (about 40-60% for 5x10- and 10x10-fold CV).  Use

* :func:`corrected_resampled_ttest` -- Nadeau and Bengio (2003), *Inference for
  the generalization error*, Machine Learning 52, 239-281,
  doi:10.1023/A:1024068626366.  The variance of the mean difference is
  inflated by ``n_test / n_train`` to account for the overlap.
* :func:`paired_5x2cv_ttest` -- Dietterich (1998), *Approximate statistical
  tests for comparing supervised classification learning algorithms*, Neural
  Computation 10(7), 1895-1923, doi:10.1162/089976698300017197 (with the
  combined 5x2cv F test of Alpaydin, 1999, as ``method="f"``).
* :func:`mcnemar_test` -- two classifiers evaluated on one held-out test set.
* :func:`wilcoxon_test` / :func:`friedman_test` -- models compared over
  *independent* units (data sets, buildings, wind directions, specimens), with
  Holm-adjusted pairwise post-hoc tests.

Other helpers: :func:`bootstrap_ci` (percentile / BCa, fixed seed, optional
cluster bootstrap), effect sizes (:func:`cohens_d`, :func:`hedges_g`,
:func:`cliffs_delta`, :func:`rank_biserial`, :func:`eta_squared`,
:func:`epsilon_squared`, :func:`kendalls_w`), :func:`p_adjust` (Holm,
Benjamini-Hochberg, Bonferroni) and :func:`compare_groups`, which runs the
test that :func:`utils.research_advisor.recommend_statistical_tests`
recommends and attaches the matching effect size.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from itertools import combinations

import numpy as np
from scipy import stats

__all__ = [
    "bootstrap_ci",
    "cliffs_delta",
    "cohens_d",
    "compare_groups",
    "corrected_resampled_ttest",
    "epsilon_squared",
    "eta_squared",
    "format_apa",
    "friedman_test",
    "hedges_g",
    "kendalls_w",
    "mcnemar_test",
    "p_adjust",
    "paired_5x2cv_ttest",
    "rank_biserial",
    "repeated_measures_anova",
    "welch_anova",
    "wilcoxon_test",
]

_ALTERNATIVES = ("two-sided", "greater", "less")


def _num(x):
    """Convert numpy scalars to Python numbers; NaN/inf become None."""
    if x is None:
        return None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    x = float(x)
    return x if math.isfinite(x) else None


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (str, type(None))):
        return obj
    if isinstance(obj, (bool, np.bool_, int, float, np.integer, np.floating)):
        return _num(obj)
    if hasattr(obj, "item"):
        return _jsonable(obj.item())
    return str(obj)


def _vector(x, name: str = "data") -> np.ndarray:
    arr = np.asarray(x, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or inf; remove or impute them first")
    return arr


def _check_alternative(alternative: str) -> str:
    if alternative not in _ALTERNATIVES:
        raise ValueError(f"alternative must be one of {_ALTERNATIVES} (got {alternative!r})")
    return alternative


_ZERO_VARIANCE_NOTE = "zero variance: test undefined"


def _no_spread(values, *raw) -> bool:
    """Whether ``values`` vary only by the rounding error of the ``raw`` data behind them."""
    scale = max(float(np.abs(r).max()) for r in (raw or (values,)))
    return float(np.ptp(values)) <= 1e-12 * scale


def _t_p_value(t: float, df: float, alternative: str) -> float:
    if not math.isfinite(t):
        return float("nan")
    if alternative == "greater":
        return float(stats.t.sf(t, df))
    if alternative == "less":
        return float(stats.t.cdf(t, df))
    return float(min(1.0, 2 * stats.t.sf(abs(t), df)))


def _t_ci(estimate: float, se: float, df: float, confidence: float, alternative: str):
    if not (math.isfinite(se) and se > 0):
        return [estimate, estimate] if se == 0 else None
    if alternative == "two-sided":
        q = stats.t.ppf(0.5 + confidence / 2, df)
        return [estimate - q * se, estimate + q * se]
    q = stats.t.ppf(confidence, df)
    if alternative == "greater":
        return [estimate - q * se, float("inf")]
    return [float("-inf"), estimate + q * se]


def _effect(name: str, symbol: str, value, ci=None) -> dict:
    return {"name": name, "symbol": symbol, "value": _num(value), "ci": _jsonable(ci)}


def _result(**fields) -> dict:
    base = {
        "test": None,
        "method": None,
        "statistic": None,
        "statistic_name": None,
        "df": None,
        "p_value": None,
        "estimate": None,
        "ci": None,
        "confidence": None,
        "effect_size": None,
        "n": None,
        "alternative": "two-sided",
        "notes": [],
    }
    base.update(fields)
    return _jsonable(base)


def _check_confidence(confidence: float) -> float:
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be between 0 and 1 (got {confidence})")
    return float(confidence)


def p_adjust(p_values: Sequence[float], method: str = "holm") -> list:
    """Adjust p-values for multiple comparisons.

    ``method``: ``"holm"`` (Holm-Bonferroni step-down, controls the family-wise
    error rate; the default), ``"bh"``/``"fdr_bh"`` (Benjamini-Hochberg, controls
    the false discovery rate) or ``"bonferroni"``.  Returns a list of adjusted
    p-values in the input order (``None`` entries stay ``None``).
    """
    method = method.lower().replace("-", "_")
    if method in ("fdr_bh", "benjamini_hochberg", "fdr"):
        method = "bh"
    if method not in ("holm", "bh", "bonferroni"):
        raise ValueError("method must be 'holm', 'bh' or 'bonferroni'")
    values = list(p_values)
    idx = [i for i, p in enumerate(values) if p is not None and math.isfinite(float(p))]
    p = np.array([float(values[i]) for i in idx])
    if np.any((p < 0) | (p > 1)):
        raise ValueError("p-values must lie in [0, 1]")
    m = len(p)
    adjusted = np.empty(m)
    if m:
        order = np.argsort(p, kind="mergesort")
        ranked = p[order]
        if method == "bonferroni":
            adj = np.minimum(1.0, ranked * m)
        elif method == "holm":
            adj = np.maximum.accumulate(np.minimum(1.0, ranked * (m - np.arange(m))))
        else:
            adj = ranked * m / np.arange(1, m + 1)
            adj = np.minimum(1.0, np.minimum.accumulate(adj[::-1])[::-1])
        adjusted[order] = adj
    out = [None] * len(values)
    for j, i in enumerate(idx):
        out[i] = float(adjusted[j])
    return out


def cohens_d(
    x,
    y=None,
    *,
    paired: bool = False,
    mu: float = 0.0,
    hedges_correction: bool = False,
    confidence: float = 0.95,
) -> dict:
    """Standardised mean difference with an approximate confidence interval.

    * ``y`` given, ``paired=False``: Cohen's d with the pooled SD (``hedges_correction``
      gives Hedges' g).
    * ``y`` given, ``paired=True``: Cohen's d_z = mean(x - y) / sd(x - y).
    * ``y`` omitted: one-sample d = (mean(x) - mu) / sd(x) (e.g. ``x`` already
      holds paired differences).

    The CI uses the large-sample normal approximation of the standard error
    (Hedges and Olkin, 1985).
    """
    confidence = _check_confidence(confidence)
    x = _vector(x, "x")
    z = stats.norm.ppf(0.5 + confidence / 2)
    if y is None or paired:
        if y is not None:
            y = _vector(y, "y")
            if len(y) != len(x):
                raise ValueError("paired samples must have the same length")
            diff = x - y
        else:
            diff = x - mu
        n = len(diff)
        if n < 2:
            raise ValueError("need at least 2 observations")
        raw = (x, mu) if y is None else (x, y)
        d = float("nan") if _no_spread(diff, *raw) else diff.mean() / diff.std(ddof=1)
        corr = 1 - 3 / (4 * (n - 1) - 1) if hedges_correction else 1.0
        value = d * corr
        se = math.sqrt(1 / n + value**2 / (2 * n)) if math.isfinite(value) else float("nan")
        symbol = "g_z" if hedges_correction else "d_z"
        name = "Hedges' g_z" if hedges_correction else "Cohen's d_z"
        if y is None:
            symbol, name = ("g", "Hedges' g") if hedges_correction else ("d", "Cohen's d")
    else:
        y = _vector(y, "y")
        n1, n2 = len(x), len(y)
        if n1 < 2 or n2 < 2:
            raise ValueError("each group needs at least 2 observations")
        sp = math.sqrt(((n1 - 1) * x.var(ddof=1) + (n2 - 1) * y.var(ddof=1)) / (n1 + n2 - 2))
        d = float("nan") if _no_spread(x) and _no_spread(y) else (x.mean() - y.mean()) / sp
        corr = 1 - 3 / (4 * (n1 + n2) - 9) if hedges_correction else 1.0
        value = d * corr
        se = (
            math.sqrt((n1 + n2) / (n1 * n2) + value**2 / (2 * (n1 + n2)))
            if math.isfinite(value)
            else float("nan")
        )
        symbol, name = ("g", "Hedges' g") if hedges_correction else ("d", "Cohen's d")
    ci = [value - z * se, value + z * se] if math.isfinite(se) else None
    return _effect(name, symbol, value, ci)


def hedges_g(x, y=None, *, paired: bool = False, mu: float = 0.0, confidence: float = 0.95):
    """Cohen's d with Hedges' small-sample bias correction (see :func:`cohens_d`)."""
    return cohens_d(x, y, paired=paired, mu=mu, hedges_correction=True, confidence=confidence)


def cliffs_delta(x, y) -> dict:
    """Cliff's delta = P(X > Y) - P(X < Y), computed exactly from mid-ranks.

    Equals the (independent-samples) rank-biserial correlation for the
    Mann-Whitney U test.  |delta| < 0.147 negligible, < 0.33 small, < 0.474
    medium, otherwise large (Romano et al., 2006).
    """
    x, y = _vector(x, "x"), _vector(y, "y")
    n1, n2 = len(x), len(y)
    ranks = stats.rankdata(np.concatenate([x, y]))
    u1 = ranks[:n1].sum() - n1 * (n1 + 1) / 2
    return _effect("Cliff's delta", "delta", 2 * u1 / (n1 * n2) - 1)


def rank_biserial(x, y=None, *, paired: bool = True) -> dict:
    """Rank-biserial correlation, the effect size for Wilcoxon / Mann-Whitney tests.

    ``paired=True`` (default): matched-pairs r = (R+ - R-) / (R+ + R-) over the
    ranks of the non-zero differences ``x - y`` (Kerby, 2014); ``y`` may be
    omitted when ``x`` holds the differences.  ``paired=False``: the
    independent-samples version, identical to Cliff's delta.
    """
    if not paired:
        if y is None:
            raise ValueError("independent-samples rank-biserial needs x and y")
        out = cliffs_delta(x, y)
        out.update(name="rank-biserial r", symbol="r_rb")
        return out
    diff = _vector(x, "x")
    if y is not None:
        y = _vector(y, "y")
        if len(y) != len(diff):
            raise ValueError("paired samples must have the same length")
        diff = diff - y
    diff = diff[diff != 0]
    if diff.size == 0:
        return _effect("matched-pairs rank-biserial r", "r_rb", 0.0)
    ranks = stats.rankdata(np.abs(diff))
    r_plus, r_minus = ranks[diff > 0].sum(), ranks[diff < 0].sum()
    return _effect("matched-pairs rank-biserial r", "r_rb", (r_plus - r_minus) / ranks.sum())


def _groups(groups, min_groups: int = 2) -> list:
    data = [_vector(g, f"group {i + 1}") for i, g in enumerate(groups)]
    if len(data) < min_groups:
        raise ValueError(f"need at least {min_groups} groups")
    return data


def eta_squared(*groups) -> dict:
    """Eta-squared (SS_between / SS_total) for a one-way between-groups design."""
    data = _groups(groups)
    allv = np.concatenate(data)
    grand = allv.mean()
    ss_b = sum(len(g) * (g.mean() - grand) ** 2 for g in data)
    ss_t = ((allv - grand) ** 2).sum()
    return _effect("eta-squared", "eta2", ss_b / ss_t if ss_t > 0 else float("nan"))


def epsilon_squared(*groups, rank: bool = False) -> dict:
    """Epsilon-squared.

    ``rank=False``: the bias-corrected ANOVA effect size
    (SS_between - (k-1) MS_within) / SS_total.  ``rank=True``: the Kruskal-Wallis
    effect size H / (n - 1) (Tomczak and Tomczak, 2014).
    """
    data = _groups(groups)
    allv = np.concatenate(data)
    n, k = len(allv), len(data)
    if rank:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            h = stats.kruskal(*data).statistic
        return _effect("epsilon-squared (rank)", "epsilon2", h / (n - 1))
    grand = allv.mean()
    ss_b = sum(len(g) * (g.mean() - grand) ** 2 for g in data)
    ss_t = ((allv - grand) ** 2).sum()
    ms_w = (ss_t - ss_b) / (n - k)
    return _effect(
        "epsilon-squared", "epsilon2", (ss_b - (k - 1) * ms_w) / ss_t if ss_t > 0 else None
    )


def _matrix(data, name="data") -> np.ndarray:
    arr = np.asarray(data, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2-D: one row per unit, one column per condition")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains NaN or inf; remove incomplete units first")
    return arr


def kendalls_w(data) -> dict:
    """Kendall's W (coefficient of concordance), the Friedman effect size.

    ``data``: array of shape (n_units, k_conditions).  W = chi2_F / (n (k - 1)).
    """
    arr = _matrix(data)
    n, k = arr.shape
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        chi2 = stats.friedmanchisquare(*arr.T).statistic
    return _effect("Kendall's W", "W", chi2 / (n * (k - 1)))


def bootstrap_ci(
    data,
    statistic: Callable = np.mean,
    *,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    method: str = "bca",
    seed: int = 42,
    groups=None,
) -> dict:
    """Bootstrap confidence interval of ``statistic`` with a fixed seed.

    Parameters
    ----------
    data : array-like or tuple of array-likes
        One sample, or several equally long arrays that are resampled *jointly*
        (by row index), e.g. ``(y_true, y_pred)`` for a metric.
    statistic : callable
        ``statistic(*arrays) -> float``, e.g. ``np.mean`` or
        ``lambda yt, yp: np.sqrt(np.mean((yt - yp) ** 2))``.
    method : ``"bca"`` (bias-corrected and accelerated, Efron 1987; default) or
        ``"percentile"``.
    seed : int
        Seed of ``numpy.random.default_rng`` -- the interval is reproducible.
    groups : array-like, optional
        Cluster labels (one per row).  Whole clusters (e.g. all taps of one
        building, all records of one earthquake) are resampled together -- use
        it whenever rows within a cluster are correlated.
    """
    confidence = _check_confidence(confidence)
    if method not in ("bca", "percentile"):
        raise ValueError("method must be 'bca' or 'percentile'")
    if n_resamples < 100:
        raise ValueError("n_resamples should be at least 100 (2000+ recommended)")
    arrays = data if isinstance(data, tuple) else (data,)
    arrays = tuple(np.asarray(a, dtype=float) for a in arrays)
    n = len(arrays[0])
    if any(len(a) != n for a in arrays):
        raise ValueError("all arrays in data must have the same length")
    if n < 2:
        raise ValueError("need at least 2 observations")
    if any(not np.isfinite(a).all() for a in arrays):
        raise ValueError("data contains NaN or inf; remove or impute them first")

    def stat(idx):
        return float(statistic(*(a[idx] for a in arrays)))

    rng = np.random.default_rng(seed)
    if groups is not None:
        groups = np.asarray(groups)
        if len(groups) != n:
            raise ValueError("groups needs one label per row")
        labels = np.unique(groups)
        units = [np.flatnonzero(groups == g) for g in labels]
    else:
        units = [np.array([i]) for i in range(n)]
    m = len(units)
    if m < 2:
        raise ValueError("need at least 2 clusters")

    estimate = stat(np.arange(n))
    boot = np.empty(n_resamples)
    for b in range(n_resamples):
        pick = rng.integers(0, m, m)
        idx = np.concatenate([units[i] for i in pick]) if groups is not None else pick
        boot[b] = stat(idx)
    boot = boot[np.isfinite(boot)]
    notes = []
    if len(boot) < n_resamples:
        notes.append(f"{n_resamples - len(boot)} resample(s) gave a non-finite statistic")
    alpha = 1 - confidence
    lo_q, hi_q = alpha / 2, 1 - alpha / 2
    used = method
    if method == "bca":
        prop = (np.sum(boot < estimate) + 0.5 * np.sum(boot == estimate)) / len(boot)
        if prop <= 0 or prop >= 1:
            used = "percentile"
            notes.append("BCa undefined (estimate outside the bootstrap distribution)")
        else:
            z0 = stats.norm.ppf(prop)
            jack = np.array(
                [stat(np.concatenate([units[j] for j in range(m) if j != i])) for i in range(m)]
            )
            diffs = jack.mean() - jack
            denom = 6 * (np.sum(diffs**2) ** 1.5)
            accel = np.sum(diffs**3) / denom if denom > 0 else 0.0
            za = stats.norm.ppf([lo_q, hi_q])
            adj = stats.norm.cdf(z0 + (z0 + za) / (1 - accel * (z0 + za)))
            lo_q, hi_q = float(adj[0]), float(adj[1])
    ci = [float(np.quantile(boot, lo_q)), float(np.quantile(boot, hi_q))]
    if groups is not None:
        notes.append(f"cluster bootstrap over {m} clusters")
    return _result(
        test="Bootstrap confidence interval",
        method=f"bootstrap_{used}",
        statistic=estimate,
        estimate=estimate,
        ci=ci,
        confidence=confidence,
        n=n,
        estimate_name="M" if statistic is np.mean else "estimate",
        n_resamples=n_resamples,
        seed=seed,
        notes=notes,
    )


def corrected_resampled_ttest(
    scores_a,
    scores_b=None,
    *,
    n_folds: int | None = None,
    n_repeats: int = 1,
    n_train: int | None = None,
    n_test: int | None = None,
    test_train_ratio: float | None = None,
    alternative: str = "two-sided",
    confidence: float = 0.95,
) -> dict:
    """Corrected resampled t-test for (repeated) k-fold CV scores.

    Nadeau and Bengio (2003), doi:10.1023/A:1024068626366; corrected repeated
    k-fold form of Bouckaert and Frank (2004).  With J = k * r fold differences
    d_j (``scores_a - scores_b``; pass only ``scores_a`` if it already holds the
    differences)::

        t = mean(d) / sqrt((1/J + n_test/n_train) * var(d)),  df = J - 1

    The ratio ``n_test / n_train`` comes from ``n_train``/``n_test``, from
    ``test_train_ratio``, or from ``n_folds`` (1 / (k - 1)).  Scores must be in
    the same fold order for both models (same splits, same seeds).

    The effect size is the mean score difference with its *corrected* CI;
    a standardised d computed from fold scores would be inflated by the same
    overlap and is deliberately not reported.
    """
    alternative = _check_alternative(alternative)
    confidence = _check_confidence(confidence)
    a = _vector(scores_a, "scores_a")
    if scores_b is not None:
        b = _vector(scores_b, "scores_b")
        if len(b) != len(a):
            raise ValueError("scores_a and scores_b must have one score per fold, same order")
        d = a - b
        constant = _no_spread(d, a, b)
    else:
        d = a
        constant = _no_spread(d)
    j = len(d)
    if n_repeats < 1:
        raise ValueError("n_repeats must be >= 1")
    if n_folds is not None:
        if n_folds < 2:
            raise ValueError("n_folds must be >= 2")
        if n_folds * n_repeats != j:
            raise ValueError(
                f"expected n_folds * n_repeats = {n_folds * n_repeats} scores per model, got {j}"
            )
    if n_train is not None and n_test is not None:
        if n_train <= 0 or n_test <= 0:
            raise ValueError("n_train and n_test must be positive")
        ratio = n_test / n_train
    elif test_train_ratio is not None:
        ratio = float(test_train_ratio)
    elif n_folds is not None:
        ratio = 1 / (n_folds - 1)
    else:
        raise ValueError(
            "give n_folds (k-fold CV), n_train and n_test, or test_train_ratio; the "
            "correction needs the size of the test fold relative to the training set"
        )
    if j < 2:
        raise ValueError("need at least 2 fold scores")
    mean = float(d.mean())
    var = float(d.var(ddof=1))
    se = math.sqrt((1 / j + ratio) * var)
    df = j - 1
    identical = not d.any()
    undefined = constant and not identical
    if constant:
        t, p = (0.0, 1.0) if identical else (None, None)
    else:
        t = mean / se
        p = _t_p_value(t, df, alternative)
    ci = None if undefined else _t_ci(mean, se, df, confidence, alternative)
    notes = [
        f"variance inflated by (1/J + n_test/n_train) with J = {j}, "
        f"n_test/n_train = {ratio:.4g} (Nadeau and Bengio, 2003)"
    ]
    if n_repeats > 1:
        notes.append(f"{n_repeats} x {j // n_repeats}-fold cross-validation")
    if undefined:
        notes.append(_ZERO_VARIANCE_NOTE)
    return _result(
        test="Corrected resampled t-test",
        method="corrected_resampled_t",
        statistic=t,
        statistic_name="t",
        df=df,
        p_value=p,
        estimate=mean,
        ci=ci,
        confidence=confidence,
        effect_size=_effect("mean difference", "Delta", mean, ci),
        n=j,
        alternative=alternative,
        notes=notes,
        test_train_ratio=ratio,
    )


def paired_5x2cv_ttest(scores_a, scores_b=None, *, method: str = "t") -> dict:
    """5x2cv paired t-test (Dietterich, 1998) or combined 5x2cv F test (Alpaydin, 1999).

    ``scores_a`` / ``scores_b``: shape (5, 2) -- 5 replications of 2-fold CV,
    the two folds of each replication in columns (a flat array of 10 values is
    read replication by replication).  Pass only ``scores_a`` if it already
    holds the differences.  Dietterich (1998), doi:10.1162/089976698300017197::

        t = p_1^(1) / sqrt(sum_i s_i^2 / 5),  df = 5
        F = sum_i sum_j (p_i^(j))^2 / (2 sum_i s_i^2),  df = (10, 5)
    """
    if method not in ("t", "f"):
        raise ValueError("method must be 't' or 'f'")
    a = np.asarray(scores_a, dtype=float)
    d = a - np.asarray(scores_b, dtype=float) if scores_b is not None else a
    if d.size != 10:
        raise ValueError("5x2cv needs 5 replications x 2 folds = 10 scores per model")
    if d.ndim != 1 and d.shape != (5, 2):
        raise ValueError(
            f"scores must have shape (5, 2): 5 replications in rows, 2 folds in columns "
            f"(got {d.shape})"
        )
    d = d.reshape(5, 2)
    if not np.isfinite(d).all():
        raise ValueError("scores contain NaN or inf")
    s2 = ((d - d.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
    denom = s2.sum()
    mean = float(d.mean())
    raw = (a,) if scores_b is None else (a, np.asarray(scores_b, dtype=float))
    undefined = _no_spread(d - d[:, :1], *raw)
    notes = [_ZERO_VARIANCE_NOTE] if undefined else []
    if method == "t":
        t = float("nan") if undefined else d[0, 0] / math.sqrt(denom / 5)
        p = _t_p_value(t, 5, "two-sided")
        return _result(
            test="5x2cv paired t-test",
            method="5x2cv_t",
            statistic=t,
            statistic_name="t",
            df=5,
            p_value=p,
            estimate=mean,
            effect_size=_effect("mean difference", "Delta", mean),
            n=10,
            notes=["Dietterich (1998); 5 replications of 2-fold cross-validation", *notes],
        )
    f = float("nan") if undefined else (d**2).sum() / (2 * denom)
    p = float(stats.f.sf(f, 10, 5)) if math.isfinite(f) else None
    return _result(
        test="Combined 5x2cv F test",
        method="5x2cv_f",
        statistic=f,
        statistic_name="F",
        df=[10, 5],
        p_value=p,
        estimate=mean,
        effect_size=_effect("mean difference", "Delta", mean),
        n=10,
        notes=["Alpaydin (1999) combined F version of the Dietterich (1998) 5x2cv test", *notes],
    )


def mcnemar_test(
    y_true=None,
    pred_a=None,
    pred_b=None,
    *,
    b: int | None = None,
    c: int | None = None,
    exact: bool | None = None,
    correction: bool = True,
) -> dict:
    """McNemar test for two classifiers evaluated on the same test set.

    Give the labels and both predictions, or the discordant counts directly:
    ``b`` = cases only model A classified correctly, ``c`` = only model B.
    ``exact=None`` uses the exact binomial test when b + c < 25, otherwise the
    chi-square test (with Edwards' continuity correction unless
    ``correction=False``).  The effect size is the odds ratio b / c.
    """
    if b is None or c is None:
        if y_true is None or pred_a is None or pred_b is None:
            raise ValueError("give y_true, pred_a and pred_b, or the counts b and c")
        yt, pa, pb = (np.asarray(v).ravel() for v in (y_true, pred_a, pred_b))
        if not (len(yt) == len(pa) == len(pb)):
            raise ValueError("y_true, pred_a and pred_b must have the same length")
        ok_a, ok_b = pa == yt, pb == yt
        b, c = int(np.sum(ok_a & ~ok_b)), int(np.sum(~ok_a & ok_b))
        n = len(yt)
    else:
        if b < 0 or c < 0:
            raise ValueError("counts must be non-negative")
        b, c, n = int(b), int(c), None
    nd = b + c
    if exact is None:
        exact = nd < 25
    notes = [f"discordant pairs: b = {b} (only A correct), c = {c} (only B correct)"]
    odds = b / c if c > 0 else (float("inf") if b > 0 else float("nan"))
    if nd == 0:
        stat, p, name, df = None, 1.0, None, None
        notes.append("no discordant pairs: the classifiers never disagree in correctness")
    elif exact:
        stat, name, df = float(min(b, c)), None, None
        p = float(min(1.0, 2 * stats.binom.cdf(min(b, c), nd, 0.5)))
    else:
        num = (abs(b - c) - (1 if correction else 0)) ** 2
        stat, name, df = num / nd, "chi2", 1
        p = float(stats.chi2.sf(stat, 1))
    return _result(
        test="McNemar exact test" if exact else "McNemar chi-square test",
        method="mcnemar_exact" if exact else "mcnemar_chi2",
        statistic=stat,
        statistic_name=name,
        df=df,
        p_value=p,
        effect_size=_effect("odds ratio (b/c)", "OR", odds),
        n=n,
        notes=notes,
        b=b,
        c=c,
    )


def wilcoxon_test(
    x, y=None, *, alternative: str = "two-sided", zero_method: str = "wilcox"
) -> dict:
    """Wilcoxon signed-rank test for paired, *independent* units.

    Use it for two models compared over independent units (data sets, wind
    directions, specimens) -- not over CV folds.  Effect size: matched-pairs
    rank-biserial r.
    """
    alternative = _check_alternative(alternative)
    diff = _vector(x, "x")
    if y is not None:
        yv = _vector(y, "y")
        if len(yv) != len(diff):
            raise ValueError("paired samples must have the same length")
        diff = diff - yv
    notes = []
    if np.all(diff == 0):
        stat, p = None, 1.0
        notes.append("all differences are zero")
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            res = stats.wilcoxon(diff, zero_method=zero_method, alternative=alternative)
        stat, p = float(res.statistic), float(res.pvalue)
    if len(diff) < 6:
        notes.append("n < 6: a two-sided p below .05 is impossible with Wilcoxon")
    return _result(
        test="Wilcoxon signed-rank test",
        method="wilcoxon",
        statistic=stat,
        statistic_name="W",
        p_value=p,
        estimate=float(np.median(diff)),
        effect_size=rank_biserial(diff),
        n=len(diff),
        alternative=alternative,
        notes=notes,
    )


def _pairwise(data, labels, test_fn, adjust):
    rows = []
    for i, j in combinations(range(len(data)), 2):
        res = test_fn(data[i], data[j])
        rows.append(
            {
                "a": labels[i],
                "b": labels[j],
                "statistic": res.get("statistic"),
                "statistic_name": res.get("statistic_name"),
                "df": res.get("df"),
                "p_value": res.get("p_value"),
                "estimate": res.get("estimate"),
                "effect_size": res.get("effect_size"),
                "test": res.get("test"),
            }
        )
    adjusted = p_adjust([r["p_value"] for r in rows], adjust)
    for r, p in zip(rows, adjusted, strict=True):
        r["p_adjusted"] = p
    return rows


def friedman_test(data, labels=None, *, posthoc: bool = True, adjust: str = "holm") -> dict:
    """Friedman test over independent units with Holm-adjusted Wilcoxon post-hoc tests.

    ``data``: shape (n_units, k_models), e.g. the RMSE of k models on n
    independent data sets / wind directions / specimens.  Do not use CV folds
    as units.  Effect size: Kendall's W; post-hoc effect size: matched-pairs
    rank-biserial r.
    """
    arr = _matrix(data)
    n, k = arr.shape
    if k < 3:
        raise ValueError("Friedman needs at least 3 conditions; use wilcoxon_test for 2")
    if n < 2:
        raise ValueError("need at least 2 units")
    labels = list(labels) if labels is not None else [f"condition {i + 1}" for i in range(k)]
    if len(labels) != k:
        raise ValueError("labels needs one name per column")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = stats.friedmanchisquare(*arr.T)
    out = _result(
        test="Friedman test",
        method="friedman",
        statistic=float(res.statistic),
        statistic_name="chi2",
        df=k - 1,
        p_value=float(res.pvalue),
        effect_size=kendalls_w(arr),
        n=n,
        labels=labels,
        mean_ranks=dict(
            zip(labels, np.mean(np.apply_along_axis(stats.rankdata, 1, arr), axis=0), strict=True)
        ),
    )
    if posthoc:
        out["posthoc"] = _jsonable(
            _pairwise(list(arr.T), labels, lambda a, b: wilcoxon_test(a, b), adjust)
        )
        out["posthoc_method"] = f"pairwise Wilcoxon signed-rank, {adjust} adjusted"
    return out


def welch_anova(*groups) -> dict:
    """Welch's heteroscedastic one-way ANOVA (Welch, 1951). Effect size: eta-squared."""
    data = _groups(groups)
    k = len(data)
    n = np.array([len(g) for g in data], dtype=float)
    if np.any(n < 2):
        raise ValueError("each group needs at least 2 observations")
    m = np.array([g.mean() for g in data])
    v = np.array([g.var(ddof=1) for g in data])
    if any(_no_spread(g) for g in data):
        raise ValueError("Welch's ANOVA is undefined for a group with zero variance")
    w = n / v
    sw = w.sum()
    mw = (w * m).sum() / sw
    a = (w * (m - mw) ** 2).sum() / (k - 1)
    tmp = ((1 - w / sw) ** 2 / (n - 1)).sum()
    f = a / (1 + 2 * (k - 2) / (k**2 - 1) * tmp)
    df2 = (k**2 - 1) / (3 * tmp)
    return _result(
        test="Welch's ANOVA",
        method="welch_anova",
        statistic=f,
        statistic_name="F",
        df=[k - 1, df2],
        p_value=float(stats.f.sf(f, k - 1, df2)),
        effect_size=eta_squared(*data),
        n=int(n.sum()),
    )


def repeated_measures_anova(data) -> dict:
    """One-way repeated-measures ANOVA with the Greenhouse-Geisser correction.

    ``data``: shape (n_subjects, k_conditions) of *independent* subjects.  Not
    for CV folds (use :func:`corrected_resampled_ttest` pairwise instead).
    Effect size: partial eta-squared.  ``p_value`` is GG-corrected; the
    uncorrected value is ``p_uncorrected``.
    """
    arr = _matrix(data)
    n, k = arr.shape
    if n < 2 or k < 2:
        raise ValueError("need at least 2 subjects and 2 conditions")
    grand = arr.mean()
    ss_cond = n * ((arr.mean(axis=0) - grand) ** 2).sum()
    ss_subj = k * ((arr.mean(axis=1) - grand) ** 2).sum()
    residuals = arr - arr.mean(axis=0) - arr.mean(axis=1, keepdims=True) + grand
    undefined = _no_spread(residuals, arr)
    ss_err = ((arr - grand) ** 2).sum() - ss_cond - ss_subj
    df1, df2 = k - 1, (n - 1) * (k - 1)
    f = float("nan") if undefined else (ss_cond / df1) / (ss_err / df2)
    contrasts = np.linalg.qr(np.eye(k) - 1 / k)[0][:, : k - 1].T
    cov = contrasts @ np.cov(arr, rowvar=False) @ contrasts.T
    eps = np.trace(cov) ** 2 / ((k - 1) * np.trace(cov @ cov)) if np.trace(cov) > 0 else 1.0
    eps = float(min(1.0, max(eps, 1 / (k - 1))))
    p_unc = float(stats.f.sf(f, df1, df2)) if math.isfinite(f) else None
    p_gg = float(stats.f.sf(f, df1 * eps, df2 * eps)) if math.isfinite(f) else None
    peta = ss_cond / (ss_cond + ss_err) if ss_cond + ss_err > 0 else float("nan")
    return _result(
        test="Repeated-measures ANOVA",
        method="rm_anova",
        statistic=f,
        statistic_name="F",
        df=[df1 * eps, df2 * eps],
        p_value=p_gg,
        p_uncorrected=p_unc,
        gg_epsilon=eps,
        effect_size=_effect("partial eta-squared", "eta2_p", peta),
        n=n,
        notes=[
            f"Greenhouse-Geisser corrected (epsilon = {eps:.3f})",
            *([_ZERO_VARIANCE_NOTE] if undefined else []),
        ],
    )


def _ttest_result(res, name, method, est, se, df, confidence, alternative, effect, n):
    return _result(
        test=name,
        method=method,
        statistic=float(res.statistic),
        statistic_name="t",
        df=df,
        p_value=float(res.pvalue),
        estimate=est,
        ci=_t_ci(est, se, df, confidence, alternative),
        confidence=confidence,
        effect_size=effect,
        n=n,
        alternative=alternative,
    )


_TESTS = (
    "paired_t",
    "wilcoxon",
    "t",
    "welch",
    "mannwhitney",
    "anova",
    "welch_anova",
    "rm_anova",
    "kruskal",
    "friedman",
)


def compare_groups(
    *groups,
    test: str,
    labels=None,
    alternative: str = "two-sided",
    confidence: float = 0.95,
    posthoc: bool = True,
    adjust: str = "holm",
) -> dict:
    """Run a group-comparison test and attach the effect size that matches it.

    ``test``: ``"paired_t"`` (d_z), ``"wilcoxon"`` (rank-biserial r), ``"t"`` /
    ``"welch"`` (Hedges' g), ``"mannwhitney"`` (Cliff's delta), ``"anova"`` /
    ``"welch_anova"`` (eta-squared), ``"rm_anova"`` (partial eta-squared),
    ``"kruskal"`` (rank epsilon-squared), ``"friedman"`` (Kendall's W).  These
    are the keys in the ``stats_utils`` field of
    :func:`utils.research_advisor.recommend_statistical_tests`.

    With 3+ groups ``posthoc=True`` adds pairwise tests adjusted with
    ``adjust`` (Holm by default): Tukey HSD after ANOVA, Welch t-tests after
    Welch's ANOVA, Mann-Whitney U after Kruskal-Wallis, paired t-tests after
    RM-ANOVA, Wilcoxon after Friedman.

    Paired tests treat each position as one *independent* unit; never pass
    cross-validation fold scores (use :func:`corrected_resampled_ttest`).
    """
    if test not in _TESTS:
        raise ValueError(f"test must be one of {_TESTS} (got {test!r})")
    alternative = _check_alternative(alternative)
    confidence = _check_confidence(confidence)
    data = _groups(groups)
    k = len(data)
    labels = list(labels) if labels is not None else [f"group {i + 1}" for i in range(k)]
    if len(labels) != k:
        raise ValueError("labels needs one name per group")
    paired = test in ("paired_t", "wilcoxon", "rm_anova", "friedman")
    if paired and len({len(g) for g in data}) > 1:
        raise ValueError("paired tests need groups of equal length (matched units)")
    two = test in ("paired_t", "wilcoxon", "t", "welch", "mannwhitney")
    if two and k != 2:
        raise ValueError(f"test={test!r} compares exactly 2 groups (got {k})")
    if not two and k < 3 and test in ("friedman",):
        raise ValueError("friedman needs at least 3 groups")
    if not two and alternative != "two-sided":
        raise ValueError("omnibus tests are two-sided")
    x = data[0]
    y = data[1] if k > 1 else None
    if test == "paired_t":
        undefined = _no_spread(x - y, x, y)
    else:
        undefined = test in ("t", "welch", "anova") and all(_no_spread(g) for g in data)

    if test == "paired_t":
        diff = x - y
        n = len(diff)
        res = stats.ttest_rel(x, y, alternative=alternative)
        se = diff.std(ddof=1) / math.sqrt(n)
        out = _ttest_result(
            res,
            "Paired t-test",
            "paired_t",
            float(diff.mean()),
            se,
            n - 1,
            confidence,
            alternative,
            cohens_d(x, y, paired=True, confidence=confidence),
            n,
        )
    elif test == "wilcoxon":
        out = wilcoxon_test(x, y, alternative=alternative)
    elif test in ("t", "welch"):
        n1, n2 = len(x), len(y)
        v1, v2 = x.var(ddof=1), y.var(ddof=1)
        res = stats.ttest_ind(x, y, equal_var=test == "t", alternative=alternative)
        if test == "t":
            sp2 = ((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2)
            se, df = math.sqrt(sp2 * (1 / n1 + 1 / n2)), n1 + n2 - 2
        else:
            se = math.sqrt(v1 / n1 + v2 / n2)
            df = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
        out = _ttest_result(
            res,
            "Independent t-test" if test == "t" else "Welch's t-test",
            test,
            float(x.mean() - y.mean()),
            se,
            df,
            confidence,
            alternative,
            hedges_g(x, y, confidence=confidence),
            n1 + n2,
        )
    elif test == "mannwhitney":
        res = stats.mannwhitneyu(x, y, alternative=alternative)
        out = _result(
            test="Mann-Whitney U test",
            method="mannwhitney",
            statistic=float(res.statistic),
            statistic_name="U",
            p_value=float(res.pvalue),
            estimate=float(np.median(np.subtract.outer(x, y))),
            effect_size=cliffs_delta(x, y),
            n=len(x) + len(y),
            alternative=alternative,
            notes=["estimate: Hodges-Lehmann median of pairwise differences"],
        )
    elif test == "anova":
        res = stats.f_oneway(*data)
        n = sum(len(g) for g in data)
        out = _result(
            test="One-way ANOVA",
            method="anova",
            statistic=float(res.statistic),
            statistic_name="F",
            df=[k - 1, n - k],
            p_value=float(res.pvalue),
            effect_size=eta_squared(*data),
            epsilon_squared=epsilon_squared(*data)["value"],
            n=n,
        )
    elif test == "welch_anova":
        out = welch_anova(*data)
    elif test == "rm_anova":
        out = repeated_measures_anova(np.column_stack(data))
    elif test == "kruskal":
        res = stats.kruskal(*data)
        n = sum(len(g) for g in data)
        out = _result(
            test="Kruskal-Wallis H test",
            method="kruskal",
            statistic=float(res.statistic),
            statistic_name="H",
            df=k - 1,
            p_value=float(res.pvalue),
            effect_size=epsilon_squared(*data, rank=True),
            n=n,
        )
    else:
        return friedman_test(np.column_stack(data), labels, posthoc=posthoc, adjust=adjust)

    if undefined:
        out.update(statistic=None, p_value=None, ci=None)
        out["notes"].append(_ZERO_VARIANCE_NOTE)
    out["labels"] = _jsonable(labels)
    if posthoc and k >= 3:
        if test == "anova":
            res = stats.tukey_hsd(*data)
            rows = []
            for i, j in combinations(range(k), 2):
                rows.append(
                    {
                        "a": labels[i],
                        "b": labels[j],
                        "estimate": float(res.statistic[i, j]),
                        "p_adjusted": float(res.pvalue[i, j]),
                        "effect_size": hedges_g(data[i], data[j]),
                    }
                )
            out["posthoc"] = _jsonable(rows)
            out["posthoc_method"] = "Tukey HSD"
        else:
            fn, name = {
                "welch_anova": (
                    lambda a, b: compare_groups(a, b, test="welch", posthoc=False),
                    "pairwise Welch t-tests",
                ),
                "kruskal": (
                    lambda a, b: compare_groups(a, b, test="mannwhitney", posthoc=False),
                    "pairwise Mann-Whitney U tests",
                ),
                "rm_anova": (
                    lambda a, b: compare_groups(a, b, test="paired_t", posthoc=False),
                    "pairwise paired t-tests",
                ),
            }[test]
            out["posthoc"] = _jsonable(_pairwise(data, labels, fn, adjust))
            out["posthoc_method"] = f"{name}, {adjust} adjusted"
    return out


def _fmt_p(p) -> str:
    if p is None:
        return "p = n/a"
    if p < 0.001:
        return "p < .001"
    text = f"{p:.3f}"
    return "p = " + (text[1:] if text.startswith("0") else text)


def _fmt_num(x, digits: int) -> str:
    if x is None:
        return "n/a"
    if x == math.inf:
        return "inf"
    if x == -math.inf:
        return "-inf"
    return f"{x:.{digits}f}"


def _fmt_df(df) -> str:
    def one(v):
        return str(int(round(v))) if abs(v - round(v)) < 1e-9 else f"{v:.2f}"

    if isinstance(df, (list, tuple)):
        return ", ".join(one(v) for v in df)
    return one(df)


_SYMBOLS = {"chi2": "χ²", "eta2": "η²", "eta2_p": "η²p", "epsilon2": "ε²", "delta": "δ"}


def _fmt_ci(interval, confidence, digits: int) -> str:
    lo, hi = interval
    lo = -math.inf if lo is None and hi is not None else lo
    hi = math.inf if hi is None and lo is not None and lo != -math.inf else hi
    level = round(100 * (confidence or 0.95))
    return f"{level}% CI [{_fmt_num(lo, digits)}, {_fmt_num(hi, digits)}]"


def format_apa(result: dict, digits: int = 2, *, effect: bool = True, ci: bool = True) -> str:
    """Format a ``stats_utils`` result as an APA-like sentence fragment.

    >>> format_apa(res)                                    # doctest: +SKIP
    't(9) = 2.31, p = .046, difference = 0.06, 95% CI [0.00, 0.12], d_z = 0.73, 95% CI [0.03, 1.43]'

    Each CI follows the number it belongs to: first ``estimate`` (e.g. the mean
    difference), then the effect size.  When the estimate is itself the effect
    size (corrected resampled t-test) only its CI is printed.  A bootstrap result
    is ``"M = 0.12, 95% CI [0.05, 0.20]"`` for a mean and ``"estimate = ..."`` for
    any other statistic.
    """
    parts = []
    name = result.get("statistic_name")
    stat = result.get("statistic")
    estimate = _fmt_num(result.get("estimate"), digits)
    if name and stat is not None:
        sym = _SYMBOLS.get(name, name)
        df = result.get("df")
        head = f"{sym}({_fmt_df(df)})" if df is not None else sym
        parts.append(f"{head} = {_fmt_num(stat, digits)}")
    elif result.get("method", "").startswith("bootstrap"):
        parts.append(f"{result.get('estimate_name', 'estimate')} = {estimate}")
    if result.get("p_value") is not None or name:
        parts.append(_fmt_p(result.get("p_value")))
    confidence = result.get("confidence")
    es = result.get("effect_size") if effect else None
    effect_parts = []
    if es and es.get("value") is not None and es.get("symbol") not in ("Delta",):
        sym = _SYMBOLS.get(es["symbol"], es["symbol"])
        effect_parts.append(f"{sym} = {_fmt_num(es['value'], digits)}")
        if ci and es.get("ci"):
            effect_parts.append(_fmt_ci(es["ci"], confidence, digits))
    interval = _fmt_ci(result["ci"], confidence, digits) if ci and result.get("ci") else None
    if interval and effect_parts and result.get("estimate") is not None:
        parts += [f"difference = {estimate}", interval, *effect_parts]
    else:
        parts += effect_parts + ([interval] if interval else [])
    return ", ".join(parts)
