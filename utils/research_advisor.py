"""Research methodology advisors: statistical tests and figure type recommendations.

The advisors only *recommend*; :mod:`utils.stats_utils` runs the recommended
tests (statistic, p-value, CI, matching effect size, APA-style sentence).  Every
code snippet here uses scipy or ``utils.stats_utils`` only.
"""

import warnings

import numpy as np
import pandas as pd
from scipy import stats

# Below this sample size a normality test has too little power to be useful;
# such samples are reported as "not testable" rather than "normal".
_MIN_NORMALITY_N = 8
# Shapiro-Wilk is used below this size, D'Agostino-Pearson above it.
_SHAPIRO_MAX_N = 5000
_ALPHA = 0.05

_DESIGNS = ("independent", "paired", "cv", "5x2cv")

_NB_REF = "Nadeau and Bengio (2003), doi:10.1023/A:1024068626366"
_DIETTERICH_REF = "Dietterich (1998), doi:10.1162/089976698300017197"
_CV_WARNING = (
    "If these values are cross-validation fold scores, do not use this test: folds share "
    "training data, so a paired t-test / repeated-measures ANOVA on them rejects a true "
    "null hypothesis far too often. Pass design='cv', cv_folds=k (and n_repeats=r) to get "
    f"the corrected resampled t-test ({_NB_REF})."
)
_OTHER_DESIGNS_NOTE = (
    "One held-out classification test set: McNemar test "
    "(stats_utils.mcnemar_test(y_true, pred_a, pred_b)). Models compared over independent "
    "units (data sets, buildings, wind directions): Wilcoxon signed-rank for 2 models, "
    "Friedman with Holm-adjusted Wilcoxon post-hoc for 3+ (design='paired')."
)

# Effect size that matches each recommended test.
_EFFECT_SIZES = {
    "Paired t-test": (
        "Cohen's d_z",
        "stats_utils.cohens_d(group1, group2, paired=True)",
        "d_z = mean(diff) / sd(diff); small=0.2, medium=0.5, large=0.8",
    ),
    "Wilcoxon signed-rank": (
        "Matched-pairs rank-biserial r",
        "stats_utils.rank_biserial(group1, group2)",
        "r = (R+ - R-) / (R+ + R-); small=0.1, medium=0.3, large=0.5",
    ),
    "Independent t-test": (
        "Hedges' g",
        "stats_utils.hedges_g(group1, group2)",
        "bias-corrected pooled-SD d; small=0.2, medium=0.5, large=0.8",
    ),
    "Welch's t-test": (
        "Hedges' g",
        "stats_utils.hedges_g(group1, group2)",
        "bias-corrected pooled-SD d; small=0.2, medium=0.5, large=0.8",
    ),
    "Mann-Whitney U": (
        "Cliff's delta",
        "stats_utils.cliffs_delta(group1, group2)",
        "P(X>Y) - P(X<Y); |delta| <0.147 negligible, <0.33 small, <0.474 medium",
    ),
    "One-way ANOVA": (
        "Eta-squared",
        "stats_utils.eta_squared(*groups)",
        "SS_between / SS_total; small=0.01, medium=0.06, large=0.14",
    ),
    "Welch's ANOVA": (
        "Eta-squared",
        "stats_utils.eta_squared(*groups)",
        "SS_between / SS_total; small=0.01, medium=0.06, large=0.14",
    ),
    "Repeated-measures ANOVA": (
        "Partial eta-squared",
        "stats_utils.repeated_measures_anova(np.column_stack(groups))['effect_size']",
        "SS_cond / (SS_cond + SS_error); small=0.01, medium=0.06, large=0.14",
    ),
    "Kruskal-Wallis H": (
        "Epsilon-squared (rank)",
        "stats_utils.epsilon_squared(*groups, rank=True)",
        "H / (n - 1); small=0.01, medium=0.08, large=0.26",
    ),
    "Friedman test": (
        "Kendall's W",
        "stats_utils.kendalls_w(np.column_stack(groups))",
        "chi2_F / (n (k - 1)); small=0.1, medium=0.3, large=0.5",
    ),
}

_TEST_KEYS = {
    "Paired t-test": "paired_t",
    "Wilcoxon signed-rank": "wilcoxon",
    "Independent t-test": "t",
    "Welch's t-test": "welch",
    "Mann-Whitney U": "mannwhitney",
    "One-way ANOVA": "anova",
    "Welch's ANOVA": "welch_anova",
    "Repeated-measures ANOVA": "rm_anova",
    "Kruskal-Wallis H": "kruskal",
    "Friedman test": "friedman",
}


def _format_p(p: float) -> str:
    return "p<0.0001" if p < 1e-4 else f"p={p:.4f}"


def _normality(sample: np.ndarray, alpha: float = _ALPHA) -> dict:
    """Test one sample for normality at significance level ``alpha``.

    Returns dict with test, scipy, p_value (None if not tested), is_normal,
    tested (False when n is too small to test) and constant (zero variance,
    where a normality test is undefined).
    """
    n = len(sample)
    use_shapiro = n < _SHAPIRO_MAX_N
    result = {
        "test": "Shapiro-Wilk" if use_shapiro else "D'Agostino-Pearson",
        "scipy": "scipy.stats.shapiro(data)" if use_shapiro else "scipy.stats.normaltest(data)",
        "n": n,
        "p_value": None,
        "is_normal": True,
        "tested": False,
        "constant": n > 1 and bool(np.ptp(sample) == 0),
    }
    if result["constant"]:
        result["is_normal"] = False
    elif n >= _MIN_NORMALITY_N:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            _, p = stats.shapiro(sample) if use_shapiro else stats.normaltest(sample)
        result["p_value"] = float(p)
        result["is_normal"] = bool(p > alpha)
        result["tested"] = True
    return result


def _equal_variances(group_data: list) -> bool:
    """Levene's test for homogeneity of variance (True when not rejected/untestable)."""
    if len(group_data) < 2 or any(len(g) < 2 for g in group_data):
        return True
    if all(np.ptp(g) == 0 for g in group_data):
        return True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        _, p = stats.levene(*group_data)
    return not (np.isfinite(p) and p < _ALPHA)


def _effect_size_info(test: str) -> dict:
    name, code, interpretation = _EFFECT_SIZES[test]
    return {"name": name, "code": code, "interpretation": interpretation}


def _group_comparison(group_labels, group_data: list, paired: bool) -> tuple:
    """Recommend a group-comparison test from per-group characteristics.

    Returns ``(recommendation, normality_checks, what)``.
    """
    n_groups = len(group_data)
    sizes = [len(g) for g in group_data]
    notes = []

    if paired and len(set(sizes)) > 1:
        notes.append(
            f"paired=True but group sizes differ ({sizes}); paired tests need matched "
            "samples, so independent-samples tests are recommended instead."
        )
        paired = False
    if min(sizes) < 2:
        small = [str(g) for g, n in zip(group_labels, sizes, strict=True) if n < 2]
        notes.append(
            f"Group(s) {', '.join(small)} have fewer than 2 observations; "
            "group comparisons are not meaningful. Collect more data."
        )

    if paired and n_groups == 2:
        # Paired designs: the assumption concerns the within-subject differences.
        checks = [_normality(group_data[1] - group_data[0])]
        what = "paired differences"
    else:
        # Normality is assessed within each group/condition.  Testing the pooled
        # data is wrong: groups with different means make it multimodal.  The
        # per-group level is Bonferroni-adjusted so that normal data is not
        # rejected more often just because there are more groups.
        alpha = _ALPHA / n_groups
        checks = [_normality(g, alpha) for g in group_data]
        what = "each condition" if paired else "each group"
    normal = all(c["is_normal"] for c in checks)
    untested = normal and any(not c["tested"] for c in checks)
    equal_var = _equal_variances(group_data)
    tested = [_format_p(c["p_value"]) for c in checks if c["p_value"] is not None]
    basis = f"normality of {what}" + (f" ({', '.join(tested)})" if tested else " (n < 8)")
    if untested:
        # Never claim normality that was not tested (it would end up in Methods).
        normal_text = (
            f"normality not testable for {what} (n < {_MIN_NORMALITY_N}); the parametric "
            "test assumes it -- consider the exact non-parametric alternative"
        )
    else:
        normal_text = None

    def why(tested_text: str) -> str:
        return f"{normal_text if untested else tested_text}; {basis}"

    if n_groups == 2:
        if paired and normal:
            rec = {
                "test": "Paired t-test",
                "purpose": "Compare means of 2 paired groups",
                "rationale": why("Paired differences are normally distributed"),
                "scipy": "scipy.stats.ttest_rel(group1, group2)",
                "alternative": "Wilcoxon signed-rank" if untested else None,
            }
        elif paired:
            rec = {
                "test": "Wilcoxon signed-rank",
                "purpose": "Compare distributions of 2 paired groups",
                "rationale": f"Paired differences are non-normal; {basis}",
                "scipy": "scipy.stats.wilcoxon(group1, group2)",
            }
        elif normal and equal_var:
            rec = {
                "test": "Independent t-test",
                "purpose": "Compare means of 2 groups",
                "rationale": why("Data is normally distributed within groups, 2 groups"),
                "scipy": "scipy.stats.ttest_ind(group1, group2)",
                "alternative": "Mann-Whitney U" if untested else None,
            }
        elif normal:
            rec = {
                "test": "Welch's t-test",
                "purpose": "Compare means of 2 groups with unequal variances",
                "rationale": why("Normal within groups but variances differ (Levene p<0.05)"),
                "scipy": "scipy.stats.ttest_ind(group1, group2, equal_var=False)",
                "alternative": "Mann-Whitney U" if untested else None,
            }
        else:
            rec = {
                "test": "Mann-Whitney U",
                "purpose": "Compare distributions of 2 groups",
                "rationale": f"Data is non-normal within groups, 2 groups; {basis}",
                "scipy": "scipy.stats.mannwhitneyu(group1, group2)",
            }
    elif paired and normal:
        rec = {
            "test": "Repeated-measures ANOVA",
            "purpose": f"Compare means across {n_groups} paired conditions",
            "rationale": why("Normally distributed repeated measures, 3+ conditions"),
            "scipy": "stats_utils.repeated_measures_anova(np.column_stack(groups))",
            "post_hoc": "Paired t-tests with Holm correction (included by "
            "stats_utils.compare_groups(..., test='rm_anova'))",
            "alternative": "Friedman test" if untested else None,
        }
    elif paired:
        rec = {
            "test": "Friedman test",
            "purpose": f"Compare distributions across {n_groups} paired conditions",
            "rationale": f"Non-normal repeated measures, 3+ conditions; {basis}",
            "scipy": "scipy.stats.friedmanchisquare(*groups)",
            "post_hoc": "Wilcoxon signed-rank tests with Holm correction "
            "(stats_utils.friedman_test(np.column_stack(groups), labels))",
        }
    elif normal and equal_var:
        rec = {
            "test": "One-way ANOVA",
            "purpose": f"Compare means across {n_groups} groups",
            "rationale": why("Data is normally distributed within groups, 3+ groups"),
            "scipy": "scipy.stats.f_oneway(*groups)",
            "post_hoc": "Tukey HSD: scipy.stats.tukey_hsd(*groups)",
            "alternative": "Kruskal-Wallis H" if untested else None,
        }
    elif normal:
        rec = {
            "test": "Welch's ANOVA",
            "purpose": f"Compare means across {n_groups} groups with unequal variances",
            "rationale": why("Normal within groups but variances differ (Levene p<0.05)"),
            "scipy": "stats_utils.welch_anova(*groups)",
            "post_hoc": "Welch t-tests with Holm correction (included by "
            "stats_utils.compare_groups(..., test='welch_anova'))",
            "alternative": "Kruskal-Wallis H" if untested else None,
        }
    else:
        rec = {
            "test": "Kruskal-Wallis H",
            "purpose": f"Compare distributions across {n_groups} groups",
            "rationale": f"Data is non-normal within groups, 3+ groups; {basis}",
            "scipy": "scipy.stats.kruskal(*groups)",
            "post_hoc": "Mann-Whitney U tests with Holm correction (included by "
            "stats_utils.compare_groups(..., test='kruskal'))",
        }
    if rec.get("alternative") is None:
        rec.pop("alternative", None)
    rec["stats_utils"] = (
        f"stats_utils.compare_groups(*groups, test='{_TEST_KEYS[rec['test']]}', labels=names)"
    )
    rec["effect_size"] = _effect_size_info(rec["test"])
    labels = [g.item() if hasattr(g, "item") else g for g in group_labels]
    rec["group_sizes"] = dict(zip(labels, sizes, strict=True))
    if paired:
        rec["note"] = _CV_WARNING
    if notes:
        rec["warning"] = " ".join(notes)
    return rec, checks, what


def _cv_comparison(group_labels, group_data: list, design: str, cv_folds, n_repeats) -> dict:
    """Model comparison on fold scores of the same cross-validation splits."""
    sizes = [len(g) for g in group_data]
    labels = [g.item() if hasattr(g, "item") else g for g in group_labels]
    n_models = len(group_data)
    if design == "5x2cv":
        expected, k, r = 10, 2, 5
    else:
        expected, k, r = cv_folds * n_repeats, cv_folds, n_repeats
    bad = {lab: n for lab, n in zip(labels, sizes, strict=True) if n != expected}
    if bad:
        raise ValueError(
            f"each model needs one score per fold ({k} folds x {r} repeats = {expected}); "
            f"got {bad}. Scores must come from the same splits, in the same order."
        )
    if design == "5x2cv":
        name = "5x2cv paired t-test"
        code = "stats_utils.paired_5x2cv_ttest(scores_a, scores_b)  # shape (5, 2) each"
        ref = _DIETTERICH_REF
        detail = "5 replications of 2-fold CV"
    else:
        name = "Corrected resampled t-test"
        code = (
            f"stats_utils.corrected_resampled_ttest(scores_a, scores_b, n_folds={k}, n_repeats={r})"
        )
        ref = _NB_REF
        detail = f"{r} x {k}-fold CV" if r > 1 else f"{k}-fold CV"
    rationale = (
        f"Scores of the same {detail} splits are not independent (training sets overlap); "
        "a plain paired t-test or repeated-measures ANOVA on fold scores inflates the "
        f"type-I error, so the variance is corrected ({ref})"
    )
    if n_models == 2:
        rec = {
            "test": name,
            "purpose": "Compare 2 models evaluated on the same cross-validation folds",
            "rationale": rationale,
            "scipy": code,
            "stats_utils": code,
        }
    else:
        rec = {
            "test": f"Pairwise {name}s with Holm correction",
            "purpose": f"Compare {n_models} models evaluated on the same cross-validation folds",
            "rationale": rationale
            + "; no omnibus test (RM-ANOVA/Friedman) is valid for fold scores, so all "
            f"{n_models * (n_models - 1) // 2} pairs are tested and Holm-adjusted",
            "scipy": "res = [" + code.replace("scores_a, scores_b", "s[a], s[b]") + " for a, b "
            "in itertools.combinations(names, 2)]; "
            "p_adj = stats_utils.p_adjust([x['p_value'] for x in res], 'holm')",
            "stats_utils": code,
            "post_hoc": "Holm: stats_utils.p_adjust(p_values, 'holm')",
        }
    if design == "cv" and k == 2 and r == 5:
        rec["alternative"] = f"5x2cv paired t-test ({_DIETTERICH_REF}): " + (
            "stats_utils.paired_5x2cv_ttest(scores_a, scores_b)"
        )
    rec["effect_size"] = {
        "name": "Mean score difference with corrected CI",
        "code": "res['estimate'], res['ci']  # from the test result",
        "interpretation": "report in metric units (e.g. delta RMSE); a standardised d from "
        "fold scores is inflated by the same fold overlap",
    }
    rec["group_sizes"] = dict(zip(labels, sizes, strict=True))
    rec["note"] = _OTHER_DESIGNS_NOTE
    return rec


def _unique_labels(groups: np.ndarray) -> list:
    try:
        return list(np.unique(groups))
    except TypeError:  # mixed label types cannot be sorted
        return list(dict.fromkeys(groups.tolist()))


def _missing_labels(groups: np.ndarray) -> np.ndarray:
    return np.asarray(pd.isna(groups), dtype=bool).reshape(groups.shape)


def _normality_item(data: np.ndarray, checks=None, what=None, labels=None) -> dict:
    """The normality recommendation: pooled for one sample, per group otherwise."""
    if checks is None:
        normality = _normality(data)
        if normality["constant"]:
            result, conclusion = "zero variance", "Constant data"
        elif normality["tested"]:
            result = _format_p(normality["p_value"])
            conclusion = "Normal" if normality["is_normal"] else "Non-normal"
        else:
            result = "n too small"
            conclusion = f"Not testable (n < {_MIN_NORMALITY_N})"
        rec = {
            "test": normality["test"],
            "purpose": "Normality check",
            "result": result,
            "conclusion": conclusion,
            "scipy": normality["scipy"],
            "p_value": normality["p_value"],
            "n": len(data),
        }
        if not normality["tested"] and not normality["constant"]:
            rec["note"] = (
                f"Normality is not testable with n < {_MIN_NORMALITY_N}; "
                "consider exact or non-parametric tests."
            )
        return rec
    if what == "paired differences":
        names = ["differences"]
    else:
        names = [str(g.item() if hasattr(g, "item") else g) for g in labels]
    parts = [
        f"{nm}: {_format_p(c['p_value']) if c['tested'] else 'not testable (n < 8)'}"
        for nm, c in zip(names, checks, strict=True)
    ]
    if not all(c["is_normal"] for c in checks):
        conclusion = "Non-normal"
    elif all(c["tested"] for c in checks):
        conclusion = "Normal"
    else:
        conclusion = f"Not testable (n < {_MIN_NORMALITY_N})"
    p_values = [c["p_value"] for c in checks if c["p_value"] is not None]
    return {
        "test": checks[0]["test"],
        "purpose": f"Normality check ({what})",
        "result": "; ".join(parts),
        "conclusion": conclusion,
        "scipy": checks[0]["scipy"].replace("(data)", "(group)"),
        "p_value": min(p_values) if p_values else None,
        "per_group": {nm: c["p_value"] for nm, c in zip(names, checks, strict=True)},
        "n": len(data),
        "note": "Normality is assessed within each group (or on the paired differences); "
        "the pooled data of groups with different means is not normal by construction.",
    }


def _correlation(x: np.ndarray, y: np.ndarray) -> dict:
    nx, ny = _normality(x), _normality(y)
    both = nx["is_normal"] and ny["is_normal"]
    untested = both and not (nx["tested"] and ny["tested"])
    if untested:
        reason = f"normality not testable (n < {_MIN_NORMALITY_N}); rank correlation is safer"
        both = False
    elif both:
        reason = "both variables are normally distributed"
    else:
        reason = "at least one variable is non-normal"
    tested = [_format_p(c["p_value"]) for c in (nx, ny) if c["p_value"] is not None]
    if tested:
        reason += f" ({', '.join(tested)})"
    return {
        "test": "Pearson r" if both else "Spearman rho",
        "purpose": "Correlation between data and y",
        "rationale": reason[0].upper() + reason[1:],
        "scipy": "scipy.stats.pearsonr(x, y)" if both else "scipy.stats.spearmanr(x, y)",
        "effect_size": {
            "name": "r (the correlation itself)",
            "code": "stats_utils.bootstrap_ci((x, y), lambda a, b: np.corrcoef(a, b)[0, 1])",
            "interpretation": "small=0.1, medium=0.3, large=0.5",
        },
        "n": len(x),
    }


def _effect_size_item(rec: dict | None, normal_single: bool) -> dict:
    if rec is None:
        if normal_single:
            return {
                "test": "Cohen's d",
                "purpose": "Effect size for a one-sample comparison against a reference value "
                "(one-sample t-test)",
                "formula": "d = (mean - mu0) / sd",
                "code": "stats_utils.cohens_d(data, mu=mu0)",
                "interpretation": "small=0.2, medium=0.5, large=0.8",
            }
        return {
            "test": "Matched-pairs rank-biserial r",
            "purpose": "Effect size for a one-sample Wilcoxon signed-rank test against a "
            "reference value",
            "formula": "r = (R+ - R-) / (R+ + R-) of data - mu0",
            "code": "stats_utils.rank_biserial(data - mu0)",
            "interpretation": "small=0.1, medium=0.3, large=0.5",
        }
    es = rec["effect_size"]
    return {
        "test": es["name"],
        "purpose": f"Effect size for the {rec['test']}",
        "formula": es["interpretation"].split(";")[0],
        "code": es["code"],
        "interpretation": es["interpretation"],
    }


def recommend_statistical_tests(
    data: np.ndarray,
    groups: np.ndarray = None,
    paired: bool = False,
    *,
    design: str = None,
    cv_folds: int = None,
    n_repeats: int = 1,
    y=None,
) -> list:
    """Recommend appropriate statistical tests based on data characteristics.

    Parameters
    ----------
    data : np.ndarray
        Data array (1D for single-sample / groups, 2D for multi-variable). Any
        array-like is accepted; NaN/inf values are excluded (and reported in a
        ``note``).
    groups : np.ndarray, optional
        Group labels (same length as ``data``, or one per row of 2-D data).
        Rows with a missing label (None/NaN/pd.NA) are excluded and reported.
        Normality is assessed within each group, variance homogeneity with
        Levene's test.
    paired : bool
        Whether groups are paired/matched samples of *independent* units
        (observations matched by order within each group; all groups must have
        the same size).  Same as ``design="paired"``.
    design : str, optional
        ``"independent"``, ``"paired"`` (independent units such as data sets,
        specimens or wind directions measured under every condition), ``"cv"``
        (scores of the same k-fold / repeated k-fold cross-validation folds;
        needs ``cv_folds``) or ``"5x2cv"``.  Cross-validation fold scores are
        never routed to a paired t-test or repeated-measures ANOVA: they get the
        corrected resampled t-test (Nadeau and Bengio, 2003) or the 5x2cv test
        (Dietterich, 1998), pairwise with Holm correction for 3+ models.
    cv_folds, n_repeats : int
        Number of folds k and repeats r of the cross-validation (``cv_folds``
        implies ``design="cv"``); each model must have k * r scores.
    y : array-like, optional
        Second variable.  A correlation test is recommended only when ``y`` is
        given (1-D data).

    Returns
    -------
    list[dict]
        Recommended tests with rationale, scipy / ``utils.stats_utils`` code and
        the matching effect size.  Run them with :mod:`utils.stats_utils`.
    """
    if design is None:
        design = "cv" if cv_folds is not None else ("paired" if paired else "independent")
    if design not in _DESIGNS:
        raise ValueError(f"design must be one of {_DESIGNS} (got {design!r})")
    if paired and design == "independent":
        raise ValueError("paired=True contradicts design='independent'")
    if design == "paired":
        paired = True
    if design == "cv":
        if cv_folds is None or int(cv_folds) < 2:
            raise ValueError("design='cv' needs cv_folds=k (k >= 2), the number of CV folds")
        if n_repeats is None or int(n_repeats) < 1:
            raise ValueError("n_repeats must be >= 1")
        cv_folds, n_repeats = int(cv_folds), int(n_repeats)
    if design in ("cv", "5x2cv") and groups is None:
        raise ValueError(f"design={design!r} needs groups: the model label of each fold score")

    data = np.asarray(data, dtype=float)
    recommendations = []
    notes = []

    if groups is not None:
        groups = np.asarray(groups)
        if groups.ndim != 1 or groups.shape != data.shape[:1]:
            raise ValueError(
                f"groups must be a 1-D array with one label per data value "
                f"(got shape {groups.shape} for data of shape {data.shape})"
            )
        missing = _missing_labels(groups)
        if missing.any():
            notes.append(f"{int(missing.sum())} row(s) without a group label excluded")
    else:
        missing = np.zeros(data.shape[:1], dtype=bool)

    if data.ndim == 1:
        keep = np.isfinite(data) & ~missing
        if y is not None:
            y = np.asarray(y, dtype=float)
            if y.shape != data.shape:
                raise ValueError(
                    f"y must have the same shape as data (got {y.shape} and {data.shape})"
                )
            keep &= np.isfinite(y)
        n_nonfinite = int((~keep & ~missing).sum())
        if n_nonfinite:
            notes.insert(0, f"{n_nonfinite} non-finite value(s) (NaN/inf) excluded")
        data = data[keep]
        groups = groups[keep] if groups is not None else None
        y = y[keep] if y is not None else None

        constant = len(data) < 2 or bool(np.ptp(data) == 0)
        group_rec = None
        labels = _unique_labels(groups) if groups is not None else []
        group_data = [data[groups == g] for g in labels]

        if design in ("cv", "5x2cv"):
            if len(labels) < 2:
                raise ValueError("design='cv' needs scores of at least 2 models")
            group_rec = _cv_comparison(labels, group_data, design, cv_folds, n_repeats)
            if notes:
                group_rec["warning"] = "; ".join(notes)
            recommendations.append(group_rec)
        elif constant:
            rec = _normality_item(data)
            rec["warning"] = (
                "Data has no variability (or fewer than 2 values); "
                "group comparison and correlation tests are undefined."
            )
            if notes:
                rec["note"] = "; ".join(notes)
            return [rec]
        elif groups is not None and len(labels) >= 2:
            group_rec, checks, what = _group_comparison(labels, group_data, paired)
            rec = _normality_item(data, checks, what, labels)
            if notes:
                rec["note"] = "; ".join(notes) + ". " + rec["note"]
            recommendations.extend([rec, group_rec])
        else:
            rec = _normality_item(data)
            if groups is not None:
                notes.append("fewer than 2 groups after excluding missing labels")
            if notes:
                rec["note"] = "; ".join([*notes, rec["note"]] if "note" in rec else notes)
            recommendations.append(rec)

        if y is not None and len(data) >= 3:
            recommendations.append(_correlation(data, y))

        normal_single = recommendations[0].get("conclusion") in ("Normal",)
        recommendations.append(_effect_size_item(group_rec, normal_single))
        return recommendations

    if data.ndim != 2:
        raise ValueError(f"data must be 1-D or 2-D (got {data.ndim}-D)")
    if y is not None:
        raise ValueError("y is only used with 1-D data; pass the variables as columns")
    if design in ("cv", "5x2cv"):
        raise ValueError("design='cv' expects 1-D fold scores with model labels in groups")
    _, n_features = data.shape
    recommendations.append(
        {
            "test": "Pearson correlation matrix",
            "purpose": f"Pairwise correlations among {n_features} variables",
            "scipy": "np.corrcoef(data, rowvar=False)",
        }
    )
    if n_features <= 20:
        recommendations.append(
            {
                "test": "Principal Component Analysis",
                "purpose": "Dimensionality reduction / feature analysis",
                "scipy": "sklearn.decomposition.PCA(n_components=k).fit(data)",
            }
        )
    if not np.isfinite(data).all():
        recommendations[0]["note"] = (
            "Data contains NaN/inf; drop or impute them first (e.g. pandas.DataFrame.corr)."
        )
    if groups is not None:
        recommendations.append(_per_variable(data, groups, missing, paired, notes))
    return recommendations


def _per_variable(data, groups, missing, paired, notes) -> dict:
    """Group comparison of each column of 2-D data, Holm-adjusted across columns."""
    per_variable = []
    for j in range(data.shape[1]):
        col = data[:, j]
        keep = np.isfinite(col) & ~missing
        g = groups[keep]
        labels = _unique_labels(g)
        if len(labels) < 2:
            continue
        rec, _, _ = _group_comparison(labels, [col[keep][g == lab] for lab in labels], paired)
        per_variable.append(
            {
                "variable": j,
                "test": rec["test"],
                "stats_utils": rec["stats_utils"].replace("*groups", f"*groups_of_column_{j}"),
                "effect_size": rec["effect_size"]["name"],
                "group_sizes": rec["group_sizes"],
                **({"warning": rec["warning"]} if "warning" in rec else {}),
            }
        )
    rec = {
        "test": "Per-variable group comparisons with Holm correction",
        "purpose": f"Compare groups on each of {data.shape[1]} variables",
        "rationale": "One test per variable (chosen from that variable's per-group normality "
        "and variances); the p-values are adjusted across variables with Holm. A MANOVA is "
        "not available in scipy.",
        "scipy": "p_adj = stats_utils.p_adjust([r['p_value'] for r in results], 'holm')",
        "per_variable": per_variable,
    }
    if notes:
        rec["note"] = "; ".join(notes)
    return rec


_DATA_TYPES = ("continuous", "categorical", "time_series", "spatial")
_COMPARISONS = ("groups", "correlation", "distribution", "trend", "prediction")
_OPTION_ALIASES = {
    "timeseries": "time_series",
    "group": "groups",
    "correlations": "correlation",
    "distributions": "distribution",
    "trends": "trend",
    "predictions": "prediction",
    "parity": "prediction",
}


def _normalise_option(value, options: tuple, name: str):
    if value is None and name == "comparison":
        return None
    key = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    key = _OPTION_ALIASES.get(key, key)
    if key not in options:
        raise ValueError(f"{name} must be one of {list(options)} (got {value!r})")
    return key


def recommend_figure_type(
    data: np.ndarray,
    n_variables: int = None,
    data_type: str = "continuous",
    comparison: str = None,
) -> list:
    """Recommend appropriate figure types based on data characteristics.

    Parameters
    ----------
    data : np.ndarray
        The data to visualize.
    n_variables : int, optional
        Number of variables (inferred from data if not provided).
    data_type : str
        "continuous", "categorical", "time_series", "spatial" (case, spaces and
        hyphens are normalised: "time series" works).
    comparison : str, optional
        "groups", "correlation", "distribution", "trend", "prediction"
        (predicted vs. measured values of a model: parity, residual and Q-Q plots).

    Returns
    -------
    list[dict]
        Recommended figure types with matplotlib code snippets.

    Raises
    ------
    ValueError
        For an unknown ``data_type`` or ``comparison`` (the message lists the options).
    """
    data_type = _normalise_option(data_type, _DATA_TYPES, "data_type")
    comparison = _normalise_option(comparison, _COMPARISONS, "comparison")
    data = np.asarray(data)
    if n_variables is None:
        n_variables = data.shape[1] if data.ndim == 2 else 1

    recommendations = []

    if data_type == "continuous":
        if comparison == "groups" or comparison is None:
            recommendations.append(
                {
                    "type": "Box plot",
                    "best_for": "Comparing distributions across groups",
                    "when": "3-10 groups, showing median/quartiles/outliers",
                    "code": "ax.boxplot(data, patch_artist=True)",
                }
            )
            recommendations.append(
                {
                    "type": "Violin plot",
                    "best_for": "Distribution shape comparison across groups",
                    "when": "When distribution shape matters more than summary stats",
                    "code": "ax.violinplot(data)",
                }
            )
            recommendations.append(
                {
                    "type": "Bar chart with 95% CI error bars",
                    "best_for": "Comparing means with confidence intervals",
                    "when": "Presenting model performance metrics (state CI vs. SD in the caption)",
                    "code": "half = [1.96 * stats.sem(g) for g in groups]  # or "
                    "stats_utils.bootstrap_ci(g)['ci']\nax.bar(x, means, yerr=half, capsize=3)",
                }
            )

        if comparison == "correlation" or n_variables >= 2:
            recommendations.append(
                {
                    "type": "Scatter plot",
                    "best_for": "Relationship between two continuous variables",
                    "when": "Checking linearity, outliers, clusters",
                    "code": "ax.scatter(x, y, alpha=0.5)",
                }
            )
            if n_variables > 3:
                recommendations.append(
                    {
                        "type": "Heatmap (correlation matrix)",
                        "best_for": "Pairwise correlations among many variables",
                        "when": "Feature analysis, multicollinearity check",
                        "code": "sns.heatmap(df.corr(), annot=True, cmap='RdBu_r')",
                    }
                )

        if comparison == "trend":
            recommendations.append(
                {
                    "type": "Line plot with markers",
                    "best_for": "Trend of a response versus a continuous parameter",
                    "when": "Parametric studies, convergence, response vs. load/time",
                    "code": "ax.plot(x, y, marker='o')",
                }
            )

        if comparison == "distribution":
            recommendations.append(
                {
                    "type": "Histogram",
                    "best_for": "Single variable distribution",
                    "when": "Checking normality, skewness, modality",
                    "code": "ax.hist(data, bins=50, density=True)",
                }
            )
            recommendations.append(
                {
                    "type": "Q-Q plot",
                    "best_for": "Normality assessment",
                    "when": "Residual analysis, distribution validation",
                    "code": "stats.probplot(data, plot=ax)",
                }
            )

    elif data_type == "time_series":
        recommendations.append(
            {
                "type": "Line plot",
                "best_for": "Temporal trends and patterns",
                "when": "Time history, signal visualization",
                "code": "ax.plot(t, data, linewidth=0.5)",
            }
        )
        recommendations.append(
            {
                "type": "PSD (log-log)",
                "best_for": "Frequency content analysis",
                "when": "Signal processing, spectral characteristics",
                "code": "ax.loglog(f, psd)",
            }
        )

    elif data_type == "spatial":
        recommendations.append(
            {
                "type": "Contour plot",
                "best_for": "2D spatial distribution",
                "when": "Pressure coefficients, temperature fields",
                "code": "ax.contourf(X, Y, Z, levels=20, cmap='RdBu_r')",
            }
        )
        recommendations.append(
            {
                "type": "Polar plot",
                "best_for": "Directional dependence (wind direction, etc.)",
                "when": "Wind direction analysis, angular data",
                "code": "ax.plot(theta, r) # subplot_kw={'projection': 'polar'}",
            }
        )

    elif data_type == "categorical":
        recommendations.append(
            {
                "type": "Confusion matrix",
                "best_for": "Classification performance visualization",
                "when": "Multi-class classification results",
                "code": "ax.imshow(cm, cmap='Blues')",
            }
        )
        recommendations.append(
            {
                "type": "Grouped bar chart",
                "best_for": "Per-class accuracy comparison",
                "when": "Comparing multiple models across categories",
                "code": "ax.bar(x + offset, values, width)",
            }
        )

    if comparison == "prediction":
        recommendations.extend(
            [
                {
                    "type": "Parity plot (predicted vs. measured)",
                    "best_for": "Overall agreement of a model with the measurements",
                    "when": "Regression models; add the 1:1 line and +/-10% bands",
                    "code": "ax.scatter(y_true, y_pred, s=8, alpha=0.6)\n"
                    "lim = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]\n"
                    "ax.plot(lim, lim, 'k--', lw=0.8); ax.set_aspect('equal')",
                },
                {
                    "type": "Residuals vs. predicted",
                    "best_for": "Bias and heteroscedasticity of the errors",
                    "when": "After fitting any regression model",
                    "code": "ax.scatter(y_pred, y_true - y_pred, s=8, alpha=0.6)\n"
                    "ax.axhline(0, color='k', lw=0.8)",
                },
                {
                    "type": "Q-Q plot of residuals",
                    "best_for": "Normality of the residuals",
                    "when": "Before reporting parametric intervals on the errors",
                    "code": "stats.probplot(y_true - y_pred, plot=ax)",
                },
            ]
        )

    # Always recommend for ML papers
    if n_variables >= 5:
        recommendations.append(
            {
                "type": "Feature importance (horizontal bar)",
                "best_for": "Ranking feature contributions",
                "when": "Random Forest / Gradient Boosting feature analysis",
                "code": "ax.barh(features, importances)",
            }
        )

    return recommendations
