import numpy as np
import pytest
from scipy import stats

from utils.research_advisor import recommend_figure_type, recommend_statistical_tests

# All data is deterministic.  "Clearly normal" / "clearly non-normal" samples are
# exact distribution quantiles in a seeded random order, so a normality test
# accepts / rejects them regardless of sampling luck (unseeded np.random data
# made these tests flaky: ~5% of runs rejected normality of normal data).


def _normal(n, loc=0.0, scale=1.0, seed=0):
    q = stats.norm.ppf((np.arange(n) + 0.5) / n, loc=loc, scale=scale)
    return np.random.default_rng(seed).permutation(q)


def _exponential(n, seed=0):
    q = stats.expon.ppf((np.arange(n) + 0.5) / n)
    return np.random.default_rng(seed).permutation(q)


def _test_names(recs):
    return [r["test"] for r in recs]


def _group_rec(recs):
    """The group-comparison recommendation (the one carrying group_sizes)."""
    matches = [r for r in recs if "group_sizes" in r]
    assert len(matches) == 1, recs
    return matches[0]


class TestRecommendStatisticalTests:
    def test_normal_data_single_sample(self):
        recs = recommend_statistical_tests(_normal(100))
        assert len(recs) >= 2
        assert any("Normality" in r.get("purpose", "") for r in recs)
        assert recs[0]["conclusion"] == "Normal"

    def test_two_groups_normal(self):
        data = np.concatenate([_normal(50, seed=1), _normal(50, seed=2)])
        groups = np.array([0] * 50 + [1] * 50)
        recs = recommend_statistical_tests(data, groups)
        test_names = _test_names(recs)
        assert any("t-test" in t for t in test_names)

    def test_two_groups_non_normal(self):
        data = np.concatenate([_exponential(50, seed=1), _exponential(50, seed=2)])
        groups = np.array([0] * 50 + [1] * 50)
        recs = recommend_statistical_tests(data, groups)
        test_names = _test_names(recs)
        assert any("Mann-Whitney" in t or "Wilcoxon" in t for t in test_names)

    def test_three_groups(self):
        data = np.concatenate([_normal(50, seed=s) for s in range(3)])
        groups = np.array([0] * 50 + [1] * 50 + [2] * 50)
        recs = recommend_statistical_tests(data, groups)
        test_names = _test_names(recs)
        assert "One-way ANOVA" in test_names

    def test_three_groups_non_normal(self):
        data = np.concatenate([_exponential(50, seed=s) for s in range(3)])
        groups = np.repeat([0, 1, 2], 50)
        recs = recommend_statistical_tests(data, groups)
        assert "Kruskal-Wallis H" in _test_names(recs)

    def test_2d_data(self):
        data = np.random.default_rng(42).normal(size=(100, 5))
        recs = recommend_statistical_tests(data)
        assert any("correlation" in r["test"].lower() or "PCA" in r["test"] for r in recs)

    def test_includes_effect_size(self):
        recs = recommend_statistical_tests(_normal(100))
        assert any("Cohen" in r["test"] for r in recs)

    def test_paired_groups(self):
        data = np.concatenate([_normal(50, seed=1), _normal(50, seed=2)])
        groups = np.array([0] * 50 + [1] * 50)
        recs = recommend_statistical_tests(data, groups, paired=True)
        test_names = _test_names(recs)
        assert any("Paired" in t or "Wilcoxon" in t for t in test_names)


class TestStatisticalTestsRegressions:
    def test_separated_normal_groups_use_parametric_test(self):
        # Two normal groups with different means: the pooled data is bimodal, so
        # testing normality on pooled data wrongly chose Mann-Whitney U.
        data = np.concatenate([_normal(60, loc=0), _normal(60, loc=6, seed=1)])
        groups = np.array([0] * 60 + [1] * 60)
        recs = recommend_statistical_tests(data, groups)
        # The normality item reports each group (ana-08: the pooled data is bimodal and
        # used to be reported as "Non-normal", contradicting the per-group t-test choice).
        assert recs[0]["conclusion"] == "Normal"
        assert recs[0]["purpose"] == "Normality check (each group)"
        assert set(recs[0]["per_group"]) == {"0", "1"}
        assert _group_rec(recs)["test"] == "Independent t-test"

    def test_unequal_variances_use_welch(self):
        data = np.concatenate([_normal(40, 0, 1), _normal(120, 0.5, 6, seed=1)])
        groups = np.array([0] * 40 + [1] * 120)
        rec = _group_rec(recommend_statistical_tests(data, groups))
        assert rec["test"] == "Welch's t-test"
        assert "equal_var=False" in rec["scipy"]
        assert rec["group_sizes"] == {0: 40, 1: 120}

    def test_unequal_variances_three_groups_use_welch_anova(self):
        data = np.concatenate([_normal(40, 0, 1), _normal(40, 0, 5, seed=1), _normal(40, 1, 9)])
        groups = np.repeat([0, 1, 2], 40)
        assert _group_rec(recommend_statistical_tests(data, groups))["test"] == "Welch's ANOVA"

    def test_large_non_normal_sample_reports_p_value(self):
        # p underflows to exactly 0.0; a truthiness check reported "n too small".
        recs = recommend_statistical_tests(_exponential(20000))
        assert recs[0]["result"] == "p<0.0001"
        assert recs[0]["conclusion"] == "Non-normal"
        assert recs[0]["test"] == "D'Agostino-Pearson"
        assert "normaltest" in recs[0]["scipy"]

    def test_nan_and_inf_values_are_excluded(self):
        data = _normal(50)
        data[[3, 7]] = [np.nan, np.inf]
        recs = recommend_statistical_tests(data)
        assert recs[0]["conclusion"] == "Normal"
        assert recs[0]["n"] == 48
        assert "2 non-finite" in recs[0]["note"]

    def test_nan_values_are_excluded_with_their_group_labels(self):
        data = np.concatenate([_normal(30, loc=0), _normal(30, loc=8, seed=1)])
        data[0] = np.nan
        groups = np.array([0] * 30 + [1] * 30)
        rec = _group_rec(recommend_statistical_tests(data, groups))
        assert rec["test"] == "Independent t-test"
        assert rec["group_sizes"] == {0: 29, 1: 30}

    def test_constant_data_is_flagged_not_called_non_normal(self):
        recs = recommend_statistical_tests(np.full(30, 2.5), np.array([0, 1] * 15))
        assert recs[0]["conclusion"] == "Constant data"
        assert "warning" in recs[0]
        names = _test_names(recs)
        assert "Spearman rho" not in names and "Pearson r" not in names
        assert not any("group_sizes" in r for r in recs)

    def test_paired_with_unequal_group_sizes_falls_back_to_independent(self):
        data = np.concatenate([_normal(30), _normal(70, seed=1)])
        groups = np.array([0] * 30 + [1] * 70)
        rec = _group_rec(recommend_statistical_tests(data, groups, paired=True))
        assert rec["test"] == "Independent t-test"
        assert "group sizes differ" in rec["warning"]

    def test_paired_normality_is_assessed_on_differences(self):
        before = _exponential(40)
        after = before + _normal(40, loc=0.5, scale=0.1, seed=3)  # normal differences
        data = np.concatenate([before, after])
        groups = np.array([0] * 40 + [1] * 40)
        assert _group_rec(recommend_statistical_tests(data, groups, paired=True))["test"] == (
            "Paired t-test"
        )

    def test_paired_three_groups_use_repeated_measures_tests(self):
        data = np.concatenate([_normal(30, seed=s) for s in range(3)])
        groups = np.repeat([0, 1, 2], 30)
        rec = _group_rec(recommend_statistical_tests(data, groups, paired=True))
        assert rec["test"] == "Repeated-measures ANOVA"
        data = np.concatenate([_exponential(30, seed=s) for s in range(3)])
        rec = _group_rec(recommend_statistical_tests(data, groups, paired=True))
        assert rec["test"] == "Friedman test"

    def test_group_with_single_observation_warns(self):
        data = np.append(_normal(20), 0.3)
        groups = np.array([0] * 20 + [1])
        rec = _group_rec(recommend_statistical_tests(data, groups))
        assert "fewer than 2 observations" in rec["warning"]

    def test_groups_length_mismatch_raises_value_error(self):
        with pytest.raises(ValueError, match="one label per data value"):
            recommend_statistical_tests(_normal(10), np.array([0, 1]))

    def test_accepts_python_lists(self):
        data = list(_normal(20))
        recs = recommend_statistical_tests(data, [0, 1] * 10)
        assert recs[0]["n"] == 20
        assert any("t-test" in t for t in _test_names(recs))

    def test_string_group_labels(self):
        data = np.concatenate([_normal(30), _normal(30, loc=4, seed=1)])
        groups = np.array(["RF"] * 30 + ["GBR"] * 30)
        rec = _group_rec(recommend_statistical_tests(data, groups))
        assert rec["group_sizes"] == {"GBR": 30, "RF": 30}

    def test_normal_groups_are_rarely_rejected_regardless_of_group_count(self):
        # Requiring every group to pass its own alpha=0.05 test would reject
        # normal data in ~23% of 5-group cases; the per-group level is adjusted.
        groups = np.repeat(np.arange(5), 30)
        non_parametric = 0
        for seed in range(100):
            data = np.random.default_rng(seed).normal(size=150)
            test = _group_rec(recommend_statistical_tests(data, groups))["test"]
            non_parametric += test == "Kruskal-Wallis H"
        assert non_parametric <= 10


class TestCrossValidationDesign:
    """ana-01 / pipe-08: fold scores never go to a plain paired t-test or RM-ANOVA."""

    def _scores(self, n_models, k=10, r=1):
        rng = np.random.default_rng(0)
        data = np.concatenate([rng.normal(0.8 + 0.01 * m, 0.02, k * r) for m in range(n_models)])
        groups = np.repeat([f"M{m}" for m in range(n_models)], k * r)
        return data, groups

    def test_two_models_get_corrected_resampled_t_test(self):
        data, groups = self._scores(2, k=10, r=10)
        recs = recommend_statistical_tests(data, groups, cv_folds=10, n_repeats=10)
        rec = _group_rec(recs)
        assert rec["test"] == "Corrected resampled t-test"
        assert "corrected_resampled_ttest" in rec["stats_utils"]
        assert "n_folds=10, n_repeats=10" in rec["stats_utils"]
        assert "10.1023/A:1024068626366" in rec["rationale"]
        names = _test_names(recs)
        assert not any("Paired t-test" == n or "Repeated-measures" in n for n in names)
        assert "Cohen" not in recs[-1]["test"]

    def test_paired_flag_does_not_override_cv_design(self):
        data, groups = self._scores(3, k=5)
        rec = _group_rec(recommend_statistical_tests(data, groups, paired=True, cv_folds=5))
        assert "Holm" in rec["test"] and "Corrected resampled" in rec["test"]
        assert "RM-ANOVA" in rec["rationale"]  # explains why no omnibus test

    def test_5x2cv(self):
        data, groups = self._scores(2, k=2, r=5)
        rec = _group_rec(recommend_statistical_tests(data, groups, cv_folds=2, n_repeats=5))
        assert "paired_5x2cv_ttest" in rec["alternative"]
        rec = _group_rec(recommend_statistical_tests(data, groups, design="5x2cv"))
        assert rec["test"] == "5x2cv paired t-test"
        assert "10.1162/089976698300017197" in rec["rationale"]

    def test_fold_count_must_match(self):
        data, groups = self._scores(2, k=10)
        with pytest.raises(ValueError, match="one score per fold"):
            recommend_statistical_tests(data, groups, cv_folds=5)
        with pytest.raises(ValueError, match="cv_folds"):
            recommend_statistical_tests(data, groups, design="cv")
        with pytest.raises(ValueError, match="needs groups"):
            recommend_statistical_tests(data, cv_folds=10)
        with pytest.raises(ValueError, match="design must be"):
            recommend_statistical_tests(data, groups, design="crossval")

    def test_paired_recommendation_warns_about_fold_scores(self):
        data = np.concatenate([_normal(30, seed=s) for s in range(3)])
        rec = _group_rec(recommend_statistical_tests(data, np.repeat([0, 1, 2], 30), paired=True))
        assert "design='cv'" in rec["note"]


class TestSnippetsAndEffectSizes:
    """ana-03 / pipe-08: scipy/stats_utils only, effect size matches the test."""

    CASES = [
        (np.concatenate([_normal(40, 0, 1), _normal(40, 0, 5, seed=1), _normal(40, 1, 9)]), False),
        (np.concatenate([_exponential(30, seed=s) for s in range(3)]), False),
        (np.concatenate([_normal(30, seed=s) for s in range(3)]), True),
        (np.concatenate([_exponential(30, seed=s) for s in range(3)]), True),
        (np.concatenate([_normal(30, loc=0.3 * s, seed=s) for s in range(3)]), False),
    ]

    @pytest.mark.parametrize("data,paired", CASES)
    def test_no_uninstalled_packages_and_runnable_stats_utils(self, data, paired):
        from utils import stats_utils

        groups = np.repeat([0, 1, 2], len(data) // 3)
        recs = recommend_statistical_tests(data, groups, paired=paired)
        text = repr(recs)
        assert "statsmodels" not in text and "posthocs" not in text and "Games-Howell" not in text
        rec = _group_rec(recs)
        key = rec["stats_utils"].split("test='")[1].split("'")[0]
        result = stats_utils.compare_groups(*[data[groups == g] for g in range(3)], test=key)
        assert result["p_value"] is not None
        assert recs[-1]["test"] == rec["effect_size"]["name"]

    @pytest.mark.parametrize(
        "data,expected",
        [
            (np.concatenate([_exponential(40, seed=s) for s in range(3)]), "Epsilon-squared"),
            (np.concatenate([_normal(40, seed=s) for s in range(3)]), "Eta-squared"),
        ],
    )
    def test_effect_size_matches_test(self, data, expected):
        recs = recommend_statistical_tests(data, np.repeat([0, 1, 2], 40))
        assert recs[-1]["test"].startswith(expected)
        assert "Cohen" not in recs[-1]["test"]

    def test_two_dimensional_data_with_groups(self):
        # ana-15: groups used to be ignored for 2-D data.
        data = np.column_stack([_normal(40), _exponential(40), _normal(40, loc=3)])
        recs = recommend_statistical_tests(data, np.repeat([0, 1], 20))
        per = [r for r in recs if "per_variable" in r]
        assert len(per) == 1 and len(per[0]["per_variable"]) == 3
        assert "Holm" in per[0]["test"]
        assert "Cohen" not in _test_names(recs)


class TestNormalityAndCorrelation:
    """ana-08: no pooled normality with groups, correlation only with y."""

    def test_no_correlation_without_y(self):
        names = _test_names(recommend_statistical_tests(_normal(50)))
        assert "Pearson r" not in names and "Spearman rho" not in names

    def test_correlation_uses_both_variables(self):
        x = _normal(50)
        recs = recommend_statistical_tests(x, y=_normal(50, seed=4))
        assert "Pearson r" in _test_names(recs)
        recs = recommend_statistical_tests(x, y=_exponential(50))
        assert "Spearman rho" in _test_names(recs)

    def test_small_groups_are_not_called_normal(self):
        data = np.array([1.0, 2.2, 2.9, 4.1, 5.0, 6.3, 7.1, 8.4])
        recs = recommend_statistical_tests(data, np.repeat([0, 1], 4))
        rec = _group_rec(recs)
        assert "normally distributed" not in rec["rationale"]
        assert "not testable" in rec["rationale"]
        assert rec["alternative"] == "Mann-Whitney U"
        assert recs[0]["conclusion"].startswith("Not testable")

    def test_small_single_sample(self):
        recs = recommend_statistical_tests(np.array([1.0, 2.5, 2.0, 4.0]))
        assert recs[0]["conclusion"].startswith("Not testable")
        assert "non-parametric" in recs[0]["note"]


class TestMissingGroupLabels:
    """ana-09: None/NaN labels in object or categorical columns."""

    @pytest.mark.parametrize("categorical", [False, True])
    def test_missing_label_is_dropped_with_note(self, categorical):
        import pandas as pd

        df = pd.DataFrame(
            {
                "s": np.concatenate([_normal(20), _normal(20, seed=1)]),
                "g": ["A"] * 19 + [None] + ["B"] * 20,
            }
        )
        g = df["g"].astype("category") if categorical else df["g"]
        recs = recommend_statistical_tests(df["s"], g)
        assert _group_rec(recs)["group_sizes"] == {"A": 19, "B": 20}
        assert "1 row(s) without a group label" in recs[0]["note"]

    def test_float_nan_label(self):
        groups = np.array([0.0] * 20 + [np.nan] + [1.0] * 19)
        rec = _group_rec(recommend_statistical_tests(_normal(40), groups))
        assert rec["group_sizes"] == {0.0: 20, 1.0: 19}


class TestRecommendFigureType:
    def setup_method(self):
        self.rng = np.random.default_rng(7)

    def test_continuous_data(self):
        data = self.rng.normal(size=(100, 3))
        recs = recommend_figure_type(data, data_type="continuous")
        types = [r["type"] for r in recs]
        assert any("Box" in t or "Scatter" in t for t in types)

    def test_group_comparison(self):
        data = self.rng.normal(size=(100, 1))
        recs = recommend_figure_type(data, data_type="continuous", comparison="groups")
        types = [r["type"] for r in recs]
        assert any("Box" in t for t in types)

    def test_time_series(self):
        data = self.rng.normal(size=(1000, 1))
        recs = recommend_figure_type(data, data_type="time_series")
        types = [r["type"] for r in recs]
        assert any("Line" in t for t in types)
        assert any("PSD" in t for t in types)

    def test_spatial(self):
        data = self.rng.normal(size=(100, 2))
        recs = recommend_figure_type(data, data_type="spatial")
        types = [r["type"] for r in recs]
        assert any("Contour" in t or "Polar" in t for t in types)

    def test_categorical(self):
        data = self.rng.normal(size=(100, 1))
        recs = recommend_figure_type(data, data_type="categorical")
        types = [r["type"] for r in recs]
        assert any("Confusion" in t for t in types)

    def test_many_features_suggests_importance(self):
        data = self.rng.normal(size=(100, 10))
        recs = recommend_figure_type(data, data_type="continuous")
        types = [r["type"] for r in recs]
        assert any("importance" in t.lower() for t in types)

    def test_all_have_code(self):
        data = self.rng.normal(size=(100, 3))
        recs = recommend_figure_type(data, data_type="continuous", comparison="correlation")
        for r in recs:
            assert "code" in r or "formula" in r

    def test_trend_comparison_is_supported(self):
        # "trend" is a documented comparison but used to return no recommendation.
        recs = recommend_figure_type(self.rng.normal(size=100), comparison="trend")
        assert recs and any("Line" in r["type"] for r in recs)
        assert all("code" in r for r in recs)

    def test_accepts_python_lists(self):
        recs = recommend_figure_type([[1.0, 2.0], [3.0, 4.0]])
        assert any("Scatter" in r["type"] for r in recs)


class TestFigureTypeValidation:
    """ana-15: invalid options raise; aliases, prediction plots, CI snippet."""

    def test_invalid_options_raise_with_choices(self):
        data = np.arange(10.0)
        with pytest.raises(ValueError, match="time_series"):
            recommend_figure_type(data, data_type="timeline")
        with pytest.raises(ValueError, match="prediction"):
            recommend_figure_type(data, comparison="ranking")

    @pytest.mark.parametrize("alias", ["time series", "timeseries", "Time-Series"])
    def test_time_series_aliases(self, alias):
        recs = recommend_figure_type(np.arange(100.0), data_type=alias)
        assert any("Line" in r["type"] for r in recs)

    def test_group_alias(self):
        recs = recommend_figure_type(np.arange(100.0), comparison="group")
        assert any("Box" in r["type"] for r in recs)

    def test_prediction_plots(self):
        recs = recommend_figure_type(np.arange(100.0), comparison="prediction")
        types = " ".join(r["type"] for r in recs)
        assert "Parity" in types and "Residuals" in types and "Q-Q" in types

    def test_error_bar_snippet_is_a_confidence_interval(self):
        recs = recommend_figure_type(np.arange(100.0), comparison="groups")
        bar = next(r for r in recs if r["type"].startswith("Bar chart"))
        assert "CI" in bar["type"]
        assert "stds" not in bar["code"] and "1.96" in bar["code"]
