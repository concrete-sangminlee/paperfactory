"""Tests for utils.stats_utils (Step 4 statistics)."""

import json
import math

import numpy as np
import pytest
from scipy import stats

from utils import stats_utils as su


def _json_ok(result):
    json.dumps(result, allow_nan=False)
    return result


def _cv_scores(rng, n=60, n_folds=10, n_repeats=10):
    """Per-fold MSE of two equally good 1-feature linear models (H0 is true).

    y = x1 + x2 + noise; model A regresses y on x1, model B on x2.  The models
    are exchangeable, so their expected generalisation errors are equal.
    """
    x = rng.normal(size=(n, 2))
    y = x[:, 0] + x[:, 1] + rng.normal(size=n)
    xa = np.column_stack([np.ones(n), x[:, 0]])
    xb = np.column_stack([np.ones(n), x[:, 1]])
    a, b = [], []
    for _ in range(n_repeats):
        folds = np.array_split(rng.permutation(n), n_folds)
        for test in folds:
            train = np.setdiff1d(np.arange(n), test)
            for design, out in ((xa, a), (xb, b)):
                coef = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
                out.append(np.mean((y[test] - design[test] @ coef) ** 2))
    return np.array(a), np.array(b)


class TestCorrectedResampledTTest:
    def test_formula(self):
        rng = np.random.default_rng(3)
        a, b = rng.normal(1, 0.1, 10), rng.normal(0.9, 0.1, 10)
        res = _json_ok(su.corrected_resampled_ttest(a, b, n_folds=10))
        d = a - b
        se = math.sqrt((1 / 10 + 1 / 9) * d.var(ddof=1))
        assert res["statistic"] == pytest.approx(d.mean() / se)
        assert res["df"] == 9
        assert res["p_value"] == pytest.approx(2 * stats.t.sf(abs(d.mean() / se), 9))
        q = stats.t.ppf(0.975, 9)
        assert res["ci"] == pytest.approx([d.mean() - q * se, d.mean() + q * se])
        assert res["effect_size"]["name"] == "mean difference"
        # The corrected test is always more conservative than the naive paired t-test.
        assert res["p_value"] > stats.ttest_rel(a, b).pvalue

    def test_ratio_sources_agree(self):
        d = np.random.default_rng(0).normal(0.01, 0.02, 50)
        r1 = su.corrected_resampled_ttest(d, n_folds=5, n_repeats=10)
        r2 = su.corrected_resampled_ttest(d, n_train=80, n_test=20)
        r3 = su.corrected_resampled_ttest(d, test_train_ratio=0.25)
        assert r1["statistic"] == pytest.approx(r2["statistic"]) == r3["statistic"]

    def test_requires_ratio_and_matching_fold_count(self):
        d = np.arange(10.0)
        with pytest.raises(ValueError, match="n_folds"):
            su.corrected_resampled_ttest(d)
        with pytest.raises(ValueError, match="n_folds \\* n_repeats"):
            su.corrected_resampled_ttest(d, n_folds=5, n_repeats=3)

    def test_type_i_error_is_controlled_where_naive_test_is_not(self):
        # 200 null datasets, 10x10-fold CV.  The naive paired t-test on the 100
        # fold scores rejects a true H0 far above 5%; the corrected test does not.
        rng = np.random.default_rng(2026)
        naive = corrected = 0
        n_sim = 200
        for _ in range(n_sim):
            a, b = _cv_scores(rng)
            naive += stats.ttest_rel(a, b).pvalue < 0.05
            corrected += (
                su.corrected_resampled_ttest(a, b, n_folds=10, n_repeats=10)["p_value"] < 0.05
            )
        assert corrected / n_sim < 0.10
        assert naive / n_sim > 0.25
        assert naive > 3 * corrected


class TestFiveByTwoCV:
    def test_dietterich_t(self):
        d = np.array([[0.02, 0.01], [0.03, -0.01], [0.0, 0.02], [0.01, 0.01], [0.02, 0.0]])
        res = _json_ok(su.paired_5x2cv_ttest(d))
        s2 = ((d - d.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
        t = d[0, 0] / math.sqrt(s2.mean())
        assert res["statistic"] == pytest.approx(t)
        assert res["df"] == 5
        assert res["p_value"] == pytest.approx(2 * stats.t.sf(abs(t), 5))

    def test_combined_f_and_flat_input(self):
        a = np.linspace(0.8, 0.9, 10)
        b = a - np.array([0.02, 0.01, 0.03, -0.01, 0.0, 0.02, 0.01, 0.01, 0.02, 0.0])
        res = su.paired_5x2cv_ttest(a, b, method="f")
        d = (a - b).reshape(5, 2)
        s2 = ((d - d.mean(axis=1, keepdims=True)) ** 2).sum()
        assert res["statistic"] == pytest.approx((d**2).sum() / (2 * s2))
        assert res["df"] == [10, 5]

    def test_wrong_size(self):
        with pytest.raises(ValueError, match="10 scores"):
            su.paired_5x2cv_ttest(np.ones(8))


class TestMcNemar:
    def test_exact_from_predictions(self):
        y = np.array([1] * 20)
        pa = np.array([1] * 15 + [0] * 5)
        pb = np.array([1] * 5 + [0] * 15)
        res = _json_ok(su.mcnemar_test(y, pa, pb))
        assert (res["b"], res["c"]) == (10, 0)
        assert res["method"] == "mcnemar_exact"
        assert res["p_value"] == pytest.approx(2 * 0.5**10)

    def test_chi_square_with_continuity(self):
        res = su.mcnemar_test(b=40, c=20)
        assert res["statistic"] == pytest.approx((20 - 1) ** 2 / 60)
        assert res["p_value"] == pytest.approx(stats.chi2.sf(361 / 60, 1))
        assert res["effect_size"]["value"] == pytest.approx(2.0)
        assert su.format_apa(res).startswith("χ²(1) = 6.02, p = .014")

    def test_no_discordant_pairs(self):
        assert su.mcnemar_test(b=0, c=0)["p_value"] == 1.0


class TestBootstrap:
    def test_reproducible_with_seed(self):
        x = np.random.default_rng(1).exponential(size=40)
        assert su.bootstrap_ci(x)["ci"] == su.bootstrap_ci(x)["ci"]
        assert su.bootstrap_ci(x, seed=1)["ci"] != su.bootstrap_ci(x, seed=2)["ci"]

    @pytest.mark.parametrize("method", ["percentile", "bca"])
    def test_matches_scipy(self, method):
        x = np.random.default_rng(5).exponential(size=50)
        ours = su.bootstrap_ci(x, n_resamples=4000, method=method)["ci"]
        ref = stats.bootstrap(
            (x,),
            np.mean,
            n_resamples=4000,
            method="BCa" if method == "bca" else method,
            random_state=np.random.default_rng(0),
        ).confidence_interval
        assert ours[0] == pytest.approx(ref.low, abs=0.04)
        assert ours[1] == pytest.approx(ref.high, abs=0.04)

    def test_joint_resampling_metric(self):
        rng = np.random.default_rng(2)
        yt = rng.normal(size=80)
        yp = yt + rng.normal(0, 0.5, 80)
        res = _json_ok(
            su.bootstrap_ci((yt, yp), lambda a, b: np.sqrt(np.mean((a - b) ** 2)), method="bca")
        )
        assert res["ci"][0] < res["estimate"] < res["ci"][1]
        assert 0.3 < res["estimate"] < 0.7

    def test_cluster_bootstrap_is_wider_for_clustered_data(self):
        rng = np.random.default_rng(4)
        cluster = np.repeat(np.arange(10), 20)
        x = rng.normal(size=10)[cluster] + rng.normal(0, 0.1, 200)
        naive = su.bootstrap_ci(x, method="percentile")["ci"]
        clus = su.bootstrap_ci(x, method="percentile", groups=cluster)["ci"]
        assert clus[1] - clus[0] > 2 * (naive[1] - naive[0])

    def test_format(self):
        res = su.bootstrap_ci(np.arange(10.0))
        assert su.format_apa(res).startswith("M = 4.50, 95% CI [")


class TestEffectSizes:
    def test_cohens_d_and_hedges_g(self):
        x, y = np.array([5.0, 6, 7, 8, 9]), np.array([3.0, 4, 5, 6, 7])
        d = su.cohens_d(x, y)
        assert d["value"] == pytest.approx(2 / np.std(x, ddof=1))
        g = su.hedges_g(x, y)
        assert g["value"] == pytest.approx(d["value"] * (1 - 3 / (4 * 10 - 9)))
        assert d["ci"][0] < d["value"] < d["ci"][1]

    def test_paired_d_z(self):
        x = np.array([1.0, 2, 3, 4, 5])
        y = x - np.array([0.5, 1.0, 0.2, 0.8, 0.5])
        diff = x - y
        res = su.cohens_d(x, y, paired=True)
        assert res["symbol"] == "d_z"
        assert res["value"] == pytest.approx(diff.mean() / diff.std(ddof=1))

    def test_cliffs_delta_brute_force(self):
        rng = np.random.default_rng(0)
        x, y = rng.integers(0, 5, 30).astype(float), rng.integers(1, 6, 25).astype(float)
        brute = (np.sign(np.subtract.outer(x, y))).mean()
        assert su.cliffs_delta(x, y)["value"] == pytest.approx(brute)
        assert su.rank_biserial(x, y, paired=False)["value"] == pytest.approx(brute)

    def test_matched_pairs_rank_biserial(self):
        d = np.array([1.0, 2.0, -3.0, 4.0, 0.0])
        # ranks of |d| without the zero: 1, 2, 3, 4 -> R+ = 7, R- = 3
        assert su.rank_biserial(d)["value"] == pytest.approx((7 - 3) / 10)

    def test_anova_and_kruskal_effect_sizes(self):
        g = [np.array([1.0, 2, 3]), np.array([2.0, 3, 4]), np.array([5.0, 6, 7])]
        allv = np.concatenate(g)
        ss_b = sum(3 * (x.mean() - allv.mean()) ** 2 for x in g)
        ss_t = ((allv - allv.mean()) ** 2).sum()
        assert su.eta_squared(*g)["value"] == pytest.approx(ss_b / ss_t)
        ms_w = (ss_t - ss_b) / 6
        assert su.epsilon_squared(*g)["value"] == pytest.approx((ss_b - 2 * ms_w) / ss_t)
        h = stats.kruskal(*g).statistic
        assert su.epsilon_squared(*g, rank=True)["value"] == pytest.approx(h / 8)

    def test_kendalls_w_perfect_agreement(self):
        data = np.array([[1.0, 2, 3], [2.0, 3, 4], [0.0, 1, 5], [3.0, 4, 9]])
        assert su.kendalls_w(data)["value"] == pytest.approx(1.0)


class TestPAdjust:
    def test_holm_and_bonferroni(self):
        p = [0.01, 0.04, 0.03, 0.2]
        assert su.p_adjust(p) == pytest.approx([0.04, 0.09, 0.09, 0.2])
        assert su.p_adjust(p, "bonferroni") == pytest.approx([0.04, 0.16, 0.12, 0.8])

    def test_bh_matches_scipy(self):
        p = np.random.default_rng(1).uniform(size=20) ** 2
        assert su.p_adjust(p, "bh") == pytest.approx(stats.false_discovery_control(p, method="bh"))

    def test_none_is_preserved_and_bad_values_rejected(self):
        assert su.p_adjust([0.01, None, 0.02]) == pytest.approx([0.02, None, 0.02])
        with pytest.raises(ValueError):
            su.p_adjust([1.5])
        with pytest.raises(ValueError):
            su.p_adjust([0.1], "sidak")


class TestCompareGroups:
    def setup_method(self):
        rng = np.random.default_rng(11)
        self.a = rng.normal(10, 1, 12)
        self.b = rng.normal(11, 2, 12)
        self.c = rng.normal(13, 3, 12)

    @pytest.mark.parametrize(
        "test,effect",
        [
            ("paired_t", "d_z"),
            ("wilcoxon", "r_rb"),
            ("t", "g"),
            ("welch", "g"),
            ("mannwhitney", "delta"),
        ],
    )
    def test_two_group_effect_sizes_match_test(self, test, effect):
        res = _json_ok(su.compare_groups(self.a, self.b, test=test))
        assert res["effect_size"]["symbol"] == effect
        assert 0 <= res["p_value"] <= 1

    def test_p_values_match_scipy(self):
        assert su.compare_groups(self.a, self.b, test="welch")["p_value"] == pytest.approx(
            stats.ttest_ind(self.a, self.b, equal_var=False).pvalue
        )
        assert su.compare_groups(self.a, self.b, test="paired_t")["p_value"] == pytest.approx(
            stats.ttest_rel(self.a, self.b).pvalue
        )
        res = su.compare_groups(self.a, self.b, self.c, test="kruskal")
        assert res["p_value"] == pytest.approx(stats.kruskal(self.a, self.b, self.c).pvalue)

    def test_welch_anova_two_groups_equals_welch_t_squared(self):
        res = su.welch_anova(self.a, self.b)
        t = stats.ttest_ind(self.a, self.b, equal_var=False)
        assert res["statistic"] == pytest.approx(t.statistic**2)
        assert res["p_value"] == pytest.approx(t.pvalue)

    def test_rm_anova_two_conditions_equals_paired_t_squared(self):
        res = su.repeated_measures_anova(np.column_stack([self.a, self.b]))
        t = stats.ttest_rel(self.a, self.b)
        assert res["statistic"] == pytest.approx(t.statistic**2)
        assert res["p_value"] == pytest.approx(t.pvalue)
        assert res["gg_epsilon"] == pytest.approx(1.0)

    @pytest.mark.parametrize("test", ["anova", "welch_anova", "kruskal", "rm_anova", "friedman"])
    def test_omnibus_tests_have_holm_or_tukey_posthoc(self, test):
        res = _json_ok(su.compare_groups(self.a, self.b, self.c, test=test, labels=list("ABC")))
        assert len(res["posthoc"]) == 3
        assert {(r["a"], r["b"]) for r in res["posthoc"]} == {("A", "B"), ("A", "C"), ("B", "C")}
        assert all(0 <= r["p_adjusted"] <= 1 for r in res["posthoc"])
        if test != "anova":
            assert all(r["p_adjusted"] >= r["p_value"] for r in res["posthoc"])

    def test_friedman_over_units(self):
        rng = np.random.default_rng(0)
        base = rng.normal(size=(12, 1))
        data = base + np.array([0.0, 0.5, 1.0]) + rng.normal(0, 0.1, (12, 3))
        res = su.friedman_test(data, ["RF", "XGB", "MLP"])
        assert res["p_value"] == pytest.approx(stats.friedmanchisquare(*data.T).pvalue)
        assert res["effect_size"]["symbol"] == "W"
        assert res["mean_ranks"]["MLP"] == pytest.approx(3.0)
        assert "holm" in res["posthoc_method"]

    def test_input_validation(self):
        with pytest.raises(ValueError, match="test must be"):
            su.compare_groups(self.a, self.b, test="ttest")
        with pytest.raises(ValueError, match="exactly 2"):
            su.compare_groups(self.a, self.b, self.c, test="t")
        with pytest.raises(ValueError, match="equal length"):
            su.compare_groups(self.a, self.b[:5], test="paired_t")
        with pytest.raises(ValueError, match="NaN"):
            su.compare_groups([1.0, np.nan, 2], [1.0, 2, 3], test="t")


class TestFormatApa:
    def test_t_test_fragment(self):
        res = {
            "statistic": 2.3141,
            "statistic_name": "t",
            "df": 9,
            "p_value": 0.0459,
            "effect_size": {"symbol": "d", "value": 0.7312},
            "ci": [0.0112, 0.1234],
            "confidence": 0.95,
        }
        assert su.format_apa(res) == "t(9) = 2.31, p = .046, d = 0.73, 95% CI [0.01, 0.12]"

    def test_small_p_and_fractional_df(self):
        res = su.compare_groups(np.arange(10.0), np.arange(10.0) + 20, test="welch")
        text = su.format_apa(res)
        assert "p < .001" in text and text.startswith("t(18)")
        res = su.welch_anova(np.array([1.0, 2, 3, 4]), np.array([2.0, 4, 6, 9]), np.arange(5.0))
        assert su.format_apa(res).startswith("F(2, ")
        assert "." in su.format_apa(res).split(",")[1]
