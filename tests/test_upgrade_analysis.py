"""Regression tests for the statistics, evidence, revision, abstract and advisor modules."""

import copy
import json
import warnings
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest

from utils import stats_utils as su
from utils.abstract_generator import clean_sentence, generate_abstract
from utils.claim_evidence import review_claims, review_uploaded_claims, write_result_claims
from utils.data_sources import suggest_sources
from utils.evidence_bundle import build_evidence_zip, verify_evidence_zip
from utils.guidelines import available_journal_keys, load_guideline
from utils.quality_checker import classify_heading, find_placeholders
from utils.research_advisor import recommend_statistical_tests
from utils.revision_tracker import (
    address_comment,
    create_revision,
    generate_response_letter,
    track_changes,
)
from utils.template_system import generate_skeleton, list_templates

ROOT = Path(__file__).resolve().parents[1]
ZERO_VARIANCE = "zero variance: test undefined"
KOREAN_JOURNALS = [
    key
    for key in available_journal_keys()
    if load_guideline(key)["manuscript_structure"].get("abstract_language") == "en"
]


def _claim(text, value, **link):
    link = {"artifact": "a.json", "pointer": "/x", "value": value, **link}
    return {
        "abstract": text,
        "claims": [{"passage": "/abstract", "text": text, "evidence": [link]}],
    }


def _status(paper, value):
    report = review_uploaded_claims(paper, {"a.json": json.dumps({"x": value}).encode()})
    return report["claims"][0]["status"]


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("RMSE of 1.23 MPa.", 4.83),
        ("RMSE of 4.8 MPa.", 4.74),
        ("The C30 mixes failed at 12 MPa.", 30),
        ("The rate was 2.0e-3 per year.", 0.02),
        ("The effect was significant (p < .001).", 0.02),
        ("The accuracy exceeds 90%.", 0.85),
        ("The error was below 5%.", 6.2),
        ("The error does not exceed 5%.", 6.2),
        ("오차는 5% 이하이다.", 6.2),
        ("10개 이상치를 제거하였다.", 14),
        ("The peak load was 47.3 kN.", 45300),
        ("The stress stayed below 50 MPa.", 62),
        ("We tested 12 specimens.", 12000),
        ("The RMSE over 5 folds was 1.23.", 9.1),
        ("The slab carried 2 × 10⁶ cycles.", 3e6),
    ],
)
def test_number_that_contradicts_its_result_needs_attention(text, value):
    assert _status(_claim(text, value), value) == "needs_attention"
    assert _status(_claim(text, value, derived=True), value) == "matched"


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("RMSE of 4.8 MPa.", 4.83),
        ("The accuracy was 93.1%.", 0.9312),
        ("The error fell by 22%.", -21.8),
        ("The error changed by −0.12 MPa.", -0.12),
        ("The database has 1,030 specimens.", 1030),
        ("The rate was 2.0e-3 per year.", 0.002),
        (r"The rate was $2.0 \times 10^{-3}$ per year.", 0.002),
        ("The effect was significant (p < .001).", 3e-7),
        ("The effect was significant (p ≤ 0.001).", 0.0004),
        ("The accuracy exceeds 90%.", 0.93),
        ("The accuracy was over 90%.", 93.1),
        ("The error was below 5%.", 3.2),
        ("The error does not exceed 5%.", 3.2),
        ("오차는 5% 이하이다.", 3.2),
        ("반복은 10회 이상이다.", 12),
        ("The peak load was 45.3 kN.", 45300),
        ("The peak loads were 45.3 and 47.1 kN.", [45300, 47100]),
        ("The peak load stayed below 50 kN.", 45300),
        ("We used 12{,}000 samples.", 12000),
        ("The slab carried 2 × 10⁶ cycles.", 2e6),
        ("The strain rate was 1.5·10^-4 per second.", 1.5e-4),
        ("The slab carried $10^{6}$ cycles.", 1e6),
        ("RMSE는 4.83MPa이다.", 4.83),
        ("The forest was the best of 5 models.", "RF"),
        ("The forest was the best of 5 models.", True),
        ("The error decreased.", 4.83),
    ],
)
def test_printed_result_stays_matched(text, value):
    assert _status(_claim(text, value), value) == "matched"


def test_result_claims_mark_derived_pointers(tmp_path):
    paper = {"abstract": "RMSE fell by 50%."}
    paper["claims"] = write_result_claims(
        paper,
        tmp_path,
        {"a": 2.0, "b": 1.0, "gain": 50.0},
        {"/abstract": ["/a", "/b", "/gain"]},
        derived=("/a", "/b"),
    )
    assert review_claims(paper, tmp_path)["complete_links"]
    assert ["derived" in link for link in paper["claims"][0]["evidence"]] == [True, True, False]


@pytest.mark.parametrize("passage", ["/sections/0/content", "/sections/7/content"])
def test_moved_claim_names_its_new_passage(passage):
    paper = _claim("Scores.", 1)
    paper["claims"][0]["passage"] = passage
    paper["sections"] = [{"heading": "Overview", "content": "New."}]
    review = review_uploaded_claims(paper, {"a.json": b'{"x": 1}'})["claims"][0]
    assert review["issues"] == ["Passage: claim text moved to /abstract; update passage"]
    paper["highlights"] = ["Scores."]
    review = review_uploaded_claims(paper, {"a.json": b'{"x": 1}'})["claims"][0]
    assert "moved" not in review["issues"][0]


@pytest.mark.parametrize(
    "field", ["practical_applications", "research_significance", "novelty_statement"]
)
def test_journal_specific_text_can_carry_claims(field, tmp_path):
    paper = _claim("Scores.", 1)
    paper[field] = paper.pop("abstract")
    paper["claims"][0]["passage"] = f"/{field}"
    (tmp_path / "a.json").write_text('{"x": 1}')
    assert review_claims(paper, tmp_path)["complete_links"]


@pytest.mark.parametrize("change", ["number", "moved", "field"])
def test_evidence_zip_of_an_earlier_release_still_verifies(change):
    paper = _claim("RMSE of 1.23 MPa.", 4.83)
    if change == "moved":
        paper["title"], paper["abstract"] = paper["abstract"], "Rewritten."
    elif change == "field":
        paper["practical_applications"] = paper["abstract"]
        paper["claims"][0]["passage"] = "/practical_applications"
    artifacts = {"a.json": b'{"x": 4.83}'}
    earlier = review_uploaded_claims(paper, artifacts, legacy_rules=True)
    current = review_uploaded_claims(paper, artifacts)
    assert earlier != current
    for report, legacy in ((earlier, True), (current, None)):
        result = verify_evidence_zip(BytesIO(build_evidence_zip(paper, artifacts, report)))
        assert result["reports_match"] == {"evidence.json": True, "evidence.html": True}
        assert result["report"] == report and result.get("legacy_rules") is legacy


@pytest.mark.parametrize("response", ["", "  \n", None])
def test_blank_response_is_rejected(response):
    record = create_revision({"title": "T"}, [{"comment": "Explain X."}])
    with pytest.raises(ValueError, match="response to comment 1 is empty"):
        address_comment(record, 1, response, "Section 2")
    assert record["comments"][0]["status"] == "pending"


def test_major_revision_type_and_unchanged_manuscript():
    comments = [{"comment": "a", "type": "Major revision"}, {"comment": "b", "type": "Minor"}]
    record = create_revision({"title": "T"}, comments)
    assert (record["summary"]["major"], record["summary"]["minor"]) == (1, 1)
    address_comment(record, 1, "We respectfully disagree.", " ")
    letter = generate_response_letter(record)
    assert "Changes made:\n  No change to the manuscript." in letter


def test_renamed_headings_are_counted_as_changes():
    before = {
        "sections": [
            {
                "heading": "Methods",
                "content": "",
                "subsections": [{"heading": "Old", "content": ""}],
            }
        ]
    }
    after = copy.deepcopy(before)
    after["sections"][0]["subsections"][0]["heading"] = "New"
    diff = track_changes(before, after)
    assert (diff["added_words"], diff["removed_words"]) == (1, 1)
    assert diff["sections_changed"] == ["Methods"] and diff["similarity"] < 1
    after["sections"][0]["heading"] = "Approach"
    assert track_changes(before, after)["added_words"] == 2


def test_apa_text_puts_each_interval_after_its_own_number():
    rng = np.random.default_rng(1)
    res = su.compare_groups(rng.normal(0, 100, 12), rng.normal(50, 100, 12), test="welch")
    low, high = res["ci"]
    effect = res["effect_size"]
    g_low, g_high = effect["ci"]
    assert su.format_apa(res).endswith(
        f"difference = {res['estimate']:.2f}, 95% CI [{low:.2f}, {high:.2f}], "
        f"g = {effect['value']:.2f}, 95% CI [{g_low:.2f}, {g_high:.2f}]"
    )
    corrected = su.corrected_resampled_ttest(rng.normal(size=10), n_folds=10)
    assert "difference" not in su.format_apa(corrected)


def test_bootstrap_label_names_a_mean_only_for_the_mean():
    data = np.arange(10.0)
    assert su.format_apa(su.bootstrap_ci(data)).startswith("M = 4.50")
    assert su.format_apa(su.bootstrap_ci(data, np.median)).startswith("estimate = 4.50")


STEPS = np.arange(6) * 0.1
FOLDS = np.arange(10) * 0.1


@pytest.mark.parametrize(
    "run",
    [
        lambda: su.compare_groups(STEPS + 0.3, STEPS, test="paired_t"),
        lambda: su.compare_groups(np.full(6, 0.3), np.full(6, 0.1), test="t"),
        lambda: su.compare_groups(np.full(6, 0.3), np.full(6, 0.1), test="welch"),
        lambda: su.compare_groups(
            np.full(6, 0.3), np.full(6, 0.1), np.full(6, 0.2), test="anova", posthoc=False
        ),
        lambda: su.repeated_measures_anova(np.column_stack([STEPS, STEPS + 0.3, STEPS + 0.7])),
        lambda: su.corrected_resampled_ttest(FOLDS + 0.2, FOLDS, n_folds=10),
        lambda: su.corrected_resampled_ttest(np.full(10, 0.2), n_folds=10),
        lambda: su.paired_5x2cv_ttest(FOLDS + 0.2, FOLDS),
        lambda: su.paired_5x2cv_ttest(FOLDS + 0.2, FOLDS, method="f"),
    ],
)
def test_constant_difference_has_no_test_statistic(run):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = run()
    assert res["statistic"] is None and res["p_value"] is None
    assert ZERO_VARIANCE in res["notes"]
    assert "p = n/a" in su.format_apa(res)
    json.dumps(res, allow_nan=False)


def test_rounding_residue_is_not_an_effect_size():
    assert su.cohens_d(STEPS + 0.3, STEPS, paired=True)["value"] is None
    assert su.hedges_g(np.full(6, 0.3), np.full(6, 0.1))["value"] is None
    assert su.cohens_d(np.full(6, 0.3), mu=0.1)["value"] is None
    small = 1e-9 * np.arange(6)
    assert su.cohens_d(small, small[::-1])["value"] == pytest.approx(0, abs=1e-9)
    assert su.cohens_d(small + 1e-9)["value"] is not None
    same = su.corrected_resampled_ttest(FOLDS, FOLDS, n_folds=10)
    assert (same["statistic"], same["p_value"]) == (0.0, 1.0)


def test_5x2cv_rejects_transposed_scores():
    scores = np.random.default_rng(1).normal(size=(5, 2))
    assert su.paired_5x2cv_ttest(scores) == su.paired_5x2cv_ttest(scores.ravel())
    with pytest.raises(ValueError, match=r"\(5, 2\)"):
        su.paired_5x2cv_ttest(scores.T)


@pytest.mark.parametrize(
    ("sentence", "expected"),
    [
        ("According to Fig. 4, the model achieved 93.1%.", "The model achieved 93.1%."),
        ("In Table 2, RF achieved 95.1%.", "RF achieved 95.1%."),
        ("From Figs. 4, 5 and 6, RF achieved 95.1%.", "RF achieved 95.1%."),
        ("In Table 2 RF achieved 95.1%, while MLP reached 90%.", ""),
        (r"The loss in \eqref{eq:x} was used.", ""),
        ("It trained **all** *seven* models.", "It trained all seven models."),
        ("The ratio $p^{*}$ exceeds $q^{*}$.", "The ratio $p^{*}$ exceeds $q^{*}$."),
    ],
)
def test_clean_sentence_keeps_results_and_drops_references(sentence, expected):
    assert clean_sentence(sentence) == expected


def test_korean_abstract_has_no_dangling_lead_in():
    source = ROOT / "examples" / "demo_ksce_kr" / "paper" / "paper_content.json"
    abstract = generate_abstract(json.loads(source.read_text(encoding="utf-8")), max_words=200)
    assert abstract and "이러한 공백" not in abstract and "다음과 같다." not in abstract


@pytest.mark.parametrize("journal", KOREAN_JOURNALS)
def test_korean_journal_skeleton_is_bilingual(journal):
    limit = load_guideline(journal)["manuscript_structure"]["abstract_word_limit"]
    for template in list_templates():
        skeleton = generate_skeleton(template["key"], "x", journal)
        fields = {"title_en", "authors_en", "abstract_en", "keywords_en"}
        assert fields <= set(find_placeholders(skeleton)) and skeleton["language"] == "ko"
        assert f"max {limit} words" in skeleton["abstract_en"]
        headings = [section["heading"] for section in skeleton["sections"]]
        assert not any(heading.isascii() for heading in headings)
        assert classify_heading(headings[0]) == ["introduction"]
        assert classify_heading(headings[-1]) == ["conclusions"]


@pytest.mark.parametrize("sample", ["normal", "exponential"])
def test_correlation_brings_no_one_sample_effect_size(sample):
    rng = np.random.default_rng(1)
    x = getattr(rng, sample)(size=40)
    recommended = recommend_statistical_tests(x, y=x + rng.normal(size=40))
    assert [r["test"] for r in recommended[1:]] in (["Pearson r"], ["Spearman rho"])
    assert "correlation itself" in recommended[-1]["effect_size"]["name"]


def test_paired_columns_without_groups_are_rejected():
    columns = np.random.default_rng(1).normal(size=(20, 2))
    for option in ({"paired": True}, {"design": "paired"}):
        with pytest.raises(ValueError, match="needs groups"):
            recommend_statistical_tests(columns, **option)


def test_korean_topic_explains_the_english_keywords():
    with pytest.warns(UserWarning, match="English keywords"):
        assert suggest_sources("콘크리트 압축강도 예측") == []
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert suggest_sources("concrete compressive strength 예측")
        assert suggest_sources("unrelated topic") == []
