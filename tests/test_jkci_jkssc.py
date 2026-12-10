"""한국콘크리트학회 논문집 (jkci) and 한국강구조학회 논문집 (jkssc).

The guideline values come from the journals' official rules (see
guidelines/SOURCES.md); these tests pin what PaperFactory does with them.
"""

import pytest
from _paper_fixtures import passing_paper

from utils.citation_check import check_citations
from utils.guidelines import load_guideline, resolve_journal_key
from utils.quality_checker import check_paper, journal_requirements
from utils.reference_model import parse_reference
from utils.reference_styles import format_references, render, style_for_journal
from utils.reference_utils import validate_references

CROSSREF_ARTICLE = (
    'Kim, S., and Lee, J. (2020). "Seismic fragility of RC frames." Engineering Structures, '
    "210, 110371, https://doi.org/10.1016/j.engstruct.2020.110371"
)


class TestKeys:
    @pytest.mark.parametrize(
        "alias,key", [("kci", "jkci"), ("KSSC", "jkssc"), ("kjoss", "jkssc"), ("JKCI", "jkci")]
    )
    def test_aliases(self, alias, key):
        assert resolve_journal_key(alias) == key

    def test_both_are_korean_with_english_abstracts(self):
        for key in ("jkci", "jkssc"):
            ms = load_guideline(key)["manuscript_structure"]
            assert ms["abstract_language"] == "en"
            assert ms["min_body_words"] == 2500
            assert "references" in ms["english_elements"]


class TestJkciReferences:
    def test_journal_article_layout(self):
        text = render(CROSSREF_ARTICLE, "jkci")
        assert text == (
            "Kim, S., and Lee, J. (2020) Seismic fragility of RC frames. Engineering Structures "
            "210, 110371. https://doi.org/10.1016/j.engstruct.2020.110371"
        )

    def test_journal_name_is_italic(self):
        marked = format_references([CROSSREF_ARTICLE], "jkci", markup=True)[0]
        assert "*Engineering Structures*" in marked

    def test_korean_work_ends_with_in_korean(self):
        ref = parse_reference(
            "Kim, T. H. (2016) Title of a Korean Paper. Journal of the Korea Concrete Institute "
            "28(1), 75-84. (In Korean)"
        )
        assert ref.language == "Korean" and ref.volume == "28" and ref.issue == "1"
        assert render(ref, "jkci").endswith("75-84. (In Korean)")

    def test_list_is_alphabetical(self):
        refs = [
            CROSSREF_ARTICLE,
            "Ahn, B. (2019) Another Title. Cement and Concrete Research 120, 1-10.",
        ]
        out = format_references(refs, "jkci")
        assert out[0].startswith("Ahn, B.") and out[1].startswith("Kim, S.")

    def test_standard_and_book(self):
        std = parse_reference(
            "ACI Committee 209 (2008) Guide for Modeling and Calculating Shrinkage and Creep in "
            "Hardened Concrete (ACI 209.2R-08) Farmington Hills, MI: American Concrete Institute."
        )
        assert std.type == "standard" and std.number == "ACI 209.2R-08"
        assert std.place == "Farmington Hills, MI"
        book = parse_reference(
            "[2] A.M. Neville, Properties of Concrete, fifth ed., Pearson, Harlow, 2011."
        )
        assert render(book, "jkci") == (
            "Neville, A. M. (2011) Properties of Concrete. 5th edition. Harlow: Pearson."
        )

    def test_author_date_citations_without_comma(self):
        paper = {
            "sections": [
                {
                    "heading": "1. 서 론",
                    "content": "선행 연구 (Kim and Lee 2020)와 Ahn(2019) 그리고 "
                    "(Kim and Lee 2020; Ahn 2019).",
                }
            ],
            "references": format_references(
                [
                    CROSSREF_ARTICLE,
                    "Ahn, B. (2019) Another Title. Cement and Concrete Research 120, 1-10.",
                ],
                "jkci",
            ),
        }
        result = check_citations(paper, "jkci")
        assert result["ok"], result["issues"]


class TestJksscReferences:
    def test_journal_article_layout(self):
        text = render(CROSSREF_ARTICLE, "jkssc", 3)
        assert text == (
            "[3] Kim, S., and Lee, J. (2020) Seismic fragility of RC frames, Engineering "
            "Structures, Vol.210, 110371, https://doi.org/10.1016/j.engstruct.2020.110371."
        )

    def test_society_is_kept_and_language_last(self):
        ref = parse_reference(
            "[1] Ga, N.D., Lee, G.J., and Cho, A.R. (1996) Composite Behaviors of Shear Studs, "
            "Journal of Korean Society of Steel Construction, KSSC, Vol.11, No.1, pp.111-120 "
            "(in Korean)."
        )
        assert (ref.type, ref.publisher, ref.volume, ref.issue, ref.pages) == (
            "article",
            "KSSC",
            "11",
            "1",
            "111-120",
        )
        assert ref.container == "Journal of Korean Society of Steel Construction"

    def test_report_and_thesis(self):
        report = parse_reference(
            "Ga, N.D. et al. (1999) Composite Behaviors of Shear Studs: The Final Report, "
            "Research Report No. KSSC-01, KSSC, Korea (in Korean)."
        )
        assert report.type == "report" and report.et_al and report.number.endswith("KSSC-01")
        thesis = parse_reference(
            "Ga, N.D. (2002) Composite Behaviors of Shear Studs, Ph.D. Dissertation, "
            "University of Steel Structures, Korea (in Korean)."
        )
        assert (thesis.type, thesis.note, thesis.publisher, thesis.place) == (
            "thesis",
            "Ph.D. Dissertation",
            "University of Steel Structures",
            "Korea",
        )

    def test_numbered_in_order_of_citation(self):
        assert style_for_journal("jkssc").numbered
        refs = [
            CROSSREF_ARTICLE,
            "Ahn, B. (2019) Another Title. Cement and Concrete Research 120, 1-10.",
        ]
        out = format_references(refs, "jkssc")
        assert out[0].startswith("[1] Kim, S.") and out[1].startswith("[2] Ahn, B.")

    def test_validator_accepts_the_rendered_list(self):
        refs = format_references([CROSSREF_ARTICLE], "jkssc")
        assert validate_references(refs, load_guideline("jkssc")) == []


class TestGates:
    def test_jkssc_abstract_is_less_than_100_words(self, figs):
        paper = passing_paper("jkssc")
        paper["abstract"] = " ".join(["word"] * 99)
        assert check_paper(paper, "jkssc", figures=figs[:7])["passed"]
        paper["abstract"] = " ".join(["word"] * 100)
        result = check_paper(paper, "jkssc", figures=figs[:7])
        assert "abstract_word_count" in result["critical_failures"]

    def test_jkssc_keywords_five_to_ten(self, figs):
        paper = passing_paper("jkssc")
        paper["keywords"] = "a; b; c; d"
        result = check_paper(paper, "jkssc", figures=figs[:7])
        assert not next(c for c in result["checks"] if c["name"] == "keywords")["passed"]

    def test_competing_interests_only_for_jkci(self):
        assert journal_requirements(load_guideline("jkci"))["competing_interests"]
        assert not journal_requirements(load_guideline("jkssc"))["competing_interests"]

    def test_english_abstract_is_checked_for_korean_manuscripts(self, figs):
        paper = passing_paper("jkssc")
        paper.update(
            title="강구조 보의 내화 거동",
            abstract="한국어 초록 " * 120,
            abstract_en=" ".join(["word"] * 90),
            title_en="Fire Behaviour of Steel Beams",
        )
        result = check_paper(paper, "jkssc", figures=figs[:7])
        check = next(c for c in result["checks"] if c["name"] == "abstract_word_count")
        assert check["passed"] and check["value"] == 90

    @pytest.mark.parametrize("key,label", [("jkci", "Fig. {n} "), ("jkssc", "Fig. {n}. ")])
    def test_caption_styles(self, key, label):
        style = load_guideline(key)["figures_tables"]["figure_caption_style"]
        assert style.startswith(label)
