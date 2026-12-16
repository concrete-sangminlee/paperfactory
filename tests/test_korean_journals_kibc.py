"""한국건축시공학회지 (jkibc) and 한국방재학회논문집 (jkosham).

The guideline values come from the journals' official rules and their 2026 papers
(see guidelines/SOURCES.md); these tests pin what PaperFactory does with them.
"""

import pytest
from _paper_fixtures import passing_paper
from test_reference_verifier import FakeCrossref

from utils.guidelines import load_guideline, resolve_journal_key
from utils.quality_checker import check_paper, journal_requirements
from utils.reference_model import parse_reference
from utils.reference_styles import format_references, render
from utils.reference_verifier import reference_from_doi

ARTICLE = (
    'Kim, S., and Lee, J. (2020). "Seismic fragility of RC frames." Engineering Structures, '
    "210(3), 110371, https://doi.org/10.1016/j.engstruct.2020.110371"
)
PAGED = (
    'Park, H., Choi, J., and Lee, K. (2019). "Bond of FRP sheets." Construction and Building '
    "Materials, 200, 115-127."
)


class TestGuideline:
    def test_alias_and_gates(self):
        assert resolve_journal_key("KIBC") == "jkibc"
        ms = load_guideline("jkibc")["manuscript_structure"]
        assert (ms["abstract_word_limit"], ms["abstract_language"]) == (200, "en")
        assert (ms["min_body_words"], ms["keywords_count"]) == (2500, "3-5")

    def test_ai_disclosure_before_the_references(self):
        ai = journal_requirements(load_guideline("jkibc"))["ai_declaration"]
        assert ai["required"] and "Use of Generative AI" in ai["where"]
        assert not ai["artwork_forbidden"]

    def test_english_abstract_limit(self, figs):
        paper = passing_paper("jkibc")
        paper["abstract"] = " ".join(["word"] * 200)
        assert check_paper(paper, "jkibc", figures=figs[:7])["passed"]
        paper["abstract"] = " ".join(["word"] * 201)
        result = check_paper(paper, "jkibc", figures=figs[:7])
        assert "abstract_word_count" in result["critical_failures"]


class TestRenderer:
    def test_full_journal_name_and_abbreviated_pages(self):
        assert render(PAGED, "jkibc") == (
            "1. Park H, Choi J, Lee K. Bond of FRP sheets. Construction and Building Materials. "
            "2019;200:115-27."
        )

    def test_abbreviated_journal_is_expanded(self):
        ref = parse_reference(ARTICLE)
        ref.container, ref.month = "Eng. Struct.", "Mar"
        assert render(ref, "jkibc") == (
            "1. Kim S, Lee J. Seismic fragility of RC frames. Engineering Structures. "
            "2020 Mar;210(3):110371. https://doi.org/10.1016/j.engstruct.2020.110371"
        )

    def test_all_authors_are_listed(self):
        names = ", ".join(f"Author{c}, {c}." for c in "ABCDEFGH")
        ref = parse_reference(f'{names} (2021). "Title." Structures, 30, 1-9.')
        text = render(ref, "jkibc")
        assert "AuthorH H" in text and "et al" not in text

    def test_hyphenated_given_names_lose_the_hyphen(self):
        ref = parse_reference(PAGED)
        ref.authors[0].given = "Jea-Hyung"
        assert render(ref, "jkibc").startswith("1. Park JH, Choi J")
        assert render(ref, "nlm").startswith("1. Park JH, Choi J")

    def test_standard_with_number_first(self):
        text = (
            "10. KS F 2527. Aggregates for concrete. Eumseong (Korea): Korean Agency for "
            "Technology and Standards; 2024. 137 p."
        )
        ref = parse_reference(text)
        assert (ref.type, ref.number, ref.title, ref.extent) == (
            "standard", "KS F 2527", "Aggregates for concrete", "137 pp.",
        )  # fmt: skip
        assert render(ref, "jkibc", number=10) == text

    def test_book_year_has_no_copyright_mark(self):
        text = "12. Komatsubara A. Human error. 2nd ed. Seoul (Korea): Sejinsa; 2016. 168 p."
        assert render(text, "jkibc", number=12) == text
        assert "Sejinsa; c2016. 168 p." in render(text, "nlm")

    def test_doctoral_dissertation_label(self):
        text = (
            "5. Lee JW. Evaluation of concrete using ferronickel slag aggregate [doctoral "
            "dissertation]. [Seoul (Korea)]: Hanyang University; 2024. 107 p."
        )
        assert parse_reference(text).type == "thesis"
        assert render(text, "jkibc", number=5) == text
        assert "[dissertation]" in render(text, "nlm")

    def test_list_in_citation_order(self):
        refs = format_references([PAGED, ARTICLE], "jkibc")
        assert refs[0].startswith("1. Park H") and refs[1].startswith("2. Kim S")


class TestKistiDoi:
    DOI = "10.5345/JKIBC.2026.26.5.495"
    CSL = {
        "type": "article-journal",
        "DOI": DOI,
        "title": "A Study on the Basic Properties of Zinc Slag Aggregate",
        "author": [{"family": "Lee", "given": "Jea-Hyung"}, {"family": "Ra", "given": "Jeong-Min"}],
        "issued": {"date-parts": [[2026, 10, 20]]},
        "container-title": "Journal of the Korea Institute of Building Construction",
        "volume": "26",
        "issue": "5",
        "page": "495-505",
    }

    def test_ref_from_doi_keeps_the_month(self):
        fake = FakeCrossref(handles=[self.DOI], csl={self.DOI: self.CSL})
        assert reference_from_doi(self.DOI, style="jkibc", index=1, fetch=fake) == (
            "1. Lee JH, Ra JM. A Study on the Basic Properties of Zinc Slag Aggregate. Journal "
            "of the Korea Institute of Building Construction. 2026 Oct;26(5):495-505. "
            "https://doi.org/10.5345/JKIBC.2026.26.5.495"
        )


class TestKosham:
    def test_alias_and_gates(self):
        assert resolve_journal_key("KOSHAM") == "jkosham"
        ms = load_guideline("jkosham")["manuscript_structure"]
        assert (ms["abstract_word_limit"], ms["keywords_count"]) == (300, "3-5")
        assert ms["min_body_words"] == 2500

    def test_article_without_quotes(self):
        assert render(PAGED, "jkosham") == (
            "Park, H., Choi, J., and Lee, K. (2019). Bond of FRP sheets. Construction and "
            "Building Materials, Vol. 200, pp. 115-127."
        )
        assert '"Bond of FRP sheets."' in render(PAGED, "ksce_kr")

    def test_bare_article_number(self):
        text = render(ARTICLE, "jkosham")
        assert "Engineering Structures, Vol. 210, No. 3, 110371" in text
        assert "Article No." not in text

    def test_korean_work_and_thesis(self):
        ref = parse_reference(PAGED)
        ref.language = "Korean"
        assert render(ref, "jkosham").endswith("pp. 115-127 (in Korean).")
        thesis = (
            "Beltaos, S. (1974). Turbulent impinging jets. Ph.D. dissertation, University of "
            "Alberta, Edmonton, Alberta, Canada."
        )
        assert parse_reference(thesis).type == "thesis"
        assert render(thesis, "jkosham") == thesis

    def test_alphabetical_list(self):
        refs = format_references([PAGED, ARTICLE], "jkosham")
        assert refs[0].startswith("Kim, S.") and refs[1].startswith("Park, H.")


@pytest.mark.parametrize("key", ["jkibc", "jkosham"])
def test_examples_render_verbatim(key):
    examples = load_guideline(key)["references"]["examples"]
    for i, example in enumerate(examples, 1):
        number = int(example.split(".", 1)[0]) if example[0].isdigit() else i
        assert render(example, key, number=number) == example
