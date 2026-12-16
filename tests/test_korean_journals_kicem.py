"""한국건설관리학회 논문집 (kjcem) and 한국풍공학회지 (jweik).

The guideline values come from the journals' official rules and their 2026 papers
(see guidelines/SOURCES.md); these tests pin what PaperFactory does with them.
"""

import pytest
from _paper_fixtures import passing_paper

from utils.guidelines import load_guideline, resolve_journal_key
from utils.quality_checker import check_paper
from utils.reference_model import parse_reference
from utils.reference_styles import format_references, render
from utils.reference_verifier import _normalise_record

ARTICLE = (
    'Kim, S., and Lee, J. (2020). "Seismic fragility of RC frames." Engineering Structures, '
    "210(3), 110371, https://doi.org/10.1016/j.engstruct.2020.110371"
)
PAGED = (
    'Park, H., Choi, J., and Lee, K. (2019). "Bond of FRP sheets." Construction and Building '
    "Materials, 200, 115-127."
)


class TestKjcem:
    def test_alias_and_gates(self):
        assert resolve_journal_key("KICEM") == "kjcem"
        ms = load_guideline("kjcem")["manuscript_structure"]
        assert (ms["abstract_word_limit"], ms["abstract_language"]) == (250, "en")
        assert (ms["min_body_words"], ms["keywords_count"]) == (2500, "3-5")

    def test_english_abstract_limit(self, figs):
        paper = passing_paper("kjcem")
        paper["abstract"] = " ".join(["word"] * 250)
        assert check_paper(paper, "kjcem", figures=figs[:7])["passed"]
        paper["abstract"] = " ".join(["word"] * 251)
        result = check_paper(paper, "kjcem", figures=figs[:7])
        assert "abstract_word_count" in result["critical_failures"]

    def test_article_with_dx_doi_link(self):
        assert render(ARTICLE, "kjcem") == (
            'Kim, S., and Lee, J. (2020). "Seismic fragility of RC frames." Engineering '
            "Structures, 210(3), 110371. https://dx.doi.org/10.1016/j.engstruct.2020.110371"
        )

    def test_society_between_journal_and_volume(self):
        text = (
            'Hong, G.D., and Kim, M.S. (2005). "A project scheduling method." Korean Journal '
            "of Construction Engineering and Management, KICEM, 14(3), 71-75."
        )
        ref = parse_reference(text)
        assert (ref.type, ref.volume, ref.issue, ref.pages) == ("article", "14", "3", "71-75")
        assert render(ref, "kjcem") == text

    def test_alphabetical_list(self):
        refs = format_references([PAGED, ARTICLE], "kjcem")
        assert refs[0].startswith("Kim, S.") and refs[1].startswith("Park, H.")


class TestJweik:
    def test_alias_and_gates(self):
        assert resolve_journal_key("WEIK") == "jweik"
        ms = load_guideline("jweik")["manuscript_structure"]
        assert (ms["abstract_word_limit"], ms["keywords_count"]) == (300, "1-10")
        assert ms["min_body_words"] == 2500

    def test_two_authors_joined_by_and_with_year_last(self):
        assert render(ARTICLE, "jweik") == (
            "1. Kim, S. and Lee, J., “Seismic fragility of RC frames”, Engineering Structures, "
            "Vol.210, No.3, 110371, 2020. https://doi.org/10.1016/j.engstruct.2020.110371"
        )

    def test_three_authors_use_a_serial_comma(self):
        assert render(PAGED, "jweik").startswith("1. Park, H., Choi, J., and Lee, K., “Bond")

    def test_list_in_citation_order(self):
        refs = format_references([PAGED, ARTICLE], "jweik")
        assert refs[0].startswith("1. Park, H.") and refs[1].startswith("2. Kim, S.")


class TestCrossrefAffiliationAuthor:
    def test_korean_affiliation_is_dropped(self):
        record = _normalise_record(
            {
                "title": ["Moment-Based Aerodynamic Force Balance Method"],
                "author": [
                    {"name": "㈜한양풍동실험연구소 사장, 공학박사"},
                    {"family": "Lim", "given": "Jaehyun"},
                ],
            }
        )
        assert [a.get("family") for a in record["author_details"]] == ["Lim"]

    def test_nameless_author_alone_is_kept(self):
        record = _normalise_record({"title": ["T"], "author": [{"name": "한양대학교"}]})
        assert len(record["author_details"]) == 1


@pytest.mark.parametrize("key", ["kjcem", "jweik"])
def test_examples_render_verbatim(key):
    examples = load_guideline(key)["references"]["examples"]
    for i, example in enumerate(examples, 1):
        number = int(example.split(".", 1)[0]) if example[0].isdigit() else i
        assert render(example, key, number=number) == example


def test_swapped_letters_are_suggested_first():
    from utils.guidelines import UnknownJournalError

    with pytest.raises(UnknownJournalError, match=r"Did you mean: jweia, jweik"):
        load_guideline("jweai")
    with pytest.raises(UnknownJournalError, match=r"Did you mean: kjcem"):
        load_guideline("jkcem")
