"""Wind and Structures, Computers and Concrete, Earthquakes and Structures and Smart
Structures and Systems (Techno-Press SCIE journals), 한국도로학회논문집 (ijhe) and
한국터널지하공간학회 논문집 (jktua).

The guideline values come from the journals' official pages and their 2026 papers
(see guidelines/SOURCES.md); these tests pin what PaperFactory does with them.
"""

import datetime

import pytest
from _paper_fixtures import SURNAMES, passing_paper

from utils.guidelines import load_guideline, resolve_journal_key
from utils.quality_checker import check_paper
from utils.reference_model import parse_reference
from utils.reference_styles import format_references, render, style_for_journal
from utils.reference_utils import validate_references
from utils.word_generator import _reference_label_format

TECHNO_PRESS = ["was", "cac", "eas", "sss"]
ARTICLE = (
    'Kim, S., and Lee, J. (2020). "Seismic fragility of RC frames." Engineering Structures, '
    "210(3), 110371, https://doi.org/10.1016/j.engstruct.2020.110371"
)
PAGED = (
    'Park, H., Choi, J., and Lee, K. (2019). "Bond of FRP sheets." Construction and Building '
    "Materials, 200, 115-127."
)


@pytest.mark.parametrize("key", TECHNO_PRESS)
def test_techno_press_gates_and_indexing(key):
    g = load_guideline(key)
    assert style_for_journal(key).renderer == "technopress"
    ms = g["manuscript_structure"]
    assert (ms["abstract_word_minimum"], ms["abstract_word_limit"]) == (100, 250)
    assert ms["keywords_count"] == "5-10"
    assert g["indexing"]["wos_index"] == "SCIE" and g["indexing"]["sjr"]["year"] == 2025


@pytest.mark.parametrize("key", [*TECHNO_PRESS, "ijhe", "jktua"])
def test_examples_render_verbatim(key):
    examples = load_guideline(key)["references"]["examples"]
    assert format_references(examples, key) == examples


class TestIjhe:
    def test_alias_and_gates(self):
        assert resolve_journal_key("KSRE") == "ijhe"
        ms = load_guideline("ijhe")["manuscript_structure"]
        assert (ms["abstract_word_limit"], ms["abstract_language"]) == (200, "en")
        assert (ms["min_body_words"], ms["keywords_count"]) == (2500, "4-6")

    def test_english_abstract_limit(self, figs):
        paper = passing_paper("ijhe")
        paper["abstract"] = " ".join(["word"] * 200)
        assert check_paper(paper, "ijhe", figures=figs[:7])["passed"]
        paper["abstract"] = " ".join(["word"] * 201)
        result = check_paper(paper, "ijhe", figures=figs[:7])
        assert "abstract_word_count" in result["critical_failures"]

    def test_spaced_initials_two_authors_bare_article_number(self):
        assert render(ARTICLE, "ijhe") == (
            'Kim, S. and Lee, J. (2020). "Seismic fragility of RC frames." Engineering '
            "Structures, Vol. 210, No. 3, 110371, https://doi.org/10.1016/j.engstruct.2020.110371"
        )

    def test_three_authors_use_a_serial_comma(self):
        assert render(PAGED, "ijhe").startswith('Park, H., Choi, J., and Lee, K. (2019). "Bond')

    def test_book_and_thesis_without_quotation_marks(self):
        book = "Norris, C. H. and Wibur, J. B. (1960). Elementary structural analysis, McGraw-Hill, New York, N.Y."
        thesis = (
            "Beltaos, S. (1974). Turbulent impinging jets, Ph.D. Dissertation, University of "
            "Alberta, Edmonton, Alberta, Canada."
        )
        assert render(book, "ijhe") == book
        assert parse_reference(thesis).type == "thesis"
        assert render(thesis, "ijhe") == thesis


class TestJktua:
    def test_alias_and_gates(self):
        assert resolve_journal_key("KTA") == "jktua"
        ms = load_guideline("jktua")["manuscript_structure"]
        assert (ms["abstract_word_limit"], ms["abstract_language"]) == (250, "en")
        assert (ms["min_body_words"], ms["keywords_count"]) == (2500, "up to 5")

    def test_article_with_curly_quotes_and_article_number(self):
        assert render(ARTICLE, "jktua", number=3) == (
            "3. Kim, S., Lee, J. (2020), “Seismic fragility of RC frames”, Engineering "
            "Structures, Vol. 210, No. 3, Art. 110371. "
            "https://doi.org/10.1016/j.engstruct.2020.110371"
        )

    def test_alphabetical_list_is_numbered(self):
        refs = format_references([PAGED, ARTICLE], "jktua")
        assert refs[0].startswith("1. Kim, S.") and refs[1].startswith("2. Park, H.")
        assert validate_references(refs, load_guideline("jktua")) == []
        assert _reference_label_format("jktua") == "{n}. "

    def test_unnumbered_or_unsorted_list_is_flagged(self):
        refs = format_references([PAGED, ARTICLE], "jktua")
        codes = {i["code"] for i in validate_references(refs[::-1], load_guideline("jktua"))}
        assert codes == {"numbering", "list_order"}
        bare = [r.split(". ", 1)[1] for r in refs]
        codes = {i["code"] for i in validate_references(bare, load_guideline("jktua"))}
        assert codes == {"numbering"}

    def test_author_date_citations_pass_and_numeric_ones_do_not(self, figs):
        paper = passing_paper("jktua", cite=False)
        year = datetime.date.today().year - 1
        cites = "; ".join(f"{name}, {year}" for name in SURNAMES[:19])
        paper["sections"][0]["content"] += (
            f" Previous work ({cites}) motivates this study. Figs. 1-7 and Tables 1-3 "
            "summarize the results."
        )
        assert check_paper(paper, "jktua", figures=figs[:7])["passed"]
        numeric = passing_paper("jktua", cite=False)
        numeric["sections"][0]["content"] += " Previous work [1]-[19] motivates this study."
        checks = check_paper(numeric, "jktua", figures=figs[:7])["checks"]
        assert not next(c for c in checks if c["name"] == "citation_format")["passed"]
