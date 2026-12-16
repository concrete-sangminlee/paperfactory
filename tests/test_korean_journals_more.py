"""한국지진공학회 (jeesk), 대한건축학회 (jaik), 한국구조물진단유지관리공학회 (jksmi) and
한국전산구조공학회 (jcoseik) 논문집.

The guideline values come from the journals' official rules and published papers
(see guidelines/SOURCES.md); these tests pin what PaperFactory does with them.
"""

import pytest
from _paper_fixtures import passing_paper
from test_reference_verifier import FakeCrossref

from utils.guidelines import load_guideline, resolve_journal_key
from utils.quality_checker import check_paper
from utils.reference_model import parse_reference
from utils.reference_styles import format_references, render
from utils.reference_verifier import reference_from_doi
from utils.word_generator import _document_layout

ARTICLE = (
    'Kim, S., and Lee, J. (2020). "Seismic fragility of RC frames." Engineering Structures, '
    "210(3), 110371, https://doi.org/10.1016/j.engstruct.2020.110371"
)
PAGED = (
    'Park, H., Choi, J., and Lee, K. (2019). "Bond of FRP sheets." Construction and Building '
    "Materials, 200, 115-127."
)


class TestKeys:
    @pytest.mark.parametrize(
        "alias,key",
        [("eesk", "jeesk"), ("AIK", "jaik"), ("ksmi", "jksmi"), ("COSEIK", "jcoseik")],
    )
    def test_aliases(self, alias, key):
        assert resolve_journal_key(alias) == key

    @pytest.mark.parametrize(
        "key,limit,keywords",
        [
            ("jeesk", 200, "3-6"),
            ("jaik", 300, "3-8"),
            ("jksmi", 300, "3-10"),
            ("jcoseik", 200, "3-7"),
        ],
    )
    def test_english_abstract_and_eojeol_gates(self, key, limit, keywords):
        ms = load_guideline(key)["manuscript_structure"]
        assert ms["abstract_language"] == "en" and ms["abstract_word_limit"] == limit
        assert ms["min_body_words"] == 2500 and ms["keywords_count"] == keywords
        assert "references" in ms["english_elements"]


class TestNlm:
    def test_article_with_month(self):
        ref = parse_reference(ARTICLE)
        ref.month = "Mar"
        assert render(ref, "nlm") == (
            "1. Kim S, Lee J. Seismic fragility of RC frames. Eng Struct. 2020 Mar;210(3):110371. "
            "https://doi.org/10.1016/j.engstruct.2020.110371"
        )

    def test_report_page_count_and_number(self):
        text = (
            "1. Federal Emergency Management Agency. Seismic performance assessment of buildings. "
            "Washington (DC): FEMA; c2018 Dec. 340 p. Report No.: FEMA P-58-1."
        )
        ref = parse_reference(text)
        assert (ref.type, ref.year, ref.extent, ref.number) == (
            "report", "2018", "340 pp.", "FEMA P-58-1",
        )  # fmt: skip
        assert render(ref, "nlm") == text

    def test_page_count_from_other_styles_is_written_p(self):
        ref = parse_reference(
            "ATC (1996) Seismic Evaluation and Retrofit of Concrete Buildings, ATC-40, "
            "Applied Technology Council, California, p.630."
        )
        assert " 630 p. " in render(ref, "nlm")


class TestJaik:
    def test_article_layout(self):
        assert format_references([PAGED], "jaik") == [
            "Park, H., Choi, J., & Lee, K. (2019). Bond of FRP sheets, Construction and Building "
            "Materials, 200, 115-127."
        ]

    def test_thesis(self):
        ref = parse_reference(
            "Hwang, J. H. (2013). Evaluation on the structural stability, Thesis, Hanyang "
            "University, Korea."
        )
        assert (ref.type, ref.publisher, ref.place) == ("thesis", "Hanyang University", "Korea")


class TestJksmi:
    def test_article_keeps_society_and_en_dash(self):
        text = (
            "Cesare, M. A., Santamarina, C., Turkstra, C., and Vanmarcke, E. H. (1992), Modeling "
            "Bridge Deterioration with Markov Chains, Journal of Transportation Engineering, ASCE, "
            "118(6), 820–833."
        )
        ref = parse_reference(text)
        assert (ref.type, ref.publisher, ref.volume, ref.issue, ref.pages) == (
            "article", "ASCE", "118", "6", "820-833",
        )  # fmt: skip
        assert render(ref, "jksmi") == text

    def test_published_language_note_is_read(self):
        ref = parse_reference(
            "Ha, M. H., and Park, J. S. (2010), Estimation of National Loss Expenses, Journal of "
            "the Korea Institute for Structural Maintenance and Inspection, KSMI, 14(6), 246–253 "
            "(in Korean, with English abstract)."
        )
        assert ref.language == "Korean" and ref.pages == "246-253"
        assert render(ref, "jksmi").endswith("246–253 (in Korean).")

    def test_corporate_author_with_abbreviation(self):
        ref = parse_reference(
            "Ministry of Land, Infrastructure and Transport (MOLIT) (2012), Guideline and "
            "Commentary of Safety Inspection, MOLIT, Sejong, Korea (in Korean)."
        )
        assert ref.authors[0].literal == "Ministry of Land, Infrastructure and Transport (MOLIT)"
        assert (ref.publisher, ref.place, ref.language) == ("MOLIT", "Sejong, Korea", "Korean")

    def test_book_edition_is_not_title(self):
        ref = parse_reference(
            "Neville, A. M. (2011), Properties of Concrete, 5th ed., Pearson, Harlow."
        )
        assert (ref.type, ref.title, ref.edition, ref.publisher) == (
            "book", "Properties of Concrete", "5th", "Pearson",
        )  # fmt: skip

    def test_journal_is_italic_and_list_alphabetical(self):
        marked = format_references([PAGED, ARTICLE], "jksmi", markup=True)
        assert marked[0].startswith("Kim, S., and Lee, J. (2020), ")
        assert "*Engineering Structures*" in marked[0]


class TestCoseik:
    def test_article_with_tilde_pages(self):
        assert format_references([PAGED], "jcoseik") == [
            "Park, H., Choi, J., Lee, K. (2019) Bond of FRP sheets, Constr. Build. Mater., 200, "
            "pp.115~127."
        ]

    def test_article_number_and_page_count(self):
        assert render(ARTICLE, "coseik") == (
            "Kim, S., Lee, J. (2020) Seismic fragility of RC frames, Eng. Struct., 210(3), "
            "p.110371. https://doi.org/10.1016/j.engstruct.2020.110371"
        )
        book = parse_reference(
            "Connor, J.J. (1976) Analysis of Structural Member System, Ronald Press Company, "
            "New York, p.342."
        )
        assert (book.type, book.extent, book.publisher, book.place) == (
            "book", "342 pp.", "Ronald Press Company", "New York",
        )  # fmt: skip

    def test_proceedings_and_report(self):
        conf = parse_reference(
            "Veletsos, A.S., Newmark, N.M. (1960) Effect of Inelastic Behavior, Proc. 2nd World "
            "Conf. Earthq. Eng., 2, pp.895~912."
        )
        assert (conf.type, conf.volume, conf.pages) == ("conference", "2", "895-912")
        report = parse_reference(
            "ATC (1996) Seismic Evaluation, ATC-40, Applied Technology Council, California, p.630."
        )
        assert (report.type, report.number, report.extent) == ("report", "ATC-40", "630 pp.")


class TestGatesAndLayout:
    @pytest.mark.parametrize("key", ["jksmi", "jcoseik"])
    def test_english_abstract_limit(self, key, figs):
        limit = load_guideline(key)["manuscript_structure"]["abstract_word_limit"]
        paper = passing_paper(key)
        paper["abstract"] = " ".join(["word"] * limit)
        assert check_paper(paper, key, figures=figs[:7])["passed"]
        paper["abstract"] = " ".join(["word"] * (limit + 1))
        result = check_paper(paper, key, figures=figs[:7])
        assert "abstract_word_count" in result["critical_failures"]

    def test_statements_stay_before_references_listed_after_them(self):
        order = _document_layout(load_guideline("jksmi"))["order"]
        refs = order.index("references")
        assert order.index("competing_interests") < refs
        assert order.index("data_availability") < refs
        assert order.index("notation") > refs  # 기호 색인 after the references (제3조)


class TestKistiDoi:
    DOI = "10.11112/jksmi.2026.30.5.1"
    CSL = {
        "type": "article-journal",
        "DOI": "10.11112/JKSMI.2026.30.5.1",
        "title": "Evaluation of Reinforcement Corrosion Levels in Concrete",
        "author": [{"family": "Lee", "given": "Juwon"}, {"family": "Choi", "given": "Hajin"}],
        "issued": {"date-parts": [[2026, 10, 31]]},
        "container-title": "Journal of the Korea institute for structural maintenance and inspection",
        "volume": "30",
        "issue": "5",
        "page": "1-11",
    }

    def test_ref_from_doi_falls_back_to_doi_org(self):
        fake = FakeCrossref(handles=[self.DOI], csl={self.DOI: self.CSL})
        text = reference_from_doi(self.DOI, style="jksmi", fetch=fake)
        assert text == (
            "Lee, J., and Choi, H. (2026), Evaluation of Reinforcement Corrosion Levels in "
            "Concrete, Journal of the Korea Institute for Structural Maintenance and Inspection, "
            "30(5), 1–11. https://doi.org/10.11112/JKSMI.2026.30.5.1"
        )

    def test_unknown_everywhere_is_not_found(self):
        with pytest.raises(LookupError):
            reference_from_doi(self.DOI, style="jksmi", fetch=FakeCrossref())
