"""International Journal of Concrete Structures and Materials (ijcsm) and International
Journal of Steel Structures (ijss): SCIE journals of Korean societies (Springer Nature).

The guideline values come from the journals' submission guidelines and 2025-2026 papers
(see guidelines/SOURCES.md); these tests pin what PaperFactory does with them.
"""

import pytest
from _paper_fixtures import passing_paper

from utils.guidelines import load_guideline
from utils.quality_checker import check_paper, journal_requirements
from utils.reference_model import parse_reference
from utils.reference_styles import format_references, render, style_for_journal

PROCEEDINGS = (
    "Chang, K. H., & Cheng, C. Y. (2020). Learning to simulate and design for structural "
    "engineering. In Proceedings of the 37th International Conference on Machine Learning "
    "(Vol. 119, pp. 1426–1436). PMLR."
)


@pytest.mark.parametrize("key", ["ijcsm", "ijss"])
def test_apa_renderer_and_springer_policies(key):
    assert style_for_journal(key).renderer == "apa"
    req = journal_requirements(load_guideline(key))
    assert req["competing_interests"]
    assert req["ai_declaration"]["required"] and req["ai_declaration"]["artwork_forbidden"]


@pytest.mark.parametrize("key", ["ijcsm", "ijss"])
def test_examples_render_verbatim(key):
    for example in load_guideline(key)["references"]["examples"]:
        assert render(example, key) == example


class TestIjcsm:
    def test_gates(self):
        ms = load_guideline("ijcsm")["manuscript_structure"]
        assert (ms["abstract_word_limit"], ms["keywords_count"]) == (250, "up to 9")
        assert "title_max_characters" not in ms  # contradicted by published titles
        assert journal_requirements(load_guideline("ijcsm"))["data_availability"] == "required"

    def test_abstract_limit(self, figs):
        paper = passing_paper("ijcsm")
        paper["abstract"] = " ".join(["word"] * 250)
        assert check_paper(paper, "ijcsm", figures=figs[:7])["passed"]
        paper["abstract"] = " ".join(["word"] * 251)
        result = check_paper(paper, "ijcsm", figures=figs[:7])
        assert "abstract_word_count" in result["critical_failures"]

    def test_ai_generated_figure_is_blocked(self, figs):
        paper = passing_paper("ijcsm")
        paper["ai_generated_figures"] = [figs[0]]
        result = check_paper(paper, "ijcsm", figures=figs[:7])
        assert not result["passed"]


class TestIjss:
    def test_gates(self):
        ms = load_guideline("ijss")["manuscript_structure"]
        assert (ms["abstract_word_minimum"], ms["abstract_word_limit"]) == (150, 250)
        assert (ms["keywords_count"], ms["word_limit"]) == ("4-6", 10000)
        assert journal_requirements(load_guideline("ijss"))["data_availability"] == "encouraged"

    def test_alphabetical_list(self):
        later = (
            "Alenezi, A. M., & Mohareb, M. (2021). Buckling solutions. Journal of "
            "Constructional Steel Research, 181, Article 106505."
        )
        refs = format_references([PROCEEDINGS, later], "ijss")
        assert refs[0].startswith("Alenezi") and refs[1].startswith("Chang")


class TestApaVolumes:
    def test_proceedings_keep_volume_and_publisher(self):
        ref = parse_reference(PROCEEDINGS)
        assert (ref.type, ref.volume, ref.pages) == ("conference", "119", "1426-1436")
        assert "Proceedings of the 37th" in ref.container and "Vol." not in ref.container
        assert render(ref, "ijss") == PROCEEDINGS

    def test_edited_book_keeps_volume(self):
        text = (
            "Lewellen, W. S. (1977). Use of invariant modeling. In W. Frost (Ed.), Handbook of "
            "turbulence (Vol. 1, pp. 237–280). Plenum Press."
        )
        ref = parse_reference(text)
        assert (ref.type, ref.volume, ref.container) == ("chapter", "1", "Handbook of turbulence")
        assert render(ref, "ksce_jce") == text
