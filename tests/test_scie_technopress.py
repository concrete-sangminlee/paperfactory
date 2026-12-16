"""Steel and Composite Structures (scs) and Structural Engineering and Mechanics (sem):
SCIE journals of Techno-Press, 2026 guide.

The guideline values come from the Techno-Press instructions and 2025-2026 papers (see
guidelines/SOURCES.md); these tests pin what PaperFactory does with them.
"""

import pytest
from _paper_fixtures import passing_paper
from test_reference_verifier import FakeCrossref

from utils.guidelines import load_guideline
from utils.quality_checker import check_paper, journal_requirements
from utils.reference_model import parse_reference
from utils.reference_styles import format_references, render, style_for_journal
from utils.reference_verifier import verify_reference

APA = (
    "Kim, S., Lee, J., & Park, H. (2020). Seismic fragility of RC frames. Engineering "
    "Structures, 210(3), 110371. https://doi.org/10.1016/j.engstruct.2020.110371"
)
OLD_STYLE = (
    'Jeong, Y., Kwon, M. and Kim, J. (2021), "Development of a lattice model for predicting '
    'nonlinear torsional behavior of RC beams", Struct. Eng. Mech., 79(6), 779-789. '
    "https://doi.org/10.12989/sem.2021.79.6.779."
)


@pytest.mark.parametrize("key", ["scs", "sem"])
def test_renderer_and_gates(key):
    assert style_for_journal(key).renderer == "technopress"
    ms = load_guideline(key)["manuscript_structure"]
    assert (ms["abstract_word_minimum"], ms["abstract_word_limit"]) == (100, 250)
    assert ms["keywords_count"] == "5-10"
    req = journal_requirements(load_guideline(key))
    assert req["data_availability"] is None and not req["competing_interests"]


@pytest.mark.parametrize("key", ["scs", "sem"])
def test_examples_render_verbatim(key):
    for i, example in enumerate(load_guideline(key)["references"]["examples"], 1):
        assert render(example, key, number=i) == example


class TestRenderer:
    def test_commas_without_and_full_journal_doi_period(self):
        assert render(APA, "scs") == (
            "[1] Kim, S., Lee, J., Park, H. (2020). Seismic fragility of RC frames. "
            "Engineering Structures, 210(3), 110371. "
            "https://doi.org/10.1016/j.engstruct.2020.110371."
        )

    def test_old_techno_press_entry_converts(self):
        text = render(OLD_STYLE, "sem", number=4)
        assert text.startswith("[4] Jeong, Y., Kwon, M., Kim, J. (2021). Development of")
        assert "Structural Engineering and Mechanics, 79(6), 779-789." in text
        assert '"' not in text and text.endswith("sem.2021.79.6.779.")

    def test_standard_head_is_the_code(self):
        text = (
            "ACI 318 (2011). Building code requirements for structural concrete and "
            "commentary. American Concrete Institute, Farmington Hills, MI, USA."
        )
        assert render(text, "sem", number=1) == f"[1] {text}"

    def test_list_in_citation_order(self):
        refs = format_references([OLD_STYLE, APA], "scs")
        assert refs[0].startswith("[1] Jeong") and refs[1].startswith("[2] Kim")

    def test_thesis(self):
        text = (
            "Xiao, L. (2012). Study of PBL shear connectors. Ph.D. Dissertation, Southwest "
            "Jiaotong University, Chengdu, China."
        )
        assert parse_reference(text).type == "thesis"
        assert render(text, "scs", number=1) == f"[1] {text}"


def test_abstract_minimum(figs):
    paper = passing_paper("sem")
    paper["abstract"] = " ".join(["word"] * 99)
    result = check_paper(paper, "sem", figures=figs[:7])
    assert result["passed"]  # the 100-word minimum is a warning
    check = next(c for c in result["checks"] if c["name"] == "abstract_word_minimum")
    assert not check["passed"]


def test_doi_without_metadata_is_a_manual_check():
    doi = "10.12989/sem.2026.99.1.107"
    fake = FakeCrossref(handles=[doi])
    result = verify_reference(
        f"Hassanvand, P. (2026). Performance-based assessment. Structural Engineering and "
        f"Mechanics, 99(1), 107-120. https://doi.org/{doi}.",
        fetch=fake,
    )
    assert result["status"] == "error"
    assert "neither Crossref nor doi.org serves its metadata" in result["issues"][0]
