"""Tests for finding, repairing and checking references (find-refs, verify-refs --fix, ...).

Nothing here uses the network: every lookup is answered by an injected ``fetch``.
"""

import pytest

from utils.bibtex_import import _latex_to_text
from utils.citation_check import check_citations
from utils.guidelines import list_journals
from utils.journal_abbrev import abbreviate
from utils.reference_model import Author, Reference, parse_reference
from utils.reference_styles import render, style_for_journal

COOK = [Author(family="Cook", given="N.J."), Author(family="Lee", given="J.-H.")]


def _venues() -> list[str]:
    """One venue key per renderer."""
    by_renderer = {}
    for journal in list_journals():
        by_renderer.setdefault(style_for_journal(journal["key"]).renderer, journal["key"])
    return sorted(by_renderer.values())


def _article(**fields) -> Reference:
    return Reference(
        **{
            "authors": COOK,
            "title": "Seismic resilience of columns: experimental analysis",
            "container": "ACI Structural Journal",
            "volume": "115",
            "issue": "2",
            "pages": "458-463",
            "year": "2018",
            "doi": "10.1016/j.jweia.2017.08.015",
            "parsed": True,
            **fields,
        }
    )


@pytest.mark.parametrize("venue", _venues())
@pytest.mark.parametrize(
    "fields",
    [
        {"title": "Further discussion of “The annual rate of extreme winds” by A. B. Torrielli"},
        {"title": "Closure to “Seismic behavior of steel frames” by M. Kim (June, 1986, No. 6)"},
        {"title": "“Smart” sensors for bridge monitoring"},
        {"title": 'The "weak beam" problem in reinforced concrete frames'},
        {"title": "SEISMIC RESILIENCE OF RC COLUMNS: ANALYSIS", "container": "PLANNING MALAYSIA"},
        {"pages": ""},
        {"pages": "", "issue": ""},
    ],
)
def test_rendered_reference_reads_back_as_written(venue, fields):
    """Quotation marks in the title, capitals and missing pages survive a round trip."""
    spec = style_for_journal(venue)
    text = render(_article(**fields), spec, 1)
    assert render(parse_reference(text), spec, 1) == text


def test_quotation_marks_around_the_title_are_still_delimiters():
    text = 'Kim, S., and J. Lee. 2020. "Title of the paper." J. Struct. Eng., 146 (3), 1-9.'
    assert parse_reference(text).title == "Title of the paper"
    text = 'Kim, S. 2020. "The "weak beam" problem." J. Struct. Eng., 146 (3), 1-9.'
    assert parse_reference(text).title == 'The "weak beam" problem'


@pytest.mark.parametrize(
    "name, abbreviation",
    [
        ("Engineering Failure Analysis", "Eng. Fail. Anal."),
        ("Structural and Multidisciplinary Optimization", "Struct. Multidiscip. Optim."),
        ("Computers and Geotechnics", "Comput. Geotech."),
        ("Archives of Civil and Mechanical Engineering", "Arch. Civ. Mech. Eng."),
        ("International Journal of Disaster Risk Reduction", "Int. J. Disaster Risk Reduct."),
        ("Frontiers in Materials", "Front. Mater."),
        ("Renewable Energy", "Renew. Energy"),
        ("Journal of risk research", "J. Risk Res."),
        ("npj Materials Degradation", "npj Mater. Degrad."),
        ("The Journal of Physical Chemistry C", "J. Phys. Chem. C"),
        ("Materials Science and Engineering: A", "Mater. Sci. Eng. A"),
        ("Revista de la Construcción", "Revista de la Construcción"),
    ],
)
def test_journal_names_follow_the_ltwa(name, abbreviation):
    assert abbreviate(name) == abbreviation


def test_abbreviation_that_is_a_word_does_not_hide_the_end_of_a_title():
    text = (
        "An, S.H. (2022). Errors using the m-SHEL model. Journal of Risk Research, 22(4), 415-423."
    )
    ref = parse_reference(text)
    assert (ref.title, ref.container) == (
        "Errors using the m-SHEL model",
        "Journal of Risk Research",
    )


@pytest.mark.parametrize(
    "latex, text",
    [
        (r"{\em Bulletin of the Seismological Society}", "Bulletin of the Seismological Society"),
        (r"{\bf 48}(2)", "48(2)"),
        (r"Behaviour {\em in situ} tests", "Behaviour in situ tests"),
        (r"{\itshape J. Struct. Eng.}", "J. Struct. Eng."),
        (r"\emph{A} {\o}", "A ø"),
    ],
)
def test_bibtex_font_switches_leave_no_letters(latex, text):
    assert _latex_to_text(latex) == text


def _citation_issues(text, references, journal):
    paper = {"sections": [{"heading": "METHODS", "content": text}], "references": references}
    return [issue["message"] for issue in check_citations(paper, journal)["issues"]]


GROUP_REFERENCES = [
    "American Concrete Institute (ACI) Committee 522. (2020). Specification for pervious concrete "
    "construction. American Concrete Institute.",
    "British Standards Institution (BSI) BS EN 1008. (2020). Mixing water for concrete. BSI.",
    "British Standards Institution (BSI) BS 812. (2019). Testing aggregates. BSI, London.",
    "ACI Committee 318. (2019). Building code requirements for structural concrete (ACI 318-19). "
    "American Concrete Institute, Farmington Hills, MI.",
    "Korean Agency for Technology and Standards. (2017). KS F 2405: Test method for compressive "
    "strength of concrete. KATS, Seoul.",
]


@pytest.mark.parametrize(
    "text",
    [
        "(ACI Committee 522, 2020). Water followed BS EN 1008 (2020) and aggregates BS 812 (2019). "
        "Design per ACI 318 (2019); strength per KS F 2405 (2017).",
        "(ACI 522, 2020), (BS EN 1008, 2020), (BSI, 2019), (ACI, 2019), (KATS, 2017).",
    ],
)
def test_committee_and_standard_citations_find_their_entry(text):
    references = [
        ref.replace("concrete construction", "concrete (ACI 522-20)", 1) for ref in GROUP_REFERENCES
    ]
    assert _citation_issues(text, references, "ksce_jce") == []


def test_designation_in_an_article_title_is_no_citation_of_that_article():
    references = ["Kim, S. (2021). Effect of ASTM C39 end caps. Eng. Struct., 200, 1-9."]
    issues = _citation_issues("Tested per ASTM C39 (2021).", references, "ksce_jce")
    assert any("never cited" in message for message in issues)


NUMBERED = [
    "[1] Kim S. Title one. Eng Struct 2020;1:1-2.",
    "[2] Lee J. Two. Eng Struct 2021;1:3-4.",
]


def test_product_with_a_year_is_prose_in_a_numbered_paper():
    text = "MATLAB ran on a MacBook Air (2022) [1], an iPhone (2021) and Windows Server (2019) [2]."
    assert _citation_issues(text, NUMBERED, "eng_structures") == []


def test_dangling_citations_are_still_reported():
    issues = _citation_issues("Park et al. (2020) and [1,2].", NUMBERED, "eng_structures")
    assert "Park et al. (2020)" in issues[0]
    author_date = [
        "Kim, S., 2020. Title one. Eng. Struct. 1, 1-2.",
        "Lee, J., 2021. Title two. Eng. Struct. 1, 3-4.",
    ]
    text = "Kim (2020), Lee (2021) and Smith (2019) agree with [1]."
    assert any("Smith (2019)" in m for m in _citation_issues(text, author_date, "jweia"))
