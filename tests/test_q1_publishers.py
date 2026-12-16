"""Reference renderers for the SJR Q1 journals of Springer Nature, Tsinghua University
Press, Emerald, Wiley, SAGE and Elsevier (cacaie) added on 2026-12-16.

The printed forms they reproduce are recorded in guidelines/SOURCES.md ("Renderer gap").
"""

import pytest

from utils.guidelines import load_guideline
from utils.reference_model import Author, Reference, parse_reference
from utils.reference_styles import format_references, render, style_for_journal

EIGHT = Reference(
    type="article",
    authors=[Author(f"Kim{c}", "S.") for c in "ABCDEFGH"],
    title="Seismic fragility of RC frames",
    container="Engineering Structures",
    volume="258",
    issue="4",
    pages="1291-1318",
    year="2022",
    doi="10.1016/j.engstruct.2022.114148",
    parsed=True,
)
TWO = Reference(
    **{
        **EIGHT.__dict__,
        "authors": [Author("Kim", "S."), Author("Lee", "J.-H.")],
        "pages": "",
        "article_number": "114148",
    }
)
DOI = "https://doi.org/10.1016/j.engstruct.2022.114148"

RENDERERS = {
    "bull_earthq_eng": "springer_basic",
    "mater_struct": "springer_basic_numbered",
    "build_simul": "build_simul",
    "ecam": "emerald_harvard",
    "cacaie": "apa",
    "struct_control_hm": "wiley_chicago_numbered",
    "struct_health_monit": "sage_vancouver",
    "earthq_spectra": "chicago_author_date",
}


@pytest.mark.parametrize("key,renderer", RENDERERS.items())
def test_renderer_of_each_journal(key, renderer):
    assert style_for_journal(key).renderer == renderer


@pytest.mark.parametrize(
    "key,many,two",
    [
        (
            "bull_earthq_eng",
            "KimA S, KimB S, KimC S, KimD S, KimE S, KimF S, KimG S, KimH S (2022) Seismic "
            f"fragility of RC frames. Eng Struct 258(4):1291–1318. {DOI}",
            f"Kim S, Lee J-H (2022) Seismic fragility of RC frames. Eng Struct 258(4):114148. {DOI}",
        ),
        (
            "build_simul",
            "KimA S, KimB S, KimC S, et al. (2022). Seismic fragility of RC frames. Engineering "
            f"Structures, 258: 1291–1318. {DOI}",
            "Kim S, Lee J-H (2022). Seismic fragility of RC frames. Engineering Structures, "
            f"258: 114148. {DOI}",
        ),
        (
            "ecam",
            "KimA, S., KimB, S., KimC, S., KimD, S., KimE, S., KimF, S., KimG, S. and KimH, S. "
            "(2022), “Seismic fragility of RC frames”, Engineering Structures, Vol. 258 No. 4, "
            f"pp. 1291-1318, doi: {DOI}.",
            "Kim, S. and Lee, J.-H. (2022), “Seismic fragility of RC frames”, Engineering "
            f"Structures, Vol. 258 No. 4, 114148, doi: {DOI}.",
        ),
        (
            "cacaie",
            "KimA, S., KimB, S., KimC, S., KimD, S., KimE, S., KimF, S., KimG, S., & KimH, S. "
            "(2022). Seismic fragility of RC frames. Engineering Structures, 258(4), 1291–1318. "
            f"{DOI}",
            "Kim, S., & Lee, J.-H. (2022). Seismic fragility of RC frames. Engineering "
            f"Structures, 258(4), 114148. {DOI}",
        ),
        (
            "struct_control_hm",
            "[1] S. KimA, S. KimB, S. KimC, et al., “Seismic fragility of RC frames,” "
            f"Engineering Structures 258, no. 4 (2022): 1291–1318, {DOI}.",
            "[1] S. Kim and J.-H. Lee, “Seismic fragility of RC frames,” Engineering Structures "
            f"258, no. 4 (2022): 114148, {DOI}.",
        ),
        (
            "struct_health_monit",
            "1. KimA S, KimB S, KimC S, et al. Seismic fragility of RC frames. Eng Struct 2022; "
            f"258(4): 1291–1318. {DOI}",
            "1. Kim S, Lee J-H. Seismic fragility of RC frames. Eng Struct 2022; 258(4): 114148. "
            f"{DOI}",
        ),
        (
            "earthq_spectra",
            "KimA, S., S. KimB, S. KimC, et al. 2022. “Seismic fragility of RC frames.” "
            f"Engineering Structures 258, no. 4: 1291–1318. {DOI}.",
            "Kim, S., and J.-H. Lee. 2022. “Seismic fragility of RC frames.” Engineering "
            f"Structures 258, no. 4: 114148. {DOI}.",
        ),
    ],
)
def test_full_article_with_et_al_and_article_number(key, many, two):
    assert render(EIGHT, key) == many
    assert render(TWO, key) == two


def test_chicago_lists_five_authors_in_full():
    five = Reference(**{**EIGHT.__dict__, "authors": EIGHT.authors[:5]})
    assert render(five, "earthq_spectra").startswith(
        "KimA, S., S. KimB, S. KimC, S. KimD, and S. KimE. 2022."
    )
    six = Reference(**{**EIGHT.__dict__, "authors": EIGHT.authors[:6]})
    assert render(six, "struct_control_hm").startswith(
        "[1] S. KimA, S. KimB, S. KimC, S. KimD, S. KimE, and S. KimF, “Seismic"
    )


def test_springer_keeps_a_printed_et_al_and_numbers_the_list():
    text = (
        "Ruan L, Zheng X, Luo Y et al (2025) Multi-crack propagation in asphalt mixtures. "
        "Mater Struct 58:339. https://doi.org/10.1617/s11527-025-02852-1"
    )
    assert render(text, "mater_struct", number=7) == f"7. {text}"
    refs = format_references([TWO, text], "bull_earthq_eng")
    assert refs[0].startswith("Kim S, Lee J-H (2022)") and refs[1].startswith("Ruan L")


def test_springer_book_has_edition_and_no_final_period():
    text = "Clough RW, Penzien J (2003) Dynamics of structures, 3rd edn. Computers and Structures Inc, Berkeley"
    ref = parse_reference(text)
    assert (ref.edition, ref.publisher, ref.place) == (
        "3rd",
        "Computers and Structures Inc",
        "Berkeley",
    )
    assert render(text, "bull_earthq_eng") == text


def test_emerald_journal_with_comma_and_double_issue():
    text = (
        "Jeelani, I., Han, K. and Albert, A. (2020), “Development of virtual reality”, "
        "Engineering, Construction and Architectural Management, Vol. 27 No. 8, pp. 1853-1876, "
        "doi: https://doi.org/10.1108/ecam-07-2019-0391."
    )
    ref = parse_reference(text)
    assert (ref.container, ref.volume, ref.issue) == (
        "Engineering, Construction and Architectural Management",
        "27",
        "8",
    )
    assert render(ref, "ecam") == text
    assert "Eng. Constr. Archit. Manag. 27 (2020)" in render(ref, "autom_constr")
    double = Reference(**{**TWO.__dict__, "issue": "4-5"})
    assert ", Vol. 258 Nos 4-5, 114148," in render(double, "ecam")


def test_building_simulation_journal_has_no_trailing_comma():
    ref = parse_reference(
        "Amaripadath D, Santamouris M, Attia S (2024). Climate change. Building Simulation, 17: 893–906."
    )
    assert (ref.container, ref.volume, ref.pages) == ("Building Simulation", "17", "893-906")


def test_chicago_numbered_book_and_conference():
    book = (
        "[4] I. Goodfellow, Y. Bengio, and A. Courville, Deep Learning (MIT Press, 2016), "
        "https://www.deeplearningbook.org."
    )
    ref = parse_reference(book)
    assert (ref.title, ref.publisher, ref.type) == ("Deep Learning", "MIT Press", "book")
    assert render(book, "struct_control_hm", number=4) == book
    conf = parse_reference(
        "Mahdavi A, Spasojevic B (2007). Incorporating simulation into building systems control "
        "logic. In: Proceedings of the 10th IBPSA Conference (BS2007), Beijing, China, pp.1175–1181."
    )
    out = render(conf, "struct_control_hm")
    assert out.endswith(
        "in Proceedings of the 10th IBPSA Conference (BS2007) (Beijing, China, 2007), 1175–1181."
    )
    assert parse_reference(out).place == "Beijing, China"


def test_sage_suffix_and_book():
    ref = Reference(**{**TWO.__dict__, "authors": [Author("Spencer", "B.F.", suffix="Jr")]})
    assert render(ref, "struct_health_monit").startswith("1. Spencer BF, Jr. Seismic")
    book = (
        "5. Forsyth D, Ponce J. Computer vision: a modern approach. 2nd ed. Boston: Pearson, 2012."
    )
    assert render(book, "struct_health_monit", number=5) == book


def test_apa_bare_article_number_only_where_the_guideline_says_so():
    assert style_for_journal("cacaie").bare_article_number
    assert not style_for_journal("ksce_jce").bare_article_number
    assert ", 258(4), Article 114148." in render(TWO, "ksce_jce")
    assert "bare article number" in load_guideline("cacaie")["references"]["formatting_rules"]
