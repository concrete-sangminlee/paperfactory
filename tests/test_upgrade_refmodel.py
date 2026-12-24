"""Regression tests: reference parsing, rendering, BibTeX import and Crossref verification."""

import pytest

from utils.bibtex_import import parse_bib_records
from utils.guidelines import list_journals
from utils.journal_abbrev import abbreviate, expand, same_journal
from utils.reference_model import parse_reference, reference_from_bibtex, to_bibtex
from utils.reference_styles import STYLES, format_references, render
from utils.reference_utils import extract_doi
from utils.reference_verifier import (
    _SEARCH_FIELDS,
    CrossrefUnavailable,
    reference_from_doi,
    verify_reference,
)

AMS_DOI = "10.1175/1520-0469(1957)014<0160:PSOHWS>2.0.CO;2"
TITLE = "Machine learning prediction of wind pressure on tall buildings"
WORK = {
    "DOI": "10.1016/j.x.2022.1",
    "title": [TITLE],
    "author": [{"family": "Kim", "given": "S."}, {"family": "Lee", "given": "J."}],
    "issued": {"date-parts": [[2022]]},
    "container-title": ["Engineering Structures"],
    "volume": "258",
    "page": "114123",
    "type": "journal-article",
}
REF = f"[1] S. Kim, J. Lee, {TITLE}, Eng. Struct. 258 (2022) 114123. https://doi.org/{WORK['DOI']}"


def _names(ref):
    return [(a.name, a.initials(), a.suffix.rstrip(".")) for a in ref.authors]


def _verify(text=REF, **changes):
    return verify_reference(text, fetch=lambda url: (200, {"message": {**WORK, **changes}}))


@pytest.mark.parametrize(
    "changes",
    [
        {"updated-by": [{"type": "retraction", "DOI": "10.1/notice"}]},
        {"updated-by": [{"type": "withdrawal", "DOI": "10.1/notice"}]},
        {"update-to": [{"type": "retraction", "DOI": "10.1/paper"}]},
        {"title": [f"RETRACTED: {TITLE}"]},
        {"title": [f"RETRACTION : {TITLE}"]},
        {"title": [f"Retraction notice to {TITLE}"]},
    ],
)
def test_retracted_work_is_not_verified(changes):
    result = _verify(**changes)
    assert result["status"] == "mismatch"
    assert result["issues"][0].startswith("RETRACTED: ")


def test_expression_of_concern_and_correction_do_not_block():
    concern = _verify(**{"updated-by": [{"type": "expression_of_concern", "DOI": "10.1/eoc"}]})
    assert concern["status"] == "verified"
    assert concern["issues"] == ["expression of concern registered: see https://doi.org/10.1/eoc"]
    assert _verify(**{"updated-by": [{"type": "correction", "DOI": "10.1/c"}]})["issues"] == []
    title = "Withdrawal capacity of screws in cross-laminated timber"
    text = REF.replace(TITLE, title)
    assert _verify(text, title=[title])["status"] == "verified"


def test_cached_record_without_retraction_data_is_fetched_again():
    class OldCache(dict):
        def get(self, key, allow_stale=False):
            return {"found": True, "data": {"doi": WORK["DOI"], "title": TITLE}}

        def set(self, key, *args, **kwargs):
            self[key] = args

    message = {**WORK, "updated-by": [{"type": "retraction", "DOI": "10.1/notice"}]}
    result = verify_reference(REF, fetch=lambda url: (200, {"message": message}), cache=OldCache())
    assert result["status"] == "mismatch"


def test_search_asks_only_for_fields_crossref_can_select():
    fields = _SEARCH_FIELDS.split(",")
    assert "journal-issue" not in fields
    assert {"updated-by", "update-to"} <= set(fields)


def test_journal_and_missing_coauthor_are_warnings():
    wrong = f"[1] S. Kim, {TITLE}, J. Wind Eng. Ind. Aerodyn. 258 (2022) 114123. "
    result = _verify(wrong + f"https://doi.org/{WORK['DOI']}")
    assert result["status"] == "verified"
    assert any("Engineering Structures" in issue for issue in result["issues"])
    assert "registered author(s) missing from the reference: 'Lee'" in result["issues"]
    assert _verify()["issues"] == []
    et_al = _verify(REF.replace("S. Kim, J. Lee,", "S. Kim, et al.,"))
    assert et_al["issues"] == []


def test_metadata_timeout_at_doi_org_is_not_cached():
    def fetch(url):
        if "api.crossref.org" in url:
            return 404, None
        if "/api/handles/" in url:
            return 200, {"responseCode": 1}
        raise CrossrefUnavailable("timeout")

    stored = {}

    class Cache:
        def get(self, key, allow_stale=False):
            return stored.get(key)

        def set(self, key, *args, **kwargs):
            stored[key] = args

    assert verify_reference(REF, fetch=fetch, cache=Cache())["status"] == "error"
    assert not any("doi.org" in key for key in stored)


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (
            {
                "title": ["Building Code Requirements for Structural Concrete"],
                "publisher": "American Concrete Institute",
                "type": "edited-book",
            },
            "American Concrete Institute, 2005. Building Code",
        ),
        (
            {
                "title": ["Handbook of Structural Engineering"],
                "editor": [
                    {"family": "Chen", "given": "Wai-Fah"},
                    {"family": "Lui", "given": "Eric"},
                ],
                "publisher": "CRC Press",
                "type": "edited-book",
            },
            "Chen, W.-F., Lui, E. (Eds.), 2005. Handbook",
        ),
        (
            {
                "title": ["POWER SPECTRUM OF HORIZONTAL WIND SPEED"],
                "author": [{"family": "Hoven", "given": "I."}],
                "container-title": ["Journal of Meteorology"],
                "type": "journal-article",
            },
            "Hoven, I., 2005. POWER SPECTRUM OF HORIZONTAL WIND SPEED. J. Meteorol.",
        ),
    ],
)
def test_reference_from_doi_heads_the_entry(message, expected):
    message = {"DOI": "10.5555/x", "issued": {"date-parts": [[2005]]}, **message}
    text = reference_from_doi(
        "10.5555/x", style="jweia", fetch=lambda url: (200, {"message": message})
    )
    assert text.startswith(expected)


@pytest.mark.parametrize(
    ("literal", "expected"),
    [
        ("Dhall, Ankit", "Dhall, A., 2019."),
        ("I-Cheng Yeh", "Yeh, I.-C., 2019."),
        ("Jane B. Smith", "Smith, J.B., 2019."),
        ("World Bank", "World Bank, 2019."),
        ("Statistics Korea", "Statistics Korea, 2019."),
        ("National Renewable Energy Laboratory", "National Renewable Energy Laboratory, 2019."),
    ],
)
def test_datacite_literal_names(literal, expected):
    record = {
        "title": "Concrete data",
        "author": [{"literal": literal}],
        "issued": {"date-parts": [[2019]]},
        "publisher": "ETH Zurich",
        "type": "dataset",
        "DOI": "10.5555/x",
    }

    def fetch(url):
        if "api.crossref.org" in url:
            return 404, None
        return 200, {"responseCode": 1} if "/api/handles/" in url else record

    assert reference_from_doi("10.5555/x", style="jweia", fetch=fetch).startswith(expected)


def test_ams_doi_is_kept_whole():
    assert extract_doi(f"https://doi.org/{AMS_DOI}") == AMS_DOI
    text = reference_from_doi(
        AMS_DOI, style="jweia", fetch=lambda url: (200, {"message": {**WORK, "DOI": AMS_DOI}})
    )
    assert AMS_DOI in text
    escaped = AMS_DOI.replace("<", "&lt;").replace(">", "&gt;")
    text = reference_from_doi(
        AMS_DOI, style="jweia", fetch=lambda url: (200, {"message": {**WORK, "DOI": escaped}})
    )
    assert AMS_DOI in text


CORPORATE = [
    (
        "ACI Committee 318",
        "Building Code Requirements for Structural Concrete (ACI 318-19) and Commentary",
        "American Concrete Institute, Farmington Hills, MI, 2019.",
    ),
    ("Architectural Institute of Japan", "Recommendations for Loads", "AIJ, Tokyo, Japan, 2015."),
    ("Dassault Systemes", "Abaqus Documentation", "Simulia Corp., Providence, RI, 2022."),
    ("fib", "Model Code for Concrete Structures 2010", "Ernst & Sohn, Berlin, 2013."),
    (
        "Ministry of Land, Infrastructure and Transport",
        "Korean Design Standard",
        "MOLIT, Sejong, Korea, 2022.",
    ),
]


@pytest.mark.parametrize("renderer", sorted(STYLES))
@pytest.mark.parametrize(("author", "title", "rest"), CORPORATE, ids=[c[0] for c in CORPORATE])
def test_corporate_author_survives_every_style(author, title, rest, renderer):
    ref = parse_reference(f"[1] {author}, {title}, {rest}")
    assert ([a.literal for a in ref.authors], ref.title) == ([author], title)
    back = parse_reference(render(ref, renderer))
    assert ([a.literal for a in back.authors], back.title, back.year) == ([author], title, ref.year)


def test_bare_designation_is_still_a_standard():
    ref = parse_reference("EN 1992-1-1, Design of concrete structures, CEN, Brussels, 2004.")
    assert (ref.type, ref.number, ref.authors) == ("standard", "EN 1992-1-1", [])


@pytest.mark.parametrize("journal", [j["key"] for j in list_journals()])
def test_designation_of_a_standard_is_printed_once(journal):
    text = (
        "[1] CEN, Design of concrete structures, EN 1992-1-1, "
        "European Committee for Standardization, Brussels, 2004."
    )
    assert format_references([text], journal)[0].count("1992-1-1") == 1


ARXIV = "arXiv preprint arXiv:1412.6980"


@pytest.mark.parametrize("renderer", sorted(STYLES))
def test_arxiv_reference_survives_every_style(renderer):
    ref = parse_reference(
        f"[1] D.P. Kingma, J. Ba, Adam: A method for stochastic optimization, {ARXIV}, 2014."
    )
    assert (ref.type, ref.container, ref.year) == ("article", ARXIV, "2014")
    text = render(ref, renderer)
    assert ARXIV in text
    assert parse_reference(text).container == ARXIV


@pytest.mark.parametrize(
    "venue", ["arXiv:1412.6980v9 [cs.LG]", "arXiv preprint arXiv:cs/0112017", "arXiv:1412.6980"]
)
def test_arxiv_identifier_forms(venue):
    ref = parse_reference(f"Kingma DP, Ba J. Stochastic optimization. {venue}. 2014.")
    assert (ref.type, ref.container, ref.year) == ("article", venue, "2014")


@pytest.mark.parametrize(
    ("eprint", "container", "doi"),
    [
        ("1512.03385v2", "arXiv preprint arXiv:1512.03385v2", "10.48550/arXiv.1512.03385"),
        ("arXiv:cs/0112017", "arXiv preprint arXiv:cs/0112017", "10.48550/arXiv.cs/0112017"),
    ],
)
def test_bibtex_eprint(eprint, container, doi):
    entry = (
        "@article{e, title={Deep residual learning}, author={He, Kaiming}, year={2015}, "
        f"eprint={{{eprint}}}, archivePrefix={{arXiv}}, url={{https://arxiv.org/abs/1512.03385}}}}"
    )
    ref = parse_bib_records(entry)[0]
    assert (ref.type, ref.container, ref.doi, ref.url) == ("article", container, doi, "")
    published = reference_from_bibtex(
        {"ENTRYTYPE": "article", "journal": "Structures", "eprint": eprint, "eprinttype": "arxiv"}
    )
    assert published.container == "Structures"


@pytest.mark.parametrize("renderer", sorted(STYLES))
def test_name_suffixes_survive_every_style(renderer):
    ref = parse_reference(
        "[1] E.J. O'Brien, W.F. Baker Jr., J.Q. Smith III, K. Lee, Bridge loads, "
        "Eng. Struct. 1 (2020) 1-9."
    )
    assert _names(ref)[1:3] == [("Baker", "W.F.", "Jr"), ("Smith", "J.Q.", "III")]
    back = parse_reference(render(ref, renderer))
    count = len(back.authors)
    assert count == 4 or back.et_al
    assert (_names(back), back.title) == (_names(ref)[:count], "Bridge loads")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I-C. Yeh, Bridge loads, Eng. Struct. 1 (1998) 1-9.", ("Yeh", "I.-C.")),
        ("Yeh, I-C. (1998). Bridge loads. Engineering Structures, 1, 1-9.", ("Yeh", "I.-C.")),
        (
            "I-Cheng Yeh and Bo Park. Bridge loads. Engineering Structures, 1:1-9, 1998.",
            ("Yeh", "I-Cheng"),
        ),
        (
            "Eugene O'Brien and Bo Park. Bridge loads. Engineering Structures, 1:1-9, 1998.",
            ("O'Brien", "Eugene"),
        ),
    ],
)
def test_hyphenated_and_apostrophe_names(text, expected):
    ref = parse_reference(text)
    assert ref.title == "Bridge loads"
    assert (ref.authors[0].family, ref.authors[0].given) == expected


@pytest.mark.parametrize(
    ("text", "number", "publisher", "place"),
    [
        (
            "[1] FEMA, Seismic Performance Assessment of Buildings, FEMA P-58, "
            "Federal Emergency Management Agency, Washington, DC, 2012.",
            "FEMA P-58",
            "Federal Emergency Management Agency",
            "Washington, DC",
        ),
        (
            "Federal Emergency Management Agency. (2018). Seismic performance assessment "
            "of buildings (FEMA P-58-1). Washington, DC.",
            "FEMA P-58-1",
            "",
            "Washington, DC",
        ),
        (
            "Moehle J, Deierlein G. Framework methodology. PEER 2004/01. Berkeley, CA, 2004.",
            "PEER 2004/01",
            "",
            "Berkeley, CA",
        ),
    ],
)
def test_report_designation_is_the_number(text, number, publisher, place):
    ref = parse_reference(text)
    assert (ref.number, ref.publisher, ref.place) == (number, publisher, place)


def test_dated_european_standard_keeps_its_part():
    text = (
        "EN 1998-1:2004. Eurocode 8: Design of structures for earthquake resistance. "
        "Part 1: General rules, seismic actions and rules for buildings. CEN, Brussels, 2004."
    )
    assert format_references([text], "asce_jse") == [
        "CEN. 2004. Eurocode 8: Design of structures for earthquake resistance. Part 1: General "
        "rules, seismic actions and rules for buildings. EN 1998-1. Brussels: CEN."
    ]


@pytest.mark.parametrize(
    "text",
    [
        'Vamvatsikos, Dimitrios, and C. Allin Cornell. "Incremental dynamic analysis." '
        "Earthquake Engineering & Structural Dynamics 31.3 (2002): 491-514.",
        'Vamvatsikos, Dimitrios, and C. Allin Cornell. "Incremental dynamic analysis." '
        "Earthquake Engineering & Structural Dynamics 31, no. 3 (2002): 491-514.",
        "Vamvatsikos, D., Cornell, C.A. Incremental dynamic analysis (2002) "
        "Earthquake Engineering and Structural Dynamics, 31 (3), pp. 491-514.",
    ],
)
def test_scholar_and_scopus_exports(text):
    assert format_references([text], "asce_jse") == [
        'Vamvatsikos, D., and C. A. Cornell. 2002. "Incremental dynamic analysis." '
        "Earthq. Eng. Struct. Dyn., 31 (3), 491-514."
    ]


def test_scopus_article_number():
    ref = parse_reference("Kim, S. Wind loads (2020) Engineering Structures, 208, art. no. 110123.")
    assert (ref.title, ref.volume, ref.article_number) == ("Wind loads", "208", "110123")


@pytest.mark.parametrize(
    ("name", "abbreviation"),
    [
        ("Journal of Machine Learning Research", "J. Mach. Learn. Res."),
        ("Nature Communications", "Nat. Commun."),
        ("Expert Systems with Applications", "Expert Syst. Appl."),
        ("Case Studies in Construction Materials", "Case Stud. Constr. Mater."),
        ("Engineering Fracture Mechanics", "Eng. Fract. Mech."),
        ("Neural Networks", "Neural Netw."),
        ("Journal of the Structural Division", "J. Struct. Div."),
        ("Solar Energy", "Sol. Energy"),
        ("Machine Learning", "Mach. Learn."),
        ("Scientific Reports", "Sci. Rep."),
        ("Transportation Research Record", "Transp. Res. Rec."),
    ],
)
def test_iso4_abbreviations(name, abbreviation):
    assert abbreviate(name) == abbreviation
    assert expand(abbreviation) == name
    assert same_journal(name, abbreviation)


def test_society_suffix_and_single_word_titles():
    assert same_journal("Journal of Structural Engineering, ASCE", "J. Struct. Eng.")
    assert abbreviate("Nature") == "Nature"


@pytest.mark.parametrize(
    ("title", "expected"),
    [
        (
            r"RC columns under $P$-$\Delta$ effects: 2$^{nd}$ order",
            "RC columns under P-\u0394 effects: 2nd order",
        ),
        (r"Loads of 5 kN/m$^2$ and CO$_2$", "Loads of 5 kN/m^{2} and CO_{2}"),
        (r"Repairs from \$5 to \$10 million", "Repairs from $5 to $10 million"),
    ],
)
def test_bibtex_title_math(title, expected):
    entry = (
        f"@article{{a, author={{Kim, S.}}, title={{{title}}}, journal={{Structures}}, year=2020}}"
    )
    assert parse_bib_records(entry)[0].title == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "[1] S.M. Lee, Wind loads, Eng. Struct. (2025), in press.",
            'Lee, S. M. 2025. "Wind loads." Eng. Struct. (in press).',
        ),
        (
            "[1] S.M. Lee, Wind loads, Engineering Structures (in press).",
            'Lee, S. M. n.d. "Wind loads." Eng. Struct. (in press).',
        ),
        (
            "Lee, S.M., 2025. Wind loads. Eng. Struct. 12, 1-9.",
            'Lee, S. M. 2025. "Wind loads." Eng. Struct., 12, 1-9.',
        ),
    ],
)
def test_in_press_status(text, expected):
    assert format_references([text], "asce_jse") == [expected]
    assert format_references([expected], "asce_jse") == [expected]


def test_chapter_role_survives_asce_and_aci():
    source = [
        "B.F. Spencer, S. Nagarajaiah, Structural control, in: W.F. Chen, E.M. Lui (Eds.), "
        "Handbook of Structural Engineering, CRC Press, Boca Raton, 2005, pp. 201-245."
    ]
    tail = "Handbook of Structural Engineering. Boca Raton: CRC Press; 2005, p. 201\u201345."
    head = "[1] Spencer BF, Nagarajaiah S. Structural control. In: "
    asce = format_references(source, "asce_jse")
    assert format_references(asce, "eng_structures") == [f"{head}Chen WF, Lui EM, editors. {tail}"]
    aci = format_references(source, "aci_sj")
    assert format_references(aci, "eng_structures") == [head + tail]


def test_book_headed_by_editors():
    text = "Chen, W.F., Lui, E.M. (Eds.), 2005. Handbook. CRC Press, Boca Raton."
    ref = parse_reference(text)
    assert render(ref, "elsevier_harvard") == text
    entry = to_bibtex(ref)
    assert "editor = {Chen, W. F. and Lui, E. M.}" in entry
    assert "author =" not in entry
    assert render(parse_bib_records(entry)[0], "elsevier_harvard") == text


@pytest.mark.parametrize(
    "text",
    [
        "Paulay, T., and Priestley, M. J. N., Seismic Design of Reinforced Concrete and Masonry "
        "Buildings, John Wiley & Sons, Inc., New York, 1992, 744 pp.",
        "Nilson, A. H.; Darwin, D.; and Dolan, C. W., Design of Concrete Structures, "
        "14th edition, McGraw-Hill, New York, 2010, 795 pp.",
    ],
)
def test_an_initial_is_never_the_title(text):
    ref = parse_reference(text)
    assert (ref.type, ref.place) == ("book", "New York")
    assert ref.title.endswith(("Masonry Buildings", "Concrete Structures"))


def test_lncs_proceedings_pages_and_series():
    he = parse_reference(
        "He, K., Sun, J.: Deep residual learning for image recognition. In: CVPR, pp. 770-778 (2016)"
    )
    assert (he.type, he.container, he.pages) == ("conference", "CVPR", "770-778")
    assert format_references([he], "eccv")[0].endswith("In: CVPR. pp. 770–778 (2016)")
    unet = (
        "Brox, T.: U-Net: Convolutional networks for image segmentation. In: MICCAI 2015. "
        "LNCS, vol. 9351, pp. 234–241. Springer, Cham (2015)"
    )
    assert parse_reference(unet).pages == "234-241"
    assert format_references([unet], "eccv") == [f"1. {unet}"]
    assert all("9351" in format_references([unet], key)[0] for key in ("jbe", "kdd", "ksce_jce"))


def test_acm_article_pages_and_suffix_before_the_initials():
    svm = parse_reference(
        "Chang, C.-C., Lin, C.-J., 2011. LIBSVM: A library for support vector machines. "
        "ACM Trans. Intell. Syst. Technol. 2, 27:1-27:27."
    )
    assert (svm.type, svm.volume, svm.pages) == ("article", "2", "27:1-27:27")
    boore = parse_reference(
        "Boore DM, Lee J. Ground motion of rock. Earthq Spectra 2008; 24:99-138."
    )
    assert (boore.volume, boore.pages) == ("24", "99-138")
    smith = parse_reference(
        "Smith Jr., R.B., Jones, T., 2018. Wind loads. J. Wind Eng. Ind. Aerodyn. 180, 1-15."
    )
    author = smith.authors[0]
    assert (author.family, author.given, author.suffix) == ("Smith", "R.B.", "Jr.")


@pytest.mark.parametrize(
    ("ours", "registered", "warns"),
    [
        ("Proceedings of the IEEE", "Proceedings of the ASME", True),
        ("Trans. ASME", "Transactions of the IEEE", True),
        ("Proc. IEEE", "Proceedings of the IEEE", False),
        (
            "Struct. Des. Tall Spec. Build.",
            "The Structural Design of Tall and Special Buildings",
            False,
        ),
        ("Comput. Geotech.", "Computers and Geotechnics", False),
        ("Comput. Struct.", "Composite Structures", True),
    ],
)
def test_journal_warning_only_for_another_journal(ours, registered, warns):
    text = REF.replace("Eng. Struct.", ours)
    assert ours in text
    report = _verify(text, **{"container-title": [registered]})
    assert report["status"] == "verified"
    assert any(issue.startswith("journal ") for issue in report["issues"]) == warns
