"""Tests for finding, repairing and checking references (find-refs, verify-refs --fix, ...).

Nothing here uses the network: every lookup is answered by an injected ``fetch``.
"""

import copy
import json
import re
import urllib.parse
from pathlib import Path

import pytest

import utils.reference_verifier as rv
from cli import main
from utils.bibtex_import import _latex_to_text
from utils.citation_check import check_citations
from utils.citation_converter import sentence_case, sentence_case_titles
from utils.guidelines import list_journals, load_guideline
from utils.journal_abbrev import abbreviate
from utils.literature_search import find_references, missing_references
from utils.paper_analytics import MEASURED_NOTE, analyze_paper, reference_profile
from utils.reference_model import Author, Reference, parse_reference
from utils.reference_repair import repair_references
from utils.reference_styles import render, style_for_journal
from utils.reference_utils import validate_references
from utils.reference_verifier import (
    CrossrefCache,
    CrossrefUnavailable,
    ReferenceWarning,
    reference_from_doi,
    verify_reference,
    verify_references,
)

RECORDED = json.loads(
    (Path(__file__).parent / "fixtures" / "literature.json").read_text(encoding="utf-8")
)
ACI = "10.14359/13393"
SEIBLE = "10.1061/(asce)1090-0268(1997)1:2(52)"
MANDER = "10.1061/(asce)0733-9445(1988)114:8(1804)"
STRUCTURES = "10.1016/j.istruc.2024.107279"
COMPOSITE = "10.1016/j.compstruct.2023.116670"
ENG_STRUCT = "10.1016/j.engstruct.2024.118665"
PREPRINT = "10.2139/ssrn.5005342"
PUBLISHED = "10.1016/j.buildenv.2025.112620"
RETROFIT = [ENG_STRUCT, STRUCTURES, COMPOSITE, SEIBLE, ACI]

SAUSE_TITLE = (
    "Flexural Behavior of Concrete Columns Retrofitted with Carbon Fiber-Reinforced Polymer Jackets"
)
SAUSE = (
    f"[1] Sause R, Harries KA, Walkup SL, Pessiki S, Ricles JM. {SAUSE_TITLE}. ACI Struct J "
    f"2004;101:708-16. https://doi.org/{ACI}"
)


class FakeServices:
    """``fetch(url)`` double: recorded Crossref and OpenAlex answers, and the URLs asked for.

    ``down`` maps a part of a URL to the HTTP status (or the exception) it answers with.
    """

    def __init__(self, hits=(), down=None):
        data = copy.deepcopy(RECORDED)
        self.crossref, self.openalex = data["crossref"], data["openalex"]
        self.hits = list(hits)
        self.found = []
        self.down = dict(down or {})
        self.calls = []

    def _works(self, dois) -> list[dict]:
        return [copy.deepcopy(self.openalex[doi]) for doi in dois if self.openalex.get(doi)]

    def __call__(self, url):
        self.calls.append(url)
        plain = urllib.parse.unquote_plus(url)
        for part, answer in self.down.items():
            if part in plain:
                if isinstance(answer, Exception):
                    raise answer
                return answer, None
        parts = urllib.parse.urlsplit(url)
        query = dict(urllib.parse.parse_qsl(parts.query))
        if parts.netloc == "api.crossref.org" and parts.path == "/works":
            wanted = re.findall(r"doi:(.+?)(?=,doi:|$)", query.get("filter", "")) or self.found
            items = [self.crossref[doi] for doi in wanted if doi in self.crossref]
            return 200, {"message": {"items": items}}
        if parts.netloc == "api.crossref.org":
            message = self.crossref.get(urllib.parse.unquote(parts.path[len("/works/") :]).lower())
            return (200, {"message": message}) if message else (404, None)
        if parts.netloc == "api.openalex.org" and parts.path == "/works":
            wanted = query["filter"]
            if wanted.startswith("doi:"):
                return 200, {"results": self._works(wanted[len("doi:") :].split("|"))}
            if wanted.startswith("openalex:"):
                ids = wanted[len("openalex:") :].split(",")[0].split("|")
                found = [w for w in self.openalex.values() if w["id"].rsplit("/", 1)[-1] in ids]
                return 200, {"results": copy.deepcopy(found)}
            return 200, {"results": self._works(self.hits)}
        if parts.netloc == "api.openalex.org":
            work = self.openalex.get(urllib.parse.unquote(parts.path[len("/works/doi:") :]).lower())
            return (200, work) if work else (404, None)
        return 404, {"responseCode": 100}

    def count(self, part: str) -> int:
        return sum(part in urllib.parse.unquote_plus(url) for url in self.calls)


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path, monkeypatch):
    """Never read or write the user's real cache, and never use a real key."""
    monkeypatch.setenv("PAPERFACTORY_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("OPENALEX_API_KEY", raising=False)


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
        {"title": "Erratum to “Wind engineering in Africa” [J. Wind Eng. 95 (2007) 908–927]"},
        {"title": "“Smart” sensors for bridge monitoring"},
        {"title": 'The "weak beam" problem in reinforced concrete frames'},
        {"title": "SEISMIC RESILIENCE OF RC COLUMNS: ANALYSIS", "container": "PLANNING MALAYSIA"},
        {"pages": ""},
        {"pages": "", "issue": ""},
        {"volume": "2018", "issue": "", "pages": "", "article_number": "8796384"},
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
    assert parse_reference("Roger Leinen “A study on slabs on piles”.").title.startswith("A study")


def test_quotation_in_an_author_name_is_put_back():
    ref = parse_reference('National "R&D" Agency. 2020. Report on "smart" things. Seoul: NRDA.')
    assert ref.authors[0].literal == 'National "R&D" Agency'
    assert ref.title == 'Report on "smart" things'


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
    for title in ("Collapse of a masonry arch", "Fatigue of a Repaired Weld", "Shear Stud"):
        ref = parse_reference(f"Kim, S. (2022). {title}. Engineering Structures, 22(4), 415-423.")
        assert (ref.title, ref.container) == (title, "Engineering Structures")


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
    issues = _citation_issues("Kim (2019) tested it [1,2].", NUMBERED, "eng_structures")
    assert "Kim (2019)" in issues[0]
    author_date = [
        "Kim, S., 2020. Title one. Eng. Struct. 1, 1-2.",
        "Lee, J., 2021. Title two. Eng. Struct. 1, 3-4.",
    ]
    text = "Kim (2020), Lee (2021) and Smith (2019) agree with [1]."
    assert any("Smith (2019)" in m for m in _citation_issues(text, author_date, "jweia"))


def _reference(doi: str, journal: str = "eng_structures", index: int = 1) -> str:
    return rv.format_record(
        rv._normalise_record(RECORDED["crossref"][doi]), style=journal, index=index
    )


def test_verification_asks_for_all_dois_at_once():
    fake = FakeServices()
    refs = [_reference(doi, index=i) for i, doi in enumerate((SEIBLE, MANDER, STRUCTURES), 1)]
    report = verify_references(refs, fetch=fake)
    assert report["ok"] and len(fake.calls) == 1
    assert "filter=doi" in fake.calls[0]


def test_failed_batch_falls_back_to_single_lookups():
    fake = FakeServices(down={"/works?filter": 429})
    refs = [_reference(SEIBLE), _reference(MANDER, index=2)]
    assert verify_references(refs, fetch=fake)["ok"]
    assert len(fake.calls) == 3


def test_list_queries_are_spaced_by_a_second(monkeypatch):
    sleeps, clock = [], [100.0]

    class Response:
        status = 200

        def read(self):
            return b"{}"

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def sleep(seconds):
        sleeps.append(round(seconds, 2))
        clock[0] += seconds

    monkeypatch.setattr(rv.time, "sleep", sleep)
    monkeypatch.setattr(rv.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(rv.urllib.request, "urlopen", lambda request, timeout: Response())
    monkeypatch.setattr(rv, "_last_request", 0.0)
    monkeypatch.setattr(rv, "_last_list_request", 0.0)
    for url in ("/works?filter=a", "/works/10.1", "/works?filter=b"):
        rv._default_fetch(rv.CROSSREF_API + url)
    assert sleeps == [0.25, 0.75]


def test_openalex_budget_answer_is_not_retried(monkeypatch):
    answers = []

    def urlopen(request, timeout):
        answers.append(request.full_url)
        raise rv.urllib.error.HTTPError(request.full_url, 429, "", None, None)

    monkeypatch.setattr(rv.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(rv.urllib.request, "urlopen", urlopen)
    assert rv._default_fetch(rv.OPENALEX_API + "/works?search=x") == (429, None)
    assert len(answers) == 1


def test_authors_missing_at_crossref_are_compared_with_openalex():
    result = verify_reference(SAUSE, fetch=FakeServices())
    assert (result["status"], result["issues"]) == ("verified", [])
    assert result["record"]["authors_from"] == "OpenAlex"

    invented = SAUSE.replace("Sause R, Harries KA, Walkup SL, Pessiki S, Ricles JM", "Kim S, Lee Q")
    result = verify_reference(invented, fetch=FakeServices())
    assert result["status"] == "mismatch"
    assert "none of the authors is in OpenAlex's list" in result["issues"][0]

    partly = SAUSE.replace("Sause R, Harries KA", "Kim S, Harries KA")
    result = verify_reference(partly, fetch=FakeServices())
    assert result["status"] == "verified"
    assert result["issues"][0] == "author(s) not in OpenAlex's author list: 'Kim'"


def test_authors_that_cannot_be_checked_now_are_no_verification():
    result = verify_reference(SAUSE, fetch=FakeServices(down={"api.openalex.org": 503}))
    assert result["status"] == "error"
    assert "OpenAlex returned HTTP 503" in result["issues"][0]


def test_committee_paper_without_any_author_list_asks_for_a_check_by_hand():
    fake = FakeServices()
    fake.openalex[ACI]["authorships"] = []
    result = verify_reference(SAUSE, fetch=fake)
    assert result["status"] == "verified"
    assert result["issues"] == ["no authors are registered; compare them with the paper by hand"]


def test_openalex_failures_do_not_stop_the_crossref_checks():
    fake = FakeServices(down={"api.openalex.org": 503})
    refs = [SAUSE] * 4 + [_reference(SEIBLE, index=5)]
    report = verify_references(refs, fetch=fake)
    assert [r["status"] for r in report["results"]] == ["error"] * 4 + ["verified"]
    assert fake.count("api.openalex.org") == 1


def test_reference_from_doi_names_what_the_record_lacks():
    with pytest.warns(ReferenceWarning, match="authors taken from OpenAlex.*no pages registered"):
        text = reference_from_doi(ACI, style="aci_sj", fetch=FakeServices())
    assert text.startswith("1. Sause, R.; Harries, K. A.; Walkup, S. L.; Pessiki, S.; and Ricles")


@pytest.mark.parametrize(
    "name, family, given",
    [
        ("James M. Ricles", "Ricles", "James M."),
        ("Jan van der Berg", "van der Berg", "Jan"),
        ("H.-S. Moon", "Moon", "H.-S."),
        ("RICLES", "RICLES", ""),
        ("John B. Smith, Jr.", "Smith", "John B."),
        ("Moon, Hyun-Soo", "Moon", "Hyun-Soo"),
    ],
)
def test_openalex_names_are_split(name, family, given):
    assert rv._spelled_names(name) == [{"family": family, "given": given}]


def test_openalex_committees_suffixes_and_joined_names():
    assert rv._spelled_names("Jr.") == []
    assert [n["family"] for n in rv._spelled_names("A. Kim, and B. Lee")] == ["Kim", "Lee"]
    fake = FakeServices()
    fake.openalex[ACI]["authorships"] = [{"raw_author_name": "ACI Committee 544"}]
    with pytest.warns(ReferenceWarning):
        text = reference_from_doi(ACI, style="jweia", fetch=fake)
    assert text.startswith("ACI Committee 544, 2004. ")
    assert verify_reference(text, fetch=fake)["status"] == "verified"


def test_paper_retracted_after_it_was_cached_is_found(tmp_path, monkeypatch):
    fake = FakeServices()
    ref = _reference(STRUCTURES)
    cache = CrossrefCache(tmp_path / "c")
    assert verify_references([ref], fetch=fake, cache_dir=cache)["ok"]
    fake.crossref[STRUCTURES]["updated-by"] = [{"DOI": "10.1/notice", "type": "retraction"}]
    assert verify_references([ref], fetch=fake, cache_dir=cache)["ok"]

    later = rv.time.time() + rv.POSITIVE_TTL + 60
    monkeypatch.setattr(rv.time, "time", lambda: later)
    offline = verify_references([ref], online=False, cache_dir=cache)
    assert offline["results"][0]["status"] == "verified"
    down = FakeServices(down={"": 503})
    results = verify_references([ref] * 4, fetch=down, cache_dir=cache)["results"]
    assert {result["status"] for result in results} == {"error"}
    online = verify_references([ref], fetch=fake, cache_dir=cache)
    assert online["results"][0]["issues"][0].startswith("RETRACTED")


def test_metadata_comes_from_datacite_when_doi_org_is_down():
    doi = "10.48550/arxiv.1603.02754"
    csl = {
        "type": "article-journal",
        "title": "XGBoost: A Scalable Tree Boosting System",
        "author": [{"family": "Chen", "given": "Tianqi"}],
        "issued": {"date-parts": [[2016]]},
        "publisher": "arXiv",
        "DOI": doi,
    }

    def fetch(url):
        if "/api/handles/" in url:
            return 200, {"responseCode": 1}
        if url.startswith("https://doi.org/"):
            raise CrossrefUnavailable("the read operation timed out")
        return (200, csl) if url == f"{rv.DATACITE_CSL}/{doi}" else (404, None)

    ref = f"Chen, T., 2016. XGBoost: A Scalable Tree Boosting System. arXiv. https://doi.org/{doi}"
    result = verify_reference(ref, fetch=fetch)
    assert result["status"] == "verified", result["issues"]
    with pytest.raises(CrossrefUnavailable, match="neither doi.org nor DataCite"):
        rv._resolve_elsewhere(
            "10.5281/x", online=True, cache=None,
            fetch=lambda url: (200, {}) if "handles" in url else (503, None),
        )  # fmt: skip


def test_title_with_the_doi_of_another_paper_gets_a_suggestion():
    fake = FakeServices()
    fake.found = [SEIBLE, STRUCTURES]
    wrong = _reference(STRUCTURES).replace(STRUCTURES, MANDER)
    result = verify_reference(wrong, fetch=fake)
    assert result["status"] == "mismatch"
    assert result["suggestion"]["doi"] == STRUCTURES
    assert verify_reference(wrong, fetch=fake, search_missing=False)["suggestion"] is None


def test_preprint_is_told_its_published_version():
    fake = FakeServices()
    preprint = _reference(PREPRINT, "jweia")
    result = verify_reference(preprint, fetch=fake)
    assert result["status"] == "verified"
    assert f"published version: https://doi.org/{PUBLISHED}" in result["issues"][0]
    fake.crossref[PUBLISHED]["author"] = [{"family": "Other", "given": "A."}]
    assert verify_reference(preprint, fetch=fake)["issues"] == []


def _repaired(refs, journal="eng_structures", fake=None):
    fake = fake or FakeServices()
    results = verify_references(refs, fetch=fake)["results"]
    return repair_references(results, journal, fetch=fake)


def test_wrong_fields_are_rewritten_from_the_record_of_the_same_paper():
    good = [_reference(STRUCTURES), _reference(COMPOSITE, index=2)]
    assert _repaired(good) == []
    [repair] = _repaired([good[0].replace("2024;69", "2024;72"), good[1]])
    assert (repair["index"], repair["after"], repair["cited_as"]) == (1, good[0], None)
    assert repair["record"]["volume"] == "69"


def test_reference_with_another_papers_doi_is_repaired_by_its_title():
    fake = FakeServices()
    fake.found = [STRUCTURES]
    good = _reference(STRUCTURES)
    [repair] = _repaired([good.replace(STRUCTURES, MANDER)], fake=fake)
    assert repair["after"] == good


def test_invented_and_differently_authored_references_are_left_alone():
    fake = FakeServices()
    fake.found = [STRUCTURES, COMPOSITE]
    invented = "[1] Kim S. Imaginary dampers for tapered silos. Eng Struct 2021;233:111999."
    other_author = _reference(STRUCTURES).replace("To QB", "Kim S")
    assert _repaired([invented, other_author], fake=fake) == []


def test_repair_keeps_what_the_record_does_not_register():
    """ACI registers neither authors nor pages: the reference's own ones stay."""
    [repair] = _repaired([SAUSE.replace("2004;101", "2004;100")])
    assert repair["after"].startswith("[1] Sause R, Harries KA, Walkup SL, Pessiki S, Ricles JM.")
    assert "2004;101:708" in repair["after"]


def test_repair_names_the_changed_in_text_citation():
    wrong = _reference(MANDER, "jweia").replace("1988", "1980", 1)
    [repair] = _repaired([wrong], "jweia")
    assert repair["cited_as"] == ("Mander et al., 1980", "Mander et al., 1988")


def test_repair_drops_the_year_letter_with_the_year():
    good = _reference(MANDER, "jweia")
    [repair] = _repaired([good.replace("1988", "1980a", 1)], "jweia")
    assert repair["after"] == good
    [repair] = _repaired([good.replace("1988", "1988a", 1).replace("114", "115", 1)], "jweia")
    assert repair["after"] == good.replace("1988", "1988a", 1)


def test_topic_search_returns_confirmed_references_in_the_journal_format():
    fake = FakeServices(hits=RETROFIT)
    result = find_references("seismic retrofit of RC columns", "aci_sj", limit=5, fetch=fake)
    assert sorted(row["doi"] for row in result["found"]) == sorted(RETROFIT)
    assert validate_references(result["references"], load_guideline("aci_sj")) == []
    assert [r.split(".")[0] for r in result["references"]] == ["1", "2", "3", "4", "5"]
    assert len(result["reference_records"]) == 5
    aci = next(row for row in result["found"] if row["doi"] == ACI)
    assert aci["authors_from"] == "OpenAlex" and "Sause, R.;" in aci["reference"]
    assert fake.count("search.semantic") == 2 and fake.count("rerank=true") == 2


def test_unconfirmed_works_are_left_out_and_counted():
    fake = FakeServices(hits=[*RETROFIT, MANDER])
    del fake.crossref[SEIBLE]
    fake.crossref[STRUCTURES]["updated-by"] = [{"DOI": "10.1/n", "type": "retraction"}]
    fake.crossref[COMPOSITE]["title"] = ["An entirely different paper on concrete"]
    fake.openalex[ENG_STRUCT]["primary_location"]["source"]["is_suspected_hijacked"] = True
    result = find_references("retrofit", "jweia", limit=6, fetch=fake)
    assert {row["doi"] for row in result["found"]} == {ACI, MANDER}
    assert result["left_out"] == {
        "without a usable Crossref record": 1,
        "retracted": 1,
        "with another title at Crossref": 1,
        "from a hijacked journal": 1,
    }


def test_missing_references_are_what_the_list_cites_together():
    fake = FakeServices()
    mander = fake.openalex[MANDER]["id"]
    seible = fake.openalex[SEIBLE]["id"]
    for doi in (ENG_STRUCT, STRUCTURES, COMPOSITE):
        fake.openalex[doi]["referenced_works"] = [mander, seible]
    refs = [_reference(doi, "jweia") for doi in (ENG_STRUCT, STRUCTURES, COMPOSITE)]
    result = missing_references(refs, "jweia", fetch=fake)
    assert {row["doi"]: row["links"] for row in result["found"]} == {MANDER: 3, SEIBLE: 3}
    without_doi = _reference(SEIBLE, "jweia").split(" https://")[0]
    result = missing_references([*refs, without_doi], "jweia", fetch=fake)
    assert [row["doi"] for row in result["found"]] == [MANDER]
    assert missing_references([MANDER], "jweia", fetch=fake)["found"] == []


def test_search_stops_when_crossref_is_down():
    """It neither tries every candidate nor blames the topic."""
    fake = FakeServices(hits=RETROFIT, down={"api.crossref.org": 503})
    with pytest.raises(CrossrefUnavailable, match="Crossref returned HTTP 503"):
        find_references("retrofit", "jweia", fetch=fake)
    assert fake.count("api.crossref.org") == rv.MAX_CONSECUTIVE_FAILURES


def test_doi_that_openalex_cannot_filter_is_not_sent():
    fake = FakeServices()
    assert missing_references(["https://doi.org/10.1016/a,b"], "jweia", fetch=fake)["found"] == []
    assert fake.calls == []


def test_used_up_openalex_budget_gets_a_clear_message():
    with pytest.raises(CrossrefUnavailable, match="free daily budget.*OPENALEX_API_KEY"):
        find_references("wind", "jweia", fetch=FakeServices(down={"api.openalex.org": 429}))


def test_openalex_key_is_sent_only_when_set(monkeypatch):
    fake = FakeServices()
    find_references("wind", "jweia", fetch=fake)
    assert fake.count("api_key") == 0
    monkeypatch.setenv("OPENALEX_API_KEY", "abc")
    find_references("wind", "jweia", fetch=fake)
    assert fake.count("api_key=abc") == 4


@pytest.mark.parametrize(
    "title, expected",
    [
        (
            "Seismic Retrofit of RC Columns with LC3: A Review for Hong Kong",
            "Seismic retrofit of RC columns with LC3: A review for Hong Kong",
        ),
        (
            "SEISMIC RESILIENCE OF CFRP CONFINED RC COLUMNS: EXPERIMENTAL ANALYSIS",
            "Seismic resilience of CFRP confined RC columns: Experimental analysis",
        ),
        (
            "Low-Rise Buildings under Non-Gaussian Loads",
            "Low-rise buildings under non-Gaussian loads",
        ),
        (
            "Effect of Poisson’s Ratio on Steel–Concrete Composite Beams",
            "Effect of Poisson’s ratio on steel–concrete composite beams",
        ),
        ("PART II: MODE I FRACTURE BY IMPACT", "Part II: Mode I fracture by impact"),
        (
            "Closure to “Shear Strength of Deep Beams” by A. Park and Mina Lee",
            "Closure to “Shear strength of deep beams” by A. Park and Mina Lee",
        ),
        ("Wind loads on the Forth Road Bridge", "Wind loads on the Forth Road Bridge"),
        ("Random Forests", "Random Forests"),
        ("", ""),
    ],
)
def test_sentence_case(title, expected):
    assert sentence_case(title) == expected


def test_sentence_case_reaches_the_references_and_their_records():
    title = "Predicting Roof Pressures on a Low-Rise Structure"
    text = f"[1] Kim S. {title}. Eng Struct 2020;1:1-2."
    paper = {"references": [text], "reference_records": [{"title": title, "year": "2020"}]}
    new, changes = sentence_case_titles(paper)
    assert changes == [(title, "Predicting roof pressures on a low-rise structure")]
    assert changes[0][1] in new["references"][0]
    assert new["reference_records"][0]["title"] == changes[0][1]
    assert paper["references"] == [text]


def _list_of(journal: str, count: int, author: str = "Park, J.") -> list[str]:
    return [
        f"{author}, 2020. Title number {i} of a paper. {journal} {i}, {i}-{i + 9}."
        for i in range(1, count + 1)
    ]


def test_reference_profile_counts_journals_and_own_papers():
    refs = _list_of("Eng. Struct.", 12) + _list_of("Struct. Saf.", 8, "Kim, S.M.")
    paper = {"authors": "Sang-Min Kim, J.H. Lee", "references": refs, "sections": []}
    profile = reference_profile(paper, "struct_safety")
    assert profile["top_journal"] == {"name": "Engineering Structures", "count": 12, "share": 0.6}
    assert profile["target_journal"]["count"] == 8
    assert profile["self_citations"]["count"] == 8
    assert profile["above_measured"] == ["top_journal", "self_citations"]
    summary = analyze_paper(paper, "struct_safety")["summary"]
    assert "higher than in most papers" in summary and MEASURED_NOTE in summary


def test_reference_profile_flags_nothing_in_short_lists():
    paper = {"references": _list_of("Eng. Struct.", 10)}
    profile = reference_profile(paper)
    assert profile["above_measured"] == []
    assert profile["target_journal"] is profile["self_citations"] is None
    assert reference_profile({}) is None and "References" not in analyze_paper({})["summary"]


@pytest.fixture
def services(monkeypatch):
    fake = FakeServices(hits=RETROFIT)
    monkeypatch.setattr(rv, "_default_fetch", fake)
    return fake


def test_find_refs_output_feeds_the_other_commands(services, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PAPERFACTORY_RUNS_DIR", str(tmp_path / "runs"))
    out = tmp_path / "refs.json"
    command = ["find-refs", "retrofit of RC columns", "-j", "aci_sj", "-n", "5", "-o", str(out)]
    assert main(command) == 0
    printed = capsys.readouterr().out
    assert "5 papers, each confirmed on Crossref" in printed
    assert "Read each paper before you cite it" in printed
    assert main(["verify-refs", "-p", str(out), "--strict"]) == 0
    assert "Authors compared with OpenAlex, because Crossref lists none" in capsys.readouterr().out
    assert main(["validate-refs", "-p", str(out), "-j", "aci_sj", "--strict"]) == 0
    assert main(["new", "-t", "retrofit", "-j", "aci_sj"]) == 0
    [run] = [path.name for path in (tmp_path / "runs").iterdir()]
    assert main(["step", "save", "-r", run, "--references", str(out)]) == 0
    assert main(["verify-refs", "-r", run, "--strict"]) == 0
    assert main(["validate-refs", "-r", run, "--strict"]) == 0
    assert main(["convert-refs", "-r", run, "-s", "jweia"]) == 0


@pytest.mark.parametrize("name", ["refs.txt", "refs.bib", "refs.json"])
def test_reference_commands_read_bare_lists(services, tmp_path, name):
    path = tmp_path / name
    refs = [_reference(SEIBLE), _reference(MANDER, index=2)]
    content = {
        "refs.txt": "\n".join(refs),
        "refs.json": json.dumps(refs),
        "refs.bib": "@article{a, author={Seible, F. and Priestley, M.}, year={1997}, volume={1},"
        " title={Seismic Retrofit of RC Columns with Continuous Carbon Fiber Jackets},"
        " journal={Journal of Composites for Construction}, doi={" + SEIBLE + "}}",
    }
    path.write_text(content[name], encoding="utf-8")
    assert main(["verify-refs", "-p", str(path), "--strict"]) == 0
    assert main(["validate-refs", "-p", str(path), "-j", "eng_structures"]) == 0
    assert main(["convert-refs", "-p", str(path), "-s", "jweia"]) == 0


def test_find_refs_reports_wrong_input(services, tmp_path, capsys):
    listed = tmp_path / "refs.txt"
    listed.write_text(_reference(SEIBLE), encoding="utf-8")
    empty = tmp_path / "empty.json"
    empty.write_text("{}", encoding="utf-8")
    for arguments, message in (
        (["-p", str(empty), "-j", "jweia"], "no references to start from"),
        (["-j", "jweia"], "Give a topic or a list"),
        (["wind", "-p", str(listed), "-j", "jweia"], "Give a topic or a list"),
        (["wind"], "--journal/-j is required"),
        (["wind", "-j", "jweia", "-n", "0"], "from 1 to 50"),
        (["--doi", "abc", "-j", "jweia"], "not a DOI"),
        (["-p", str(listed), "-j", "jweia"], "No confirmed paper found"),
    ):
        assert main(["find-refs", *arguments]) == 1
        assert message in capsys.readouterr().err


def test_find_refs_advises_english_for_a_korean_topic(services, capsys):
    assert main(["find-refs", "철근콘크리트 기둥 내진보강", "-j", "jkci", "--json"]) == 0
    captured = capsys.readouterr()
    assert "English topic" in captured.err
    assert len(json.loads(captured.out)["found"]) == 5


def test_verify_refs_fix_writes_only_the_named_file(services, tmp_path, capsys):
    paper = tmp_path / "paper.json"
    wrong = _reference(MANDER, "jweia").replace("1988", "1980", 1)
    good = _reference(SEIBLE, "jweia")
    content = {"title": "T", "references": [wrong, good], "reference_records": [{}, {"key": "b"}]}
    paper.write_text(json.dumps(content), encoding="utf-8")
    before = paper.read_text(encoding="utf-8")
    assert main(["verify-refs", "-p", str(paper), "-j", "jweia", "--fix"]) == 1
    assert "--fix needs --output/-o" in capsys.readouterr().err
    out = tmp_path / "fixed.json"
    assert main(["verify-refs", "-p", str(paper), "-o", str(out)]) == 1
    assert "add --fix" in capsys.readouterr().err
    assert main(["verify-refs", "-p", str(paper), "-j", "jweia", "--fix", "-o", str(out)]) == 0
    printed = capsys.readouterr().out
    assert f"- {wrong}" in printed
    assert "change (Mander et al., 1980) to (Mander et al., 1988)" in printed
    fixed = json.loads(out.read_text(encoding="utf-8"))
    assert fixed["title"] == "T"
    assert fixed["references"] == [_reference(MANDER, "jweia"), good]
    assert fixed["reference_records"][0]["year"] == "1988"
    assert fixed["reference_records"][1] == {"key": "b"}
    assert paper.read_text(encoding="utf-8") == before


def test_convert_refs_sentence_case_lists_the_changes(tmp_path, capsys):
    path = tmp_path / "refs.txt"
    path.write_text(_reference(SEIBLE), encoding="utf-8")
    assert main(["convert-refs", "-p", str(path), "-s", "jweia"]) == 0
    assert "Seismic Retrofit of RC Columns" in capsys.readouterr().out
    assert main(["convert-refs", "-p", str(path), "-s", "jweia", "--sentence-case"]) == 0
    captured = capsys.readouterr()
    assert "Seismic retrofit of RC columns with continuous carbon fiber jackets" in captured.out
    assert "1 title(s) put in sentence case" in captured.err


def test_quoted_title_is_verified_with_its_own_year():
    title = "Closure to “Shear Strength of Beams” by A. Kim (June, 1986, Vol. 112, No. 6)"
    record = {
        "DOI": "10.5555/closure",
        "title": [
            "Closure to “\n <i>Shear Strength of Beams</i>\n ” by A. Kim (June, 1986, "
            "Vol. 112, No. 6)"
        ],
        "author": [{"family": "Kim", "given": "A."}],
        "issued": {"date-parts": [[1988]]},
        "container-title": ["Journal of Structural Engineering"],
        "volume": "114",
        "page": "10-12",
        "type": "journal-article",
    }
    for journal in ("jweia", "asce_jse", "eng_structures"):
        text = rv.format_record(rv._normalise_record(record), style=journal)
        assert title in text
        fetch = lambda url: (200, {"message": record})  # noqa: E731
        result = verify_reference(text, fetch=fetch)
        assert (result["status"], result["issues"]) == ("verified", [])
