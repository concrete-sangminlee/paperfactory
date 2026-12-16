"""Tests for utils.reference_verifier (Crossref DOI and metadata verification).

The default suite never touches the network: a fake ``fetch`` serves Crossref
responses recorded in tests/fixtures/crossref/ (trimmed to the fields the
verifier reads) plus a few synthetic records.  Set PAPERFACTORY_ONLINE_TESTS=1
to also run the live check against api.crossref.org.
"""

import io
import json
import os
import urllib.error
import urllib.parse
from pathlib import Path

import pytest

from utils import reference_verifier as rv
from utils.citation_converter import convert_style
from utils.reference_verifier import (
    STATUSES,
    CrossrefCache,
    CrossrefUnavailable,
    DOINotFound,
    crossref_lookup,
    crossref_search,
    format_record,
    reference_from_doi,
    title_similarity,
    verify_reference,
    verify_references,
)

FIXTURES = Path(__file__).parent / "fixtures" / "crossref"

BRE_DOI = "10.1016/j.enbuild.2017.11.045"
BRE_TITLE = (
    "Prediction of wind pressure coefficients on building surfaces using artificial neural networks"
)
BRE_REF = (
    "[1] F. Bre, J.M. Gimenez, V.D. Fachinotti, Prediction of wind pressure coefficients on "
    "building surfaces using artificial neural networks, Energy Build. 158 (2018) 1429-1441. "
    "https://doi.org/10.1016/j.enbuild.2017.11.045"
)
BRE_REF_NO_DOI = (
    "[1] F. Bre, J.M. Gimenez, V.D. Fachinotti, Prediction of wind pressure coefficients on "
    "building surfaces using artificial neural networks, Energy Build. 158 (2018) 1429-1441."
)
# Seismic demo reference [1]: the DOI belongs to an unrelated paper (Song et al.).
XIE_REF = (
    "[1] Y. Xie, J. Zhang, R. DesRoches, Damage detection using deep learning in seismic "
    "response data, Earthquake Eng. Struct. Dyn. 48 (14) (2019) 1736-1752. "
    "https://doi.org/10.1002/eqe.3228"
)
IDA_REF = (
    'Vamvatsikos, D., and Cornell, C. A. 2002. "Incremental dynamic analysis." '
    "Earthquake Eng. Struct. Dyn., 31 (3), 491-514. doi:10.1002/eqe.141"
)
MJ_DOI = "10.1016/j.engstruct.2018.01.008"
MJ_REF = (
    "[2] S. Mangalathu, J.-S. Jeon, Classification of failure mode and prediction of shear "
    "strength for reinforced concrete beam-column joints using machine learning techniques, "
    "Eng. Struct. 160 (2018) 85–94. https://doi.org/10.1016/j.engstruct.2018.01.008"
)
FAKE_DOI = "10.1016/j.jweia.2099.999999"
MOEHLE_REF = "[15] J.P. Moehle, Seismic Design of RC Buildings, McGraw-Hill, New York, 2015."


def _fixture(name):
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _work(message):
    """Wrap a synthetic record the way api.crossref.org/works/{doi} does."""
    return {"status": "ok", "message-type": "work", "message": message}


RECORDED_WORKS = {
    BRE_DOI: "10.1016_j.enbuild.2017.11.045.json",
    "10.1002/eqe.3228": "10.1002_eqe.3228.json",
    "10.1002/eqe.141": "10.1002_eqe.141.json",
    MJ_DOI: "10.1016_j.engstruct.2018.01.008.json",
}


class FakeCrossref:
    """A ``fetch(url) -> (status, json)`` double serving recorded responses.

    Unknown DOIs answer 404 at Crossref and at doi.org.  ``works`` values may
    be a payload dict or an HTTP status code; ``fail`` is raised on every call.
    """

    def __init__(self, works=None, search=None, handles=(), csl=None, fail=None):
        merged = {doi: _fixture(name) for doi, name in RECORDED_WORKS.items()}
        merged.update(works or {})
        self.works = {doi.lower(): value for doi, value in merged.items()}
        self.search = search if search is not None else _fixture("search_bre_2018.json")
        self.handles = {doi.lower() for doi in handles}
        self.csl = {doi.lower(): value for doi, value in (csl or {}).items()}
        self.fail = fail
        self.calls = []

    def __call__(self, url):
        self.calls.append(url)
        if self.fail is not None:
            raise self.fail
        parts = urllib.parse.urlsplit(url)
        if parts.netloc == "api.crossref.org":
            if parts.path == "/works":
                return (self.search, None) if isinstance(self.search, int) else (200, self.search)
            doi = urllib.parse.unquote(parts.path[len("/works/") :]).lower()
            value = self.works.get(doi)
            if value is None:
                return 404, None
            return (value, None) if isinstance(value, int) else (200, value)
        if parts.netloc == "doi.org":
            if parts.path.startswith("/api/handles/"):
                doi = urllib.parse.unquote(parts.path[len("/api/handles/") :]).lower()
                if doi in self.handles:
                    return 200, {"responseCode": 1, "handle": doi}
                return 404, {"responseCode": 100, "handle": doi}
            doi = urllib.parse.unquote(parts.path[1:]).lower()
            return (200, self.csl[doi]) if doi in self.csl else (404, None)
        raise AssertionError(f"unexpected URL {url}")

    def urls(self, host):
        return [u for u in self.calls if urllib.parse.urlsplit(u).netloc == host]


def _no_network(url):
    raise AssertionError(f"network call not expected: {url}")


@pytest.fixture(autouse=True)
def _isolated_cache(tmp_path, monkeypatch):
    """Never read or write the user's real cache from the test suite."""
    monkeypatch.setenv("PAPERFACTORY_CACHE_DIR", str(tmp_path / "default-cache"))


# ── crossref_lookup / crossref_search ────────────────────────────────────────


def test_lookup_normalises_record():
    fake = FakeCrossref()
    record = crossref_lookup(BRE_DOI, fetch=fake)
    assert fake.calls == ["https://api.crossref.org/works/10.1016%2Fj.enbuild.2017.11.045"]
    assert record["doi"] == BRE_DOI
    assert record["title"] == BRE_TITLE
    assert record["authors"] == ["Bre, F.", "Gimenez, J.M.", "Fachinotti, V.D."]
    assert record["first_author_family"] == "Bre"
    assert record["year"] == 2018
    assert record["journal"] == "Energy and Buildings"
    assert (record["volume"], record["issue"], record["pages"]) == ("158", None, "1429-1441")
    assert record["type"] == "journal-article"


def test_lookup_decodes_entities_and_prefers_print_year():
    record = crossref_lookup("10.1002/eqe.141", fetch=FakeCrossref())
    assert record["journal"] == "Earthquake Engineering & Structural Dynamics"
    assert record["year"] == 2002  # the issue year, as the paper is cited
    assert sorted(record["years"]) == [2001, 2002]  # online year kept for matching


def test_lookup_prefers_journal_issue_year_and_plain_hyphens():
    message = {
        "DOI": "10.5555/i",
        "title": ["A state\u2010of\u2010the\u2011art review"],
        "issued": {"date-parts": [[2020, 10]]},
        "published-online": {"date-parts": [[2020, 10]]},
        "journal-issue": {"issue": "8", "published-print": {"date-parts": [[2022, 6]]}},
    }
    record = crossref_lookup("10.5555/i", fetch=FakeCrossref(works={"10.5555/i": _work(message)}))
    assert record["year"] == 2022
    assert 2020 in record["years"]
    assert record["title"] == "A state-of-the-art review"


def test_lookup_year_falls_back_to_print_then_online():
    message = {"DOI": "10.5555/a", "title": ["T"], "published-online": {"date-parts": [[2020, 5]]}}
    fake = FakeCrossref(works={"10.5555/a": _work(message)})
    assert crossref_lookup("10.5555/a", fetch=fake)["year"] == 2020
    message["published-print"] = {"date-parts": [[2021, 1]]}
    assert crossref_lookup("10.5555/a", fetch=fake)["year"] == 2021


def test_lookup_uses_article_number_when_no_page():
    message = {"DOI": "10.5555/b", "title": ["T"], "article-number": "04020037"}
    record = crossref_lookup("10.5555/b", fetch=FakeCrossref(works={"10.5555/b": _work(message)}))
    assert record["pages"] == "04020037"


@pytest.mark.parametrize(
    "doi",
    [
        "https://doi.org/10.1016/j.enbuild.2017.11.045",
        "http://dx.doi.org/10.1016/j.enbuild.2017.11.045",
        "doi:10.1016/j.enbuild.2017.11.045",
        "DOI: 10.1016/J.ENBUILD.2017.11.045.",
        "  10.1016/j.enbuild.2017.11.045  ",
    ],
)
def test_lookup_accepts_doi_prefixes(doi):
    fake = FakeCrossref()
    assert crossref_lookup(doi, fetch=fake)["title"] == BRE_TITLE
    assert len(fake.calls) == 1


def test_lookup_quotes_special_characters():
    fake = FakeCrossref()
    crossref_lookup("https://doi.org/10.1061/(ASCE)ST.1943-541X.0002575", fetch=fake)
    assert fake.calls == ["https://api.crossref.org/works/10.1061%2F%28ASCE%29ST.1943-541X.0002575"]


def test_lookup_rejects_non_doi():
    with pytest.raises(ValueError):
        crossref_lookup("not-a-doi", fetch=_no_network)


def test_lookup_404_returns_none():
    assert crossref_lookup(FAKE_DOI, fetch=FakeCrossref()) is None


@pytest.mark.parametrize(
    "fake",
    [
        FakeCrossref(works={BRE_DOI: 503}),
        FakeCrossref(works={BRE_DOI: 429}),
        FakeCrossref(works={BRE_DOI: 403}),
        FakeCrossref(fail=urllib.error.URLError("proxy refused the connection")),
        FakeCrossref(fail=TimeoutError("timed out")),
        FakeCrossref(works={BRE_DOI: {"status": "ok"}}),  # 200 without a message
    ],
)
def test_lookup_unavailable_raises(fake):
    with pytest.raises(CrossrefUnavailable):
        crossref_lookup(BRE_DOI, fetch=fake)


def test_search_returns_scored_records():
    fake = FakeCrossref()
    records = crossref_search(BRE_REF_NO_DOI, rows=3, fetch=fake)
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(fake.calls[0]).query)
    assert query["rows"] == ["3"]
    assert query["query.bibliographic"][0].startswith("[1] F. Bre")
    assert [r["doi"] for r in records][0] == BRE_DOI
    assert records[0]["score"] == pytest.approx(124.3538)
    assert all(isinstance(r["score"], float) for r in records)


def test_search_empty_query_makes_no_request():
    assert crossref_search("   ", fetch=_no_network) == []


def test_search_error_raises_unavailable():
    with pytest.raises(CrossrefUnavailable):
        crossref_search("anything", fetch=FakeCrossref(search=500))


# ── verify_reference: statuses ───────────────────────────────────────────────


def test_verified_match():
    result = verify_reference(BRE_REF, 3, fetch=FakeCrossref())
    assert result["status"] == "verified"
    assert result["index"] == 3
    assert result["doi"] == BRE_DOI
    assert result["issues"] == []
    assert result["score"] == pytest.approx(1.0)
    assert result["record"]["title"] == BRE_TITLE
    assert result["suggestion"] is None
    assert set(result) == {
        "index",
        "reference",
        "doi",
        "status",
        "issues",
        "record",
        "score",
        "suggestion",
    }


def test_wrong_doi_is_title_and_author_mismatch():
    result = verify_reference(XIE_REF, fetch=FakeCrossref())
    assert result["status"] == "mismatch"
    assert result["score"] < 0.6
    issues = " | ".join(result["issues"])
    assert "title differs from Crossref record (similarity" in issues
    assert "Advancing fracture fragility assessment" in issues
    assert "first author 'Xie' not found; registered first author 'Song'" in issues
    assert "volume 48 != 49" in issues
    assert "pages 1736-1752 != 132-154" in issues


def test_title_mismatch_alone():
    ref = BRE_REF.replace(BRE_TITLE, "Neural network prediction of wind pressure on buildings")
    result = verify_reference(ref, fetch=FakeCrossref())
    assert result["status"] == "mismatch"
    assert len(result["issues"]) == 1
    assert result["issues"][0].startswith("title differs from Crossref record (similarity 0.54)")


def test_partial_title_is_verified_with_warning():
    ref = BRE_REF.replace(
        BRE_TITLE, "Wind pressure coefficient prediction for building surfaces with ANN"
    )
    result = verify_reference(ref, fetch=FakeCrossref())
    assert result["status"] == "verified"
    assert 0.6 <= result["score"] < 0.85
    assert result["issues"][0].startswith("title only partly matches the Crossref record")


def test_close_title_is_verified_without_warning():
    ref = BRE_REF.replace("using artificial neural networks", "by neural networks")
    result = verify_reference(ref, fetch=FakeCrossref())
    assert result["status"] == "verified"
    assert result["issues"] == []
    assert result["score"] >= 0.85


def test_subtitle_prefix_is_accepted():
    doi = "10.5555/subtitle"
    message = {
        "DOI": doi,
        "title": ["Seismic fragility of reinforced concrete frames: a machine learning approach"],
        "author": [{"family": "Kim", "given": "Min-Ji"}],
        "issued": {"date-parts": [[2022]]},
    }
    ref = f"M.-J. Kim, Seismic fragility of reinforced concrete frames, Eng. Struct. (2022). doi:{doi}"
    result = verify_reference(ref, fetch=FakeCrossref(works={doi: _work(message)}))
    assert result["status"] == "verified"
    assert result["issues"] == []
    assert result["score"] < 0.85  # accepted by the prefix rule, not the ratio


def test_first_author_mismatch():
    ref = BRE_REF.replace("F. Bre, J.M. Gimenez", "K. Smith, J.M. Gimenez")
    result = verify_reference(ref, fetch=FakeCrossref())
    assert result["status"] == "mismatch"
    assert result["issues"] == ["first author 'Smith' not found; registered first author 'Bre'"]


def test_first_author_out_of_order():
    ref = BRE_REF.replace("F. Bre, J.M. Gimenez", "J.M. Gimenez, F. Bre")
    result = verify_reference(ref, fetch=FakeCrossref())
    assert result["status"] == "mismatch"
    assert result["issues"] == [
        "first author 'Gimenez' is author #2 in the Crossref record; registered first author 'Bre'"
    ]


def test_first_initial_differs_is_warning():
    result = verify_reference(BRE_REF.replace("F. Bre", "K. Bre"), fetch=FakeCrossref())
    assert result["status"] == "verified"
    assert result["issues"] == ["first author initial 'K.' differs from registered 'Bre, F.'"]


def test_unknown_coauthor_is_warning():
    ref = BRE_REF.replace("V.D. Fachinotti", "H. Jeon, S.V. Deshmukh")
    result = verify_reference(ref, fetch=FakeCrossref())
    assert result["status"] == "verified"
    assert result["issues"] == ["author(s) not in the Crossref record: 'Jeon', 'Deshmukh'"]


def test_year_within_one_is_warning():
    result = verify_reference(BRE_REF.replace("(2018)", "(2017)"), fetch=FakeCrossref())
    assert result["status"] == "verified"
    assert result["issues"] == ["year 2017 != 2018 (within one year: online vs issue date)"]


def test_print_year_matches_without_warning():
    # Issued (online) 2001, printed 2002: citing the issue year is fine.
    result = verify_reference(IDA_REF, fetch=FakeCrossref())
    assert result["status"] == "verified"
    assert result["issues"] == []


def test_year_off_by_more_than_one_is_mismatch():
    result = verify_reference(BRE_REF.replace("(2018)", "(2015)"), fetch=FakeCrossref())
    assert result["status"] == "mismatch"
    assert result["issues"] == ["year 2015 != 2018"]


def test_volume_and_page_mismatch():
    ref = BRE_REF.replace("158 (2018) 1429-1441", "159 (2018) 1529-1541")
    result = verify_reference(ref, fetch=FakeCrossref())
    assert result["status"] == "mismatch"
    assert result["issues"] == ["volume 159 != 158", "pages 1529-1541 != 1429-1441"]


def test_article_number_matches_pages():
    doi = "10.1016/j.engstruct.2021.113024"
    message = {
        "DOI": doi,
        "title": [
            "Resilience-Based seismic design of buildings through multiobjective optimization"
        ],
        "author": [{"family": "Joyner", "given": "Matthew D."}],
        "issued": {"date-parts": [[2021, 11]]},
        "container-title": ["Engineering Structures"],
        "volume": "246",
        "page": "113024",
        "article-number": "113024",
    }
    ref = (
        "[5] M.D. Joyner, Resilience-based seismic design of buildings through multiobjective "
        f"optimization, Eng. Struct. 246 (2021) 113024. https://doi.org/{doi}"
    )
    result = verify_reference(ref, fetch=FakeCrossref(works={doi: _work(message)}))
    assert result["status"] == "verified", result["issues"]


def test_not_found_checks_doi_org_and_suggests():
    fake = FakeCrossref()
    ref = BRE_REF_NO_DOI + f" https://doi.org/{FAKE_DOI}"
    result = verify_reference(ref, fetch=fake)
    assert result["status"] == "not_found"
    assert result["doi"] == FAKE_DOI
    assert result["record"] is None
    assert (
        result["issues"][0] == f"DOI {FAKE_DOI} is not registered (Crossref and doi.org: not found)"
    )
    assert fake.urls("doi.org") == [f"https://doi.org/api/handles/{FAKE_DOI}"]
    assert result["suggestion"]["doi"] == BRE_DOI
    assert f"possible Crossref match: https://doi.org/{BRE_DOI}" in result["issues"][1]


def test_not_found_without_search():
    fake = FakeCrossref()
    result = verify_reference(BRE_REF_NO_DOI + f" doi:{FAKE_DOI}", fetch=fake, search_missing=False)
    assert result["status"] == "not_found"
    assert result["suggestion"] is None
    assert not any("/works?" in url for url in fake.calls)


@pytest.mark.parametrize(
    "fake",
    [
        FakeCrossref(fail=urllib.error.URLError("proxy refused the connection")),
        FakeCrossref(fail=ConnectionResetError("reset by peer")),
        FakeCrossref(works={BRE_DOI: 503}),
    ],
)
def test_network_error_is_error_not_not_found(fake):
    result = verify_reference(BRE_REF, fetch=fake)
    assert result["status"] == "error"
    assert result["issues"][0].startswith("Crossref lookup failed:")
    assert result["record"] is None


def test_handle_server_error_is_error():
    fake = FakeCrossref()

    def fetch(url):
        if "/api/handles/" in url:
            return 502, None
        return fake(url)

    result = verify_reference(BRE_REF_NO_DOI + f" doi:{FAKE_DOI}", fetch=fetch)
    assert result["status"] == "error"


def test_datacite_doi_verified_through_doi_org():
    doi = "10.5281/zenodo.3678171"
    csl = {
        "type": "dataset",
        "DOI": "10.5281/ZENODO.3678171",
        "title": "DCASE 2020 Challenge Task 2 Development Dataset",
        "author": [
            {"family": "Koizumi", "given": "Yuma"},
            {"family": "Kawaguchi", "given": "Yohei"},
        ],
        "issued": {"date-parts": [[2020, 3, 1]]},
        "publisher": "Zenodo",
    }
    ref = (
        "Koizumi, Y., & Kawaguchi, Y. (2020). DCASE 2020 Challenge Task 2 Development Dataset. "
        f"Zenodo. https://doi.org/{doi}"
    )
    fake = FakeCrossref(handles=[doi], csl={doi: csl})
    result = verify_reference(ref, fetch=fake)
    assert result["status"] == "verified", result["issues"]
    assert result["record"]["source"] == "doi.org"
    assert fake.calls[-1] == f"https://doi.org/{doi}"


def test_registered_elsewhere_without_metadata_is_error():
    doi = "10.9999/other.agency"
    fake = FakeCrossref(handles=[doi])
    result = verify_reference(f"A. Author, Some title of a report, 2020. doi:{doi}", fetch=fake)
    assert result["status"] == "error"
    assert "neither Crossref nor doi.org serves its metadata" in result["issues"][0]


def test_no_doi_gets_suggestion_from_search():
    fake = FakeCrossref()
    result = verify_reference(BRE_REF_NO_DOI, fetch=fake)
    assert result["status"] == "no_doi"
    assert result["doi"] is None
    suggestion = result["suggestion"]
    assert suggestion["doi"] == BRE_DOI
    assert suggestion["title"] == BRE_TITLE
    assert suggestion["score"] == pytest.approx(124.3538)
    assert suggestion["similarity"] >= 0.85
    assert result["issues"][0] == "no DOI in reference"
    assert len(fake.calls) == 1 and "/works?" in fake.calls[0]


def test_no_doi_without_good_match_has_no_suggestion():
    result = verify_reference(MOEHLE_REF, fetch=FakeCrossref())
    assert result["status"] == "no_doi"
    assert result["suggestion"] is None
    assert result["issues"] == ["no DOI in reference"]


@pytest.mark.parametrize(
    ("authors", "year", "expected"),
    [
        ("F. Bre, J.M. Gimenez", 2022, "10.1007/s12273-021-0881-9"),
        ("F. Bre, J.M. Gimenez", 2010, None),  # similar title, same author, other year
        ("K. Smith, J.M. Gimenez", 2022, None),  # similar title, other first author
    ],
)
def test_partial_title_suggestion_needs_author_and_year(authors, year, expected):
    ref = (
        f"{authors}, A web platform for wind pressure coefficient estimation, "
        f"Build. Simul. 15 ({year}) 1-10."
    )
    suggestion = verify_reference(ref, fetch=FakeCrossref())["suggestion"]
    assert (suggestion or {}).get("doi") == expected


def test_same_title_by_other_first_author_not_suggested():
    ref = BRE_REF_NO_DOI.replace("F. Bre, J.M. Gimenez, V.D. Fachinotti", "K. Smith")
    assert verify_reference(ref, fetch=FakeCrossref())["suggestion"] is None


def test_no_doi_search_failure_keeps_no_doi_status():
    result = verify_reference(BRE_REF_NO_DOI, fetch=FakeCrossref(search=503))
    assert result["status"] == "no_doi"
    assert result["issues"][1].startswith("Crossref search failed")


def test_no_doi_without_search_makes_no_request():
    result = verify_reference(BRE_REF_NO_DOI, fetch=_no_network, search_missing=False)
    assert result["status"] == "no_doi"


def test_offline_is_skipped_without_cache():
    result = verify_reference(BRE_REF, online=False, fetch=_no_network)
    assert result["status"] == "skipped"
    assert result["doi"] == BRE_DOI
    assert result["record"] is None


def test_offline_verifies_from_cache(tmp_path):
    cache = CrossrefCache(tmp_path)
    assert verify_reference(BRE_REF, fetch=FakeCrossref(), cache=cache)["status"] == "verified"
    result = verify_reference(BRE_REF, online=False, fetch=_no_network, cache=cache)
    assert result["status"] == "verified"
    assert result["record"]["title"] == BRE_TITLE


# ── Names ────────────────────────────────────────────────────────────────────


def _one_author_record(doi, family, given, title="Shear strength of deep beams", year=2020):
    return _work(
        {
            "DOI": doi,
            "title": [title],
            "author": [{"family": family, "given": given, "sequence": "first"}],
            "issued": {"date-parts": [[year]]},
        }
    )


@pytest.mark.parametrize(
    ("ref_author", "family", "given"),
    [
        ("J.A. Nunez", "Núñez", "José A."),  # accents in the record only
        ("J.A. Núñez", "Nunez", "Jose A."),  # accents in the reference only
        ("M. Mueller", "Müller", "Max"),  # umlaut transliteration
        ("S. Sørensen", "Sorensen", "Søren"),
        ("W. Ben Chaabene", "Chaabene", "Wassim Ben"),  # compound surname shortened
        ("J. van der Meer", "Van der Meer", "Jan"),
        ("J.-S. Jeon", "Jeon", "Jong-Su"),  # Korean, romanised
    ],
)
def test_first_author_variants_match(ref_author, family, given):
    doi = "10.5555/names"
    ref = f"{ref_author}, Shear strength of deep beams, Eng. Struct. 1 (2020) 1-10. doi:{doi}"
    fake = FakeCrossref(works={doi: _one_author_record(doi, family, given)})
    result = verify_reference(ref, fetch=fake)
    assert result["status"] == "verified", result["issues"]
    assert result["issues"] == []


def test_korean_hangul_names_match():
    doi = "10.12652/ksce.2020.40.2.123"
    message = {
        "DOI": doi,
        "title": ["철근콘크리트 보의 전단강도 예측"],
        "author": [{"family": "김", "given": "철수"}, {"family": "이", "given": "영희"}],
        "issued": {"date-parts": [[2020, 4]]},
        "container-title": ["대한토목학회논문집"],
        "volume": "40",
        "issue": "2",
        "page": "123-130",
    }
    ref = (
        "[3] 김철수, 이영희, 철근콘크리트 보의 전단강도 예측, 대한토목학회논문집 40 (2) (2020) "
        f"123-130. https://doi.org/{doi}"
    )
    result = verify_reference(ref, fetch=FakeCrossref(works={doi: _work(message)}))
    assert result["status"] == "verified", result["issues"]
    assert result["record"]["authors"] == ["김철수", "이영희"]


def test_korean_hangul_vs_romanised_is_warning_only():
    doi = "10.5555/hangul"
    ref = f"김철수, Shear strength of deep beams, Eng. Struct. 1 (2020) 1-10. doi:{doi}"
    fake = FakeCrossref(works={doi: _one_author_record(doi, "Kim", "Cheol-Su")})
    result = verify_reference(ref, fetch=fake)
    assert result["status"] == "verified"
    assert result["issues"] == [
        "first author '김철수' not compared with registered first author 'Kim'"
    ]


def test_swapped_given_and_family_name_is_warning_only():
    doi = "10.5555/swapped"
    ref = f"J.-S. Jeon, Shear strength of deep beams, Eng. Struct. 1 (2020) 1-10. doi:{doi}"
    fake = FakeCrossref(works={doi: _one_author_record(doi, "Jong-Su", "Jeon")})
    result = verify_reference(ref, fetch=fake)
    assert result["status"] == "verified"
    assert "matches the registered given name" in result["issues"][0]


def test_mangalathu_reference_verifies():
    result = verify_reference(MJ_REF, fetch=FakeCrossref())
    assert result["status"] == "verified", result["issues"]


def test_unparsed_reference_falls_back_to_text_search():
    # No recognisable layout: the title and author are looked up in the raw text.
    ref = f"Bre F et al 2018 {BRE_TITLE} Energy and Buildings vol 158 doi {BRE_DOI}"
    result = verify_reference(ref, fetch=FakeCrossref())
    assert result["status"] == "verified", result["issues"]


def test_title_similarity_normalises_markup_and_accents():
    assert (
        title_similarity(
            "<i>In situ</i> tests of the {Pont} Neuf", "In-situ tests of the pont neuf"
        )
        == 1.0
    )
    assert title_similarity("Béton & acier", "beton and acier") == 1.0
    assert title_similarity("", "anything") == 0.0


# ── Cache ────────────────────────────────────────────────────────────────────


def test_cache_hit_avoids_fetch(tmp_path):
    cache = CrossrefCache(tmp_path)
    fake = FakeCrossref()
    first = crossref_lookup(BRE_DOI, fetch=fake, cache=cache)
    assert len(fake.calls) == 1
    assert list((tmp_path / "crossref").glob("*.json"))
    again = crossref_lookup(f"https://doi.org/{BRE_DOI.upper()}", fetch=_no_network, cache=cache)
    assert again == first
    # A new cache object on the same directory sees the stored entry.
    assert crossref_lookup(BRE_DOI, fetch=_no_network, cache=CrossrefCache(tmp_path)) == first


def test_negative_cache(tmp_path, monkeypatch):
    cache = CrossrefCache(tmp_path, negative_ttl=3600)
    fake = FakeCrossref()
    assert crossref_lookup(FAKE_DOI, fetch=fake, cache=cache) is None
    assert crossref_lookup(FAKE_DOI, fetch=_no_network, cache=cache) is None
    assert len(fake.calls) == 1
    entry = cache.get(CrossrefCache.doi_key(FAKE_DOI))
    assert entry["found"] is False and entry["data"] is None

    # Once expired, a negative entry is fetched again online ...
    later = rv.time.time() + 7200
    monkeypatch.setattr(rv.time, "time", lambda: later)
    assert cache.get(CrossrefCache.doi_key(FAKE_DOI)) is None
    assert crossref_lookup(FAKE_DOI, fetch=fake, cache=cache) is None
    assert len(fake.calls) == 2
    # ... but still used offline.
    assert cache.get(CrossrefCache.doi_key(FAKE_DOI), allow_stale=True)["found"] is False


def test_not_found_is_cached_including_doi_org(tmp_path):
    cache = CrossrefCache(tmp_path)
    ref = BRE_REF_NO_DOI + f" doi:{FAKE_DOI}"
    assert verify_reference(ref, fetch=FakeCrossref(), cache=cache)["status"] == "not_found"
    again = verify_reference(ref, fetch=_no_network, cache=cache)
    assert again["status"] == "not_found"
    assert again["suggestion"]["doi"] == BRE_DOI  # the search is cached too
    offline = verify_reference(ref, online=False, cache=cache)
    assert offline["status"] == "not_found"


def test_single_file_cache(tmp_path):
    path = tmp_path / "snapshot.json"
    cache = CrossrefCache(path)
    assert cache.single_file
    crossref_lookup(BRE_DOI, fetch=FakeCrossref(), cache=cache)
    crossref_lookup(FAKE_DOI, fetch=FakeCrossref(), cache=cache)
    content = json.loads(path.read_text(encoding="utf-8"))
    assert set(content) == {f"doi:{BRE_DOI}", f"doi:{FAKE_DOI}"}
    assert (
        crossref_lookup(BRE_DOI, fetch=_no_network, cache=CrossrefCache(path))["title"] == BRE_TITLE
    )
    cache.clear()
    assert not path.exists()


def test_cache_ignores_corrupt_entries(tmp_path):
    cache = CrossrefCache(tmp_path)
    crossref_lookup(BRE_DOI, fetch=FakeCrossref(), cache=cache)
    for entry in (tmp_path / "crossref").glob("*.json"):
        entry.write_text("{not json", encoding="utf-8")
    fake = FakeCrossref()
    assert crossref_lookup(BRE_DOI, fetch=fake, cache=cache)["title"] == BRE_TITLE
    assert len(fake.calls) == 1


def test_default_cache_dir_from_env(tmp_path, monkeypatch):
    monkeypatch.setenv("PAPERFACTORY_CACHE_DIR", str(tmp_path / "x"))
    assert CrossrefCache().path == tmp_path / "x"
    monkeypatch.delenv("PAPERFACTORY_CACHE_DIR")
    assert CrossrefCache().path == Path.home() / ".cache" / "paperfactory"


# ── verify_references ────────────────────────────────────────────────────────


def test_verify_references_counts_and_index_alignment():
    refs = [BRE_REF, None, "", XIE_REF, "   ", MOEHLE_REF, BRE_REF_NO_DOI + f" doi:{FAKE_DOI}"]
    report = verify_references(refs, fetch=FakeCrossref())
    assert [r["index"] for r in report["results"]] == [1, 4, 6, 7]
    assert [r["status"] for r in report["results"]] == [
        "verified",
        "mismatch",
        "no_doi",
        "not_found",
    ]
    assert report["counts"] == {
        "verified": 1,
        "mismatch": 1,
        "not_found": 1,
        "no_doi": 1,
        "error": 0,
        "skipped": 0,
    }
    assert set(report["counts"]) == set(STATUSES)
    assert report["ok"] is False
    assert report["online"] is True
    assert report["summary"] == "1 verified, 1 mismatch, 1 not_found, 1 no_doi"


def test_verify_references_string_input_and_ok():
    text = f"{BRE_REF}\n\n{IDA_REF}\n   \n{MJ_REF}\n"
    report = verify_references(text, fetch=FakeCrossref())
    assert [r["index"] for r in report["results"]] == [1, 2, 3]
    assert report["ok"] is True
    assert report["counts"]["verified"] == 3


def test_verify_references_empty():
    report = verify_references(None, fetch=_no_network)
    assert report["results"] == [] and report["ok"] is True


def test_verify_references_offline_makes_no_requests():
    report = verify_references([BRE_REF, BRE_REF_NO_DOI], online=False, fetch=_no_network)
    assert [r["status"] for r in report["results"]] == ["skipped", "no_doi"]
    assert report["online"] is False and report["ok"] is False


def test_verify_references_fetches_duplicates_once():
    fake = FakeCrossref()
    report = verify_references([BRE_REF, BRE_REF], fetch=fake)
    assert report["ok"] is True
    assert len(fake.calls) == 1


def test_verify_references_injected_fetch_never_writes_default_cache(tmp_path):
    verify_references([BRE_REF], fetch=FakeCrossref())
    assert not (tmp_path / "default-cache").exists()


def test_verify_references_cache_dir(tmp_path):
    verify_references([BRE_REF], fetch=FakeCrossref(), cache_dir=tmp_path / "c")
    report = verify_references([BRE_REF], fetch=_no_network, cache_dir=tmp_path / "c")
    assert report["ok"] is True


def test_verify_references_stops_after_repeated_failures():
    fake = FakeCrossref(fail=urllib.error.URLError("network is unreachable"))
    refs = [BRE_REF, XIE_REF, IDA_REF, MJ_REF, BRE_REF_NO_DOI]
    report = verify_references(refs, fetch=fake)
    statuses = [r["status"] for r in report["results"]]
    assert statuses == ["error", "error", "error", "error", "no_doi"]
    assert len(fake.calls) == 3
    assert report["results"][3]["issues"][0].startswith("not checked: Crossref unavailable")


def test_verify_references_delay_between_requests(monkeypatch):
    sleeps = []
    monkeypatch.setattr(rv.time, "sleep", sleeps.append)
    verify_references([BRE_REF, IDA_REF], fetch=FakeCrossref(), delay=0.5)
    assert sleeps == [0.5]


# ── reference_from_doi ───────────────────────────────────────────────────────


def test_reference_from_doi_numbered_exact():
    ref = reference_from_doi(BRE_DOI, style="numbered", index=7, fetch=FakeCrossref())
    assert ref == (
        "[7] F. Bre, J.M. Gimenez, V.D. Fachinotti, Prediction of wind pressure coefficients on "
        "building surfaces using artificial neural networks, Energy and Buildings 158 (2018) "
        "1429-1441. https://doi.org/10.1016/j.enbuild.2017.11.045"
    )


@pytest.mark.parametrize("style", ["numbered", "author_date", "apa"])
@pytest.mark.parametrize("doi", [BRE_DOI, "10.1002/eqe.141", MJ_DOI])
def test_reference_from_doi_styles(style, doi):
    fake = FakeCrossref()
    record = crossref_lookup(doi, fetch=fake)
    ref = reference_from_doi(doi, style=style, fetch=fake)
    assert record["title"] in ref
    assert str(record["year"]) in ref
    assert f"https://doi.org/{doi}" in ref
    # The generated reference verifies against its own record.
    assert verify_reference(ref, fetch=fake)["status"] == "verified"


@pytest.mark.parametrize("style", ["author_date", "apa"])
def test_reference_from_doi_matches_citation_converter(style):
    fake = FakeCrossref()
    numbered = reference_from_doi(BRE_DOI, fetch=fake)
    assert (
        reference_from_doi(BRE_DOI, style=style, fetch=fake) == convert_style([numbered], style)[0]
    )


def test_reference_from_doi_hyphenated_initials():
    ref = reference_from_doi(MJ_DOI, style="apa", fetch=FakeCrossref())
    assert ref.startswith("Mangalathu, S., & Jeon, J.-S. (2018).")


def test_reference_from_doi_not_found_raises_lookup_error():
    with pytest.raises(DOINotFound) as info:
        reference_from_doi(FAKE_DOI, fetch=FakeCrossref())
    assert isinstance(info.value, LookupError)


@pytest.mark.parametrize(
    "fake",
    [
        FakeCrossref(works={BRE_DOI: 503}),
        FakeCrossref(fail=urllib.error.URLError("timed out")),
        FakeCrossref(fail=TimeoutError("timed out")),
    ],
)
def test_reference_from_doi_unavailable(fake):
    with pytest.raises(CrossrefUnavailable):
        reference_from_doi(BRE_DOI, fetch=fake)


def test_reference_from_doi_malformed_doi_is_lookup_and_value_error():
    with pytest.raises(rv.InvalidDOI) as info:
        reference_from_doi("not a doi", fetch=_no_network)
    assert isinstance(info.value, LookupError) and isinstance(info.value, ValueError)


def test_reference_from_doi_rejects_unknown_style():
    with pytest.raises(ValueError):
        reference_from_doi(BRE_DOI, style="chicago", fetch=_no_network)


def test_format_record_book_chapter_and_hangul():
    record = {
        "doi": "10.5555/chapter",
        "title": "Seismic isolation",
        "authors": [],
        "author_details": [{"family": "김", "given": "철수"}, {"literal": "ACI Committee 318"}],
        "year": 2019,
        "journal": "Handbook of Earthquake Engineering",
        "pages": "1-20",
        "type": "book-chapter",
        "publisher": "Springer",
    }
    ref = format_record(record, style="numbered", index=2)
    assert ref == (
        "[2] 김철수, ACI Committee 318, Seismic isolation, in: Handbook of Earthquake "
        "Engineering, Springer, 2019, pp. 1-20. https://doi.org/10.5555/chapter"
    )


# ── Default fetcher (urllib), without network ────────────────────────────────


class _Response(io.BytesIO):
    def __init__(self, status, payload):
        super().__init__(json.dumps(payload).encode("utf-8"))
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _http_error(url, code, body=b"", headers=None):
    from email.message import Message

    msg = Message()
    for key, value in (headers or {}).items():
        msg[key] = value
    return urllib.error.HTTPError(url, code, "error", msg, io.BytesIO(body))


@pytest.fixture
def urlopen(monkeypatch):
    """Replace urllib's urlopen; queue answers (responses or exceptions) in ``.answers``."""

    class Opener:
        answers = []
        requests = []

        def __call__(self, request, timeout=None):
            self.requests.append((request, timeout))
            answer = self.answers.pop(0)
            if isinstance(answer, BaseException):
                raise answer
            return answer

    opener = Opener()
    opener.answers, opener.requests, opener.sleeps = [], [], []
    monkeypatch.setattr(rv.urllib.request, "urlopen", opener)
    monkeypatch.delenv("PAPERFACTORY_USER_AGENT", raising=False)
    monkeypatch.setattr(rv, "MIN_REQUEST_INTERVAL", 0.0)
    monkeypatch.setattr(rv.time, "sleep", opener.sleeps.append)
    return opener


def test_default_fetch_success_and_headers(urlopen):
    urlopen.answers.append(_Response(200, {"message": {"DOI": BRE_DOI}}))
    status, payload = rv._default_fetch("https://api.crossref.org/works/10.5555%2Fx")
    assert status == 200 and payload == {"message": {"DOI": BRE_DOI}}
    request, timeout = urlopen.requests[0]
    assert timeout == rv.TIMEOUT
    agent = request.get_header("User-agent")
    assert agent.startswith("PaperFactory/")
    # No URL, e-mail or other identifying data unless the user opts in via the env var.
    assert "http" not in agent and "@" not in agent and " " not in agent
    assert request.get_header("Accept") == "application/json"


def test_default_fetch_doi_org_negotiates_csl(urlopen):
    urlopen.answers.append(_Response(200, {"title": "x"}))
    rv._default_fetch("https://doi.org/10.5281/zenodo.1")
    assert urlopen.requests[0][0].get_header("Accept") == "application/vnd.citationstyles.csl+json"


def test_user_agent_override(urlopen, monkeypatch):
    monkeypatch.setenv("PAPERFACTORY_USER_AGENT", "MyTool/2.0")
    urlopen.answers.append(_Response(200, {}))
    rv._default_fetch("https://api.crossref.org/works/10.5555%2Fx")
    assert urlopen.requests[0][0].get_header("User-agent") == "MyTool/2.0"


def test_default_fetch_honours_retry_after_on_429(urlopen):
    url = "https://api.crossref.org/works/10.5555%2Fx"
    urlopen.answers += [
        _http_error(url, 429, headers={"Retry-After": "2"}),
        _Response(200, {"ok": 1}),
    ]
    assert rv._default_fetch(url) == (200, {"ok": 1})
    assert len(urlopen.requests) == 2
    assert urlopen.sleeps == [2.0]


def test_default_fetch_backs_off_on_repeated_429(urlopen):
    url = "https://api.crossref.org/works/10.5555%2Fx"
    urlopen.answers += [_http_error(url, 429) for _ in range(rv.RATE_LIMIT_RETRIES + 1)]
    assert rv._default_fetch(url) == (429, None)
    assert len(urlopen.requests) == rv.RATE_LIMIT_RETRIES + 1
    assert urlopen.sleeps == [1.0, 2.0, 4.0]
    urlopen.answers += [_http_error(url, 429) for _ in range(rv.RATE_LIMIT_RETRIES + 1)]
    with pytest.raises(CrossrefUnavailable):
        crossref_lookup("10.5555/x", fetch=rv._default_fetch)


def test_default_fetch_retries_server_error_once(urlopen):
    url = "https://api.crossref.org/works/10.5555%2Fx"
    urlopen.answers += [_http_error(url, 503), _http_error(url, 503)]
    assert rv._default_fetch(url) == (503, None)
    assert len(urlopen.requests) == 2
    assert urlopen.sleeps == [1.5]
    urlopen.answers += [_http_error(url, 502), _Response(200, {"ok": 1})]
    assert rv._default_fetch(url) == (200, {"ok": 1})


def test_default_fetch_404_not_retried(urlopen):
    url = "https://api.crossref.org/works/10.5555%2Fx"
    urlopen.answers.append(_http_error(url, 404, b"Resource not found."))
    assert rv._default_fetch(url) == (404, None)
    assert len(urlopen.requests) == 1


def test_default_fetch_connection_error(urlopen):
    urlopen.answers += [urllib.error.URLError("refused"), urllib.error.URLError("refused")]
    with pytest.raises(CrossrefUnavailable):
        rv._default_fetch("https://api.crossref.org/works/10.5555%2Fx")
    assert len(urlopen.requests) == 2


def test_default_fetch_timeout_not_retried(urlopen):
    urlopen.answers.append(urllib.error.URLError(TimeoutError("timed out")))
    with pytest.raises(CrossrefUnavailable):
        rv._default_fetch("https://api.crossref.org/works/10.5555%2Fx")
    assert len(urlopen.requests) == 1


# ── Live check (opt-in) ──────────────────────────────────────────────────────


@pytest.mark.skipif(
    os.environ.get("PAPERFACTORY_ONLINE_TESTS") != "1",
    reason="live Crossref test; set PAPERFACTORY_ONLINE_TESTS=1",
)
def test_live_crossref():
    fabricated = (
        "[2] A. Author, An invented study of wind loads, J. Wind Eng. Ind. Aerodyn. 999 (2099) "
        f"999999. https://doi.org/{FAKE_DOI}"
    )
    report = verify_references([BRE_REF, fabricated], cache_dir=False, search_missing=False)
    assert [r["status"] for r in report["results"]] == ["verified", "not_found"], [
        r["issues"] for r in report["results"]
    ]
