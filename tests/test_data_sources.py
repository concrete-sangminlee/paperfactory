"""Tests for utils.data_sources (curated public dataset catalogue).

The default suite is offline.  Set PAPERFACTORY_ONLINE_TESTS=1 to also check
that every catalogue URL answers and every citation DOI resolves.
"""

import os
import re
import urllib.error
import urllib.parse
import urllib.request

import pytest

from utils.data_sources import (
    ACCESS_LEVELS,
    FIELDS,
    MAIN_FIELDS,
    REQUIRED_KEYS,
    SOURCES,
    general_repositories,
    get_source,
    list_fields,
    list_sources,
    resolve_field,
    suggest_sources,
)


class TestListSources:
    def test_returns_all(self):
        sources = list_sources()
        assert len(sources) >= 7

    def test_filter_by_wind(self):
        sources = list_sources("wind_engineering")
        assert len(sources) >= 2
        assert all("wind_engineering" in s["fields"] for s in sources)

    def test_filter_by_earthquake(self):
        sources = list_sources("earthquake_engineering")
        assert len(sources) >= 3


class TestGetSource:
    def test_valid_key(self):
        s = get_source("tpu")
        assert s["name"] == "TPU Aerodynamic Database"
        assert "url" in s

    def test_invalid_key_raises(self):
        with pytest.raises(KeyError):
            get_source("nonexistent")

    def test_all_sources_have_required_fields(self):
        for key in ["tpu", "peer_nga", "cesmd", "nist_aero", "designsafe", "knet", "cosmos"]:
            s = get_source(key)
            assert "name" in s
            assert "url" in s
            assert "description" in s
            assert "access" in s


class TestSuggestSources:
    def test_wind_topic(self):
        sources = suggest_sources("wind pressure prediction on low-rise buildings")
        assert len(sources) >= 1
        assert sources[0]["key"] in ("tpu", "nist_aero")

    def test_earthquake_topic(self):
        sources = suggest_sources(
            "seismic damage assessment of RC frames using ground motion records"
        )
        assert len(sources) >= 2

    def test_no_match(self):
        sources = suggest_sources("quantum computing optimization")
        assert len(sources) == 0

    def test_sorted_by_relevance(self):
        sources = suggest_sources("wind pressure aerodynamic database low-rise roof")
        if len(sources) >= 2:
            assert sources[0]["relevance_score"] >= sources[1]["relevance_score"]


class TestSuggestSourcesRegressions:
    @pytest.mark.parametrize(
        "topic",
        [
            "deterministic analysis of window glass",  # "nist" in deterministic, "wind" in window
            "throughput of output data",  # "tpu" in output/throughput
            "brainstorm session about shakedown analysis",  # "storm", "shake"
            "globally optimal winding layout",  # "global" -> globally, "wind" -> winding
        ],
    )
    def test_no_substring_false_positives(self, topic):
        assert suggest_sources(topic) == []

    def test_hyphen_and_plural_variants_match(self):
        keys = {s["key"]: s for s in suggest_sources("strong-motion records of earthquakes")}
        assert "strong motion" in keys["knet"]["matched_keywords"]
        assert keys["cosmos"]["relevance_score"] == 2
        tpu = next(
            s for s in suggest_sources("low rise buildings under winds") if s["key"] == "tpu"
        )
        assert set(tpu["matched_keywords"]) == {"wind", "low-rise"}

    def test_response_spectra(self):
        assert [s["key"] for s in suggest_sources("response spectra matching")] == ["peer_nga"]

    def test_empty_or_none_topic(self):
        assert suggest_sources("") == []
        assert suggest_sources(None) == []

    def test_relevance_score_counts_matched_keywords(self):
        for s in suggest_sources("wind pressure on low-rise roofs"):
            assert s["relevance_score"] == len(s["matched_keywords"])


class TestRegistryIsolation:
    def test_get_source_returns_copy(self):
        get_source("tpu")["fields"].append("LEAK")
        assert "LEAK" not in get_source("tpu")["fields"]

    def test_list_sources_returns_copies_with_keys(self):
        sources = list_sources()
        sources[0]["name"] = "LEAK"
        sources[0]["data_types"].clear()
        fresh = list_sources()
        assert fresh[0]["name"] != "LEAK" and fresh[0]["data_types"]
        assert all("key" in s for s in fresh)
        assert get_source(fresh[0]["key"])["name"] == fresh[0]["name"]

    def test_suggest_sources_returns_deep_copies(self):
        suggest_sources("wind")[0]["data_types"].append("LEAK")
        assert all("LEAK" not in s["data_types"] for s in list_sources())


# ── Catalogue schema ─────────────────────────────────────────────────────────


class TestCatalogueSchema:
    @pytest.mark.parametrize("key", sorted(SOURCES))
    def test_required_keys_and_types(self, key):
        s = get_source(key)
        for k in REQUIRED_KEYS:
            assert k in s and s[k], f"{key}: missing {k}"
        assert s["url"].startswith("https://")
        assert s["access"] in ACCESS_LEVELS
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", s["verified"])
        assert isinstance(s["keywords"], list) and isinstance(s["data_types"], list)
        assert set(s["fields"]) <= set(FIELDS)
        # Every source belongs to at least one of the five CLAUDE.md fields.
        assert set(s["fields"]) & set(MAIN_FIELDS)
        for doi_key in ("citation_doi", "paper_doi"):
            if s.get(doi_key):
                assert re.match(r"^10\.\d{4,9}/\S+$", s[doi_key])

    def test_unique_names_and_urls(self):
        names = [s["name"] for s in SOURCES.values()]
        urls = [s["url"] for s in SOURCES.values()]
        assert len(names) == len(set(names))
        assert len(urls) == len(set(urls))

    def test_every_main_field_has_sources(self):
        counts = {f["field"]: f["count"] for f in list_fields()}
        assert set(MAIN_FIELDS) <= set(counts)
        for field in MAIN_FIELDS:
            assert counts[field] >= 4, field

    def test_no_bare_generic_keywords(self):
        generic = {
            "pressure",
            "roof",
            "concrete",
            "building",
            "steel",
            "energy",
            "global",
            "experimental",
            "japan",
            "acceleration",
            "data",
            "structure",
        }
        for key, s in SOURCES.items():
            assert not generic & set(s["keywords"]), key

    def test_general_repositories(self):
        repos = general_repositories()
        assert repos and all(r["url"].startswith("https://") for r in repos)
        repos[0]["name"] = "LEAK"
        assert general_repositories()[0]["name"] != "LEAK"


class TestFields:
    def test_aliases_and_case(self):
        assert resolve_field("Building-Materials") == "building_materials"
        assert resolve_field("reliability") == "structural_reliability"
        assert resolve_field("seismic") == "earthquake_engineering"

    def test_unknown_field_suggests(self):
        with pytest.raises(ValueError, match="building_materials"):
            list_sources("matrials")

    @pytest.mark.parametrize("field", MAIN_FIELDS)
    def test_list_by_main_field(self, field):
        sources = list_sources(field)
        assert len(sources) >= 4
        assert all(field in s["fields"] for s in sources)

    def test_structural_lists_more_than_tpu(self):
        keys = {s["key"] for s in list_sources("structural_engineering")}
        assert {"tpu", "peer_nga", "peer_spd", "sdnet2018"} <= keys


# ── Ranking across fields ────────────────────────────────────────────────────


class TestRankingAcrossFields:
    @pytest.mark.parametrize(
        "topic, expected_first",
        [
            ("cyclic behavior of reinforced concrete columns", {"peer_spd", "aci369_columns"}),
            ("wind pressure prediction on low-rise buildings", {"tpu", "nist_aero"}),
            ("construction site safety helmet detection", {"shwd", "pictor_ppe"}),
            ("excavator detection on construction sites", {"acid"}),
            (
                "concrete compressive strength prediction with machine learning",
                {"uci_concrete"},
            ),
            (
                "Ensemble ML prediction of compressive strength of recycled aggregate concrete",
                {"uci_concrete"},
            ),
            ("embodied carbon of concrete mixes", {"ec3"}),
            ("reliability analysis of steel frames", {"rprepo", "jcss_pmc"}),
            ("probabilistic seismic hazard analysis for a bridge site", {"usgs_hazard"}),
            ("bridge deterioration modeling with NBI condition ratings", {"nbi"}),
            ("building energy consumption prediction", {"bdg2"}),
            ("building energy efficiency prediction", {"uci_energy_efficiency"}),
            ("thermal comfort in naturally ventilated offices", {"ashrae_thermal_comfort"}),
            ("crack detection on concrete bridges", {"sdnet2018", "codebrim", "metu_crack"}),
        ],
    )
    def test_field_topic_gets_relevant_source_first(self, topic, expected_first):
        sources = suggest_sources(topic)
        assert sources and sources[0]["key"] in expected_first

    @pytest.mark.parametrize(
        "topic",
        [
            "lateral earth pressure on retaining walls",  # bare "pressure"
            "green roof thermal performance",  # bare "roof"
            "pore pressure in saturated soils",
            "traffic flow forecasting on highways",
            "global supply chain of structural steel",
            "experimental study of timber connections",
        ],
    )
    def test_unrelated_topics_get_nothing(self, topic):
        assert suggest_sources(topic) == []

    @pytest.mark.parametrize(
        "topic",
        [
            "concrete compressive strength prediction with machine learning",
            "building energy consumption prediction",
            "construction site safety helmet detection",
            "reliability analysis of steel frames",
            "thermal comfort in office buildings",
        ],
    )
    def test_non_wind_seismic_topics_get_no_wind_or_seismic_db(self, topic):
        hazard = {"tpu", "nist_aero", "peer_nga", "cesmd", "designsafe", "knet", "cosmos"}
        assert not hazard & {s["key"] for s in suggest_sources(topic)}

    def test_field_filter_and_limit(self):
        assert [s["key"] for s in suggest_sources("crack detection", field="materials")] == [
            "sdnet2018",
            "codebrim",
        ]
        assert len(suggest_sources("wind pressure on low-rise roofs", limit=1)) == 1
        with pytest.raises(ValueError):
            suggest_sources("wind", field="nope")

    def test_specific_phrases_break_ties(self):
        keys = [s["key"] for s in suggest_sources("seismic hazard curves")]
        assert keys[0] == "usgs_hazard"


# ── Live link check (opt-in) ─────────────────────────────────────────────────

_ONLINE = os.environ.get("PAPERFACTORY_ONLINE_TESTS") == "1"
_UA = {"User-Agent": "Mozilla/5.0 (paperfactory link check)"}


def _status(url):
    req = urllib.request.Request(url, headers=_UA)
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


@pytest.mark.skipif(not _ONLINE, reason="live link check; set PAPERFACTORY_ONLINE_TESTS=1")
@pytest.mark.parametrize(
    "url",
    sorted({s["url"] for s in SOURCES.values()} | {r["url"] for r in general_repositories()}),
)
def test_live_url_answers(url):
    status = _status(url)
    # 403/429 from bot protection still proves the page exists.
    assert status < 400 or status in (403, 429), f"{url}: HTTP {status}"


@pytest.mark.skipif(not _ONLINE, reason="live DOI check; set PAPERFACTORY_ONLINE_TESTS=1")
@pytest.mark.parametrize(
    "doi",
    sorted({s[k] for s in SOURCES.values() for k in ("citation_doi", "paper_doi") if s.get(k)}),
)
def test_live_doi_resolves(doi):
    url = "https://doi.org/api/handles/" + urllib.parse.quote(doi, safe="/")
    req = urllib.request.Request(url, headers=_UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        assert b'"responseCode":1' in r.read().replace(b" ", b"")


def test_claude_md_lists_catalogue_size():
    from pathlib import Path

    text = (Path(__file__).resolve().parent.parent / "CLAUDE.md").read_text(encoding="utf-8")
    assert f"지원 데이터셋 (총 {len(SOURCES)}개)" in text
