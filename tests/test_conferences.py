"""Conference venues: per-venue minimum gates, page limits, anonymity, KIISE grades and
the conference reference renderers."""

import json

import pytest
from _paper_fixtures import figure_files, passing_paper

import cli
from pipeline.orchestrator import PaperPipeline, _gate_code, _gate_design
from utils.guidelines import list_journals, load_guideline, validate_guideline
from utils.quality_checker import (
    check_paper,
    min_body_words,
    min_figures,
    min_references,
    min_tables,
)
from utils.reference_model import Author, Reference
from utils.reference_styles import render, style_for_journal
from utils.submission_utils import submission_checklist

CONFERENCES = [
    "isscc",
    "vlsi_symp",
    "iedm",
    "cvpr",
    "iccv",
    "eccv",
    "neurips",
    "icml",
    "iclr",
    "aaai",
    "kdd",
]


def _check(result, name):
    return next((c for c in result["checks"] if c["name"] == name), None)


@pytest.fixture(scope="module")
def figs(tmp_path_factory):
    return figure_files(tmp_path_factory.mktemp("figs"))


class TestVenueModel:
    def test_eleven_conferences(self):
        venues = {j["key"]: j["venue_type"] for j in list_journals()}
        assert sorted(k for k, v in venues.items() if v == "conference") == sorted(CONFERENCES)
        assert venues["jweia"] == "journal"

    @pytest.mark.parametrize("key", CONFERENCES)
    def test_guideline_is_valid(self, key):
        assert validate_guideline(load_guideline(key)) == []

    def test_schema_rejects_bad_values(self):
        g = load_guideline("isscc")
        g["venue_type"] = "workshop"
        g["manuscript_structure"]["min_tables"] = -1
        g["manuscript_structure"]["page_limit"] = "5"
        g["indexing"]["kiise_grade"] = "B"
        issues = " ".join(validate_guideline(g))
        for field in ("venue_type", "min_tables", "page_limit", "kiise_grade"):
            assert field in issues


class TestMinimumHelpers:
    def test_journals_keep_project_minimums(self):
        g = load_guideline("jweia")
        assert (min_body_words(g), min_figures(g), min_tables(g), min_references(g)) == (
            6000,
            6,
            3,
            15,
        )

    def test_isscc_overrides(self):
        g = load_guideline("isscc")
        assert (min_body_words(g), min_figures(g), min_tables(g), min_references(g)) == (
            1300,
            7,
            0,
            8,
        )

    def test_none_guideline(self):
        assert (min_figures(None), min_tables(None), min_references(None)) == (6, 3, 15)


class TestGates:
    def test_isscc_needs_no_tables_but_seven_figures(self, figs):
        result = check_paper(passing_paper("isscc", tables=[]), "isscc", figures=figs)
        assert _check(result, "table_count")["passed"]
        assert _check(result, "table_count")["limit"] == 0
        short = check_paper(passing_paper("isscc"), "isscc", figures=figs[:6])
        assert "figure_count" in short["critical_failures"]

    def test_iclr_needs_thirty_five_references(self, figs):
        paper = passing_paper("iclr")
        assert len(paper["references"]) == 35
        assert check_paper(paper, "iclr", figures=figs)["passed"]
        assert _check(check_paper(paper, "jweia", figures=figs), "reference_count")["limit"] == 15

    def test_page_limit_warning(self, figs):
        check = _check(check_paper(passing_paper("neurips"), "neurips", figures=figs), "page_limit")
        assert check["severity"] == "warning" and not check["passed"] and check["limit"] == 9
        assert (
            _check(check_paper(passing_paper("jweia"), "jweia", figures=figs), "page_limit") is None
        )

    def test_pipeline_gates_use_venue_minimums(self):
        p = PaperPipeline("Topic", "isscc", persist=False)
        design = {"novelty": "x", "figures": list(range(7)), "tables": []}
        assert _gate_design(p, {"research_design": design}) == []
        assert any(
            "min 7" in i for i in _gate_design(p, {"research_design": {**design, "figures": [1]}})
        )
        assert "at least 7" in _gate_code(p, {"figure_paths": []})[0]


class TestChecklist:
    def test_anonymous_review_reminder(self, figs):
        items = submission_checklist(passing_paper("cvpr"), "cvpr", figures=figs)["items"]
        item = next(i for i in items if i.get("check") == "anonymous_review")
        assert not item["required"] and "affiliations" in item["note"]
        items = submission_checklist(passing_paper("vlsi_symp"), "vlsi_symp", figures=figs)["items"]
        assert not any(i.get("check") == "anonymous_review" for i in items)

    def test_venue_checklist_item(self, figs):
        paper = passing_paper("neurips")
        item = _venue_item(submission_checklist(paper, "neurips", figures=figs))
        assert not item["passed"] and not item["required"] and "Mandatory" in item["note"]
        paper["sections"].append({"heading": "NeurIPS Paper Checklist", "content": "Answers."})
        assert _venue_item(submission_checklist(paper, "neurips", figures=figs))["passed"]

    def test_llm_statement_is_critical_for_cvpr(self, figs):
        paper = passing_paper("cvpr")
        paper.pop("ai_declaration")
        result = check_paper(paper, "cvpr", figures=figs)
        assert "ai_declaration" in result["critical_failures"]


def _venue_item(checklist):
    return next(i for i in checklist["items"] if i.get("check") == "venue_checklist")


class TestKiise:
    def test_kiise_s_filter(self, capsys):
        code = cli.main(["journals", "--kiise", "S", "--json"])
        out = json.loads(capsys.readouterr().out)
        assert code == 0
        assert sorted(j["key"] for j in out) == sorted(CONFERENCES[3:])
        assert all(j["kiise_grade"] == "S" and j["venue_type"] == "conference" for j in out)

    def test_text_listing_tags(self, capsys):
        cli.main(["journals", "--kiise", "S"])
        assert "[conference, KIISE S]" in capsys.readouterr().out


REF = Reference(
    type="article",
    authors=[Author("Kim", "S."), Author("Lee", "J.-H."), Author("Park", "Hyun Woo")],
    title="Seismic fragility of RC frames",
    container="Engineering Structures",
    volume="258",
    issue="4",
    pages="1291-1318",
    year="2022",
    doi="10.1016/j.engstruct.2022.113990",
    parsed=True,
)
DOI = "https://doi.org/10.1016/j.engstruct.2022.113990"


class TestRenderers:
    @pytest.mark.parametrize(
        "renderer, expected",
        [
            (
                "ieee",
                "[1] S. Kim et al., “Seismic fragility of RC frames,” Engineering Structures, "
                "vol. 258, no. 4, pp. 1291-1318, 2022, doi: 10.1016/j.engstruct.2022.113990.",
            ),
            (
                "cvf",
                "[1] S. Kim, J.-H. Lee, and Hyun Woo Park. Seismic fragility of RC frames. "
                f"Engineering Structures, 258(4):1291–1318, 2022. {DOI}",
            ),
            (
                "iclr",
                "S. Kim, J.-H. Lee, and Hyun Woo Park. Seismic fragility of RC frames. "
                f"Engineering Structures, 258(4):1291–1318, 2022. {DOI}",
            ),
            (
                "icml",
                "Kim, S., Lee, J.-H., and Park, H. W. Seismic fragility of RC frames. "
                f"Engineering Structures, 258(4):1291–1318, 2022. {DOI}",
            ),
            (
                "lncs",
                "1. Kim, S., Lee, J.-H., Park, H.W.: Seismic fragility of RC frames. "
                f"Engineering Structures 258(4), 1291–1318 (2022) {DOI}",
            ),
            (
                "aaai",
                "Kim, S.; Lee, J.-H.; and Park, H. W. 2022. Seismic fragility of RC frames. "
                f"Engineering Structures, 258(4): 1291–1318. {DOI}",
            ),
            (
                "acm",
                "[1] S. Kim, J.-H. Lee, and Hyun Woo Park. 2022. Seismic fragility of RC frames. "
                f"Engineering Structures 258, 4 (2022), 1291–1318. {DOI}",
            ),
        ],
    )
    def test_render(self, renderer, expected):
        assert render(REF, renderer) == expected

    def test_title_less_ieee_entry(self):
        text = "[1] S. Datta et al., Science, vol. 378, pp. 733-740, 2022."
        assert render(text, style_for_journal("iedm")) == text

    @pytest.mark.parametrize(
        "key, renderer",
        [("isscc", "ieee"), ("neurips", "cvf"), ("eccv", "lncs"), ("kdd", "acm")],
    )
    def test_venue_renderer(self, key, renderer):
        assert style_for_journal(key).renderer == renderer
