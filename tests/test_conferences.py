"""Conference venues: per-venue minimum gates, page limits, anonymity, KIISE grades and
the conference reference renderers."""

import json
from dataclasses import replace

import pytest
from _paper_fixtures import figure_files, passing_paper

import cli
from pipeline.orchestrator import PaperPipeline, _gate_code, _gate_design
from utils.guidelines import list_journals, load_guideline, validate_guideline
from utils.quality_checker import (
    PAGE_ESTIMATE_MARGIN,
    check_paper,
    estimate_venue_pages,
    min_body_words,
    min_figures,
    min_references,
    min_tables,
)
from utils.reference_model import Author, Reference, parse_reference
from utils.reference_styles import format_references, render, style_for_journal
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
KIISE_S_WAVE2 = (
    "acl emnlp naacl ismb miccai icfp oopsla popl pldi cav lics focs stoc soda socg podc crypto "
    "eurocrypt ccs ndss sp usenix_security ase fse icse issta osdi nsdi fast usenix_atc sosp "
    "eurosys sigmetrics asplos hpca isca micro pact dac sc ppopp rtas rtss conext infocom mobicom "
    "mobisys sigcomm icde sigmod pods vldb icdm cikm sigir wsdm www chi uist siggraph "
    "siggraph_asia ieee_vr ismar ieee_vis ubicomp"
).split()
CONFERENCES += KIISE_S_WAVE2
AI_TEXT_BANNED = ["ismb", "osdi", "nsdi", "fast", "usenix_atc"]


def _check(result, name):
    return next((c for c in result["checks"] if c["name"] == name), None)


@pytest.fixture(scope="module")
def figs(tmp_path_factory):
    return figure_files(tmp_path_factory.mktemp("figs"))


class TestVenueModel:
    def test_seventy_six_conferences(self):
        venues = {j["key"]: j["venue_type"] for j in list_journals()}
        assert sorted(k for k, v in venues.items() if v == "conference") == sorted(CONFERENCES)
        assert len(CONFERENCES) == 76 and venues["jweia"] == "journal"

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

    @pytest.mark.parametrize(
        "key, expected",
        [("popl", (7500, 0, 0, 15)), ("sigcomm", (8500, 10, 2, 60)), ("miccai", (2300, 2, 1, 20))],
    )
    def test_wave_two_minimums(self, key, expected):
        g = load_guideline(key)
        assert (min_body_words(g), min_figures(g), min_tables(g), min_references(g)) == expected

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

    @pytest.mark.parametrize("key", CONFERENCES)
    def test_minimum_paper_fits_the_page_limit(self, key):
        structure = load_guideline(key)["manuscript_structure"]
        paper = {"sections": [{"content": "word " * structure["min_body_words"]}]}
        pages = estimate_venue_pages(
            paper, load_guideline(key), structure["min_figures"], structure["min_tables"]
        )
        assert pages <= (structure["page_limit"] or pages) + PAGE_ESTIMATE_MARGIN

    def test_pipeline_gates_use_venue_minimums(self):
        p = PaperPipeline("Topic", "isscc", persist=False)
        design = {"novelty": "x", "figures": list(range(7)), "tables": []}
        assert _gate_design(p, {"research_design": design}) == []
        assert any(
            "min 7" in i for i in _gate_design(p, {"research_design": {**design, "figures": [1]}})
        )
        assert "at least 7" in _gate_code(p, {"figure_paths": []})[0]


class TestAiTextPolicy:
    @pytest.mark.parametrize("key", AI_TEXT_BANNED)
    def test_banned_venues_fail_until_human_text(self, key, figs):
        assert load_guideline(key)["submission_notes"]["ai_text_rule"]
        paper = passing_paper(key)
        paper.pop("text_authorship", None)
        result = check_paper(paper, key, figures=figs)
        assert "ai_text_policy" in result["critical_failures"]
        assert (
            "does not accept text written by generative AI"
            in _check(result, "ai_text_policy")["message"]
        )
        paper["text_authorship"] = "human"
        assert _check(check_paper(paper, key, figures=figs), "ai_text_policy")["passed"]

    def test_checklist_item_is_required(self, figs):
        paper = passing_paper("osdi")
        paper.pop("text_authorship")
        items = submission_checklist(paper, "osdi", figures=figs)["items"]
        item = next(i for i in items if i.get("check") == "ai_text_policy")
        assert item["required"] and not item["passed"]

    @pytest.mark.parametrize("key", ["uist", "sosp", "kdd"])
    def test_other_venues_have_no_check(self, key, figs):
        assert _check(check_paper(passing_paper(key), key, figures=figs), "ai_text_policy") is None

    def test_schema(self):
        g = load_guideline("nsdi")
        g["submission_notes"]["ai_text_prohibited"] = "yes"
        assert any("ai_text_prohibited" in i for i in validate_guideline(g))
        g["submission_notes"]["ai_text_prohibited"] = True
        del g["submission_notes"]["ai_text_rule"]
        assert any("ai_text_rule" in i for i in validate_guideline(g))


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
                f"Engineering Structures 258(4), 1291–1318 (2022). {DOI}",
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
            (
                "ieeetran",
                "[1] S. Kim, J.-H. Lee, and H. W. Park, “Seismic fragility of RC frames,” "
                "Engineering Structures, vol. 258, no. 4, pp. 1291–1318, 2022, "
                "doi: 10.1016/j.engstruct.2022.113990.",
            ),
            (
                "acl",
                "S. Kim, J.-H. Lee, and Hyun Woo Park. 2022. Seismic fragility of RC frames. "
                f"Engineering Structures, 258(4):1291–1318. {DOI}",
            ),
            (
                "lipics",
                "1 S. Kim, J.-H. Lee, and Hyun Woo Park. Seismic fragility of RC frames. "
                "Engineering Structures, 258(4):1291–1318, 2022. "
                "doi:10.1016/j.engstruct.2022.113990.",
            ),
            (
                "alpha",
                "[KLP22] S. Kim, J.-H. Lee, and Hyun Woo Park. Seismic fragility of RC frames. "
                "Engineering Structures, 258(4):1291–1318, 2022. "
                "doi:10.1016/j.engstruct.2022.113990.",
            ),
            (
                "acmtog",
                "S. Kim, J.-H. Lee, and Hyun Woo Park. 2022. Seismic fragility of RC frames. "
                f"Engineering Structures 258, 4 (2022), 1291–1318. {DOI}",
            ),
            (
                "vgtc",
                "[1] S. Kim, J.-H. Lee, and H. W. Park. Seismic fragility of RC frames. "
                "Engineering Structures, 258(4):1291–1318, 2022. "
                "doi: 10.1016/j.engstruct.2022.113990",
            ),
            (
                "oup",
                "Kim S, Lee J-H, Park HW. Seismic fragility of RC frames. Eng Struct "
                f"2022;258:1291–318. {DOI}.",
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

    def test_wave_two_renderers(self):
        expected = {
            **dict.fromkeys(["acl", "emnlp", "naacl"], "acl"),
            "ismb": "oup",
            **dict.fromkeys(["miccai", "cav", "crypto", "eurocrypt"], "lncs"),
            **dict.fromkeys(["lics", "socg"], "lipics"),
            **dict.fromkeys(["focs", "stoc"], "alpha"),
            **dict.fromkeys(["soda", "usenix_security", "osdi", "nsdi", "fast"], "cvf"),
            **dict.fromkeys(
                "ndss sp ase icse hpca micro icde icdm rtas rtss infocom".split(), "ieeetran"
            ),
            **dict.fromkeys(["siggraph", "siggraph_asia"], "acmtog"),
            **dict.fromkeys(["ieee_vr", "ismar", "ieee_vis"], "vgtc"),
        }
        renderers = {k: style_for_journal(k).renderer for k in KIISE_S_WAVE2}
        assert {k: renderers[k] for k in expected} == expected
        assert {v for k, v in renderers.items() if k not in expected} == {"acm"}

    def test_pacmpl_options(self):
        spec = style_for_journal("popl")
        assert (spec.renderer, spec.doi_format, spec.month) == ("acm", "doi:{doi}", True)
        text = render(replace(REF, month="Oct."), spec)
        assert text.endswith("258, 4 (Oct. 2022), 1291–1318. doi:10.1016/j.engstruct.2022.113990")
        assert "(Oct. 2022)" not in render(replace(REF, month="Oct."), "acm")

    def test_renderer_options_schema(self):
        g = load_guideline("popl")
        g["references"]["renderer_options"] = {"doi_format": 1}
        assert any("renderer_options" in i for i in validate_guideline(g))

    def test_ieeetran_keeps_two_authors_and_et_al(self):
        two = replace(REF, authors=REF.authors[:2])
        assert render(two, "ieeetran").startswith("[1] S. Kim and J.-H. Lee, “")
        assert render(replace(REF, et_al=True, authors=REF.authors[:1]), "ieeetran").startswith(
            "[1] S. Kim et al., “"
        )

    @pytest.mark.parametrize(
        "authors, label",
        [
            ([Author("Bombieri", "E.")], "Bom22"),
            ([Author("Boyer", "R. S."), Author("Moore", "J")], "BM22"),
            ([Author(n, "A.") for n in ("Gu", "Hu", "Li", "Ma", "Xu")], "GHL+22"),
        ],
    )
    def test_alpha_labels(self, authors, label):
        assert render(replace(REF, authors=authors), "alpha").startswith(f"[{label}] ")

    def test_alpha_list_sorted_by_label(self):
        refs = [
            replace(REF, authors=[Author("Bombieri", "E.")]),
            replace(REF, authors=[Author("Bisoyi", "S."), Author("Dinesh", "K.")]),
        ]
        out = format_references(refs, "focs")
        assert [o[:6] for o in out] == ["[BD22]", "[Bom22"]

    def test_oup_cuts_four_authors_to_three(self):
        four = replace(REF, authors=[*REF.authors, Author("Choi", "M.")])
        assert render(four, "oup").startswith("Kim S, Lee J-H, Park HW, et al. Seismic")

    def test_bare_number_and_alpha_labels_are_stripped(self):
        ref = replace(REF, authors=[Author("Kim", "Seonghyun"), Author("Lee", "Jae-Hoon")])
        assert parse_reference("16 " + render(ref, "lipics")[2:]).authors[0].family == "Kim"
        assert parse_reference(render(ref, "alpha")).title == "Seismic fragility of RC frames"


def test_icml_2027_requires_an_ai_disclosure():
    result = check_paper({"title": "T"}, "icml")
    assert "ai_declaration" in result["critical_failures"]
