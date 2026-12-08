"""Quality gates: one severity model for check_paper, submission_checklist and
review_paper, journal-mandatory items, the score, and ``paperfactory finalize``.

Each test class names the review finding it pins (pipe-03, chk-01, ...).
"""

from __future__ import annotations

import copy
import datetime
import json
import os

import pytest
from _paper_fixtures import (
    GATE_FIELDS,
    add_citations,
    figure_files,
    journal_references,
    real_tables,
)

import cli
from utils.ai_reviewer import detect_study_type, review_paper
from utils.quality_checker import (
    FAIL_SCORE_CAP,
    PASS_SCORE_FLOOR,
    SEVERITY_WEIGHTS,
    check_paper,
    count_limitations,
    count_prior_comparisons,
    find_placeholders,
    journal_requirements,
    load_guideline,
    resolve_figures,
)
from utils.submission_utils import generate_cover_letter, key_findings, submission_checklist
from utils.template_system import generate_skeleton

THIS_YEAR = datetime.date.today().year
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _refs(n=19, journal="eng_structures", year=None):
    """References in the journal's own entry format (critical outside Elsevier)."""
    return journal_references(journal, n, year)


def good(journal="eng_structures", cite=True, **overrides):
    """A paper that passes every gate of *journal* (numbered references)."""
    base = {
        **GATE_FIELDS,
        "title": "Machine Learning Prediction of Wind Pressure on Low-Rise Roofs",
        "authors": "S.M. Lee, J.H. Kim",
        "abstract": "Results show that the model achieved R2 = 0.95. " + " ".join(["word"] * 130),
        "keywords": "wind pressure; machine learning; low-rise building; roof",
        "highlights": ["Highlight number one", "Highlight number two", "Highlight number three"],
        "sections": [
            {
                "heading": "INTRODUCTION",
                "content": "However, a research gap remains. This study proposes a novel model. "
                + " ".join(["intro"] * 1500),
            },
            {
                "heading": "METHODOLOGY",
                "content": "The machine learning models were evaluated with 10-fold "
                "cross-validation and random seed 42. " + " ".join(["method"] * 1500),
            },
            {
                "heading": "RESULTS",
                "content": "Table 1 and Fig. 1 compare the RMSE; the proposed model outperforms "
                "the baseline. " + " ".join(["result"] * 1800),
            },
            {"heading": "DISCUSSION", "content": " ".join(["discussion"] * 700)},
            {"heading": "CONCLUSIONS", "content": " ".join(["text"] * 600)},
        ],
        "tables": real_tables(3),
        "references": _refs(journal=journal),
        "figure_captions": [f"Fig. {i}. Caption {i}." for i in range(1, 8)],
        "data_availability": "Data will be made available on request.",
    }
    if journal == "aci_sj":
        base["title"] = "Shear Strength of Reinforced Concrete Beams"
        base["sections"].insert(
            1, {"heading": "RESEARCH SIGNIFICANCE", "content": " ".join(["sig"] * 80)}
        )
    if journal == "eesd":
        base["novelty_statement"] = "- A new damage model.\n- A new dataset."
    base.update(overrides)
    return add_citations(base) if cite else base


def _check(result, name):
    return next((c for c in result["checks"] if c["name"] == name), None)


def _item(result, prefix):
    return next((i for i in result["items"] if i["description"].startswith(prefix)), None)


def _write(tmp_path, paper, name="paper.json"):
    path = tmp_path / name
    path.write_text(json.dumps(paper), encoding="utf-8")
    return str(path)


def _run(capsys, *argv):
    code = cli.main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


@pytest.mark.parametrize("journal", ["eng_structures", "jweia", "aci_sj", "eesd", "asce_jse"])
def test_good_fixture_passes(journal, figs):
    paper = good(journal)
    result = check_paper(paper, journal, figures=figs[:7])
    assert result["passed"] is True, result["summary"]
    assert submission_checklist(paper, journal, figures=figs[:7])["checks_passed"] is True


# ── tst-02: severities are pinned ────────────────────────────────────────────

#: Every check whose severity does not depend on the journal.
FIXED_SEVERITY = {
    "placeholders": "critical",
    "abstract_word_count": "critical",
    "body_word_count": "critical",
    "required_sections": "critical",
    "reference_count": "critical",
    "duplicate_references": "critical",
    "figure_count": "critical",
    "figure_captions": "critical",
    "table_count": "critical",
    "title": "critical",
    "title_length": "critical",
    "authors": "critical",
    "competing_interests": "critical",
    "ai_artwork": "critical",
    "novelty_statement": "critical",
    "research_significance": "critical",
    "word_equivalents": "critical",
    "citations": "critical",
    "references_verified": "critical",
    "journal_sections": "warning",
    "abstract_word_minimum": "warning",
    "body_word_limit": "warning",
    "recent_references": "warning",
    "reference_style": "warning",
    "reference_dois": "warning",
    "figure_caption_count": "warning",
    "title_style": "warning",
    "ai_use_policy": "warning",
    "word_equivalents_upper": "warning",
    "page_estimate": "warning",
    "prior_comparisons": "warning",
    "limitations": "warning",
    "citation_format": "warning",
}

#: Journal-dependent severities: (journal, check) -> severity.
JOURNAL_SEVERITY = {
    ("eng_structures", "keywords"): "critical",  # Keywords listed in the structure
    ("asce_jse", "keywords"): "warning",  # optional for ASCE
    ("eng_structures", "highlights"): "critical",  # required
    ("jbe", "highlights"): "warning",  # encouraged, checked when provided
    ("eng_structures", "data_availability"): "critical",
    ("ksce_jce", "data_availability"): "warning",  # "encouraged"
    ("eng_structures", "ai_declaration"): "critical",  # Elsevier AI policy
    ("eesd", "ai_declaration"): "warning",  # no AI rule in the guideline data
    ("jweia", "graphical_abstract"): "warning",  # optional, checked when provided
    ("asce_jse", "practical_applications"): "warning",  # optional, checked when provided
    ("eng_structures", "figure_files"): "critical",  # files listed -> must exist
    ("eng_structures", "reference_format"): "warning",  # Elsevier: any style at submission
    ("aci_sj", "reference_format"): "critical",  # exact entry format elsewhere
}


class TestSeverityModel:
    def _all_checks(self, figs):
        runs = [
            check_paper(good(), "eng_structures", figures=figs[:7] + ["missing.png"]),
            check_paper(good(figure_captions=["Fig. 1."] * 9), "eng_structures", figures=figs[:7]),
            check_paper(good("aci_sj"), "aci_sj", figures=figs[:7]),
            check_paper(_apply("aci_sj", {"_pad": 2500}, figs), "aci_sj", figures=figs[:7]),
            check_paper(good("eesd"), "eesd", figures=figs[:7]),
            check_paper(good(title="The analysis"), "asce_jse", figures=figs[:7]),
            check_paper(good(), "ksce_jce", figures=figs[:7]),
            check_paper(good(ai_generated_figures=[figs[0]]), "jbe", figures=figs[:7]),
        ]
        return [c for r in runs for c in r["checks"]]

    def test_fixed_severities(self, figs):
        seen = {}
        for c in self._all_checks(figs):
            if c["name"] in FIXED_SEVERITY:
                seen.setdefault(c["name"], set()).add(c["severity"])
        for name, severities in seen.items():
            assert severities == {FIXED_SEVERITY[name]}, name
        unseen = set(FIXED_SEVERITY) - set(seen) - {"references_verified", "abstract_word_minimum"}
        assert not unseen, f"checks never produced: {unseen}"

    def test_every_check_has_a_known_severity(self, figs):
        for c in self._all_checks(figs):
            assert c["severity"] in SEVERITY_WEIGHTS
            assert c["name"] in FIXED_SEVERITY or any(n == c["name"] for _j, n in JOURNAL_SEVERITY)

    @pytest.mark.parametrize("key", sorted(JOURNAL_SEVERITY))
    def test_journal_dependent_severities(self, key, figs):
        journal, name = key
        extra = {}
        if name == "graphical_abstract":
            extra["graphical_abstract"] = "missing_ga.png"
        if name == "practical_applications":
            extra["practical_applications"] = "Too short."
        if name == "highlights" and journal == "jbe":
            extra["highlights"] = ["x" * 90] * 3
        figures = figs[:7] + (["missing.png"] if name == "figure_files" else [])
        result = check_paper(good(journal, **extra), journal, figures=figures)
        assert _check(result, name)["severity"] == JOURNAL_SEVERITY[key]


#: (journal, check name, overrides applied before citations are added)
def _critical_breaks(figs):
    long_title = "Shear Strength of Reinforced Concrete Beams with Steel Fibres and Stirrups x"
    return [
        ("eng_structures", "placeholders", {"authors": "[FILL AUTHORS]"}),
        ("eng_structures", "placeholders", {"tables": real_tables(3) + [{"caption": "T4."}]}),
        ("eng_structures", "abstract_word_count", {"abstract": ""}),
        ("eng_structures", "abstract_word_count", {"abstract": " ".join(["w"] * 260)}),
        (
            "eng_structures",
            "body_word_count",
            {
                "sections": [
                    {"heading": "INTRODUCTION", "content": "intro " * 900},
                    {"heading": "METHODS", "content": "m " * 900},
                    {"heading": "RESULTS", "content": "r " * 900},
                    {"heading": "CONCLUSIONS", "content": "c " * 900},
                ]
            },
        ),
        (
            "eng_structures",
            "required_sections",
            {
                "sections": [
                    {"heading": "INTRODUCTION", "content": "intro " * 3000},
                    {"heading": "RESULTS", "content": "r " * 3100},
                ]
            },
        ),
        ("eng_structures", "reference_count", {"references": _refs(10)}),
        ("eng_structures", "duplicate_references", {"references": _refs(19) + [_refs(1)[0]]}),
        ("eng_structures", "table_count", {"tables": real_tables(2)}),
        ("eng_structures", "keywords", {"keywords": "; ".join("abcdefgh")}),
        ("eng_structures", "keywords", {"keywords": ""}),
        ("eng_structures", "highlights", {"highlights": ["One", "Two"]}),
        ("eng_structures", "highlights", {"highlights": ["x" * 86, "Two", "Three"]}),
        ("eng_structures", "title", {"title": "Short"}),
        ("aci_sj", "title_length", {"title": long_title}),
        ("eng_structures", "authors", {"authors": ""}),
        ("eng_structures", "data_availability", {"data_availability": ""}),
        ("eng_structures", "competing_interests", {"conflict_of_interest": ""}),
        ("eng_structures", "ai_declaration", {"ai_declaration": ""}),
        ("jbe", "ai_artwork", {"ai_generated_figures": [figs[0]]}),
        ("eesd", "novelty_statement", {"novelty_statement": ""}),
        ("eesd", "novelty_statement", {"novelty_statement": "word " * 120}),
        ("aci_sj", "word_equivalents", {"_pad": 9000}),
        ("aci_sj", "research_significance", {"_rs": 150}),
    ]


def _apply(journal, overrides, figs):
    overrides = dict(overrides)
    pad = overrides.pop("_pad", 0)
    rs = overrides.pop("_rs", 0)
    paper = good(journal, **overrides)
    if pad:
        paper["sections"][2]["content"] += " pad" * pad
    if rs:
        paper["sections"][1]["content"] = " ".join(["sig"] * rs)
    return paper


class TestEachCriticalCheckBlocks:
    """For each critical check: breaking it fails check_paper, the checklist, the
    reviewer's decision and ``paperfactory check --strict``."""

    def test_cases(self, figs, tmp_path, capsys):
        for i, (journal, name, overrides) in enumerate(_critical_breaks(figs)):
            paper = _apply(journal, overrides, figs)
            result = check_paper(paper, journal, figures=figs[:7])
            assert name in result["critical_failures"], (name, result["summary"])
            assert result["passed"] is False
            assert result["score"] <= FAIL_SCORE_CAP
            checklist = submission_checklist(paper, journal, figures=figs[:7], quality=result)
            assert not checklist["checks_passed"] and not checklist["ready"], name
            review = review_paper(paper, journal, figures=figs[:7], quality=result)
            assert not review["decision"].startswith(("Accept", "Minor")), name
            path = _write(tmp_path, paper, f"p{i}.json")
            code, _, _ = _run(
                capsys, "check", "-p", path, "-j", journal, "-f", *figs[:7], "--strict"
            )
            assert code == 1, name

    def test_figure_breaks(self, figs, tmp_path, capsys):
        paper = good()
        # pipe-04 / chk-12 / cli-10: a missing file is not a figure.
        result = check_paper(paper, "eng_structures", figures=figs[:6] + ["nope.png"])
        assert _check(result, "figure_count")["value"] == 6
        assert "figure_files" in result["critical_failures"]
        result = check_paper(paper, "eng_structures", figures=[f"missing{i}.png" for i in range(7)])
        assert _check(result, "figure_count")["value"] == 0 and result["passed"] is False
        path = _write(tmp_path, paper)
        code, _, _ = _run(
            capsys,
            "check",
            "-p",
            path,
            "-j",
            "eng_structures",
            "-f",
            "a.png,b.png,c.png,d.png,e.png,f.png,g.png",
            "--strict",
        )
        assert code == 1
        # Fewer captions than figure files.
        short = good(figure_captions=["Fig. 1. Only one."])
        assert (
            "figure_captions"
            in check_paper(short, "eng_structures", figures=figs[:7])["critical_failures"]
        )

    def test_short_abstract_passes_but_empty_fails(self):
        # (tst-02: the old test_short_abstract_fails actually asserted a pass)
        short = check_paper(good(abstract="Two words."), "eng_structures")
        assert _check(short, "abstract_word_count")["passed"] is True
        empty = check_paper(good(abstract=""), "eng_structures")
        assert _check(empty, "abstract_word_count")["passed"] is False
        assert "abstract_word_count" in empty["critical_failures"]


# ── pipe-03 / ana-04: template placeholders ─────────────────────────────────


class TestPlaceholders:
    def _skeleton_with_body(self):
        sk = generate_skeleton("ml_comparison", "wind", "eng_structures")
        full = good(cite=False)
        for key in ("sections", "references", "abstract", "keywords", "highlights"):
            sk[key] = copy.deepcopy(full[key])
        return add_citations(sk)

    def test_skeleton_fails_the_gate(self, figs):
        sk = self._skeleton_with_body()
        result = check_paper(sk, "eng_structures", figures=figs[:6])
        assert "placeholders" in result["critical_failures"]
        where = _check(result, "placeholders")["value"]
        assert "authors" in where and "data_availability" in where
        assert any(w.startswith("figure_captions[") for w in where)
        assert any(w.startswith("tables[") for w in where)
        assert "ai_declaration" in where and "conflict_of_interest" in where
        # [PLAN] captions and empty tables do not count
        caption_only = check_paper(sk, "eng_structures")
        assert _check(caption_only, "figure_count")["value"] == 0
        assert _check(caption_only, "table_count")["value"] == 0
        checklist = submission_checklist(sk, "eng_structures", figures=figs[:6])
        assert not checklist["checks_passed"] and not checklist["ready"]
        assert _item(checklist, "No template placeholders")["passed"] is False

    def test_markers(self):
        assert find_placeholders({"abstract": "Results TBD."}) == ["abstract"]
        assert find_placeholders({"title": "[Fill title here]"}) == ["title"]
        assert find_placeholders({"_template": "[FILL]", "title": "A todo list"}) == []
        assert find_placeholders(
            {"tables": [{"caption": "T1.", "headers": ["A"], "rows": []}]}
        ) == ["tables[0] (empty)"]

    def test_export_strict_refuses_and_plain_export_warns(self, figs, tmp_path, capsys):
        path = _write(tmp_path, self._skeleton_with_body())
        out_dir = tmp_path / "out"
        code, _, err = _run(
            capsys,
            "export",
            "-p",
            path,
            "-j",
            "eng_structures",
            "-f",
            *figs[:6],
            "-o",
            out_dir,
            "--strict",
        )
        assert code == 1 and "placeholders" in err
        assert not out_dir.exists() or not list(out_dir.iterdir())
        code, _, err = _run(capsys, "export", "-p", path, "-j", "eng_structures", "-o", out_dir)
        assert code == 0 and "placeholders" in err and "no figure files" in err


# ── chk-01 / chk-02 / chk-04 / chk-13 ──────────────────────────────────────


class TestJournalMandatoryItems:
    def test_missing_mandatory_items_fail_check_paper(self, figs, tmp_path, capsys):
        paper = good(keywords="", highlights=[], data_availability="")
        result = check_paper(paper, "eng_structures", figures=figs[:7])
        assert {"keywords", "highlights", "data_availability"} <= set(result["critical_failures"])
        assert result["passed"] is False and result["score"] <= FAIL_SCORE_CAP
        path = _write(tmp_path, paper)
        code, _, _ = _run(
            capsys, "check", "-p", path, "-j", "eng_structures", "-f", *figs[:7], "--strict"
        )
        assert code == 1

    def test_checklist_never_ready_when_check_paper_fails(self, figs):
        # chk-02: body far below 6,000 words used to leave the checklist ready.
        paper = good(
            sections=[
                {"heading": "INTRODUCTION", "content": "intro " * 300},
                {"heading": "METHODOLOGY", "content": "m " * 300},
                {"heading": "RESULTS AND DISCUSSION", "content": "r " * 300},
                {"heading": "CONCLUSIONS", "content": "c " * 82},
            ]
        )
        quality = check_paper(paper, "eng_structures", figures=figs[:7])
        assert quality["critical_failures"] == ["body_word_count"]
        checklist = submission_checklist(paper, "eng_structures", figures=figs[:7])
        assert not checklist["checks_passed"] and not checklist["ready"]
        assert checklist["quality"]["critical_failures"] == ["body_word_count"]
        assert _item(checklist, "Body length")["passed"] is False

    def test_checklist_required_items_mirror_critical_checks(self, figs):
        paper = good()
        quality = check_paper(paper, "eng_structures", figures=figs[:7])
        severity = {c["name"]: c["severity"] for c in quality["checks"]}
        for item in submission_checklist(paper, "eng_structures", figures=figs[:7])["items"]:
            if item.get("check") in severity:
                assert item["required"] == (severity[item["check"]] == "critical"), item

    def test_coi_needs_a_declaration(self, figs):
        # chk-04: "Thanks to TPU" in the acknowledgments is not a COI statement.
        paper = good(conflict_of_interest="", acknowledgments="We thank TPU for the database.")
        for journal in ("eng_structures", "buildings_mdpi", "autom_constr"):
            checklist = submission_checklist(paper, journal, figures=figs[:7])
            assert _item(checklist, "Conflict of interest")["passed"] is False
            assert _item(checklist, "Conflict of interest")["required"] is True
            assert not checklist["checks_passed"] and not checklist["ready"]
        ok = good(
            conflict_of_interest="", acknowledgments="The authors declare no competing interests."
        )
        assert _item(submission_checklist(ok, "eng_structures"), "Conflict of interest")["passed"]

    def test_duplicates_do_not_count_toward_minimum(self, figs):
        # chk-13: 10 unique + 5 repeated references used to reach the 15 minimum.
        refs = _refs(10)
        refs += [r.replace(f"[{i + 1}]", f"[{i + 11}]") for i, r in enumerate(refs[:5])]
        result = check_paper(good(references=refs), "eng_structures", figures=figs[:7])
        assert _check(result, "reference_count")["value"] == 10
        assert {"reference_count", "duplicate_references"} <= set(result["critical_failures"])
        review = review_paper(good(references=refs), "eng_structures", figures=figs[:7])
        assert any("unique" in c["comment"] for c in review["comments"] if c["severity"] == "major")


# ── chk-07: generative-AI policy ─────────────────────────────────────────────


class TestAIPolicy:
    def test_requirements_from_guidelines(self):
        for key in ("autom_constr", "cem_con_comp", "comput_struct", "jbe", "thin_walled", "jweia"):
            assert journal_requirements(load_guideline(key))["ai_declaration"]["required"], key
        assert journal_requirements(load_guideline("jbe"))["ai_declaration"]["artwork_forbidden"]
        aci = journal_requirements(load_guideline("aci_sj"))["ai_declaration"]
        assert aci["required"] and aci["language_only"]
        assert not journal_requirements(load_guideline("eesd"))["ai_declaration"]["required"]

    def test_declaration_required(self, figs):
        result = check_paper(good(ai_declaration=""), "autom_constr", figures=figs[:7])
        assert "ai_declaration" in result["critical_failures"]
        checklist = submission_checklist(good(ai_declaration=""), "autom_constr", figures=figs[:7])
        assert _item(checklist, "Generative-AI use declared")["required"] is True
        assert not checklist["checks_passed"] and not checklist["ready"]

    def test_acknowledgment_disclosure_accepted(self, figs):
        # MDPI: GenAI use is acknowledged in the Acknowledgments.
        paper = good(
            ai_declaration="",
            acknowledgments="During the preparation of this study the authors used ChatGPT.",
        )
        assert _check(check_paper(paper, "buildings_mdpi"), "ai_declaration")["passed"] is True

    def test_jbe_ai_artwork_and_aci_language_only(self, figs):
        result = check_paper(good(ai_generated_figures=[figs[0]]), "jbe", figures=figs[:7])
        assert "ai_artwork" in result["critical_failures"]
        aci = check_paper(good("aci_sj"), "aci_sj", figures=figs[:7])
        assert _check(aci, "ai_use_policy")["passed"] is False
        assert aci["passed"] is True  # a warning: the authors must act on it


# ── chk-10: hard journal limits ──────────────────────────────────────────────


class TestHardJournalLimits:
    def test_aci_word_equivalents(self, figs):
        ok = check_paper(good("aci_sj"), "aci_sj", figures=figs[:7])
        assert _check(ok, "word_equivalents")["passed"] is True
        paper = good("aci_sj")
        paper["sections"][2]["content"] += " pad" * 6000
        result = check_paper(paper, "aci_sj", figures=figs[:7])
        check = _check(result, "word_equivalents")
        assert check["passed"] is False and check["limit"] == 12000
        assert "word_equivalents" in result["critical_failures"]

    def test_aci_research_significance(self, figs):
        paper = good("aci_sj")
        paper["sections"][1]["content"] = "sig " * 275
        result = check_paper(paper, "aci_sj", figures=figs[:7])
        assert "research_significance" in result["critical_failures"]
        del paper["sections"][1]
        result = check_paper(paper, "aci_sj", figures=figs[:7])
        assert "section missing" in _check(result, "research_significance")["message"]

    def test_eesd_novelty_statement_and_pages(self, figs):
        result = check_paper(good("eesd", novelty_statement=""), "eesd", figures=figs[:7])
        assert "novelty_statement" in result["critical_failures"]
        checklist = submission_checklist(good("eesd"), "eesd", figures=figs[:7])
        assert _item(checklist, "Author agreement file")["required"] is False
        assert _item(checklist, "Data-driven methods policy")["required"] is False
        long = good("eesd")
        long["sections"][2]["content"] += " pad" * 9000
        page = _check(check_paper(long, "eesd", figures=figs[:7]), "page_estimate")
        assert page["passed"] is False and page["severity"] == "warning"

    def test_reformat_warns_about_target_mandatory_items(self):
        from utils.submission_utils import reformat_paper

        paper = good(ai_declaration="", conflict_of_interest="")
        eesd = " ".join(reformat_paper(paper, "eng_structures", "eesd")["_warnings"])
        assert "novelty statement" in eesd
        aci = " ".join(reformat_paper(paper, "eng_structures", "aci_sj")["_warnings"])
        assert "Research Significance" in aci and "generative-AI" in aci
        jbe = " ".join(reformat_paper(paper, "eng_structures", "jbe")["_warnings"])
        assert "Competing Interest" in jbe

    def test_asce_title_rule(self, figs):
        result = check_paper(good(title="Analysis of the Peak Wind Pressure"), "asce_jse")
        assert _check(result, "title_style")["passed"] is False
        assert _check(check_paper(good(), "asce_jse"), "title_style")["passed"] is True


# ── chk-06 / pipe-09: Step 4 criteria ────────────────────────────────────────


class TestStep4Criteria:
    def test_counts_from_text(self):
        paper = {
            "sections": [
                {
                    "heading": "Introduction",
                    "content": "Smith et al. (2020) reported lower errors.",
                },
                {
                    "heading": "Results and discussion",
                    "content": (
                        "The RMSE of 0.19 is lower than the 0.25 reported in [3]. "
                        "This agrees with Lee et al. (2021). Accuracy is consistent with [4]-[6]. "
                        "Fig. 2 shows the trend."
                    ),
                    "subsections": [
                        {
                            "heading": "Limitations",
                            "content": "(1) Synthetic data. (2) One roof shape. (3) No dynamics.",
                        }
                    ],
                },
            ]
        }
        assert count_prior_comparisons(paper) == 3  # the introduction is not counted
        assert count_limitations(paper) == 3

    def test_limitation_sentences_without_section(self):
        paper = {
            "sections": [
                {"heading": "Introduction", "content": "Earlier models have limitations."},
                {
                    "heading": "Conclusions",
                    "content": "The model does not account for torsion. Future work should "
                    "test real buildings. It is limited to flat roofs.",
                },
            ]
        }
        assert count_limitations(paper) == 3

    def test_warnings_and_reviewer_majors(self, figs):
        paper = good(comparisons=[], limitations=[])
        result = check_paper(paper, "eng_structures", figures=figs[:7])
        assert _check(result, "prior_comparisons")["passed"] is False
        assert _check(result, "limitations")["passed"] is False
        assert result["passed"] is True  # warnings
        review = review_paper(paper, "eng_structures", figures=figs[:7], quality=result)
        majors = [c["comment"] for c in review["comments"] if c["severity"] == "major"]
        assert any("Comparisons with cited prior studies: 0" in c for c in majors)
        assert any("Limitations stated: 0" in c for c in majors)


# ── chk-08 / chk-09: reviewer ────────────────────────────────────────────────


class TestReviewer:
    def test_never_accepts_a_failing_paper(self, figs):
        # chk-08: 4 figures, 2 tables, over-long abstract used to get "Accept".
        paper = good(
            figure_captions=[f"Fig. {i}." for i in range(1, 5)],
            tables=real_tables(2),
            abstract=" ".join(["w"] * 253),
        )
        review = review_paper(paper, "eng_structures", figures=figs[:4])
        assert review["quality"]["passed"] is False
        assert not review["decision"].startswith(("Accept", "Minor"))
        assert review["major_issues"] >= 3

    def test_good_paper_accepted(self, figs):
        review = review_paper(good(), "eng_structures", figures=figs[:7])
        assert review["quality"]["passed"] is True
        assert review["decision"].startswith("Accept"), review["summary"]

    def _experimental(self, **kw):
        sections = [
            {
                "heading": "Introduction",
                "content": "However, a gap remains. This study tests beams. " * 80,
            },
            {
                "heading": "Experimental Program",
                "content": "Twelve RC beam specimens were tested in four-point bending with LVDTs. "
                * 40,
            },
            {
                "heading": "Results",
                "content": "Table 1 and Fig. 1 show capacities compared with ACI 318 values of 120 kN. "
                * 20,
            },
            {"heading": "Conclusions", "content": "Limitations and future work are noted. " * 40},
        ]
        return good(sections=sections, **kw)

    def test_experimental_paper_not_asked_for_train_test_split(self, figs):
        paper = self._experimental()
        assert detect_study_type(paper) == "experimental"
        comments = [c["comment"] for c in review_paper(paper, "aci_sj")["comments"]]
        assert not any("Cross-validation" in c or "train-test" in c for c in comments)

    def test_ml_paper_still_needs_validation(self):
        paper = good(
            sections=[
                {
                    "heading": "Introduction",
                    "content": "However, a gap remains. This study. " * 100,
                },
                {
                    "heading": "Methodology",
                    "content": "A random forest and a neural network and XGBoost machine learning "
                    "regression model were trained with seed 42. " * 30,
                },
                {"heading": "Results", "content": "Table 1 and Fig. 1 compare RMSE. " * 30},
                {"heading": "Conclusions", "content": "Limitations remain. " * 60},
            ]
        )
        comments = [c for c in review_paper(paper, "jweia")["comments"] if c["severity"] == "major"]
        assert any("validation strategy" in c["comment"] for c in comments)

    def test_split_methods_and_results_discussion_read_together(self):
        sections = [
            {"heading": "1. Introduction", "content": "However, gaps remain. This study. " * 100},
            {"heading": "2. Experimental Program", "content": "Specimens were tested. " * 60},
            {
                "heading": "3. Finite Element Modelling",
                "content": "The FE model was validated against the test set results. " * 20,
            },
            {"heading": "4. Results", "content": "Table 1 and Fig. 1 give 120 kN. " * 30},
            {
                "heading": "5. Discussion",
                "content": "Text. " * 50,
                "subsections": [
                    {
                        "heading": "5.1 Comparison with existing studies",
                        "content": "The capacity is consistent with [2].",
                    }
                ],
            },
            {"heading": "6. Conclusions", "content": "Limitations remain. " * 60},
        ]
        result = review_paper(good(sections=sections), "eng_structures", study_type="numerical")
        comments = [c["comment"] for c in result["comments"] if c["severity"] == "major"]
        assert not any("not validated" in c or "validation strategy" in c for c in comments)
        assert not any("compare with existing methods" in c for c in comments)

    def test_review_article_needs_no_results_or_methods(self):
        sk = generate_skeleton("review", "Wind loads", "eng_structures")
        result = review_paper(sk, "eng_structures")
        assert result["study_type"] == "review"
        structure = [c["comment"] for c in result["comments"] if c["section"] == "Structure"]
        assert not any("'RESULTS'" in c or "'METHODOLOGY'" in c for c in structure)
        assert not any("validation" in c["comment"].lower() for c in result["comments"])


# ── chk-11 / pipe-12: cover letter and graphical abstract ────────────────────


class TestCoverLetter:
    ABSTRACT = (
        "Peak suction governs roof design. This study predicts peaks. "
        "RF achieved R2 = 0.938 and RMSE = 0.195. RF reduced the RMSE by 22% relative to "
        "the baseline. Errors were larger at oblique wind directions. The most severe 5% of "
        "peaks were underestimated by 0.18 on average. The approach requires validation with "
        "measured records."
    )

    def test_findings_are_results_not_limitations(self):
        findings = key_findings(self.ABSTRACT)
        assert findings == [
            "RF achieved R2 = 0.938 and RMSE = 0.195.",
            "RF reduced the RMSE by 22% relative to the baseline.",
        ]

    def test_compliance_claim_only_when_ready(self, figs):
        ready = good(abstract=self.ABSTRACT)
        letter = generate_cover_letter(ready, "eng_structures", figures=figs[:7])
        assert "complies with the journal's guidelines" not in letter
        assert "underestimated" not in letter and "requires validation" not in letter
        assert "Highlights are included as required." in letter
        assert "generative AI" in letter
        bad = good(abstract=self.ABSTRACT, highlights=["x" * 90] * 3)
        letter = generate_cover_letter(bad, "eng_structures", figures=figs[:7])
        assert "complies" not in letter and "Highlights are included" not in letter

    def test_missing_title_warns(self):
        with pytest.warns(UserWarning, match="title"):
            letter = generate_cover_letter({}, "jweia")
        assert 'entitled ""' not in letter and "The Authors" in letter

    def test_optional_novelty_and_corresponding_author(self):
        letter = generate_cover_letter(
            good(),
            "eng_structures",
            novelty="This is the first open benchmark.",
            corresponding_author="S.M. Lee, lee@example.org",
        )
        assert "first open benchmark" in letter and "Corresponding author" in letter

    def test_graphical_abstract_must_be_an_existing_image(self, figs, tmp_path):
        assert _check(check_paper(good(graphical_abstract=figs[0]), "jweia"), "graphical_abstract")[
            "passed"
        ]
        for value in (True, "outputs/figures/nope.png", "ga.docx"):
            check = _check(
                check_paper(good(graphical_abstract=value), "jweia"), "graphical_abstract"
            )
            assert check["passed"] is False, value
        # JBE: minimum 531 x 1328 pixels
        small = figure_files(tmp_path, 1)[0]
        check = _check(check_paper(good(graphical_abstract=small), "jbe"), "graphical_abstract")
        assert check["passed"] is False and "minimum" in check["message"]


# ── chk-15: score ────────────────────────────────────────────────────────────


class TestScore:
    def test_banding_and_partial_credit(self, figs):
        sample = json.load(open(os.path.join(ROOT, "examples", "sample_paper.json")))
        result = check_paper(sample, "jweia")
        assert result["passed"] is False and result["score"] <= FAIL_SCORE_CAP
        body = _check(result, "body_word_count")
        assert body["penalty"] > 0.9 * SEVERITY_WEIGHTS["critical"]  # 2.6% of the minimum
        near = check_paper(good(abstract=" ".join(["w"] * 251)), "eng_structures", figures=figs[:7])
        assert _check(near, "abstract_word_count")["penalty"] < body["penalty"]
        assert near["score"] <= FAIL_SCORE_CAP
        warn_only = check_paper(
            good(comparisons=[], limitations=[]), "eng_structures", figures=figs[:7]
        )
        assert warn_only["passed"] is True and warn_only["score"] >= PASS_SCORE_FLOOR

    def test_same_defect_costs_the_same_in_every_journal(self, figs):
        # A warning (old references) costs the same 5 points whatever the number of
        # checks a journal has (it used to be 25/M with M journal-dependent).
        def cost(journal):
            base = check_paper(good(journal), journal, figures=figs[:7])
            old = _refs(journal=journal, year=2001)
            worse = check_paper(good(journal, references=old), journal, figures=figs[:7])
            return base["score"] - worse["score"]

        assert cost("eng_structures") == cost("struct_safety") == cost("thin_walled")


# ── pipe-14: finalize ────────────────────────────────────────────────────────


def mock_reference_check(monkeypatch, status):
    def verify(refs, *, online):
        assert online is True
        return {
            "results": [{"index": i, "status": status} for i in range(1, len(refs) + 1)],
            "counts": {status: len(refs)},
            "ok": status == "verified",
        }

    monkeypatch.setattr("utils.reference_verifier.verify_references", verify)


class TestFinalize:
    def test_evidence_gate_before_export(self, tmp_path, figs, capsys):
        paper = good()
        out = tmp_path / "submission"
        path = _write(tmp_path, paper)
        args = [
            "finalize",
            "-p",
            path,
            "-j",
            "eng_structures",
            "-f",
            *figs[:7],
            "-o",
            out,
            "--json",
        ]
        report_path = out / "submission_report.json"
        strict = [*args, "--strict-evidence"]
        assert _run(capsys, *strict)[0] == 1
        assert json.loads(report_path.read_text())["outputs"] == {}
        assert not list(out.glob("*.docx"))
        assert _run(capsys, *args, "--no-export")[0] == 0
        assert "claim_evidence" not in json.loads(report_path.read_text())

        (tmp_path / "results.json").write_text('{"r2": 0.95}')
        paper["claims"] = [
            {
                "text": "R2 = 0.95",
                "passage": "/abstract",
                "evidence": [{"artifact": "results.json", "pointer": "/r2", "value": 0.95}],
            }
        ]
        _write(tmp_path, paper)
        assert _run(capsys, *strict)[0] == 0
        result = json.loads(report_path.read_text())
        assert result["claim_evidence"]["complete_links"] and result["outputs"]["docx"]
        (tmp_path / "results.json").write_text('{"r2": 0.75}')
        assert _run(capsys, *strict)[0] == 1
        result = json.loads(report_path.read_text())
        assert result["outputs"] == {} and result["claim_evidence"]["review"] == [1]
        assert any("--strict-evidence: check claim(s) 1" in item for item in result["blocking"])

    def test_offline_paper_exports_and_reports(self, figs, tmp_path, capsys):
        path = _write(tmp_path, good())
        out = tmp_path / "out"
        code, stdout, _ = _run(
            capsys, "finalize", "-p", path, "-j", "eng_structures", "-f", *figs[:7], "-o", out
        )
        assert code == 0, stdout
        assert "Ready to submit: NO" in stdout
        names = os.listdir(out)
        assert any(n.endswith(".docx") for n in names)
        assert {"cover_letter.txt", "submission_report.json", "submission_report.md"} <= set(names)
        report = json.loads((out / "submission_report.json").read_text(encoding="utf-8"))
        assert report["checks_passed"] and report["checklist"]["checks_passed"]
        assert not report["ready"] and not report["checklist"]["ready"]
        assert report["reference_verification"] == "not_run"
        assert "Ready to submit: NO" in (out / "submission_report.md").read_text()
        assert report["review"]["decision"].startswith("Accept")

    @pytest.mark.parametrize(
        ("status", "expected"),
        [("verified", "verified"), ("mismatch", "failed"), ("error", "unavailable")],
    )
    def test_online_verdict(self, status, expected, figs, tmp_path, capsys, monkeypatch):
        mock_reference_check(monkeypatch, status)
        path = _write(tmp_path, good())
        out = tmp_path / "out"
        args = ["-p", path, "-j", "eng_structures", "-f", *figs[:7], "--online", "--json"]
        ready = status == "verified"
        for command in (["checklist", "--strict"], ["finalize", "-o", out]):
            code, stdout, _ = _run(capsys, *command, *args)
            report = json.loads(stdout)
            assert code == (0 if ready else 1)
            assert report["ready"] is ready
            assert report["reference_verification"] == expected
        assert (out / "cover_letter.txt").exists() is ready
        assert f"Crossref verification: {expected}" in (out / "submission_report.md").read_text()

    def test_no_references_cannot_verify(self, figs):
        report = submission_checklist(
            good(references=[]), "eng_structures", figures=figs[:7], verify_references=True
        )
        assert report["reference_verification"] == "failed"
        assert not _item(report, "References verified on Crossref")["passed"]
        assert not report["ready"]

    def test_failing_paper_blocks_without_exports(self, figs, tmp_path, capsys):
        path = _write(tmp_path, good(ai_declaration=""))
        out = tmp_path / "out"
        code, stdout, _ = _run(
            capsys,
            "finalize",
            "-p",
            path,
            "-j",
            "eng_structures",
            "-f",
            *figs[:7],
            "-o",
            out,
            "--json",
        )
        assert code == 1
        report = json.loads(stdout)
        assert report["ready"] is False and report["outputs"] == {}
        assert any("ai_declaration" in b for b in report["blocking"])
        assert sorted(os.listdir(out)) == ["submission_report.json", "submission_report.md"]

    def test_caption_only_figures_block(self, tmp_path, capsys):
        path = _write(tmp_path, good())
        code, stdout, _ = _run(
            capsys, "finalize", "-p", path, "-j", "eng_structures", "-o", tmp_path / "o"
        )
        assert code == 1 and "no figure files" in stdout

    def test_paper_figures_field_and_run_completion(self, figs, tmp_path, capsys, monkeypatch):
        from pipeline import PaperPipeline

        pipeline = PaperPipeline("Wind pressure ML", "eng_structures")
        pipeline.complete_step(references=_refs())
        pipeline.complete_step(research_design={"title": "x"})
        pipeline.complete_step(code_outputs={"ok": True}, figure_paths=figs[:7])
        pipeline.complete_step(analysis_results={"r2": 0.9})
        pipeline.update_outputs(paper_content=good())
        run_id = pipeline.state.run_id
        code, stdout, _ = _run(capsys, "finalize", "-r", run_id, "--no-export", "--complete-step")
        assert code == 1 and "--complete-step requires --online" in stdout
        assert not PaperPipeline.resume(pipeline.state.state_path).is_complete
        mock_reference_check(monkeypatch, "verified")
        code, stdout, _ = _run(
            capsys, "finalize", "-r", run_id, "--online", "--no-export", "--complete-step"
        )
        assert code == 0, stdout
        resumed = PaperPipeline.resume(pipeline.state.state_path)
        assert resumed.is_complete
        # paper_content['figures'] is used when no -f is given
        path = _write(tmp_path, good(figures=figs[:7]))
        assert resolve_figures(json.loads(open(path).read()))["count"] == 7
        code, stdout, _ = _run(
            capsys,
            "finalize",
            "-p",
            path,
            "-j",
            "eng_structures",
            "--no-export",
            "-o",
            tmp_path / "x",
        )
        assert code == 0, stdout


class TestFiguresOption:
    def test_space_comma_glob_and_folder(self, figs, tmp_path, capsys):
        path = _write(tmp_path, good())
        folder = os.path.dirname(figs[0])
        variants = [
            figs[:7],
            [",".join(figs[:7])],
            [os.path.join(folder, "fig_*.png")],
            [folder],
        ]
        for value in variants:
            code, stdout, _ = _run(
                capsys, "check", "-p", path, "-j", "eng_structures", "-f", *value, "--json"
            )
            check = _check(json.loads(stdout), "figure_count")
            assert code == 0 and check["value"] >= 7 and check["source"] == "files", value
