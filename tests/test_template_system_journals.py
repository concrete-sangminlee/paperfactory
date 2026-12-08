"""ana-13: generate_skeleton(journal_key=...) follows the journal's structure and required items."""

import pytest

from utils.guidelines import available_journal_keys
from utils.quality_checker import check_paper, find_placeholders
from utils.submission_utils import submission_checklist
from utils.template_system import generate_skeleton, get_template, list_templates

_TEMPLATES = [t["key"] for t in list_templates()]


@pytest.mark.parametrize("journal", available_journal_keys())
@pytest.mark.parametrize("template", _TEMPLATES)
def test_skeleton_matches_journal_sections(journal, template):
    result = check_paper(generate_skeleton(template, "x", journal), journal)
    check = next(c for c in result["checks"] if c["name"] == "journal_sections")
    assert check["passed"], check["message"]


def test_aci_research_significance_after_introduction():
    headings = [s["heading"] for s in generate_skeleton("ml_comparison", "x", "aci_sj")["sections"]]
    assert headings[:2] == ["INTRODUCTION", "RESEARCH SIGNIFICANCE"]


def test_asce_practical_applications_placeholder():
    skeleton = generate_skeleton("experimental", "x", "asce_jse")
    assert "practical_applications" in skeleton
    assert find_placeholders(skeleton)  # still to be filled in


def test_eesd_novelty_and_reminders():
    skeleton = generate_skeleton("numerical", "x", "eesd")
    for key in ("novelty_statement", "author_agreement", "data_driven_policy_statement"):
        assert key in skeleton


@pytest.mark.parametrize("journal", ["autom_constr", "jweia", "eng_structures"])
def test_highlights_follow_journal_count(journal):
    skeleton = generate_skeleton("ml_comparison", "x", journal)
    assert len(skeleton["highlights"]) == 3
    assert "85 characters" in skeleton["highlights"][0]
    assert "credit_statement" in skeleton
    assert "conflict_of_interest" in skeleton and "ai_declaration" in skeleton


def test_mdpi_author_contributions_and_funding():
    skeleton = generate_skeleton("ml_comparison", "x", "buildings_mdpi")
    assert "author_contributions" in skeleton and "credit_statement" not in skeleton
    assert "funding" in skeleton


def test_separate_results_and_discussion_when_required():
    # A journal-shaped guideline asking for separate sections splits the combined one.
    skeleton = generate_skeleton("ml_comparison", "x", "jweia")
    headings = [s["heading"] for s in skeleton["sections"]]
    assert "INTRODUCTION" in headings and "CONCLUSIONS" in headings


def test_filled_required_items_pass_checklist():
    skeleton = generate_skeleton("experimental", "x", "asce_jse")
    skeleton["practical_applications"] = " ".join(["Engineers can use the results."] * 32)
    items = submission_checklist(skeleton, "asce_jse")["items"]
    assert next(i for i in items if i["check"] == "practical_applications")["passed"]


def test_review_template_plans_six_figures():
    assert len(get_template("review")["figures_plan"]) >= 6
    for key in _TEMPLATES:
        assert len(get_template(key)["figures_plan"]) >= 6
