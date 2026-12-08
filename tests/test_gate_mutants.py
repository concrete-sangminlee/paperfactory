"""tst-13: "mutant must be killed" checks for the critical quality gates.

Line coverage says nothing about whether a test would notice a broken gate.  Each
case below plants one mutant in :mod:`utils.quality_checker` (a lowered or raised
CLAUDE.md minimum, a shifted window, inverted severities, a declaration or file
check that always succeeds, a score that ignores failures) and runs the suite's own
gate tests against it: at least one of them must fail, otherwise the mutant
"survived" and the gate is unprotected.  No mutation framework is needed; a mutant
is a ``monkeypatch`` and the whole file runs in a few seconds.

The CLAUDE.md numbers themselves are pinned separately, because a test that imports
a constant cannot notice the constant being edited in the source.
"""

from __future__ import annotations

import os

import pytest
import test_limits_boundaries as limits
from _paper_fixtures import passing_paper

import utils.quality_checker as qc

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ── the suite's gate tests, as plain callables (figs) -> None ────────────────


def _complete_paper_passes(figs):
    result = qc.check_paper(passing_paper(), "eng_structures", figures=list(figs[:7]))
    assert result["passed"] is True and result["critical_failures"] == []
    assert result["score"] >= qc.PASS_SCORE_FLOOR


def _failing_paper_fails(figs):
    result = qc.check_paper(
        passing_paper(ai_declaration="", conflict_of_interest=""),
        "eng_structures",
        figures=list(figs[:7]),
    )
    assert result["passed"] is False
    assert {"ai_declaration", "competing_interests"} <= set(result["critical_failures"])
    assert result["score"] <= 59


def _fake_figures_fail(figs):
    result = qc.check_paper(passing_paper(), "eng_structures", figures=["missing.png"] * 7)
    assert "figure_count" in result["critical_failures"]


def _placeholders_fail(figs):
    paper = passing_paper()
    paper["sections"][2]["content"] += " [FILL results here]"
    result = qc.check_paper(paper, "eng_structures", figures=list(figs[:7]))
    assert "placeholders" in result["critical_failures"]


KILLERS = {
    "body": lambda figs: limits.test_body_words_boundary("eng_structures", figs),
    "refs": lambda figs: limits.test_reference_count_boundary("eng_structures", figs),
    "figs_tables": limits.test_figure_and_table_minimum_boundaries,
    "recent": limits.test_recent_reference_window_boundary,
    "files": limits.test_figure_files_win_over_captions,
    "abstract": lambda figs: limits.test_abstract_word_limit_boundary("jweia", figs),
    "highlights": lambda figs: limits.test_highlights_boundaries("eng_structures", figs),
    "keywords": lambda figs: limits.test_keywords_range_boundary("eng_structures", figs),
    "eesd": limits.test_eesd_novelty_statement_boundary,
    "aci": limits.test_aci_word_equivalents_boundary,
    "pass": _complete_paper_passes,
    "fail": _failing_paper_fails,
    "fake_figures": _fake_figures_fail,
    "placeholders": _placeholders_fail,
}

ALL = list(KILLERS)


def _true(*_args, **_kwargs):
    return True


#: name -> (list of (attribute, mutant value), the killers expected to notice it)
MUTANTS = {
    "MIN_BODY_WORDS lowered": ([("MIN_BODY_WORDS", 5000)], ["body"]),
    "MIN_BODY_WORDS raised by one": ([("MIN_BODY_WORDS", 6001)], ["body"]),
    "MIN_REFERENCES lowered": ([("MIN_REFERENCES", 14)], ["refs"]),
    "MIN_REFERENCES raised by one": ([("MIN_REFERENCES", 16)], ["refs"]),
    "MIN_FIGURES lowered": ([("MIN_FIGURES", 5)], ["figs_tables", "files"]),
    "MIN_TABLES lowered": ([("MIN_TABLES", 2)], ["figs_tables"]),
    "MIN_RECENT_RATIO raised": ([("MIN_RECENT_RATIO", 0.51)], ["recent"]),
    "RECENT_YEARS shrunk": ([("RECENT_YEARS", 4)], ["recent"]),
    "critical becomes warning": ([("SEVERITY_CRITICAL", "warning")], ALL),
    "warning becomes critical": ([("SEVERITY_WARNING", "critical")], ALL),
    "missing figure files count": ([("file_exists", _true)], ["fake_figures", "files"]),
    "AI declaration always present": ([("has_ai_declaration", _true)], ["fail"]),
    "COI statement always present": (
        [("has_coi_statement", _true), ("has_ai_declaration", _true)],
        ["fail"],
    ),
    "placeholders ignored": ([("find_placeholders", lambda paper: [])], ["placeholders"]),
    "score ignores failures": ([("compute_score", lambda checks: 100)], ["fail"]),
    "highlight rules loosened": (
        [("highlight_rules", lambda guideline: {"min": 1, "max": 9, "max_chars": 200})],
        ["highlights"],
    ),
    "highlight characters off by one": (
        [("highlight_rules", lambda guideline: {"min": 3, "max": 5, "max_chars": 84})],
        ["highlights"],
    ),
    "keywords range ignored": (
        [("parse_range", lambda spec, default=(None, None): default)],
        ["keywords"],
    ),  # fmt: skip
}


@pytest.mark.parametrize("killer", ALL)
def test_gate_tests_pass_on_the_real_code(killer, figs):
    KILLERS[killer](figs)


@pytest.mark.parametrize("mutant", sorted(MUTANTS))
def test_mutant_is_killed(mutant, figs, monkeypatch):
    patches, killers = MUTANTS[mutant]
    for attribute, value in patches:
        assert hasattr(qc, attribute), attribute
        monkeypatch.setattr(qc, attribute, value)
    killed_by = []
    for name in killers:
        try:
            KILLERS[name](figs)
        except AssertionError:
            killed_by.append(name)
    assert killed_by, f"mutant '{mutant}' survived the gate tests {killers}"


# ── the CLAUDE.md minimums themselves ────────────────────────────────────────


def test_claude_md_minimums_are_pinned():
    """CLAUDE.md: body >= 6,000 words, >= 6 existing figure files, >= 3 tables,
    >= 15 unique references, >= 50% from the last 5 years, >= 3 comparisons and
    >= 3 limitations."""
    assert qc.MIN_BODY_WORDS == 6000
    assert qc.MIN_FIGURES == 6
    assert qc.MIN_TABLES == 3
    assert qc.MIN_REFERENCES == 15
    assert qc.MIN_RECENT_RATIO == 0.5 and qc.RECENT_YEARS == 5
    assert qc.MIN_COMPARISONS == 3 and qc.MIN_LIMITATIONS == 3
    assert qc.SEVERITY_WEIGHTS == {"critical": 20, "warning": 5, "info": 1}
    assert (qc.FAIL_SCORE_CAP, qc.PASS_SCORE_FLOOR) == (59, 60)
    with open(os.path.join(ROOT, "CLAUDE.md"), encoding="utf-8") as f:
        text = f.read()
    for phrase in (
        "6,000 단어",
        "Figure 파일 6개",
        "15편",
        "50%",
        "critical 20 / warning 5 / info 1",
    ):
        assert phrase in text, phrase
