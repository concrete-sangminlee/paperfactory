"""tst-06: journal limits in check_paper tested exactly at their boundaries.

Every limit is read from the bundled guideline data (``load_guideline``) with a
parser local to this file, so the tests follow data changes and an off-by-one in
``check_paper`` (``<`` vs ``<=``, a misparsed range, a shifted recency window) fails
at ``limit`` or ``limit + 1``.
"""

from __future__ import annotations

import datetime
import os
import re

import pytest
from _paper_fixtures import SURNAMES, passing_paper

from utils.citation_converter import convert_style
from utils.guidelines import DEFAULT_GUIDELINES_DIR, load_guideline
from utils.quality_checker import (
    MIN_BODY_WORDS,
    MIN_FIGURES,
    MIN_RECENT_RATIO,
    MIN_REFERENCES,
    MIN_TABLES,
    RECENT_YEARS,
    check_paper,
    word_equivalents,
)

BUNDLED = sorted(f[:-5] for f in os.listdir(DEFAULT_GUIDELINES_DIR) if f.endswith(".json"))
THIS_YEAR = datetime.date.today().year


# ── helpers ──────────────────────────────────────────────────────────────────


def _ms(journal):
    return load_guideline(journal)["manuscript_structure"]


def _check(result, name):
    return next((c for c in result["checks"] if c["name"] == name), None)


def _words(n, word="word"):
    return " ".join([word] * n)


def _section(paper, heading):
    return next(s for s in paper["sections"] if s["heading"] == heading)


def _set_body_words(paper, n):
    """Pad/trim the DISCUSSION section so the body has exactly *n* words."""
    sec = _section(paper, "DISCUSSION")
    others = sum(len(s["content"].split()) for s in paper["sections"] if s is not sec)
    assert n - others > 0
    sec["content"] = _words(n - others, "discussion")
    return paper


def _count_range(spec):
    """Local parser for keywords_count ("1-7", "3-10", "up to 9") -> (min, max)."""
    spec = str(spec)
    m = re.fullmatch(r"\s*(\d+)\s*-\s*(\d+)\s*", spec)
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.fullmatch(r"\s*up to (\d+)\s*", spec)
    if m:
        return 1, int(m.group(1))
    raise AssertionError(f"unexpected keywords_count spec {spec!r}: extend this parser")


def _highlight_spec(journal):
    """(min, max, max_chars) from the highlights note, or None when not used."""
    ms = _ms(journal)
    if not (ms.get("highlights_required") or ms.get("highlights_recommended")):
        return None
    note = ms["highlights_note"]
    m = re.search(r"(\d+)-(\d+) bullet points, max (\d+) characters", note)
    assert m, note
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _figs(figs, n):
    return {"figures": list(figs[:n])}


def _run(journal, figs, n_figs=7, **overrides):
    paper = passing_paper(journal, **overrides)
    return check_paper(paper, journal, figures=list(figs[:n_figs]))


def _with(journal, mutate, figs, n_figs=7):
    paper = passing_paper(journal)
    mutate(paper)
    return check_paper(paper, journal, figures=list(figs[:n_figs]))


def _refs_with_years(journal, years):
    """References in *journal*'s format, entry i published in ``years[i]``."""
    base = [
        f"[{i + 1}] A.B. {SURNAMES[i]}, Wind pressure prediction study number {i + 1}, "
        f"Eng. Struct. {200 + i} ({y}) {100000 + i}. https://doi.org/10.1016/j.engstruct.x{i}"
        for i, y in enumerate(years)
    ]
    return convert_style(base, journal)


# ── abstract word limit ──────────────────────────────────────────────────────


@pytest.mark.parametrize("journal", BUNDLED)
def test_abstract_word_limit_boundary(journal, figs):
    limit = _ms(journal)["abstract_word_limit"]
    at = _check(_run(journal, figs, abstract=_words(limit)), "abstract_word_count")
    over = _check(_run(journal, figs, abstract=_words(limit + 1)), "abstract_word_count")
    assert at["passed"] is True and at["limit"] == limit and at["value"] == limit
    assert over["passed"] is False and over["severity"] == "critical"
    empty = _run(journal, figs, abstract="")
    assert "abstract_word_count" in empty["critical_failures"]


# ── keywords range ───────────────────────────────────────────────────────────


@pytest.mark.parametrize("journal", BUNDLED)
def test_keywords_range_boundary(journal, figs):
    lo, hi = _count_range(_ms(journal)["keywords_count"])
    kws = [f"keyword {i}" for i in range(hi + 1)]
    at_max = _check(_run(journal, figs, keywords="; ".join(kws[:hi])), "keywords")
    over = _check(_run(journal, figs, keywords="; ".join(kws[: hi + 1])), "keywords")
    at_min = _check(_run(journal, figs, keywords="; ".join(kws[:lo])), "keywords")
    under = _check(_run(journal, figs, keywords="; ".join(kws[: lo - 1])), "keywords")
    assert at_max["passed"] is True and at_max["value"] == hi
    assert over["passed"] is False and over["value"] == hi + 1
    assert at_min["passed"] is True
    assert under["passed"] is False
    sections = [s.lower() for s in _ms(journal)["sections"]]
    expected = "critical" if any(s in ("keywords", "key words") for s in sections) else "warning"
    assert over["severity"] == expected


# ── title length ─────────────────────────────────────────────────────────────


@pytest.mark.parametrize("journal", [j for j in BUNDLED if _ms(j).get("title_max_characters")])
def test_title_max_characters_boundary(journal, figs):
    cap = _ms(journal)["title_max_characters"]
    title = ("Shear Strength of Reinforced Concrete Beams " * 5)[:cap].strip()
    title = title + "x" * (cap - len(title))
    assert len(title) == cap
    at = _check(_run(journal, figs, title=title), "title_length")
    over = _run(journal, figs, title=title + "s")
    assert at["passed"] is True and at["limit"] == cap
    assert _check(over, "title_length")["passed"] is False
    assert "title_length" in over["critical_failures"]


@pytest.mark.parametrize("journal", ["eng_structures", "aci_sj"])
def test_title_minimum_is_more_than_ten_characters(journal, figs):
    assert _check(_run(journal, figs, title="Wind Loads!"), "title")["passed"] is True  # 11
    short = _run(journal, figs, title="Wind Loads")  # 10
    assert "title" in short["critical_failures"]


# ── highlights count and characters ──────────────────────────────────────────

HIGHLIGHT_JOURNALS = [j for j in BUNDLED if _highlight_spec(j)]


def test_highlight_journals_cover_required_and_recommended():
    levels = {bool(_ms(j).get("highlights_required")) for j in HIGHLIGHT_JOURNALS}
    assert levels == {True, False}


@pytest.mark.parametrize("journal", HIGHLIGHT_JOURNALS)
def test_highlights_boundaries(journal, figs):
    lo, hi, chars = _highlight_spec(journal)
    severity = "critical" if _ms(journal).get("highlights_required") else "warning"

    def hl(n, length=40):
        return [(f"Highlight {i} " + "x" * length)[:length] for i in range(n)]

    def result(highlights):
        return _check(_run(journal, figs, highlights=highlights), "highlights")

    assert result(hl(lo))["passed"] is True
    assert result(hl(hi))["passed"] is True
    under, over = result(hl(lo - 1)), result(hl(hi + 1))
    assert under["passed"] is False and under["severity"] == severity
    assert over["passed"] is False and over["severity"] == severity
    exact = result(hl(lo - 1) + ["y" * chars])
    assert exact["passed"] is True and exact["char_limit"] == chars
    long = result(hl(lo - 1) + ["y" * (chars + 1)])
    assert long["passed"] is False and long["over_char_limit"] == [lo]


# ── ACI: word-equivalents and Research Significance ──────────────────────────


def _aci_words_to(paper, target):
    guideline = load_guideline("aci_sj")
    low, _, _ = word_equivalents(paper, guideline, 7, 3)
    sec = _section(paper, "DISCUSSION")
    sec["content"] += " " + _words(target - low, "pad")
    assert word_equivalents(paper, guideline, 7, 3)[0] == target


def test_aci_word_equivalents_boundary(figs):
    cap = _ms("aci_sj")["max_word_equivalents"]
    weights = _ms("aci_sj")["word_equivalents"]
    paper = passing_paper("aci_sj")
    # The estimate is text words + every figure/table at the "small" weight.
    low, _, _ = word_equivalents(paper, load_guideline("aci_sj"), 7, 3)
    assert weights["figure_small"] == 150 and weights["table_small"] == 200
    assert low > 7 * 150 + 3 * 200 + 6000
    at = passing_paper("aci_sj")
    _aci_words_to(at, cap)
    check = _check(check_paper(at, "aci_sj", figures=list(figs[:7])), "word_equivalents")
    assert check["passed"] is True and check["value"] == cap and check["limit"] == cap
    over = passing_paper("aci_sj")
    _aci_words_to(over, cap + 1)
    result = check_paper(over, "aci_sj", figures=list(figs[:7]))
    assert "word_equivalents" in result["critical_failures"]
    # One more figure file adds figure_small word-equivalents.
    more = passing_paper("aci_sj", figure_captions=[f"Fig. {i}." for i in range(1, 9)])
    _aci_words_to(more, cap - weights["figure_small"] + 1)
    assert (
        "word_equivalents"
        in check_paper(more, "aci_sj", figures=list(figs[:8]))["critical_failures"]
    )


def test_aci_research_significance_boundary(figs):
    cap = _ms("aci_sj")["research_significance_limit"]

    def run(n):
        paper = passing_paper("aci_sj")
        _section(paper, "RESEARCH SIGNIFICANCE")["content"] = _words(n, "sig")
        return check_paper(paper, "aci_sj", figures=list(figs[:7]))

    assert _check(run(cap), "research_significance")["passed"] is True
    assert "research_significance" in run(cap + 1)["critical_failures"]


# ── EESD novelty statement ("less than N words") ─────────────────────────────


def test_eesd_novelty_statement_boundary(figs):
    note = _ms("eesd")["novelty_statement_note"]
    m = re.search(r"less than (\d+) words", note)
    assert m, note
    cap = int(m.group(1))

    def run(n):
        return check_paper(
            passing_paper("eesd", novelty_statement="- " + _words(n - 1, "new")),
            "eesd",
            figures=list(figs[:7]),
        )

    below = _check(run(cap - 1), "novelty_statement")
    assert below["passed"] is True and below["value"] == cap - 1
    at = run(cap)  # "less than 100 words": exactly 100 is too long
    assert _check(at, "novelty_statement")["value"] == cap
    assert "novelty_statement" in at["critical_failures"]


# ── KSCE word limit ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("journal", [j for j in BUNDLED if _ms(j).get("word_limit")])
def test_word_limit_boundary(journal, figs):
    cap = _ms(journal)["word_limit"]

    def run(n):
        paper = _set_body_words(passing_paper(journal), n)
        return check_paper(paper, journal, figures=list(figs[:7]))

    at = _check(run(cap), "body_word_limit")
    over = run(cap + 1)
    assert at["passed"] is True and at["value"] == cap and at["limit"] == cap
    over_check = _check(over, "body_word_limit")
    assert over_check["passed"] is False and over_check["severity"] == "warning"
    assert over["passed"] is True  # extra pages are allowed for a fee


def test_journals_without_word_limit_have_no_check(figs):
    result = _run("eng_structures", figs)
    assert _check(result, "body_word_limit") is None


# ── CLAUDE.md minimums (same for every journal) ──────────────────────────────


@pytest.mark.parametrize("journal", ["eng_structures", "jweia", "asce_jse"])
def test_body_words_boundary(journal, figs):
    at = _with(journal, lambda p: _set_body_words(p, MIN_BODY_WORDS), figs)
    under = _with(journal, lambda p: _set_body_words(p, MIN_BODY_WORDS - 1), figs)
    assert _check(at, "body_word_count")["value"] == MIN_BODY_WORDS
    assert "body_word_count" not in at["critical_failures"]
    assert "body_word_count" in under["critical_failures"]


@pytest.mark.parametrize("journal", ["eng_structures", "jweia", "ksce_jce"])
def test_reference_count_boundary(journal, figs):
    year = THIS_YEAR - 1
    at = _run(journal, figs, references=_refs_with_years(journal, [year] * MIN_REFERENCES))
    under = _run(journal, figs, references=_refs_with_years(journal, [year] * (MIN_REFERENCES - 1)))
    assert _check(at, "reference_count")["value"] == MIN_REFERENCES
    assert at["passed"] is True
    assert "reference_count" in under["critical_failures"]


def test_figure_and_table_minimum_boundaries(figs):
    captions = [f"Fig. {i}." for i in range(1, MIN_FIGURES + 1)]
    at = check_paper(
        passing_paper(figure_captions=captions), "eng_structures", figures=list(figs[:MIN_FIGURES])
    )
    assert at["passed"] is True and _check(at, "figure_count")["value"] == MIN_FIGURES
    under = check_paper(
        passing_paper(figure_captions=captions[:-1]),
        "eng_structures",
        figures=list(figs[: MIN_FIGURES - 1]),
    )
    assert "figure_count" in under["critical_failures"]
    tables = [{"caption": f"Table {i}.", "headers": ["A"], "rows": [["1"]]} for i in range(5)]
    assert _run("eng_structures", figs, tables=tables[:MIN_TABLES])["passed"] is True
    fewer = _run("eng_structures", figs, tables=tables[: MIN_TABLES - 1])
    assert "table_count" in fewer["critical_failures"]


# ── recent references: window and ratio ──────────────────────────────────────


def test_recent_reference_window_boundary(figs):
    """A paper from current_year - RECENT_YEARS still counts as recent; one year older not."""
    n = 20
    edge, old = THIS_YEAR - RECENT_YEARS, THIS_YEAR - RECENT_YEARS - 1
    half = n // 2
    in_window = _run(
        "eng_structures", figs, references=_refs_with_years("eng_structures", [edge] * n)
    )
    assert _check(in_window, "recent_references")["passed"] is True
    assert _check(in_window, "recent_references")["value"] == "100%"
    out_window = _run(
        "eng_structures", figs, references=_refs_with_years("eng_structures", [old] * n)
    )
    assert _check(out_window, "recent_references")["value"] == "0%"
    assert _check(out_window, "recent_references")["passed"] is False
    exactly_half = _run(
        "eng_structures",
        figs,
        references=_refs_with_years("eng_structures", [edge] * half + [old] * half),
    )
    check = _check(exactly_half, "recent_references")
    assert MIN_RECENT_RATIO == 0.5
    assert check["passed"] is True and check["value"] == "50%"
    below = _run(
        "eng_structures",
        figs,
        references=_refs_with_years("eng_structures", [edge] * (half - 1) + [old] * (half + 1)),
    )
    below_check = _check(below, "recent_references")
    assert below_check["passed"] is False and below_check["severity"] == "warning"
    assert below["passed"] is True


# ── figure files vs captions ─────────────────────────────────────────────────


def test_figure_files_win_over_captions(figs):
    """The figure count comes from existing files; captions never stand in for files."""
    many_captions = passing_paper(figure_captions=[f"Fig. {i}." for i in range(1, 9)])
    few_files = check_paper(many_captions, "eng_structures", figures=list(figs[:5]))
    count = _check(few_files, "figure_count")
    assert count["value"] == 5 and count["source"] == "files"
    assert "figure_count" in few_files["critical_failures"]
    assert _check(few_files, "figure_caption_count")["passed"] is False

    few_captions = passing_paper(figure_captions=[f"Fig. {i}." for i in range(1, 7)])
    more_files = check_paper(few_captions, "eng_structures", figures=list(figs[:7]))
    assert _check(more_files, "figure_count")["value"] == 7
    assert "figure_captions" in more_files["critical_failures"]

    no_files = check_paper(many_captions, "eng_structures")
    assert _check(no_files, "figure_count")["source"] == "captions"
    assert _check(no_files, "figure_files")["severity"] == "warning"
