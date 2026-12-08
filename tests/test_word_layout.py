"""tst-04: the Word export follows each journal's guideline, for all 15 journals.

One complete manuscript is exported per journal and the .docx is opened with
python-docx.  Every expectation is derived from the bundled guideline with logic
local to this file (page size, margins, font, line spacing, heading case and
numbering, page/line numbers, table rules, which front-matter blocks exist), so a
generator that ignores a guideline value fails for the journals it affects.
"""

from __future__ import annotations

import os
import re

import pytest
from _paper_fixtures import passing_paper
from docx import Document
from docx.oxml.ns import qn
from docx.shared import Cm, Inches

from utils.guidelines import DEFAULT_GUIDELINES_DIR, load_guideline
from utils.word_generator import generate_word

BUNDLED = sorted(f[:-5] for f in os.listdir(DEFAULT_GUIDELINES_DIR) if f.endswith(".json"))

AFFILIATIONS = [
    "Department of Civil Engineering, Example University, Seoul, Korea",
    "Wind Engineering Laboratory, Sample Institute, Busan, Korea",
]
STATEMENTS = {
    "data_availability": "Data will be made available on request.",
    "funding": "This research received no external funding.",
    "credit_statement": "S.M. Lee: Conceptualization, Writing - original draft.",
    "acknowledgments": "The authors thank the wind tunnel staff.",
}
PRACTICAL = "Designers can use the model to estimate roof pressures for cladding design."


def _paper(journal, figures):
    paper = passing_paper(journal, figures=list(figures), affiliations=AFFILIATIONS)
    paper.update(STATEMENTS)
    paper["practical_applications"] = PRACTICAL
    for sec in paper["sections"]:
        sec["heading"] = sec["heading"].title()  # "Introduction": case comes from the journal
    method = next(s for s in paper["sections"] if s["heading"] == "Methodology")
    method["subsections"] = [{"heading": "Data Sources", "content": "Subsection text."}]
    discussion = next(s for s in paper["sections"] if s["heading"] == "Discussion")
    discussion["content"] += "\n\nA separate closing paragraph of the discussion."
    return paper


@pytest.fixture(scope="module")
def exported(tmp_path_factory, figs):
    """journal -> (paper, Document, path); each journal is exported once."""
    cache = {}

    def get(journal):
        if journal not in cache:
            out = tmp_path_factory.mktemp(f"docx_{journal}")
            paper = _paper(journal, figs[:7])
            path = generate_word(paper, journal, figures=list(figs[:7]), output_dir=str(out))
            cache[journal] = (paper, Document(path), path)
        return cache[journal]

    return get


def _texts(doc):
    return [p.text for p in doc.paragraphs]


def _index(texts, text, start=0):
    for i in range(start, len(texts)):
        if texts[i] == text:
            return i
    raise AssertionError(f"{text[:60]!r} not found")


def _expected_margin_inches(margins: str) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)\s*mm", margins)
    if m:
        return float(m.group(1)) / 25.4
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:inch|in\b)", margins)
    if m:
        return float(m.group(1))
    return 1.0  # "standard" (publisher template): one inch


def _expected_spacing(value) -> float:
    return {"single": 1.0, "double": 2.0}[str(value)]


def _heading_format(journal):
    hf = load_guideline(journal)["manuscript_structure"].get("heading_format") or {}
    text = " ".join(str(v) for v in hf.values()).lower()
    level1 = str(hf.get("level_1") or hf.get("major_headings") or "").lower()
    numbered = "numbered sections" in text
    upper = "capital" in level1 or "uppercase" in level1
    l2_italic = "italic" in str(hf.get("level_2") or "").lower()
    return numbered, upper, l2_italic


# ── page setup ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("journal", BUNDLED)
def test_page_size_and_margins(journal, exported):
    _, doc, _ = exported(journal)
    fmt = load_guideline(journal)["formatting"]
    section = doc.sections[0]
    if fmt["page_size"] == "A4":
        expected = (Cm(21.0), Cm(29.7))
    else:
        assert fmt["page_size"] == "US Letter"
        expected = (Inches(8.5), Inches(11))
    assert abs(section.page_width - expected[0]) < Cm(0.01)
    assert abs(section.page_height - expected[1]) < Cm(0.01)
    margin = _expected_margin_inches(str(fmt["margins"]))
    for side in ("top", "bottom", "left", "right"):
        assert getattr(section, f"{side}_margin").inches == pytest.approx(margin, abs=0.01)


@pytest.mark.parametrize("journal", BUNDLED)
def test_page_and_line_numbers(journal, exported):
    _, doc, _ = exported(journal)
    fmt = load_guideline(journal)["formatting"]
    section = doc.sections[0]
    footer_xml = section.footer._element.xml
    assert ("PAGE" in footer_xml) is bool(fmt.get("page_numbers"))
    has_line_numbers = section._sectPr.find(qn("w:lnNumType")) is not None
    assert has_line_numbers is bool(fmt.get("line_numbers"))


# ── fonts, spacing, headings ─────────────────────────────────────────────────


@pytest.mark.parametrize("journal", BUNDLED)
def test_font_and_line_spacing(journal, exported):
    paper, doc, _ = exported(journal)
    fmt = load_guideline(journal)["formatting"]
    font = re.split(r"\s+or\s+|,", fmt["font"])[0].strip()
    normal = doc.styles["Normal"].font
    assert normal.name == font and normal.size.pt == fmt["font_size"]
    texts = _texts(doc)
    body = doc.paragraphs[_index(texts, "A separate closing paragraph of the discussion.")]
    assert body.paragraph_format.line_spacing == _expected_spacing(fmt["line_spacing"])
    run = body.runs[0]
    assert run.font.name == font and run.font.size.pt == fmt["font_size"]


@pytest.mark.parametrize("journal", BUNDLED)
def test_heading_case_numbering_and_style(journal, exported):
    _, doc, _ = exported(journal)
    numbered, upper, l2_italic = _heading_format(journal)
    texts = _texts(doc)
    intro = "Introduction".upper() if upper else "Introduction"
    expected = f"1. {intro}" if numbered else intro
    para = doc.paragraphs[_index(texts, expected)]
    assert para.runs[0].bold is True
    assert ("2.1. Data Sources" if numbered else "Data Sources") in texts
    sub = doc.paragraphs[texts.index("2.1. Data Sources" if numbered else "Data Sources")]
    assert bool(sub.runs[0].italic) is l2_italic
    # "a\n\nb" in a section is two paragraphs, not one.
    closing = _index(texts, "A separate closing paragraph of the discussion.")
    assert texts[closing - 1].split()[-1] == "discussion"


# ── title page ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("journal", BUNDLED)
def test_title_authors_affiliations(journal, exported):
    paper, doc, _ = exported(journal)
    size = load_guideline(journal)["formatting"]["font_size"]
    texts = _texts(doc)
    t = _index(texts, paper["title"])
    title = doc.paragraphs[t]
    assert title.alignment == 1 and title.runs[0].bold is True  # centred
    assert title.runs[0].font.size.pt == size + 2
    assert texts[t + 1] == paper["authors"]
    assert texts[t + 2 : t + 4] == AFFILIATIONS
    assert all(doc.paragraphs[t + k].alignment == 1 for k in (1, 2, 3))
    abstract = _index(texts, paper["abstract"])
    assert abstract > t + 3


# ── front matter blocks the journal uses ─────────────────────────────────────


@pytest.mark.parametrize("journal", BUNDLED)
def test_highlights_and_practical_applications_only_where_used(journal, exported):
    paper, doc, _ = exported(journal)
    g = load_guideline(journal)
    ms = g["manuscript_structure"]
    sections = [s.lower() for s in ms["sections"]]
    uses_highlights = (
        "elsevier" in g["publisher"].lower()
        or bool(ms.get("highlights_required"))
        or any(s.startswith("highlights") for s in sections)
    )
    asce = g["publisher"] == "American Society of Civil Engineers"
    texts = _texts(doc)
    assert all((h in texts) is uses_highlights for h in paper["highlights"])
    assert any(t.lower() == "highlights" for t in texts) is uses_highlights
    assert (PRACTICAL in texts) is asce
    if uses_highlights:  # Elsevier: highlights come before the title
        assert _index(texts, paper["highlights"][0]) < _index(texts, paper["title"])


# ── back matter ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("journal", BUNDLED)
def test_declarations_present_and_ai_before_references(journal, exported):
    paper, doc, _ = exported(journal)
    texts = _texts(doc)
    for text in (
        *STATEMENTS.values(),
        paper["conflict_of_interest"],
        paper["ai_declaration"],
    ):
        assert texts.count(text) == 1, text
    first_ref = _index(texts, paper["references"][0])
    assert _index(texts, paper["ai_declaration"]) < first_ref
    assert _index(texts, paper["conflict_of_interest"]) < first_ref
    if "elsevier" in load_guideline(journal)["publisher"].lower():
        # Elsevier policy: the generative-AI declaration directly precedes the references.
        between = texts[_index(texts, paper["ai_declaration"]) + 1 : first_ref]
        assert not any(t in between for t in (*STATEMENTS.values(), paper["conflict_of_interest"]))


@pytest.mark.parametrize("journal", BUNDLED)
def test_every_reference_rendered_in_journal_style(journal, exported):
    paper, doc, _ = exported(journal)
    texts = _texts(doc)
    refs = paper["references"]
    assert len(refs) == 19
    start = _index(texts, refs[0])
    # Every entry, in order, exactly as formatted for the journal; no markup leaks.
    assert texts[start : start + len(refs)] == refs
    assert not any("*" in t for t in texts)
    label = next(t for t in reversed(texts[:start]) if t.strip())
    assert label.lower() in ("references", "references:", "literature cited", "bibliography")
    assert "Adams" in refs[0]


# ── tables and figures ───────────────────────────────────────────────────────


@pytest.mark.parametrize("journal", BUNDLED)
def test_tables_follow_rules(journal, exported):
    _, doc, _ = exported(journal)
    rules = str(load_guideline(journal)["figures_tables"].get("table_rules") or "").lower()
    assert len(doc.tables) == 3
    for table in doc.tables:
        borders = table._tbl.tblPr.find(qn("w:tblBorders"))
        if "no vertical" in rules:
            assert borders is not None
            for side in ("left", "right", "insideV"):
                assert borders.find(qn(f"w:{side}")).get(qn("w:val")) == "none"
            for side in ("top", "bottom", "insideH"):
                assert borders.find(qn(f"w:{side}")).get(qn("w:val")) == "single"
        else:
            vals = {
                b.get(qn("w:val"))
                for b in (borders if borders is not None else [])
                if b is not None
            }
            assert "none" not in vals


@pytest.mark.parametrize("journal", BUNDLED)
def test_figures_embedded_with_captions(journal, exported):
    paper, doc, _ = exported(journal)
    assert len(doc.inline_shapes) == 7
    texts = _texts(doc)
    for n, caption in enumerate(paper["figure_captions"], 1):
        i = _index(texts, caption)
        picture = doc.paragraphs[i - 1]
        assert picture._p.xpath(".//pic:pic"), f"no picture before caption {n}"
    assert not any("not found" in t or "could not be embedded" in t for t in texts)
