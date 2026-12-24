"""tst-04: the Word export follows each journal's guideline, for all 138 venues.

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
from _paper_fixtures import passing_paper, venue_figures
from docx import Document
from docx.oxml.ns import qn
from docx.shared import Cm, Inches

from utils.guidelines import DEFAULT_GUIDELINES_DIR, load_guideline
from utils.quality_checker import min_references
from utils.word_generator import generate_word

BUNDLED = sorted(f[:-5] for f in os.listdir(DEFAULT_GUIDELINES_DIR) if f.endswith(".json"))
CONFERENCES = {k for k in BUNDLED if load_guideline(k).get("venue_type") == "conference"}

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
        sec["heading"] = sec["heading"].title()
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
            files = venue_figures(figs, journal)
            paper = _paper(journal, files)
            path = generate_word(paper, journal, figures=files, output_dir=str(out))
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


GENERATOR_DEFAULTS = {
    "page_size": "US Letter",
    "margins": "1 inch",
    "font": "Times New Roman",
    "font_size": 12,
    "line_spacing": "double",
}


def _formatting(journal):
    """The guideline's formatting with unset (null) values replaced by the generator defaults."""
    fmt = dict(load_guideline(journal)["formatting"])
    for name, default in GENERATOR_DEFAULTS.items():
        if fmt.get(name) is None:
            fmt[name] = default
    return fmt


def _expected_margin_inches(margins: str) -> float:
    m = re.search(r"(\d+(?:\.\d+)?)\s*mm", margins)
    if m:
        return float(m.group(1)) / 25.4
    m = re.search(r"(\d+(?:\.\d+)?)\s*cm", margins)
    if m:
        return float(m.group(1)) / 2.54
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:inch|in\b)", margins)
    if m:
        return float(m.group(1))
    return 1.0


def _expected_spacing(value) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return {"single": 1.0, "double": 2.0}[str(value)]


def _heading_format(journal):
    hf = load_guideline(journal)["manuscript_structure"].get("heading_format") or {}
    if not hf:
        return False, True, False
    text = " ".join(str(v) for v in hf.values()).lower()
    level1 = str(hf.get("level_1") or hf.get("major_headings") or "").lower()
    numbered = hf.get("number_format") or ("arabic" if "numbered sections" in text else "")
    upper = "capital" in level1 or "uppercase" in level1
    l2_italic = "italic" in str(hf.get("level_2") or "").lower()
    return numbered, upper, l2_italic


@pytest.mark.parametrize("journal", BUNDLED)
def test_page_size_and_margins(journal, exported):
    _, doc, _ = exported(journal)
    fmt = _formatting(journal)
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


@pytest.mark.parametrize("journal", BUNDLED)
def test_font_and_line_spacing(journal, exported):
    paper, doc, _ = exported(journal)
    fmt = _formatting(journal)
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
    first, second = {
        "arabic": ("1. ", "2.1. "),
        "plain": ("1 ", "2.1 "),
        "ieee": ("I. ", "A. "),
        "roman_chapters": ("I. ", "2.1 "),
    }.get(numbered, ("", ""))
    expected = first + intro
    para = doc.paragraphs[_index(texts, expected)]
    assert para.runs[0].bold is True
    assert f"{second}Data Sources" in texts
    sub = doc.paragraphs[texts.index(f"{second}Data Sources")]
    assert bool(sub.runs[0].italic) is l2_italic
    closing = _index(texts, "A separate closing paragraph of the discussion.")
    assert texts[closing - 1].split()[-1] == "discussion"


@pytest.mark.parametrize("journal", BUNDLED)
def test_title_authors_affiliations(journal, exported):
    paper, doc, _ = exported(journal)
    size = _formatting(journal)["font_size"]
    texts = _texts(doc)
    t = _index(texts, paper["title"])
    title = doc.paragraphs[t]
    assert title.alignment == 1 and title.runs[0].bold is True
    assert title.runs[0].font.size.pt == size + 2
    assert texts[t + 1] == paper["authors"]
    assert texts[t + 2 : t + 4] == AFFILIATIONS
    assert all(doc.paragraphs[t + k].alignment == 1 for k in (1, 2, 3))
    abstract = _index(texts, paper["abstract"])
    assert abstract > t + 3


STRUCTURED_AUTHORS = [
    {"name": "S.M. Lee", "affiliations": [1], "corresponding": True, "email": "lee@example.ac.kr"},
    {"name": "J.H. Kim", "affiliations": [2]},
]


@pytest.mark.parametrize("journal", ["eng_structures", "jweia", "asce_jse", "eesd"])
def test_structured_authors_get_matching_markers(journal, figs, tmp_path):
    """Author records: each author is marked with their affiliation (letters for
    Elsevier, numbers elsewhere) and the affiliations carry the same markers."""
    letters = "elsevier" in load_guideline(journal)["publisher"].lower()
    a, b = ("a", "b") if letters else ("1", "2")
    paper = _paper(journal, figs[:7])
    paper["authors"] = STRUCTURED_AUTHORS
    doc = Document(generate_word(paper, journal, list(figs[:7]), output_dir=str(tmp_path)))
    texts = _texts(doc)
    t = _index(texts, paper["title"])
    author_para = doc.paragraphs[t + 1]
    supers = [r.text for r in author_para.runs if r.font.superscript]
    assert author_para.text.startswith("S.M. Lee") and "J.H. Kim" in author_para.text
    assert supers == [f"{a},*", b]
    assert texts[t + 2 : t + 4] == [a + AFFILIATIONS[0], b + AFFILIATIONS[1]]
    assert any("lee@example.ac.kr" in x for x in texts[t + 4 : t + 7])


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
    if uses_highlights:
        assert _index(texts, paper["highlights"][0]) < _index(texts, paper["title"])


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
    sections = [str(s).lower() for s in load_guideline(journal)["manuscript_structure"]["sections"]]
    ai_after_refs = "generative ai usage" in sections and sections.index(
        "generative ai usage"
    ) > sections.index("references")
    assert (_index(texts, paper["ai_declaration"]) > first_ref) is ai_after_refs
    assert _index(texts, paper["conflict_of_interest"]) < first_ref
    if "elsevier" in load_guideline(journal)["publisher"].lower():
        between = texts[_index(texts, paper["ai_declaration"]) + 1 : first_ref]
        assert not any(t in between for t in (*STATEMENTS.values(), paper["conflict_of_interest"]))


@pytest.mark.parametrize("journal", BUNDLED)
def test_every_reference_rendered_in_journal_style(journal, exported):
    paper, doc, _ = exported(journal)
    texts = _texts(doc)
    refs = paper["references"]
    assert len(refs) == max(19, min_references(load_guideline(journal)))
    start = _index(texts, refs[0])
    assert texts[start : start + len(refs)] == refs
    assert not any("*" in t for t in texts)
    label = next(t for t in reversed(texts[:start]) if t.strip())
    assert label.lower() in ("references", "references:", "literature cited", "bibliography")
    assert "Adams" in refs[0]


OFF = ("nil", "none")


@pytest.mark.parametrize("journal", BUNDLED)
def test_tables_follow_rules(journal, exported):
    """ "No vertical rules" journals get booktabs rules: top, below the header row and
    bottom only.  The others keep a full grid."""
    _, doc, _ = exported(journal)
    rules = str(load_guideline(journal)["figures_tables"].get("table_rules") or "").lower()
    assert len(doc.tables) == 3
    for table in doc.tables:
        borders = table._tbl.tblPr.find(qn("w:tblBorders"))
        assert borders is not None
        val = {side: borders.find(qn(f"w:{side}")).get(qn("w:val")) for side in
               ("top", "bottom", "left", "right", "insideH", "insideV")}  # fmt: skip
        assert val["top"] == val["bottom"] == "single"
        if "no vertical" in rules:
            assert all(val[side] in OFF for side in ("left", "right", "insideV", "insideH"))
            header, body = table.rows[0], table.rows[1:]
            for cell in header.cells:
                bottom = cell._tc.tcPr.find(qn("w:tcBorders")).find(qn("w:bottom"))
                assert bottom.get(qn("w:val")) == "single"
            for row in body:
                for cell in row.cells:
                    tc_pr = cell._tc.tcPr
                    tcb = tc_pr.find(qn("w:tcBorders")) if tc_pr is not None else None
                    assert tcb is None or tcb.find(qn("w:bottom")) is None
        else:
            assert set(val.values()) == {"single"}


def _caption_text(style: str, n: int, description: str) -> str:
    """Expected caption: the journal's label ("Fig. {n}—", "Figure {n}. ") + description."""
    m = re.match(r"(.*?)\{(n|roman)\}(\W*)", style)
    assert m, style
    number = ["I", "II", "III"][n - 1] if m.group(2) == "roman" else n
    return f"{m.group(1)}{number}{m.group(3)}{description}"


def _is_picture(paragraph) -> bool:
    return bool(paragraph._p.xpath(".//pic:pic"))


def _has_page_break(paragraph) -> bool:
    return any(br.get(qn("w:type")) == "page" for br in paragraph._p.iter(qn("w:br")))


@pytest.mark.parametrize("journal", BUNDLED)
def test_figures_embedded_with_captions(journal, exported):
    """All figures are embedded; captions use the journal's label style and follow the
    guideline's placement (below the figure, or listed on a page of their own)."""
    paper, doc, _ = exported(journal)
    ft = load_guideline(journal)["figures_tables"]
    placement = str(ft.get("placement") or "").lower()
    caption_pos = str(ft.get("caption_position_figure") or "").lower()
    caption_list = "listed" in caption_pos or (
        "separate" in caption_pos and "caption" not in placement
    )
    n_figs = len(paper["figure_captions"])
    assert len(doc.inline_shapes) == n_figs
    texts = _texts(doc)
    paragraphs = doc.paragraphs
    pictures = [i for i, p in enumerate(paragraphs) if _is_picture(p)]
    assert len(pictures) == n_figs
    expected = [
        _caption_text(ft["figure_caption_style"], n, f"Caption {n}.") for n in range(1, n_figs + 1)
    ]
    assert not any("not found" in t or "could not be embedded" in t for t in texts)
    assert "below" in caption_pos
    assert [texts[i + 1] for i in pictures] == expected
    if caption_list:
        start = _index(texts, expected[0])
        assert start < pictures[0]
        assert texts[start : start + n_figs] == expected
        assert "caption" in texts[start - 1].lower()
    else:
        assert texts.count(expected[0]) == 1
    if "separate page" in placement:
        for prev, nxt in zip(pictures, pictures[1:], strict=False):
            assert any(_has_page_break(p) for p in paragraphs[prev + 1 : nxt + 1])
    first_ref = _index(texts, paper["references"][0])
    in_text = placement.startswith("in the text") or (not placement and journal in CONFERENCES)
    if in_text or ("near" in placement and "citation" in placement):
        assert pictures[-1] < first_ref
        assert pictures[0] < _index(
            texts, next(t for t in texts if t.lower().endswith("conclusions"))
        )
    else:
        assert pictures[0] > first_ref


@pytest.mark.parametrize("journal", ["eng_structures", "asce_jse", "buildings_mdpi"])
def test_plain_author_affiliations_reach_every_format(journal, tmp_path):
    """A plain author string with a top-level affiliations list (or newline string):
    every exporter prints the affiliations, without dangling markers."""
    import pdfplumber

    from utils.latex_generator import generate_latex
    from utils.pdf_generator import generate_pdf

    paper = passing_paper(journal, affiliations="\n".join(AFFILIATIONS))
    doc = Document(generate_word(paper, journal, output_dir=str(tmp_path)))
    texts = _texts(doc)
    t = _index(texts, paper["title"])
    assert texts[t + 2 : t + 4] == AFFILIATIONS
    tex, _ = generate_latex(paper, journal, output_dir=str(tmp_path))
    with open(tex, encoding="utf-8") as f:
        source = f.read()
    assert all(a.split(",")[0] in source for a in AFFILIATIONS)
    with pdfplumber.open(generate_pdf(paper, journal, output_dir=str(tmp_path))) as pdf:
        first = pdf.pages[0].extract_text()
    assert "Department of Civil Engineering" in first and "Wind Engineering Laboratory" in first
    assert "aDepartment" not in first and "1Department" not in first
