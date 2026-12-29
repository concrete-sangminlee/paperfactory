"""Regression tests for the shared document model and the Word, PDF and LaTeX layout."""

from __future__ import annotations

import re
import warnings

import matplotlib.pyplot as plt
import pdfplumber
import pytest
from docx import Document
from docx.oxml.ns import qn

from utils import pdf_generator
from utils.body_text import EquationNumbers, parse_blocks, parse_inline
from utils.citation_check import check_citations
from utils.equation_utils import extract_equations, number_equations, render_equation_image
from utils.latex_generator import generate_latex
from utils.manuscript_model import float_rules
from utils.math_render import (
    latex_to_markup,
    latex_to_omml,
    latex_to_text,
    math_rows,
    mathtext_source,
)
from utils.pdf_generator import generate_pdf
from utils.table_utils import _mathtext, create_table_figure
from utils.word_generator import _heading_rules, _table_parts, generate_word, load_guideline

MATRIX = r"\begin{bmatrix}k_{11} & 0\\[4pt] 0 & \frac{EA}{L}\end{bmatrix}"


def _paper(sections, **extra):
    if isinstance(sections, str):
        sections = [{"heading": "Method", "content": sections}]
    return {"title": "T", "authors": "A", "abstract": "a", "sections": sections, **extra}


def _word(paper, tmp_path, journal="eng_structures", figures=()):
    return Document(generate_word(paper, journal, list(figures), output_dir=str(tmp_path)))


def _tex(paper, tmp_path, journal="eng_structures"):
    with open(generate_latex(paper, journal, [], output_dir=str(tmp_path))[0]) as f:
        return f.read()


def _pdf_pages(paper, tmp_path, journal="eng_structures"):
    with pdfplumber.open(generate_pdf(paper, journal, [], output_dir=str(tmp_path))) as pdf:
        return [page.extract_text() for page in pdf.pages]


@pytest.fixture
def picture(tmp_path):
    fig, ax = plt.subplots(figsize=(2, 1))
    ax.plot([0, 1])
    path = tmp_path / "plot.png"
    fig.savefig(path, dpi=100)
    plt.close(fig)
    return str(path)


@pytest.mark.parametrize(
    "latex, tag, text",
    [
        (rf"\mathbf{{K}}={MATRIX}", "<m:m>", "K = [k11, 0; 0, (EA)/L]"),
        (r"\left[\begin{array}{cc}1&2\end{array}\right]", "<m:m>", "[1, 2]"),
        (r"K^{\top}K", "<m:sSup>", "K⊤K"),
        (r"\lVert\mathbf{r}\rVert_2", "‖", "‖r‖2"),
        (r"\left\lVert r\right\rVert", 'm:begChr m:val="‖"', "‖r‖"),
        (r"\sum_{\substack{i=1\\i\ne j}}^{n}x", "<m:eqArr>", "∑i = 1; i ≠ jnx"),
        (r"\operatorname*{arg\,min}_{x} f", "<m:limLow>", "arg\u2009minx\u2009f"),
        (r"\underbrace{a+b}_{n}", "<m:groupChr>", "(a + b)n"),
        (r"X \overset{d}{=} Y", "<m:limUpp>", "X =d Y"),
        (r"\sum\limits_{i}^{n} x", "<m:nary>", "∑inx"),
    ],
)
def test_structured_math_is_native_and_readable(latex, tag, text):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert tag in latex_to_omml(latex)
        assert latex_to_text(latex) == text
        assert render_equation_image(mathtext_source(latex), dpi=100).startswith(b"\x89PNG")


@pytest.mark.parametrize(
    "latex",
    [
        r"\frac{1}{2}\begin{pmatrix}a&b\\c&d\end{pmatrix}^{-1}_{n}+x",
        r"d(x)=\begin{cases}1, & x>0\\ 0, &\text{otherwise}\end{cases}",
        r"y=\overbrace{c+d}^{n}+\begin{Vmatrix}1\end{Vmatrix}\begin{Bmatrix}u\end{Bmatrix}",
    ],
)
def test_matrix_and_cases_images(latex):
    assert render_equation_image(mathtext_source(latex), dpi=100).startswith(b"\x89PNG")


def test_matrix_rows_survive_in_aligned_equations():
    latex = r"\begin{aligned}a&=\begin{pmatrix}1&2\\3&4\end{pmatrix}\\b&=2\end{aligned}"
    assert math_rows(latex) == [r"a =\begin{pmatrix}1&2\\3&4\end{pmatrix}", "b =2"]


def test_unsupported_math_warns_with_its_source(tmp_path):
    paper = _paper(r"Inline $\foo{x}$.")
    for export in (generate_word, generate_pdf):
        with pytest.warns(UserWarning, match=r"Unsupported LaTeX math.*\\foo\{x\}"):
            export(paper, "eng_structures", [], output_dir=str(tmp_path))


def test_text_mode_keeps_scripts_of_display_math(tmp_path):
    path = generate_word(_paper("$$x^{2}$$"), "jweia", [], str(tmp_path), equations="text")
    runs = Document(path).tables[0].rows[0].cells[1].paragraphs[0].runs
    assert [(r.text, bool(r.font.superscript)) for r in runs] == [("x", False), ("2", True)]


@pytest.mark.parametrize(
    "text, math",
    [("10^{$n$}", "^{n}"), ("$a$ $b$ $c$ $d$ 10^{$-3$}", "^{-3}"), ("x_{$i$}", "_{i}")],
)
def test_math_inside_script_markup(text, math, tmp_path):
    last = parse_inline(text)[-1]
    assert (last.kind, last.text) == ("math", math)
    para = _word(_paper(text), tmp_path).paragraphs[-1]
    assert para.runs[-1].font.superscript or para.runs[-1].font.subscript


def test_private_use_characters_are_dropped():
    assert "".join(i.text for i in parse_inline("a\U000f0001b\U000ffff0")) == "ab"


@pytest.mark.parametrize(
    "headers, row, expected",
    [
        (["RMSE", "R2"], {"R2": "0.95", "RMSE": "1.2"}, ["1.2", "0.95"]),
        (["RMSE", "R2"], {"R2": "0.95"}, ["", "0.95"]),
        ([2020, 2021], {2021: 5, 2020: 4}, ["4", "5"]),
        (["Error", "Fit"], {"rmse": "1.2", "r2": "0.95"}, ["1.2", "0.95"]),
    ],
)
def test_dict_rows_follow_the_headers(headers, row, expected):
    assert _table_parts({"headers": headers, "rows": [row]})[2] == [expected]


def test_number_equations_output_is_not_printed_twice():
    text = number_equations("Intro.\n\n$$a=b$$\n\nMore")[0]
    blocks = parse_blocks(text, EquationNumbers())
    assert [(b.kind, b.number) for b in blocks] == [("para", None), ("equation", 1), ("para", None)]
    after = parse_blocks("$$x$$ (7)\nwhere x.", EquationNumbers())[1]
    assert after.continuation and after.inlines[0].text == "where x."


@pytest.mark.parametrize(
    "headings, word, latex",
    [
        (["1 Introduction", "2 Methods"], ["1 Introduction", "2 Methods"], ["Introduction", "Methods"]),
        (["I. INTRODUCTION", "II. METHODS"], ["I. INTRODUCTION", "II. METHODS"],
         ["INTRODUCTION", "METHODS"]),
        (["Introduction", "1.5 mm plate tests"], ["1. Introduction", "2. 1.5 mm plate tests"],
         ["Introduction", "1.5 mm plate tests"]),
        (["Introduction", "2 mm plates"], ["1. Introduction", "2. 2 mm plates"],
         ["Introduction", "2 mm plates"]),
        (["Introduction", "3. Methods"], ["1. Introduction", "2. Methods"],
         ["Introduction", "Methods"]),
    ],
)  # fmt: skip
def test_headings_carry_one_number(headings, word, latex, tmp_path):
    paper = _paper([{"heading": h, "content": "x"} for h in headings])
    doc = _word(paper, tmp_path)
    assert [p.text for p in doc.paragraphs if p.style.name == "Heading 1"][1:] == word
    tex = _tex(paper, tmp_path)
    assert all(f"\\section{{{h}}}" in tex for h in latex)
    lines = "\n".join(_pdf_pages(paper, tmp_path)).splitlines()
    assert all(any(line.endswith(h) for line in lines) for h in word)


def test_characters_without_a_glyph_are_named(tmp_path, monkeypatch):
    monkeypatch.setattr(pdf_generator, "_find_korean_ttf", lambda: (None, None))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        generate_pdf(_paper("a ≲ b, ∅, ✓, 東, 京."), "jweia", [], output_dir=str(tmp_path))
    named = [str(w.message) for w in caught if "empty boxes" in str(w.message)]
    assert len(named) == 1 and named[0].endswith(": 京 東")
    assert "DejaVuSans" in pdf_generator._fontify("✓")


def test_pdf_heading_stays_with_its_text(tmp_path):
    for lines in range(28, 40):
        filler = "\n\n".join(["Short line."] * lines)
        paper = _paper(
            [
                {"heading": "I", "content": filler},
                {"heading": "Stranded", "content": "Following paragraph goes here " * 12},
            ]
        )
        for page in _pdf_pages(paper, tmp_path, "ksce_kr"):
            body = [line for line in page.splitlines() if not line.strip().isdigit()]
            assert not body[-1].endswith("Stranded")


def test_word_tables_repeat_the_header_and_keep_rows_whole(tmp_path):
    table = {"caption": "c", "headers": ["ID"], "rows": [["1"], ["2"]]}
    rows = _word(_paper("x", tables=[table]), tmp_path).tables[0].rows
    marks = [[tag.tag for tag in row._tr.trPr] for row in rows]
    assert marks == [[qn("w:cantSplit"), qn("w:tblHeader")]] + [[qn("w:cantSplit")]] * 2


@pytest.mark.parametrize("journal", ["jaik", "jkibc", "ksce_kr", "neurips"])
def test_recorded_no_vertical_rule_reaches_word(journal, tmp_path):
    table = {"caption": "c", "headers": ["ID"], "rows": [["1"]]}
    borders = _word(_paper("x", tables=[table]), tmp_path, journal).tables[0]._tbl.tblPr
    assert borders.find(qn("w:tblBorders")).find(qn("w:insideV")).get(qn("w:val")) == "nil"


def test_table_image_renders_markup(tmp_path):
    assert _mathtext(r"$f_c$ of a \$5 mix, m^{2}, *in situ*") == (
        r"$f_c$ of a \$5 mix, m$^{\mathrm{2}}$, ${\mathit{in}}$ ${\mathit{situ}}$"
    )
    assert " " not in _mathtext(r"$\alpha = b$")
    path = create_table_figure(
        ["Model", "m^{2}"],
        [["**CNN-LSTM**", "x_{1}"], [rf"${MATRIX}$", "2"]],
        caption=r"Table 1. $f_c$ at \$5",
        output_dir=str(tmp_path),
    )
    assert path.endswith("table.png")


def test_display_math_in_a_caption_is_inline_math(tmp_path):
    pieces = parse_inline(r"Table 1. $$x\label{eq:x}$$ of beams")
    assert [(i.kind, i.text) for i in pieces] == [
        ("text", "Table 1. "), ("math", "x"), ("text", " of beams")]  # fmt: skip


NESTED = "- one\n  - nested\n    - deeper\n- two\n\n1. first\n2. second\n   - inner\n3. third"


def test_nested_lists(tmp_path):
    bullets, numbered = parse_blocks(NESTED)
    assert [m.level for m in bullets.marks] == [0, 1, 2, 0]
    assert [(m.level, m.number) for m in numbered.marks] == [(0, 1), (0, 2), (1, None), (0, 3)]
    styles = [p.style.name for p in _word(_paper(NESTED), tmp_path).paragraphs]
    assert [s for s in styles if s.startswith("List")] == [
        "List Bullet", "List Bullet 2", "List Bullet 3", "List Bullet",
        "List Number", "List Number", "List Bullet 2", "List Number"]  # fmt: skip
    assert (
        "\\item second\n\\begin{itemize}\n\\item inner\n\\end{itemize}\n\\item third\n"
        "\\end{enumerate}" in _tex(_paper(NESTED), tmp_path)
    )


def test_table_notes_reach_every_format(tmp_path):
    table = {"caption": "c", "headers": ["b"], "rows": [["1*"]], "notes": ["* p < 0.05", "a) x"]}
    paper = _paper("See Table 1.", tables=[table])
    doc = _word(paper, tmp_path)
    assert doc.tables[0]._tbl.getnext().xpath("string(.)") == "* p < 0.05"
    tex = _tex(paper, tmp_path)
    assert tex.index(r"\end{tabular}") < tex.index("p \\textless{} 0.05\\par a) x")
    assert "* p < 0.05\na) x" in "\n".join(_pdf_pages(paper, tmp_path))


@pytest.mark.parametrize("journal", ["scs", "sem", "was", "cac", "eas", "sss", "jktua"])
def test_in_the_text_journals_put_floats_after_their_citation(journal, tmp_path, picture):
    paper = _paper("Shown in Fig. 1.\n\nNext paragraph.", references=["[1] Ref."])
    texts = [p.text for p in _word(paper, tmp_path, journal, [picture]).paragraphs if p.text]
    caption = next(i for i, t in enumerate(texts) if t.startswith(("Fig. 1", "Figure 1")))
    assert texts[caption - 1] == "Shown in Fig. 1." and texts[caption + 1] == "Next paragraph."


def test_conferences_put_floats_in_the_body_unless_a_rule_says_otherwise():
    assert float_rules(load_guideline("cvpr"))["near_citation"]
    assert float_rules(load_guideline("iedm"))["at_end"]
    assert float_rules({"figures_tables": {}})["at_end"]


@pytest.mark.parametrize(
    ("venue", "labels", "table"),
    [
        ("hpca", ["I. INTRO", "A. Data", "1) Deep", "II. NEXT"], "TABLE I Results"),
        ("iedm", ["I. INTRO", "A. Data", "1) Deep", "II. NEXT"], "Table 1. Results"),
        ("infocom", ["I. INTRO", "A. Data", "1) Deep", "II. NEXT"], "TABLE I. Results"),
        ("kdd", ["1 Intro", "1.1 Data", "1.1.1 Deep", "2 Next"], "Table 1: Results"),
        ("jweik", ["I. Intro", "1.1 Data", "(1) Deep", "II. Next"], "Table 1 Results"),
    ],
)
def test_heading_and_table_numerals(venue, labels, table, tmp_path):
    lowest = [{"heading": "Deep", "content": "c"}]
    deep = [{"heading": "Data", "content": "b", "subsections": lowest}]
    paper = _paper(
        [
            {"heading": "Intro", "content": "Shown in Table 1.", "subsections": deep},
            {"heading": "Next", "content": "d"},
        ],
        tables=[{"caption": "TABLE I. Results", "headers": ["a"], "rows": [["1"]]}],
    )
    texts = [p.text for p in _word(paper, tmp_path, venue).paragraphs]
    assert [t for t in texts if t in labels] == labels
    assert any(t.rstrip(".") == table for t in texts)


def test_ieee_latex_numbers_sections_and_tables_with_roman_numerals(tmp_path):
    paper = _paper("Table I.", tables=[{"caption": "R", "headers": ["a"], "rows": [["1"]]}])
    assert r"\documentclass[conference]{IEEEtran}" in _tex(paper, tmp_path, "hpca")
    assert r"\renewcommand{\thesection}{\Roman{section}.}" in _tex(paper, tmp_path, "iedm")
    assert r"\renewcommand{\thetable}{\Roman{table}}" in _tex(paper, tmp_path, "vlsi_symp")


def test_roman_table_references_are_checked():
    paper = _paper(
        "See Table I and Tables II–III.",
        tables=[{"caption": "R", "headers": ["a"], "rows": [["1"]]}] * 2,
    )
    report = check_citations(paper, "hpca")
    assert report["tables"]["cited"] == [1, 2, 3] and report["tables"]["missing"] == [3]
    codes = {i["code"] for i in report["issues"]}
    assert "table_numerals" not in codes
    assert "table_numerals" in {i["code"] for i in check_citations(paper, "kdd")["issues"]}
    paper["sections"][0]["content"] = "See Table 1 and Table 2."
    assert "table_numerals" in {i["code"] for i in check_citations(paper, "hpca")["issues"]}


@pytest.mark.parametrize("venue", ["acl", "emnlp", "naacl", "cvpr", "ismb"])
def test_conferences_with_a_numbering_rule_are_numbered(venue):
    rules = _heading_rules(load_guideline(venue))
    assert rules["numbered"] and not rules["upper"]


def test_latex_display_environments(tmp_path):
    text = (
        "We use\n\n\\begin{equation}\\label{eq:a} R = 1 - \\frac{a}{b} \\end{equation}\n\n"
        "\\begin{align} x &= 1 \\label{eq:x}\\\\ y &= 2 \\label{eq:y}\\end{align}\n"
        "\\begin{gather*} u \\\\ v \\end{gather*}\n\nas in \\eqref{eq:y} and \\eqref{eq:a}."
    )
    numbers = EquationNumbers()
    numbers.scan(text)
    blocks = parse_blocks(text, numbers)
    equations = [(b.number, b.label, b.latex) for b in blocks if b.kind == "equation"]
    assert equations == [
        (1, "eq:a", r"R = 1 - \frac{a}{b}"),
        (2, "eq:x", "x = 1"),
        (3, "eq:y", "y = 2"),
        (4, None, r"\begin{gathered} u \\ v \end{gathered}"),
    ]
    assert numbers.lookup("eq:y") == 3
    assert [e["latex"].count("label") for e in extract_equations(text)] == [1, 1, 1, 0]
    assert _word(_paper(text), tmp_path).paragraphs[-1].text == "as in (3) and (1)."
    assert "\\begin{equation}\nx = 1\n\\label{eq:x}" in _tex(_paper(text), tmp_path)
    row = r"\begin{align} K &= \begin{bmatrix}a & b\end{bmatrix} \end{align}"
    assert parse_blocks(row)[0].latex == r"K = \begin{bmatrix}a & b\end{bmatrix}"
    kept = "$$\\begin{align} a &= b \\end{align}$$"
    assert parse_blocks(kept)[0].latex == kept.strip("$")
    assert latex_to_markup(kept.strip("$")) == "<i>a</i> = <i>b</i>"


def test_row_tags_and_spacing_do_not_reach_the_equations(tmp_path):
    text = (
        r"\begin{align} y &= a x \nonumber \\ &= c \label{eq:x} \end{align}"
        r"\begin{align} a &= b \label{eq:p}\\[6pt] c &= d \label{eq:q} \end{align}"
        r"\begin{equation} z=\begin{bmatrix}1\\[4pt] 2\end{bmatrix} \notag \end{equation}"
        r"\[ w = 1 \nonumber \]"
        "\n\nas in \\eqref{eq:q}."
    )
    assert [" ".join(b.latex.split()) for b in parse_blocks(text) if b.kind == "equation"][:4] == [
        r"\begin{aligned} y &= a x \\ &= c \end{aligned}",
        "a = b",
        "c = d",
        r"z=\begin{bmatrix}1\\[4pt] 2\end{bmatrix}",
    ]
    tex = _tex(_paper(text), tmp_path)
    assert "nonumber" not in tex and "notag" not in tex and "[6pt]" not in tex
    assert tex.count(r"\begin{equation}") == 5
    assert _word(_paper(text), tmp_path).paragraphs[-1].text == "as in (3)."


@pytest.mark.parametrize(
    "tops, subs, expected",
    [
        (
            ["1. Introduction", "2 Methods", "3. Conclusions"],
            ["28 day strength", "100 kN tests", "C. elegans data", "1.5 mm plates", "2.5 Setup"],
            ["28 day strength", "100 kN tests", "C. elegans data", "1.5 mm plates", "Setup"],
        ),
        (["I. INTRODUCTION", "II. METHODS"], ["A. Data", "B. Setup"], ["Data", "Setup"]),
        (["Ⅰ. 서론", "Ⅱ. 방법"], ["(1) 자료", "2) 장치"], ["자료", "장치"]),
        (["1. Introduction", "2. Methods"], ["2.1 data", "2.7 Setup"], ["data", "Setup"]),
        (
            ["Introduction", "Methods"],
            ["2 mm plates", "3D printing"],
            ["2 mm plates", "3D printing"],
        ),
    ],
)
def test_latex_strips_only_numbers_that_fit_the_outline(tops, subs, expected, tmp_path):
    sections = [{"heading": h, "content": "x"} for h in tops]
    sections[1]["subsections"] = [{"heading": h, "content": "x"} for h in subs]
    tex = _tex(_paper([*sections, {"heading": "9.1 Funding", "content": "x"}]), tmp_path)
    assert re.findall(r"\\subsection\{(.*?)\}", tex) == expected
    bare = [re.sub(r"^\S+[. ]\s*", "", h) if h[0] in "123IⅠⅡ" and " " in h else h for h in tops]
    assert re.findall(r"\\section\{(.*?)\}", tex) == bare
    assert (r"\section*{Funding}" in tex) == (tops[0] != "Introduction")
