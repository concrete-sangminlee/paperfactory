"""Regression tests for the manuscript generators (Word, PDF, LaTeX).

Each test names the review finding it guards against (gen-02 ... sec-02); all
of them failed on the generators before the shared document model
(utils/body_text.py, utils/math_render.py, utils/manuscript_model.py).
"""

import os
import re
import shutil
import subprocess
import warnings
import zipfile

import pdfplumber
import pytest
from docx import Document
from docx.oxml.ns import qn
from PIL import Image

from utils import latex_generator, pdf_generator, word_generator
from utils.body_text import EquationNumbers, cited_floats, parse_blocks, parse_inline
from utils.figure_utils import (
    FigureSpecWarning,
    check_figure_file,
    get_figsize,
    get_figure_spec,
    save_figure,
)
from utils.latex_generator import _escape_latex, generate_latex
from utils.manuscript_model import author_block, float_caption, front_matter, output_stem
from utils.math_render import MathParseError, latex_to_markup, latex_to_omml, math_rows
from utils.pdf_generator import generate_pdf
from utils.word_generator import generate_word

M = "http://schemas.openxmlformats.org/officeDocument/2006/math"


@pytest.fixture(autouse=True)
def _no_writes_to_outputs(tmp_path, monkeypatch):
    for module in (word_generator, pdf_generator, latex_generator):
        monkeypatch.setattr(module, "DEFAULT_PAPERS_DIR", str(tmp_path / "default_papers"))


EQ_BODY = (
    "The peak factor is\n"
    "$$g = \\sqrt{2\\ln(\\nu T)} + \\frac{0.5772}{\\sqrt{2\\ln(\\nu T)}} \\label{eq:peak}$$\n"
    "where $\\nu$ is the up-crossing rate. Eq. \\eqref{eq:peak} is Davenport's.\n\n"
    "Bracket form \\[ M_u = \\phi A_s f_y (d - a/2) \\] and inline \\(f_c' = 30\\) MPa. "
    "Cost is \\$5."
)
BASE = {
    "title": "Generator Paper",
    "authors": "A. Author",
    "abstract": "Abstract text.",
    "keywords": "a; b",
    "sections": [{"heading": "Introduction", "content": "Body text."}],
    "references": ["[1] A. Author, Title, J. Eng. 1 (2024) 1-2."],
}


def _png(path, size=(400, 300), dpi=None):
    img = Image.new("RGB", size, "white")
    img.save(path, dpi=dpi) if dpi else img.save(path)
    return str(path)


def _docx_text(path):
    return "\n".join(p.text for p in Document(path).paragraphs)


def _docx_xml(path):
    with zipfile.ZipFile(path) as z:
        return z.read("word/document.xml").decode("utf-8")


def _pdf_text(path):
    with pdfplumber.open(path) as pdf:
        return "\n".join(page.extract_text() or "" for page in pdf.pages)


def _tex(tmp_path, content, journal="jweia", figures=None):
    tex_path, bib_path = generate_latex(content, journal, figures, output_dir=str(tmp_path))
    with open(tex_path, encoding="utf-8") as f:
        return tex_path, f.read()


def _quiet(func, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return func(*args, **kwargs)


# ---------------------------------------------------------------------------
# gen-02 / ana-02 / doc-06: equations rendered and numbered, not raw LaTeX
# ---------------------------------------------------------------------------


def test_word_equations_are_native_and_numbered(tmp_path):
    content = {**BASE, "sections": [{"heading": "Intro", "content": EQ_BODY}]}
    path = generate_word(content, "asce_jse", output_dir=str(tmp_path))
    text = _docx_text(path)
    for raw in ("$$", "\\sqrt", "\\frac", "\\(", "\\[", "\\eqref", "\\$"):
        assert raw not in text, raw
    xml = _docx_xml(path)
    assert xml.count("<m:oMathPara") == 2  # two display equations
    assert "<m:rad>" in xml and "<m:f>" in xml  # real radical and fraction
    doc = Document(path)
    numbers = [t.rows[0].cells[2].text for t in doc.tables]
    assert numbers == ["(1)", "(2)"]  # right-aligned equation numbers
    assert "Eq. (1) is Davenport's." in text  # \eqref resolved to the number
    assert "Cost is $5." in text


def test_word_equation_fallbacks(tmp_path):
    content = {
        **BASE,
        "sections": [{"heading": "I", "content": "$$\\begin{pmatrix} a \\end{pmatrix}$$"}],
    }
    path = generate_word(content, "jweia", output_dir=str(tmp_path))
    # Unsupported by the OMML converter and by mathtext: readable text, no LaTeX.
    assert "\\begin" not in _docx_text(path)
    image = generate_word(
        {**BASE, "sections": [{"heading": "I", "content": EQ_BODY}]},
        "jweia",
        output_dir=str(tmp_path / "img"),
        equations="image",
    )
    assert "<m:oMath" not in _docx_xml(image)
    assert len(Document(image).inline_shapes) == 2  # display equations as pictures
    with pytest.raises(ValueError):
        generate_word(BASE, "jweia", output_dir=str(tmp_path), equations="mathml")


def test_pdf_equations_are_rendered_and_numbered(tmp_path):
    content = {**BASE, "sections": [{"heading": "Intro", "content": EQ_BODY}]}
    path = generate_pdf(content, "asce_jse", output_dir=str(tmp_path))
    text = _pdf_text(path)
    for raw in ("$$", "\\sqrt", "\\frac", "\\nu", "\\eqref", "\\$"):
        assert raw not in text, raw
    assert "(1)" in text and "(2)" in text
    assert "Eq. (1) is Davenport" in text
    with pdfplumber.open(path) as pdf:
        assert sum(len(p.images) for p in pdf.pages) == 2  # mathtext equation images


def test_latex_equations_are_numbered_with_labels(tmp_path):
    content = {**BASE, "sections": [{"heading": "Intro", "content": EQ_BODY}]}
    _, tex = _tex(tmp_path, content)
    assert tex.count("\\begin{equation}") == 2
    assert "\\label{eq:peak}" in tex and "\\label{eq:2}" in tex
    assert "\\eqref{eq:peak}" in tex
    assert "$f_c' = 30$" in tex and "Cost is \\$5." in tex
    assert "\\textbackslash" not in tex


# ---------------------------------------------------------------------------
# gen-05: \[..\], \(..\) and \$ in LaTeX
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("bracket \\[ M_u = \\phi A_s \\] end", "bracket \\[M_u = \\phi A_s\\] end"),
        ("inline \\(f_c' = 30\\) MPa", "inline $f_c' = 30$ MPa"),
        ("Cost is \\$5", "Cost is \\$5"),
        ("costs $5 and $10", "costs \\$5 and \\$10"),
        ("$$E = mc^2$$", "\\[E = mc^2\\]"),
        ("$\\sigma ≤ 1$", "$\\sigma \\ensuremath{\\leq} 1$"),
    ],
)
def test_escape_latex_delimiters(text, expected):
    assert _escape_latex(text) == expected


# ---------------------------------------------------------------------------
# gen-15: lists and inline markup in all three formats
# ---------------------------------------------------------------------------

MARKUP = (
    "Steps:\n1. Collect *TPU* data\n2. Train the **model**\n\n"
    "Notes:\n- bullet A\n- bullet B\n\nArea in m^{2}, CO_{2}, 50_000 N and m^2 stay literal."
)


def test_word_lists_and_inline_markup(tmp_path):
    content = {**BASE, "sections": [{"heading": "Intro", "content": MARKUP}]}
    doc = Document(generate_word(content, "jweia", output_dir=str(tmp_path)))
    styles = [(p.style.name, p.text) for p in doc.paragraphs]
    assert ("List Number", "Collect TPU data") in styles
    assert ("List Bullet", "bullet B") in styles
    runs = [r for p in doc.paragraphs for r in p.runs]
    assert any(r.text == "TPU" and r.italic for r in runs)
    assert any(r.text == "model" and r.bold for r in runs)
    assert any(r.text == "2" and r.font.superscript for r in runs)
    assert any(r.text == "2" and r.font.subscript for r in runs)
    text = _docx_text(generate_word(content, "jweia", output_dir=str(tmp_path / "b")))
    assert "*" not in text and "^{" not in text and "50_000 N and m^2" in text


def test_numbered_lists_restart(tmp_path):
    content = {**BASE, "sections": [{"heading": "I", "content": "1. a\n2. b\n\nx\n\n1. c"}]}
    doc = Document(generate_word(content, "jweia", output_dir=str(tmp_path)))
    num_ids = [
        p._p.pPr.numPr.numId.val
        for p in doc.paragraphs
        if p.style.name == "List Number" and p._p.pPr is not None and p._p.pPr.numPr is not None
    ]
    assert len(num_ids) == 3 and num_ids[0] == num_ids[1] != num_ids[2]


def test_pdf_lists_keep_their_lines(tmp_path):
    content = {**BASE, "sections": [{"heading": "Intro", "content": MARKUP}]}
    lines = _pdf_text(generate_pdf(content, "jweia", output_dir=str(tmp_path))).splitlines()
    assert any(line.endswith("1. Collect TPU data") for line in lines)
    assert any(line.endswith("2. Train the model") for line in lines)
    bullet_a = [line for line in lines if "bullet A" in line]
    assert bullet_a and "bullet B" not in bullet_a[0]
    assert "*" not in "\n".join(lines)


def test_latex_lists_and_inline_markup(tmp_path):
    content = {**BASE, "sections": [{"heading": "Intro", "content": MARKUP}]}
    _, tex = _tex(tmp_path, content)
    assert "\\begin{enumerate}\n\\item Collect \\textit{TPU} data" in tex
    assert "\\item Train the \\textbf{model}" in tex
    assert "\\begin{itemize}\n\\item bullet A\n\\item bullet B\n\\end{itemize}" in tex
    assert "m\\textsuperscript{2}" in tex and "CO\\textsubscript{2}" in tex
    assert "50\\_000 N and m\\textasciicircum{}2" in tex


def test_unlabeled_numbered_references_get_labels(tmp_path):
    content = {**BASE, "references": ["A. Author, Title, J. Eng. 1 (2024) 1-2."]}
    text = _docx_text(generate_word(content, "eng_structures", output_dir=str(tmp_path)))
    assert "[1] A. Author, Title" in text
    pdf = _pdf_text(generate_pdf(content, "eng_structures", output_dir=str(tmp_path)))
    assert "[1] A. Author, Title" in pdf
    mdpi = _docx_text(generate_word(content, "buildings_mdpi", output_dir=str(tmp_path)))
    assert "1. A. Author, Title" in mdpi
    # Author-date styles and already labelled references are left alone.
    harvard = _docx_text(generate_word(content, "jweia", output_dir=str(tmp_path / "j")))
    assert "[1]" not in harvard
    labelled = _docx_text(generate_word(BASE, "eng_structures", output_dir=str(tmp_path / "l")))
    assert "[1] [1]" not in labelled


# ---------------------------------------------------------------------------
# gen-03: Korean PDF fonts are embedded
# ---------------------------------------------------------------------------

KOREAN = {
    "title": "철근콘크리트 보의 전단강도 평가",
    "title_en": "Shear strength of reinforced concrete beams",
    "authors": [{"name": "홍길동", "affiliations": ["서울대학교"], "corresponding": True}],
    "authors_en": "G.D. Hong",
    "abstract": "본 연구는 전단강도를 평가한다.",
    "abstract_en": "This study evaluates the shear strength.",
    "keywords": "전단강도; 철근콘크리트",
    "keywords_en": "shear strength; reinforced concrete",
    "sections": [
        {"heading": "서론", "content": "전단강도는 중요하다 [1]."},
        {"heading": "결론", "content": "제안 모델은 R^{2} = 0.95를 달성하였다."},
    ],
    "references": ["[1] J.D. Holmes, Wind Loading of Structures, CRC Press, 2018."],
    "acknowledgments": "감사합니다.",
}


def test_korean_pdf_uses_embedded_truetype_font(tmp_path):
    regular, _bold = pdf_generator._find_korean_ttf()
    if regular is None:
        pytest.skip("no Korean TrueType font installed")
    path = generate_pdf(KOREAN, "ksce_jce", output_dir=str(tmp_path))
    with pdfplumber.open(path) as pdf:
        hangul = [c for p in pdf.pages for c in p.chars if "가" <= c["text"] <= "힣"]
        latin = [c for p in pdf.pages for c in p.chars if c["text"] == "T"]
    assert hangul and all("+" in c["fontname"] for c in hangul)  # embedded subset
    assert not any("HYSMyeongJo" in c["fontname"] for c in hangul)
    assert all(c["fontname"].startswith("Times") for c in latin)  # Latin stays Times
    if shutil.which("pdffonts"):
        out = subprocess.run(["pdffonts", path], capture_output=True, text=True).stdout
        assert "CID" not in out


def test_korean_pdf_without_truetype_font_warns(tmp_path, monkeypatch):
    monkeypatch.setattr(pdf_generator, "_find_korean_ttf", lambda: (None, None))
    monkeypatch.setattr(pdf_generator, "_registered", {})
    with pytest.warns(UserWarning, match="No Korean TrueType font"):
        path = generate_pdf(KOREAN, "ksce_jce", output_dir=str(tmp_path))
    assert "철근콘크리트" in _pdf_text(path)


def test_korean_font_can_be_chosen_by_environment(monkeypatch, tmp_path):
    regular, _bold = pdf_generator._find_korean_ttf()
    if regular is None:
        pytest.skip("no Korean TrueType font installed")
    monkeypatch.setenv("PAPERFACTORY_KOREAN_FONT", regular)
    assert pdf_generator._find_korean_ttf()[0] == regular


# ---------------------------------------------------------------------------
# gen-04: sections nested deeper than three levels
# ---------------------------------------------------------------------------

DEEP = {
    **BASE,
    "sections": [
        {
            "heading": "Method",
            "subsections": [
                {
                    "heading": "L2",
                    "subsections": [
                        {
                            "heading": "L3",
                            "subsections": [
                                {
                                    "heading": "L4",
                                    "content": "DEEPFOUR text.",
                                    "subsections": [{"heading": "L5", "content": "DEEPFIVE."}],
                                }
                            ],
                        }
                    ],
                }
            ],
        }
    ],
}


def test_deep_sections_are_kept_in_every_format(tmp_path):
    docx = generate_word(DEEP, "eng_structures", output_dir=str(tmp_path))
    text = _docx_text(docx)
    assert "DEEPFOUR" in text and "DEEPFIVE" in text
    assert "1.1.1.1. L4" in text and "1.1.1.1.1. L5" in text
    styles = {p.text: p.style.name for p in Document(docx).paragraphs}
    assert styles["1.1.1.1. L4"] == "Heading 4"
    pdf = _pdf_text(generate_pdf(DEEP, "eng_structures", output_dir=str(tmp_path)))
    assert "DEEPFOUR" in pdf and "DEEPFIVE" in pdf
    _, tex = _tex(tmp_path, DEEP, "eng_structures")
    assert "\\paragraph{L4}" in tex and "\\subparagraph{L5}" in tex and "DEEPFIVE" in tex
    assert "\\setcounter{secnumdepth}{5}" in tex


# ---------------------------------------------------------------------------
# gen-06 / pipe-10: Korean body + English front matter, Korean labels
# ---------------------------------------------------------------------------


def test_front_matter_model():
    front = front_matter(KOREAN)
    assert front["korean"] and front["english"]["abstract"].startswith("This study")
    ko = front_matter({"title": "English title", "title_ko": "한국어 제목", "abstract": "Abs"})
    assert ko["title"] == "한국어 제목" and ko["english"]["title"] == "English title"
    assert front_matter(BASE)["english"] is None
    assert not front_matter({**KOREAN, "language": "en"})["korean"]


def test_word_bilingual_front_matter(tmp_path):
    text = _docx_text(generate_word(KOREAN, "ksce_jce", output_dir=str(tmp_path)))
    for expected in (
        "초록",
        "핵심용어: 전단강도; 철근콘크리트",
        "Shear strength of reinforced concrete beams",
        "G.D. Hong",
        "This study evaluates the shear strength.",
        "Keywords: shear strength; reinforced concrete",
        "참고문헌",
        "감사의 글",
    ):
        assert expected in text, expected
    assert text.index("초록") < text.index("This study") < text.index("1. 서론")


def test_pdf_and_latex_bilingual_front_matter(tmp_path):
    pdf = _pdf_text(generate_pdf(KOREAN, "ksce_jce", output_dir=str(tmp_path)))
    assert "This study evaluates" in pdf and "Shear strength of reinforced" in pdf
    assert "참고문헌" in pdf
    _, tex = _tex(tmp_path, KOREAN, "ksce_jce")
    assert "This study evaluates the shear strength." in tex
    assert "\\abstracttitle{초록}" in tex and "\\def\\refname{참고문헌}" in tex


# ---------------------------------------------------------------------------
# gen-07: affiliations and corresponding author
# ---------------------------------------------------------------------------

AUTHORS = [
    {
        "name": "S.M. Lee",
        "affiliations": ["Seoul National University"],
        "email": "lee@snu.ac.kr",
        "orcid": "0000-0002-1825-0097",
        "corresponding": True,
    },
    {"name": "J.H. Kim", "affiliation": "KAIST"},
    {"name": "A. Park", "affiliations": [1]},
]


def test_author_block_model():
    block = author_block(AUTHORS, ["Seoul National University"])
    assert block.affiliations == ["Seoul National University", "KAIST"]
    assert [a.affiliations for a in block.authors] == [[1], [2], [1]]
    assert block.author_markers(block.authors[0], letters=True) == "a,*"
    assert not author_block("A, B").structured and author_block("A, B").plain == "A, B"


def test_word_title_page_has_affiliations(tmp_path):
    content = {**BASE, "authors": AUTHORS, "affiliations": ["Seoul National University"]}
    path = generate_word(content, "eng_structures", output_dir=str(tmp_path))
    text = _docx_text(path)
    assert "S.M. Leea,*, J.H. Kimb, A. Parka" in text
    assert "aSeoul National University" in text and "bKAIST" in text
    assert "* Corresponding author. E-mail address: lee@snu.ac.kr (S.M. Lee)." in text
    assert "https://orcid.org/0000-0002-1825-0097" in text
    runs = [r for p in Document(path).paragraphs for r in p.runs]
    assert any(r.text == "a,*" and r.font.superscript for r in runs)


def test_pdf_title_page_has_affiliations(tmp_path):
    text = _pdf_text(
        generate_pdf({**BASE, "authors": AUTHORS}, "asce_jse", output_dir=str(tmp_path))
    )
    assert "Seoul National University" in text and "lee@snu.ac.kr" in text


def test_latex_authors(tmp_path):
    _, els = _tex(tmp_path, {**BASE, "authors": AUTHORS}, "eng_structures")
    assert "\\author[aff1]{S.M. Lee\\corref{cor1}}" in els
    assert "\\ead{lee@snu.ac.kr}" in els and "\\cortext[cor1]{Corresponding author.}" in els
    assert "\\affiliation[aff2]{organization={KAIST}}" in els
    _, art = _tex(tmp_path / "a", {**BASE, "authors": AUTHORS}, "buildings_mdpi")
    assert "S.M. Lee\\thanks{Seoul National University}" in art


# ---------------------------------------------------------------------------
# gen-08: captions follow the journal style and number by position
# ---------------------------------------------------------------------------


def test_float_caption_rules():
    assert float_caption("figure", "Figure {n}. Description.", 1, "Fig. 1. A.") == "Figure 1. A."
    assert float_caption("figure", "Fig. {n}—Description", 2, "Cracks") == "Fig. 2—Cracks"
    assert float_caption("figure", "Fig. {n}. Description.", 3, "그림 3. 균열") == "Fig. 3. 균열."
    with pytest.warns(UserWarning, match="renumbered"):
        assert float_caption("table", "Table {n}. D.", 1, "Table 2. Second.") == (
            "Table 1. Second."
        )


@pytest.mark.parametrize(
    "journal,expected",
    [("eesd", "Figure 1. Mean Cp."), ("aci_sj", "Fig. 1—Mean Cp."), ("jweia", "Fig. 1. Mean Cp.")],
)
def test_figure_captions_follow_journal_style(tmp_path, journal, expected):
    content = {**BASE, "figure_captions": ["Fig. 1. Mean Cp."]}
    fig = _png(tmp_path / "f.png")
    assert expected in _quiet(
        _docx_text, _quiet(generate_word, content, journal, [fig], output_dir=str(tmp_path))
    )
    assert expected in _pdf_text(
        _quiet(generate_pdf, content, journal, [fig], output_dir=str(tmp_path))
    )


def test_unlabeled_and_swapped_captions(tmp_path):
    content = {
        **BASE,
        "figure_captions": ["Mean pressure distribution."],
        "tables": [
            {"caption": "Table 2. Second.", "headers": ["a"], "rows": [["1"]]},
            {"caption": "Table 1. First.", "headers": ["a"], "rows": [["1"]]},
        ],
    }
    with pytest.warns(UserWarning, match="renumbered"):
        text = _docx_text(generate_word(content, "jweia", output_dir=str(tmp_path)))
    assert "Fig. 1. Mean pressure distribution." in text
    assert text.index("Table 1 Second.") < text.index("Table 2 First.")


def test_latex_caption_style(tmp_path):
    _, tex = _tex(tmp_path, BASE, "aci_sj")
    assert "\\DeclareCaptionLabelSeparator{pffig}{—}" in tex
    assert "\\renewcommand{\\figurename}{Fig.}" in tex
    _, els = _tex(tmp_path / "e", BASE, "jweia")
    assert "\\captionsetup[table]{labelsep=space}" in els  # "Table {n} Description."


# ---------------------------------------------------------------------------
# gen-10: Word heading styles and metadata
# ---------------------------------------------------------------------------


def test_word_heading_styles_and_core_properties(tmp_path):
    content = {
        **BASE,
        "authors": AUTHORS,
        "sections": [{"heading": "Intro", "subsections": [{"heading": "Sub", "content": "x"}]}],
    }
    doc = Document(generate_word(content, "eng_structures", output_dir=str(tmp_path)))
    styles = {p.text: p.style.name for p in doc.paragraphs}
    assert styles["1. Intro"] == "Heading 1"
    assert styles["1.1. Sub"] == "Heading 2"
    assert styles["Generator Paper"] == "Title"
    heading1 = doc.styles["Heading 1"]
    assert heading1.font.color.rgb == (0, 0, 0) and heading1.font.name == "Times New Roman"
    props = doc.core_properties
    assert props.title == "Generator Paper" and props.author == "S.M. Lee, J.H. Kim, A. Park"
    assert props.created.year >= 2025 and props.comments == "" and props.keywords == "a; b"


# ---------------------------------------------------------------------------
# gen-11: PDF follows guideline font size, spacing, line numbers, headings
# ---------------------------------------------------------------------------


def test_pdf_layout_follows_guideline(tmp_path):
    content = {
        **BASE,
        "sections": [
            {
                "heading": "Intro",
                "content": "Body text. " * 80,
                "subsections": [
                    {"heading": "Sub", "subsections": [{"heading": "SUBSUB", "content": "x"}]}
                ],
            }
        ],
    }
    path = generate_pdf(content, "asce_jse", output_dir=str(tmp_path))
    with pdfplumber.open(path) as pdf:
        chars = pdf.pages[0].chars
        body = [c for c in chars if c["text"] == "B" and c["fontname"] == "Times-Roman"]
        assert body and all(round(c["size"]) == 12 for c in body)  # 12 pt body
        tops = sorted({round(c["top"]) for c in body})
        gaps = [b - a for a, b in zip(tops, tops[1:], strict=False) if b - a < 40]
        assert gaps and min(gaps) >= 26  # double spacing (12 pt x 1.15 x 2)
        margin_numbers = [w for w in pdf.pages[0].extract_words() if w["x1"] < 72]
        assert [w["text"] for w in margin_numbers][:3] == ["1", "2", "3"]  # line numbers
        level3 = [c for c in chars if c["text"] == "S" and "Italic" in c["fontname"]]
        assert level3  # ASCE level 3: italic
    eng = generate_pdf(BASE, "buildings_mdpi", output_dir=str(tmp_path))
    with pdfplumber.open(eng) as pdf:
        words = pdf.pages[0].extract_words()
        assert not [w for w in words if w["x1"] < 60]  # MDPI: no line numbers


# ---------------------------------------------------------------------------
# gen-12: float placement
# ---------------------------------------------------------------------------

FLOATS = {
    **BASE,
    "sections": [
        {"heading": "Intro", "content": "Results are in Table 1 and Fig. 2."},
        {"heading": "Conclusions", "content": "Fig. 1 is cited late."},
    ],
    "tables": [{"caption": "TAB-ONE", "headers": ["a"], "rows": [["1"]]}],
    "figure_captions": ["FIG-ONE", "FIG-TWO"],
}


def test_floats_near_first_citation(tmp_path):
    figs = [_png(tmp_path / "a.png"), _png(tmp_path / "b.png")]
    text = _quiet(
        _docx_text, _quiet(generate_word, FLOATS, "buildings_mdpi", figs, output_dir=str(tmp_path))
    )
    assert text.index("Table 1 and Fig. 2") < text.index("TAB-ONE") < text.index("Conclusions")
    assert text.index("FIG-TWO") < text.index("Conclusions") < text.index("FIG-ONE")
    pdf = _pdf_text(_quiet(generate_pdf, FLOATS, "buildings_mdpi", figs, output_dir=str(tmp_path)))
    assert pdf.index("TAB-ONE") < pdf.index("Conclusions")
    _, tex = _tex(tmp_path, FLOATS, "buildings_mdpi", figs)
    assert tex.index("TAB-ONE") < tex.index("section{Conclusions}") < tex.index("FIG-ONE")


def test_each_float_on_its_own_page_and_caption_list(tmp_path):
    figs = [_png(tmp_path / "a.png"), _png(tmp_path / "b.png")]
    path = _quiet(generate_word, FLOATS, "aci_sj", figs, output_dir=str(tmp_path))
    xml = _docx_xml(path)
    # References, Tables, Figure Captions, Figures + one per extra figure.
    assert xml.count('w:type="page"') == 5
    text = _docx_text(path)
    assert text.index("FIGURE CAPTIONS") < text.index("FIGURES")
    pdf = _quiet(generate_pdf, FLOATS, "aci_sj", figs, output_dir=str(tmp_path))
    with pdfplumber.open(pdf) as doc:
        image_pages = [i for i, p in enumerate(doc.pages) if p.images]
    assert len(image_pages) == 2 and image_pages[0] != image_pages[1]
    _, tex = _tex(tmp_path, FLOATS, "asce_jse", figs)
    assert tex.count("\\clearpage") == 3


def test_cited_floats_parser():
    assert cited_floats("see Figs. 2 and 4, Table 1 and Figures 5–7") == [
        ("figure", 2),
        ("figure", 4),
        ("table", 1),
        ("figure", 5),
        ("figure", 6),
        ("figure", 7),
    ]
    assert cited_floats("그림 3과 표 2") == [("figure", 3), ("table", 2)]


# ---------------------------------------------------------------------------
# gen-13: self-contained LaTeX export
# ---------------------------------------------------------------------------


def test_latex_bundle_is_self_contained(tmp_path):
    (tmp_path / "figA").mkdir()
    (tmp_path / "figB").mkdir()
    a = _png(tmp_path / "figA" / "plot.png")
    b = _png(tmp_path / "figB" / "plot.png", (200, 100))
    tiff = tmp_path / "photo.tif"
    Image.new("RGB", (50, 50), "white").save(tiff)
    content = {**BASE, "figure_captions": ["A", "B", "C", "D"]}
    out = tmp_path / "out"
    tex_path, tex = _quiet(_tex, out, content, "jweia", [a, b, str(tiff), str(tmp_path / "x.png")])
    stem = os.path.splitext(os.path.basename(tex_path))[0]
    includes = re.findall(r"keepaspectratio\]\{([^}]+)\}", tex)
    assert includes == [
        f"{stem}_figures/fig1_plot.png",
        f"{stem}_figures/fig2_plot.png",
        f"{stem}_figures/fig3_photo.png",  # TIFF converted for pdfLaTeX
    ]
    for rel in includes:
        assert os.path.isfile(out / rel)
    assert Image.open(out / includes[1]).size == (200, 100)  # no basename collision
    assert "\\fbox{" in tex and "x.png not found" in tex  # missing file: placeholder
    assert "\\graphicspath" not in tex and ".." not in "".join(includes)


def test_wide_latex_table_wraps(tmp_path):
    table = {
        "caption": "Wide.",
        "headers": ["Model", "Description"],
        "rows": [["RF", "A very long description " * 12]],
    }
    _, tex = _tex(tmp_path, {**BASE, "tables": [table]})
    assert "\\begin{tabular}{>{\\raggedright\\arraybackslash}p{" in tex
    _, narrow = _tex(
        tmp_path / "n", {**BASE, "tables": [{"headers": ["a", "b"], "rows": [["1", "2"]]}]}
    )
    assert "\\begin{tabular}{lc}" in narrow


# ---------------------------------------------------------------------------
# gen-14: Word tables use horizontal rules only, in schema order
# ---------------------------------------------------------------------------


def test_word_table_rules(tmp_path):
    content = {
        **BASE,
        "tables": [{"caption": "T", "headers": ["a", "b"], "rows": [["1", "2"]] * 3}],
    }
    doc = Document(generate_word(content, "asce_jse", output_dir=str(tmp_path)))
    table = doc.tables[0]
    tbl_pr = table._tbl.tblPr
    tags = [child.tag.split("}")[1] for child in tbl_pr]
    assert tags.index("tblBorders") < tags.index("tblLook")
    borders = tbl_pr.find(qn("w:tblBorders"))
    vals = {b.tag.split("}")[1]: b.get(qn("w:val")) for b in borders}
    assert vals["insideH"] == "nil" and vals["insideV"] == "nil" and vals["top"] == "single"
    header_cell = table.rows[0].cells[0]._tc
    assert header_cell.tcPr.find(qn("w:tcBorders")).find(qn("w:bottom")) is not None
    body_cell = table.rows[1].cells[0]._tc
    assert body_cell.tcPr is None or body_cell.tcPr.find(qn("w:tcBorders")) is None


# ---------------------------------------------------------------------------
# sec-02: exports never overwrite a different paper
# ---------------------------------------------------------------------------


def test_output_names_do_not_collide(tmp_path):
    k1 = {**BASE, "title": "철근콘크리트 보의 전단강도 예측"}
    k2 = {**BASE, "title": "강구조 접합부의 피로 수명 평가"}
    t1, _ = generate_latex(k1, "ksce_jce", output_dir=str(tmp_path))
    t2, _ = generate_latex(k2, "ksce_jce", output_dir=str(tmp_path))
    assert t1 != t2 and os.path.isfile(t1) and os.path.isfile(t2)
    long1 = "Machine Learning Prediction of Peak Wind Pressure on Low-Rise Buildings"
    long2 = "Machine Learning Prediction of Peak Wind Pressure Coefficients on High-Rise Towers"
    w1 = generate_word({**BASE, "title": long1}, "jweia", output_dir=str(tmp_path))
    w2 = generate_word({**BASE, "title": long2}, "jweia", output_dir=str(tmp_path))
    assert w1 != w2
    # Short ASCII titles keep their readable, stable names.
    assert output_stem("Regression Paper", "jweia") == "Regression_Paper_jweia"
    assert output_stem(long1, "jweia") == output_stem(long1, "jweia")


# ---------------------------------------------------------------------------
# ana-06 / gdl-12: figure artwork rules
# ---------------------------------------------------------------------------


def test_figure_spec_and_sizes():
    aci = get_figure_spec("aci_sj")
    assert aci["dpi"]["line"] == 1200 and aci["formats"] == ["TIFF", "EPS"]
    assert get_figure_spec("jweia")["dpi"]["line"] == 1000
    assert get_figsize("single", journal_key="jweia")[0] == pytest.approx(90 / 25.4, abs=1e-3)
    assert get_figsize("double", journal_key="ksce_jce")[0] == pytest.approx(174 / 25.4, abs=1e-3)
    assert get_figsize("single", journal_key="aci_sj") == get_figsize("single")


def test_save_figure_follows_journal(tmp_path):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(1, 1))
    ax.plot([0, 1])
    # ACI accepts TIFF and EPS only: vector EPS for line art, 500-dpi TIFF otherwise.
    assert save_figure(
        fig, "e", output_dir=str(tmp_path), journal_key="aci_sj", close=False
    ).endswith(".eps")
    path = save_figure(fig, "f", output_dir=str(tmp_path), journal_key="aci_sj", kind="combination")
    assert path.endswith(".tiff")
    with Image.open(path) as img:
        assert round(img.info["dpi"][0]) == 500
    fig, ax = plt.subplots(figsize=(1, 1))
    assert save_figure(fig, "g", output_dir=str(tmp_path), journal_key="jweia").endswith(".pdf")
    assert check_figure_file(path, "aci_sj", kind="combination") == []


def test_export_warns_about_figure_rules(tmp_path):
    fig = _png(tmp_path / "plot.png", dpi=(300, 300))
    issues = check_figure_file(fig, "aci_sj")
    assert any("PNG not accepted" in i for i in issues)
    assert any("below the 1200 dpi" in i for i in issues)
    with pytest.warns(FigureSpecWarning):
        generate_word(BASE, "aci_sj", [fig], output_dir=str(tmp_path))


# ---------------------------------------------------------------------------
# Shared parsers
# ---------------------------------------------------------------------------


def test_parse_blocks_and_inline():
    numbers = EquationNumbers()
    blocks = parse_blocks("Intro:\n- a\n- b\n\n$$x = 1$$ (7)\nwhere x.", numbers)
    assert [b.kind for b in blocks] == ["para", "list", "equation", "para"]
    assert blocks[2].number == 1 and blocks[3].continuation
    assert [b.kind for b in parse_blocks("$$a$$", None)] == ["equation"]
    inl = parse_inline("*C*_{p} and \\*star\\* and $x$")
    assert inl[0].text == "C" and inl[0].style == {"i"}
    assert inl[1].text == "p" and inl[1].style == {"sub"}
    assert any(i.kind == "math" and i.text == "x" for i in inl)
    assert "*star*" in "".join(i.text for i in inl)


def test_math_converters():
    omml = latex_to_omml(r"\sum_{i=1}^{n} \frac{a_i}{\sqrt{b}} \leq \left( x \right)")
    for tag in ("<m:nary>", "<m:f>", "<m:rad>", "<m:d>", "<m:sSub>"):
        assert tag in omml
    assert "<m:eqArr>" in latex_to_omml(r"\begin{aligned} a &= b \\ c &= d \end{aligned}")
    assert latex_to_markup(r"x^{-3}") == "<i>x</i><super>−3</super>"
    assert math_rows(r"\begin{aligned} a &= b \\ c &= d \end{aligned}") == ["a  = b", "c  = d"]
    with pytest.raises(MathParseError):
        latex_to_omml(r"\begin{pmatrix} a \end{pmatrix}")
    with pytest.raises(MathParseError):
        latex_to_omml(r"\unknowncommand{x}")


def test_ascelike_author_notes_use_numeric_marks(tmp_path):
    # TeX Live CI: ascelike v3 loads newtx; the TS1 dagger marks of \thanks
    # need ts1-qtmr metrics, missing in many installations.
    from utils.latex_generator import generate_latex

    paper = {
        "title": "Title",
        "authors": [
            {
                "name": "A. One",
                "affiliations": ["Univ A"],
                "email": "a@x.org",
                "corresponding": True,
            },
            {"name": "B. Two", "affiliations": ["Univ B"]},
        ],
        "sections": [{"heading": "Introduction", "content": "Text."}],
    }
    tex, _ = generate_latex(paper, "asce_jse", output_dir=str(tmp_path))
    with open(tex, encoding="utf-8") as f:
        source = f.read()
    assert r"\renewcommand{\@fnsymbol}[1]{\@arabic{#1}}" in source
    assert source.index(r"\@fnsymbol") < source.index(r"\maketitle")
