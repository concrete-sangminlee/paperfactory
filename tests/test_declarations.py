"""Generative-AI, CRediT/author-contribution and funding statements are rendered by
every generator, titled and placed as the journal guideline lists them."""

import docx
import pdfplumber
import pytest

from utils.latex_generator import generate_latex
from utils.pdf_generator import generate_pdf
from utils.word_generator import AI_DECLARATION_KEYS, CREDIT_KEYS, generate_word

AI = "During the preparation of this work, the authors used ChatGPT in order to edit text."
CREDIT = "A. Author: Conceptualization, Writing - original draft."
FUNDING = "This work was supported by Grant 1234."
ELSEVIER_AI_TITLE = (
    "Declaration of generative AI and AI-assisted technologies in the manuscript "
    "preparation process"
)


def _paper(**extra):
    paper = {
        "title": "Declaration rendering check",
        "authors": "A. Author",
        "abstract": "Short abstract.",
        "keywords": "a; b",
        "sections": [
            {"heading": "Introduction", "content": "Intro text."},
            {"heading": "Conclusions", "content": "Conclusion text."},
        ],
        "acknowledgments": "Thanks to the lab.",
        "references": ["[1] A. Author, A title, J. Test. 1 (2024) 1-2."],
    }
    paper.update(extra)
    return paper


def _docx_paragraphs(path):
    return [p.text for p in docx.Document(path).paragraphs if p.text.strip()]


@pytest.mark.parametrize("key", AI_DECLARATION_KEYS)
def test_every_ai_key_is_rendered_in_word(tmp_path, key):
    path = generate_word(_paper(**{key: AI}), "autom_constr", output_dir=str(tmp_path))
    assert AI in _docx_paragraphs(path)


@pytest.mark.parametrize("key", CREDIT_KEYS)
def test_every_credit_key_is_rendered_in_word(tmp_path, key):
    path = generate_word(_paper(**{key: CREDIT}), "autom_constr", output_dir=str(tmp_path))
    assert CREDIT in _docx_paragraphs(path)


def test_elsevier_ai_declaration_title_and_position(tmp_path):
    # Elsevier: separate section titled as recommended, immediately before the references.
    path = generate_word(
        _paper(ai_declaration=AI, credit_statement=CREDIT, funding=FUNDING),
        "jweia",
        output_dir=str(tmp_path),
    )
    paras = _docx_paragraphs(path)
    heading = next(p for p in paras if "generative ai" in p.lower())
    assert heading.lower().endswith(ELSEVIER_AI_TITLE.lower())
    references = next(i for i, p in enumerate(paras) if p.lower().endswith("references"))
    assert paras.index(AI) == references - 1
    # CRediT and funding come before the acknowledgements.
    assert paras.index(CREDIT) < paras.index("Thanks to the lab.")
    assert paras.index(FUNDING) < paras.index("Thanks to the lab.")


def test_mdpi_back_matter_order_and_labels(tmp_path):
    path = generate_word(
        _paper(author_contributions=CREDIT, funding=FUNDING, conflict_of_interest="None."),
        "buildings_mdpi",
        output_dir=str(tmp_path),
    )
    paras = _docx_paragraphs(path)
    assert any(p.lower().endswith("author contributions") for p in paras)
    order = [paras.index(t) for t in (CREDIT, FUNDING, "Thanks to the lab.", "None.")]
    assert order == sorted(order)


def test_absent_statements_add_no_headings(tmp_path):
    path = generate_word(_paper(), "autom_constr", output_dir=str(tmp_path))
    text = " ".join(_docx_paragraphs(path)).lower()
    assert "generative ai" not in text and "credit" not in text and "funding" not in text


def test_pdf_renders_statements(tmp_path):
    path = generate_pdf(
        _paper(ai_declaration=AI, author_contributions=CREDIT, funding=FUNDING),
        "cem_con_comp",
        output_dir=str(tmp_path),
    )
    with pdfplumber.open(path) as pdf:
        text = " ".join(" ".join((page.extract_text() or "").split()) for page in pdf.pages)
    for marker in ("ChatGPT in order to edit text", "Conceptualization", "Grant 1234"):
        assert marker in text


def test_latex_renders_statements(tmp_path):
    tex, _ = generate_latex(
        _paper(declaration_of_generative_ai=AI, credit_author_statement=CREDIT, funding=FUNDING),
        "ksce_jce",
        output_dir=str(tmp_path),
    )
    with open(tex, encoding="utf-8") as f:
        source = f.read()
    assert f"\\section*{{{ELSEVIER_AI_TITLE}}}" in source
    for marker in ("ChatGPT", "Conceptualization", "Grant 1234"):
        assert marker in source
    assert source.index(ELSEVIER_AI_TITLE) < source.index(r"\bibliography{")
