"""End-to-end integration tests for the full PaperFactory pipeline."""

import datetime
import os

import pdfplumber
import pytest
from _paper_fixtures import GATE_FIELDS, add_citations, passing_paper
from docx import Document

from pipeline.orchestrator import PaperPipeline
from utils.ai_reviewer import review_paper
from utils.citation_converter import convert_style
from utils.data_sources import suggest_sources
from utils.guidelines import DEFAULT_GUIDELINES_DIR
from utils.latex_generator import generate_latex
from utils.pdf_generator import generate_pdf
from utils.quality_checker import check_paper
from utils.submission_utils import generate_cover_letter, reformat_paper, submission_checklist
from utils.template_system import generate_skeleton
from utils.word_generator import generate_word

# Fixture years are relative to today so "recent reference" checks never expire.
THIS_YEAR = datetime.date.today().year
BUNDLED = sorted(f[:-5] for f in os.listdir(DEFAULT_GUIDELINES_DIR) if f.endswith(".json"))


def _docx_text(path):
    return "\n".join(p.text for p in Document(path).paragraphs)


def _pdf_text(path):
    with pdfplumber.open(path) as pdf:
        return " ".join((page.extract_text() or "") for page in pdf.pages)


def _make_full_paper():
    """Create a realistic paper_content dict for integration testing."""
    return add_citations(_full_paper_base())


def _full_paper_base():
    return {
        **GATE_FIELDS,
        "title": "Integration Test: ML Wind Pressure Prediction",
        "authors": "A. Author, B. Author",
        "abstract": " ".join(
            ["This study investigates ML models for wind pressure prediction."] * 20
        ),
        "keywords": "wind pressure; machine learning; test",
        "highlights": ["Test highlight one", "Test highlight two", "Test highlight three"],
        "sections": [
            {"heading": "INTRODUCTION", "content": " ".join(["Introduction text."] * 500)},
            {
                "heading": "METHODOLOGY",
                "content": " ".join(["Method text."] * 500),
                "subsections": [
                    {"heading": "Data", "content": " ".join(["Data text."] * 300)},
                    {"heading": "Models", "content": " ".join(["Model text."] * 300)},
                ],
            },
            {
                "heading": "RESULTS AND DISCUSSION",
                "content": " ".join(
                    ["Results text with Table 1 and Fig. 1 comparison outperform R-squared."] * 300
                ),
            },
            {
                "heading": "CONCLUSIONS",
                "content": " ".join(["Conclusion with limitations and future work."] * 200),
            },
        ],
        "tables": [
            {"caption": f"Table {i}.", "headers": ["A", "B"], "rows": [["1", "2"]]}
            for i in range(1, 5)
        ],
        "references": [
            f"[{i}] A. Author, Title of paper {i}, J. Eng. {i} ({THIS_YEAR - 1}) 1-10. https://doi.org/10.1000/test{i}"
            for i in range(1, 21)
        ],
        "figure_captions": [f"Fig. {i}. Test figure." for i in range(1, 8)],
        "data_availability": "Data available on request.",
        "acknowledgments": "Thanks.",
    }


class TestEndToEndPipeline:
    """Test the full pipeline from creation to output."""

    def test_pipeline_to_word(self, tmp_path, figs):
        """Pipeline → paper_content → Word output → quality check."""
        # Step 1: Create pipeline
        pipeline = PaperPipeline("ML wind pressure", "jweia")

        # Step 2: Complete all steps (real figure files)
        paper = _make_full_paper()
        pipeline.complete_step(references=paper["references"])
        pipeline.complete_step(research_design={"title": "Test"})
        pipeline.complete_step(code_outputs={"done": True}, figure_paths=list(figs[:7]))
        pipeline.complete_step(analysis_results={"r2": 0.99})
        pipeline.complete_step(paper_content=paper)
        assert pipeline.is_complete

        # The saved state resumes with the same manuscript and figures.
        resumed = PaperPipeline.resume(run_id=pipeline.state.run_id)
        assert resumed.is_complete
        assert resumed.state.paper_content == paper
        assert resumed.state.figure_paths == list(figs[:7])

        # Step 3: Generate Word from the resumed state
        state = resumed.state
        word_path = generate_word(
            state.paper_content, "jweia", state.figure_paths, output_dir=str(tmp_path)
        )
        text = _docx_text(word_path)
        assert paper["title"] in text and "Introduction text." in text
        assert all(ref.split("] ", 1)[1] in text for ref in paper["references"])
        assert len(Document(word_path).inline_shapes) == 7

        # Step 4: Quality check
        result = check_paper(paper, "jweia", figures=state.figure_paths)
        assert result["passed"] is True
        assert next(c for c in result["checks"] if c["name"] == "figure_count")["value"] == 7

    def test_fake_figure_paths_do_not_count(self):
        paper = _make_full_paper()
        result = check_paper(paper, "jweia", figures=["does_not_exist.png"] * 6)
        assert result["passed"] is False
        assert {"figure_count", "figure_files"} <= set(result["critical_failures"])
        checklist = submission_checklist(paper, "jweia", figures=["does_not_exist.png"] * 6)
        assert checklist["checks_passed"] is False and checklist["ready"] is False

    def test_pipeline_to_pdf(self, tmp_path):
        paper = _make_full_paper()
        pdf_path = generate_pdf(paper, "eng_structures", output_dir=str(tmp_path))
        assert pdf_path.endswith(".pdf")
        text = _pdf_text(pdf_path)
        assert "Integration Test" in text and "Conclusion with limitations" in text
        assert "Title of paper 20" in text  # the last reference made it in

    def test_pipeline_to_latex(self, tmp_path):
        paper = _make_full_paper()
        tex_path, bib_path = generate_latex(paper, "jweia", output_dir=str(tmp_path))
        with open(tex_path, encoding="utf-8") as f:
            tex = f.read()
        with open(bib_path, encoding="utf-8") as f:
            bib = f.read()
        assert "Integration Test" in tex and "\\section" in tex
        assert bib.count("@article") == 20

    def test_all_three_outputs(self, tmp_path):
        """Generate Word, PDF, and LaTeX from the same content."""
        paper = _make_full_paper()
        word = generate_word(paper, "jweia", output_dir=str(tmp_path))
        pdf = generate_pdf(paper, "jweia", output_dir=str(tmp_path))
        tex, bib = generate_latex(paper, "jweia", output_dir=str(tmp_path))
        assert all(os.path.exists(p) for p in [word, pdf, tex, bib])


class TestWorkflowIntegration:
    """Test the full submission workflow."""

    def test_quality_then_review_then_submit(self, figs):
        paper = _make_full_paper()

        # Quality check
        quality = check_paper(paper, "jweia", figures=figs[:7])
        assert quality["passed"]

        # AI review: the decision follows the major issues it reports
        review = review_paper(paper, "jweia", figures=figs[:7])
        assert review["decision"].startswith("Major") is (review["major_issues"] > 0)
        good = passing_paper("jweia")
        accepted = review_paper(good, "jweia", figures=figs[:7])
        assert accepted["decision"].startswith("Accept") and accepted["major_issues"] == 0

        # Submission checklist: every required item passes; offline it is not "ready"
        checklist = submission_checklist(paper, "jweia", figures=figs[:7])
        assert checklist["checks_passed"] is True
        assert checklist["ready"] is False and checklist["reference_verification"] == "not_run"

        # Cover letter
        letter = generate_cover_letter(paper, "jweia")
        assert "Integration Test" in letter

    def test_reformat_and_recheck(self, figs):
        paper = _make_full_paper()

        # Reformat from JWEIA to Engineering Structures
        new_paper = reformat_paper(paper, "jweia", "eng_structures")
        assert new_paper["_reformatted"]["to"] == "eng_structures"

        # Check quality for new journal: Elsevier Vancouver entries, still passing
        result = check_paper(new_paper, "eng_structures", figures=figs[:7])
        assert result["passed"] is True
        assert new_paper["references"][0].startswith("[1] Author A. Title of paper 1. J Eng ")

    def test_citation_conversion_roundtrip(self):
        paper = _make_full_paper()
        refs = paper["references"]

        # Convert to author-date
        ad_refs = convert_style(refs, "author_date")
        assert len(ad_refs) == len(refs)

        # Convert back to numbered
        num_refs = convert_style(ad_refs, "numbered")
        assert len(num_refs) == len(refs)
        assert num_refs[0].startswith("[1]")


class TestTemplateIntegration:
    """Test template → skeleton → quality check flow."""

    def test_template_to_skeleton(self):
        skeleton = generate_skeleton("ml_comparison", topic="Wind pressure ML", journal_key="jweia")
        assert len(skeleton["sections"]) >= 4
        assert skeleton["_template"] == "ml_comparison"

    def test_data_source_suggestion(self):
        sources = suggest_sources("wind pressure prediction on low-rise buildings")
        assert len(sources) >= 1
        assert sources[0]["key"] in ("tpu", "nist_aero")


class TestCrossJournalCompatibility:
    """Test that paper_content works across all 18 bundled journals."""

    @pytest.mark.parametrize("journal_key", BUNDLED)
    def test_generate_all_formats(self, tmp_path, journal_key, figs):
        paper = _make_full_paper()
        word = generate_word(paper, journal_key, figs[:7], output_dir=str(tmp_path))
        pdf = generate_pdf(paper, journal_key, figs[:7], output_dir=str(tmp_path))
        tex, bib = generate_latex(paper, journal_key, figs[:7], output_dir=str(tmp_path))
        assert all(os.path.exists(p) for p in [word, pdf, tex, bib])
        assert "Integration Test" in _docx_text(word)
        assert len(Document(word).inline_shapes) == 7
        assert "Integration Test" in _pdf_text(pdf)
