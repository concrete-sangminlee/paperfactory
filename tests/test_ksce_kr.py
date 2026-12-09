"""대한토목학회논문집 (``ksce_kr``): the Korean-language journal of the KSCE."""

from __future__ import annotations

import tempfile

import pytest

from tests._paper_fixtures import figure_files, passing_paper
from utils.guidelines import load_guideline, resolve_journal_key
from utils.quality_checker import (
    abstract_for_limit,
    check_paper,
    classify_heading,
    min_body_words,
    non_english_elements,
)
from utils.reference_model import parse_reference
from utils.reference_styles import format_references, render, style_for_journal
from utils.submission_utils import submission_checklist

FIGS = figure_files(tempfile.mkdtemp(prefix="pf_ksce_kr_"))

KOREAN_REF = (
    'Kim, S., and Lee, J. (2020). "Seismic fragility of bridges." Journal of the Korean '
    "Society of Civil Engineers, KSCE, Vol. 40, No. 1, pp. 1-10 (in Korean)."
)


def _korean_paper(**overrides):
    paper = passing_paper("ksce_kr")
    korean = " ".join(["교량의"] * 700)
    paper.update(
        title="머신러닝 기반 저층 건물 지붕 풍압 예측",
        title_en="Machine Learning Prediction of Wind Pressure on Low-Rise Roofs",
        abstract="본 연구는 저층 건물 지붕의 풍압을 예측한다. " + korean[:300],
        abstract_en="Results show that the model achieved R2 = 0.95. " + " ".join(["word"] * 150),
        keywords="풍압; 머신러닝; 저층 건물",
        keywords_en="wind pressure; machine learning; low-rise building",
    )
    for section in paper["sections"]:
        section["content"] = section["content"] + " " + korean
    paper.update(overrides)
    return paper


def _check(paper, name):
    result = check_paper(paper, "ksce_kr", figures=FIGS)
    return next(c for c in result["checks"] if c["name"] == name), result


class TestRegistry:
    def test_aliases(self):
        assert resolve_journal_key("jksce") == "ksce_kr"
        assert resolve_journal_key("KSCE_KR") == "ksce_kr"
        assert resolve_journal_key("ksce") == "ksce_jce"  # the English journal

    def test_guideline_values(self):
        g = load_guideline("ksce_kr")
        ms = g["manuscript_structure"]
        assert ms["abstract_language"] == "en" and ms["abstract_word_limit"] == 250
        assert ms["keywords_count"] == "up to 5" and min_body_words(g) == 2500
        assert "word_limit" not in ms  # the stated 2,500-word cap is not followed
        assert g["rule_sources"]["guide_url"].startswith("https://kscejournal.or.kr/")
        assert min_body_words(load_guideline("jweia")) == 6000


class TestReferences:
    def test_renderer(self):
        assert style_for_journal("ksce_kr").renderer == "ksce_kr"
        assert not style_for_journal("ksce_kr").numbered

    def test_in_korean_tag_is_parsed_and_kept(self):
        ref = parse_reference(KOREAN_REF)
        assert ref.language == "Korean" and ref.type == "article"
        assert ref.publisher == "KSCE" and ref.volume == "40" and ref.issue == "1"
        assert render(KOREAN_REF, "ksce_kr") == KOREAN_REF

    def test_doi_follows_the_language_tag(self):
        text = KOREAN_REF[:-1] + ", https://doi.org/10.12652/Ksce.2024.44.1.0001"
        rendered = render(text, "ksce_kr")
        assert rendered.endswith(
            "pp. 1-10 (in Korean), https://doi.org/10.12652/Ksce.2024.44.1.0001"
        )

    def test_other_styles_render_in_ksce_form(self):
        apa = (
            "Mangalathu, S., & Jeon, J.-S. (2018). Classification of failure mode. "
            "Engineering Structures, 160, 85–94. https://doi.org/10.1016/j.engstruct.2018.01.008"
        )
        assert render(apa, "ksce_kr") == (
            'Mangalathu, S., and Jeon, J.-S. (2018). "Classification of failure mode." '
            "Engineering Structures, Vol. 160, pp. 85-94, "
            "https://doi.org/10.1016/j.engstruct.2018.01.008"
        )

    def test_list_is_alphabetical(self):
        refs = [KOREAN_REF, 'Ahn, B. (2019). "A title." Engineering Structures, Vol. 1, pp. 1-2.']
        assert format_references(refs, "ksce_kr")[0].startswith("Ahn, B.")

    def test_chapter_with_several_editors(self):
        text = (
            'Lewellen, W.S. (1977). "Use of invariant modeling." Handbook of turbulence, '
            "Edited by Frost, W., and Moulden, T.H., Vol. 1, Plenum Press, New York, N.Y., "
            "pp. 237-280."
        )
        ref = parse_reference(text)
        assert ref.type == "chapter" and [e.family for e in ref.editors] == ["Frost", "Moulden"]
        assert render(text, "ksce_kr") == text


class TestGates:
    def test_english_paper_passes(self):
        result = check_paper(passing_paper("ksce_kr"), "ksce_kr", figures=FIGS)
        assert result["passed"], result["critical_failures"]

    def test_korean_paper_uses_english_abstract_and_eojeol_minimum(self):
        paper = _korean_paper()
        text, label = abstract_for_limit(paper, load_guideline("ksce_kr"))
        assert label == "English abstract" and text.startswith("Results show")
        check, result = _check(paper, "abstract_word_count")
        assert check["passed"] and "English abstract" in check["message"]
        body, _ = _check(paper, "body_word_count")
        assert body["limit"] == 2500 and body["passed"]
        assert result["passed"], result["critical_failures"]

    def test_missing_english_abstract_is_critical(self):
        paper = _korean_paper(abstract_en="")
        check, result = _check(paper, "abstract_word_count")
        assert not check["passed"] and "abstract_en" in check["message"]
        assert not result["passed"]

    def test_english_abstract_over_the_limit(self):
        check, _ = _check(
            _korean_paper(abstract_en=" ".join(["word"] * 260)), "abstract_word_count"
        )
        assert not check["passed"] and check["value"] == 260

    def test_short_korean_body_fails(self):
        paper = passing_paper("ksce_kr")
        paper["sections"] = [
            {"heading": "1. 서 론", "content": " ".join(["연구"] * 900)},
            {"heading": "4. 결 론", "content": " ".join(["결론"] * 900)},
        ]
        check, _ = _check(paper, "body_word_count")
        assert not check["passed"] and check["limit"] == 2500

    def test_hangul_in_english_only_parts_warns(self):
        paper = _korean_paper()
        paper["references"] = list(paper["references"]) + [
            "김철수 (2020). 교량 연구. 대한토목학회논문집."
        ]
        paper["figure_captions"] = ["Fig. 1. 풍압 분포."] + list(paper["figure_captions"][1:])
        found = non_english_elements(paper, load_guideline("ksce_kr"))
        assert any(f.startswith("references") for f in found)
        assert "figure captions 1" in found
        check, _ = _check(paper, "english_elements")
        assert check["severity"] == "warning" and not check["passed"]

    def test_other_journals_have_no_english_elements_check(self):
        result = check_paper(passing_paper("jweia"), "jweia", figures=FIGS)
        assert "english_elements" not in {c["name"] for c in result["checks"]}

    def test_checklist_mirrors_the_gates(self):
        result = submission_checklist(_korean_paper(), "ksce_kr", figures=FIGS)
        items = {i["description"]: i for i in result["items"]}
        assert "English abstract within word limit" in items
        assert "Body length (2,500+ words)" in items


@pytest.mark.parametrize(
    ("heading", "category"),
    [
        ("1. 서 론", "introduction"),
        ("4. 결 론", "conclusions"),
        ("5. 결 론 및 제 언", "conclusions"),
        ("2. 연구 방법", "methodology"),
        ("3. 결과 및 고찰", "results"),
    ],
)
def test_letter_spaced_korean_headings_are_recognised(heading, category):
    # Published KSCE papers letter-space short headings: '1. 서 론', '4. 결 론'.
    assert category in classify_heading(heading)


@pytest.mark.parametrize("fmt", ["docx", "latex"])
def test_export_korean_manuscript(tmp_path, fmt):
    from utils.latex_generator import generate_latex
    from utils.word_generator import generate_word

    paper = _korean_paper()
    if fmt == "docx":
        path = generate_word(paper, "ksce_kr", FIGS[:2], output_dir=str(tmp_path))
        assert path.endswith(".docx")
    else:
        tex, _ = generate_latex(paper, "ksce_kr", FIGS[:2], output_dir=str(tmp_path))
        with open(tex, encoding="utf-8") as f:
            source = f.read()
        assert r"\usepackage{kotex}" in source and "Machine Learning Prediction" in source


def test_cover_letter_uses_the_english_front_matter():
    from utils.submission_utils import generate_cover_letter

    paper = _korean_paper()
    paper["title_en"] = "Wind pressure prediction on low-rise roofs"
    paper["abstract_en"] = (
        "Wind pressures on low-rise roofs were predicted with gradient boosting. "
        "The model achieved R2 = 0.95 on the test set, 12% better than the baseline."
    )
    letter = generate_cover_letter(paper, "ksce_kr", figures=FIGS)
    assert '"Wind pressure prediction on low-rise roofs"' in letter
    assert "R2 = 0.95" in letter


def test_bundled_korean_demo_passes_the_gates():
    # examples/demo_ksce_kr writes a full Korean manuscript; it must pass every
    # critical gate offline (Crossref verification is run by `finalize --online`).
    import json
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    paper = json.loads(
        (root / "examples" / "demo_ksce_kr" / "paper" / "paper_content.json").read_text(
            encoding="utf-8"
        )
    )
    figures = [str(root / f) for f in paper["figures"]]
    result = check_paper(paper, "ksce_kr", figures=figures)
    assert result["passed"], result["critical_failures"]
    names = {c["name"]: c for c in result["checks"]}
    assert names["english_elements"]["passed"]
    assert "Body: " in names["body_word_count"]["message"]
