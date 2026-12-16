"""Regressions found by the ponytail audit of 2026-12-16."""

import json
import os
import zipfile

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from utils import stats_utils as su
from utils.figure_utils import raster_twin, save_figure
from utils.latex_generator import _math_source
from utils.paper_analytics import analyze_paper
from utils.quality_checker import count_limitations, count_prior_comparisons
from utils.reference_model import parse_reference
from utils.reference_styles import format_references
from utils.research_advisor import recommend_statistical_tests
from utils.revision_tracker import address_comment, create_revision, track_changes
from utils.submission_utils import reformat_paper
from utils.table_utils import format_p_value
from utils.word_generator import generate_word

COMMENTS = [{"reviewer": "R1", "comment": "Clarify.", "type": "minor"}]


def test_old_round_does_not_overwrite_latest_record(tmp_path):
    r1 = create_revision({"title": "A"}, COMMENTS, output_dir=str(tmp_path))
    create_revision({"title": "B"}, COMMENTS, output_dir=str(tmp_path))
    address_comment(r1, 1, "Done.", "Section 2")
    latest = json.loads((tmp_path / "revision_record.json").read_text(encoding="utf-8"))
    assert latest["round"] == 2


def test_diff_sees_english_front_matter_and_deep_sections():
    deep = {"heading": "D", "content": "old text here"}
    old = {
        "abstract_en": "An English abstract.",
        "sections": [{"heading": "S", "subsections": [{"subsections": [{"subsections": [deep]}]}]}],
    }
    new = json.loads(json.dumps(old))
    new["abstract_en"] = "A rewritten English abstract with new words."
    new["sections"][0]["subsections"][0]["subsections"][0]["subsections"][0]["content"] = "new"
    diff = track_changes(old, new)
    assert "abstract" in diff["fields_changed"]
    assert "S" in diff["sections_changed"]


def test_korean_comparisons_and_limitations_are_counted():
    paper = {
        "sections": [
            {
                "heading": "결과 및 고찰",
                "content": "본 연구의 결과는 Kim et al. (2020)의 결과와 일치한다. "
                "제안 모델의 오차는 Lee and Park (2021)보다 12% 작았다. "
                "이는 [3]과 비교하여 우수하다.",
            },
            {
                "heading": "한계",
                "content": "(1) 단일 건물만 다루었다. (2) 풍향을 고려하지 않았다. (3) 실측이 없다.",
            },
        ]
    }
    assert count_prior_comparisons(paper) == 3
    assert count_limitations(paper) == 3


def test_analytics_accepts_paragraph_lists():
    paper = {
        "abstract": ["One.", "Two."],
        "sections": [{"heading": "I", "content": ["A b.", "C."]}],
    }
    assert analyze_paper(paper)["word_stats"]["total_words"] > 0


def test_one_sided_interval_prints_infinity():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 30)
    res = su.compare_groups(a, a + rng.normal(0.3, 0.5, 30), test="paired_t", alternative="less")
    assert "[-inf, " in su.format_apa(res)


def test_paired_nan_is_rejected():
    data = [1.0, np.nan, 3.0, 4.0, 1.1, 2.2, np.nan, 4.4]
    with pytest.raises(ValueError, match="paired"):
        recommend_statistical_tests(data, groups=list("AAAABBBB"), design="paired")


def test_p_value_just_below_005_is_not_printed_as_005():
    assert format_p_value(0.049999) == "p = 0.049999"
    assert format_p_value(0.05) == "p = 0.050"


def test_percent_in_latex_math_is_escaped():
    assert _math_source(r"\eta = 95%") == r"\eta = 95\%"
    assert _math_source(r"5\%") == r"5\%"


def test_jr_suffix_and_stale_year_letters():
    ref = parse_reference(
        "[7] D. de Souza, J. Smith Jr., Seismic analysis of steel frames, "
        "Eng. Struct. 200 (2019) 109700."
    )
    assert [a.family for a in ref.authors] == ["de Souza", "Smith"]
    assert ref.authors[1].suffix == "Jr." and ref.title == "Seismic analysis of steel frames"
    out = format_references(
        ["Kim, S., Lee, J., 2020b. Seismic performance of RC frames. J. Struct. Eng. 146, 1-2."],
        "eng_structures",
    )
    assert "2020b" not in out[0]


def test_numbered_narrative_and_nested_text_convert_to_author_date():
    refs = [
        "[1] K.T. Tse, P.A. Hitchcock, Wind loads on tall buildings, "
        "J. Wind Eng. Ind. Aerodyn. 97 (2009) 1-10.",
        "[2] S. Kim, J. Lee, Seismic performance of RC frames, Eng. Struct. 200 (2019) 109700.",
    ]
    paper = {
        "title": "T",
        "sections": [
            {"heading": "Introduction", "content": "Tse and Hitchcock [1] showed it [2]."}
        ],
        "references": refs,
        "figure_captions": [{"text": "Fig. 1. Data from [2]."}],
        "tables": [{"caption": "Table 1. x", "headers": ["a"], "rows": [{"a": "from [1]"}]}],
    }
    out = reformat_paper(paper, "eng_structures", "jweia")
    assert out["sections"][0]["content"] == (
        "Tse and Hitchcock (2009) showed it (Kim and Lee, 2019)."
    )
    assert out["figure_captions"] == [{"text": "Fig. 1. Data from (Kim and Lee, 2019)."}]
    assert out["tables"][0]["rows"] == [{"a": "from (Tse and Hitchcock, 2009)"}]


def test_reformat_checks_the_english_abstract_of_korean_papers():
    paper = {
        "title": "한국어 제목",
        "abstract": " ".join(["단어"] * 300),
        "abstract_en": " ".join(["word"] * 120),
        "sections": [{"heading": "서론", "content": "본문."}],
        "references": [],
    }
    warnings = reformat_paper(paper, "ksce_kr", "jkci")["_warnings"]
    assert not any("exceeds" in w for w in warnings)


def test_vector_figures_get_a_png_twin_that_word_embeds(tmp_path):
    figs = []
    for i in (1, 2):
        fig, ax = plt.subplots()
        ax.plot([1, 2], [i, 3 * i])
        figs.append(save_figure(fig, f"f{i}", output_dir=str(tmp_path), journal_key="jweia"))
    assert all(f.endswith(".pdf") for f in figs)
    assert raster_twin(figs[0]) == os.path.splitext(figs[0])[0] + ".png"
    paper = {
        "title": "T",
        "authors": "A",
        "abstract": "x",
        "sections": [{"heading": "Introduction", "content": "See Fig. 1 and Fig. 2."}],
        "references": [],
        "figure_captions": ["Fig. 1. a", "Fig. 2. b"],
    }
    out = generate_word(paper, "jweia", figs, output_dir=str(tmp_path))
    media = [n for n in zipfile.ZipFile(out).namelist() if n.startswith("word/media/")]
    assert len(media) == 2


def test_step3_gate_rejects_folders(tmp_path):
    from pipeline import PaperPipeline
    from pipeline.orchestrator import _gate_code

    pipeline = PaperPipeline("t", "jweia", persist=False)
    issues = _gate_code(pipeline, {"figure_paths": [str(tmp_path)] * 6})
    assert any("not found" in i for i in issues)


def test_journal_name_with_colon_survives_every_layout():
    from utils.reference_model import parse_reference

    for text in (
        "Lin, G., & Teng, J. G. (2020). Advanced model. Composites Part B: Engineering, 197, "
        "Article 108149. https://doi.org/10.1016/j.compositesb.2020.108149",
        "Lin, G., and Teng, J. G. (2020) Advanced model. Composites Part B: Engineering 197, "
        "108149. https://doi.org/10.1016/j.compositesb.2020.108149",
    ):
        ref = parse_reference(text)
        assert (ref.type, ref.container, ref.volume) == (
            "article",
            "Composites Part B: Engineering",
            "197",
        )


def test_tunnelling_journal_abbreviation():
    from utils.journal_abbrev import abbreviate

    assert (
        abbreviate("Tunnelling and Underground Space Technology") == "Tunn. Undergr. Space Technol."
    )
