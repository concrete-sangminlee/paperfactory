"""ana-05 / ana-14: abstracts keep results, drop citations, use the journal limit, work in Korean."""

import json
import os
import re
import warnings

import pytest

from utils.abstract_generator import (
    AbstractWarning,
    clean_sentence,
    generate_abstract,
    improve_abstract,
    resolve_word_limit,
)
from utils.guidelines import load_guideline

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEMOS = [
    os.path.join(_ROOT, "examples", d, "paper", "paper_content.json")
    for d in ("demo_tpu_ml", "demo_seismic_dl")
]
_REF_RE = re.compile(r"\[\d|\bet al\.|\b(?:Fig|Figs|Table|Tables|Eq)\.?\s*\d")


def _load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _cited_paper():
    return {
        "sections": [
            {
                "heading": "Introduction",
                "content": "Wind loads matter for design. Bre et al. [12] used neural networks "
                "for wind pressure prediction in 2018. This study proposes a gradient boosting "
                "model for peak pressure prediction on low-rise roofs.",
            },
            {
                "heading": "Methodology",
                "content": "As shown in Fig. 4 and Table 2, the gradient boosting model was "
                "trained on 5184 samples using 10-fold cross-validation [7]. Table 3 summarizes "
                "the hyper-parameters of the model.",
            },
            {
                "heading": "Results",
                "content": "The model achieved R2 of 0.97 and RMSE of 0.05 on the test set "
                "(Fig. 5). The proposed model reduced the error by 23% compared with the "
                "baseline (Kim et al., 2020).",
            },
            {
                "heading": "Conclusions",
                "content": "The proposed approach is an effective surrogate for wind tunnel testing.",
            },
        ]
    }


def _korean_paper():
    return {
        "sections": [
            {
                "heading": "1. 서론",
                "content": "풍하중은 저층 건물 설계에서 중요한 하중이다. 기존 연구는 신경망을 "
                "이용하여 풍압을 예측하였다. 본 연구는 저층 건물 지붕의 최대 풍압을 예측하는 "
                "기계학습 모델을 제안한다.",
            },
            {
                "heading": "2. 연구 방법",
                "content": "랜덤 포레스트와 그래디언트 부스팅 모델을 10겹 교차 검증으로 "
                "학습하였다. 그림 2와 같이 입력 변수는 14개의 통계량이다.",
            },
            {
                "heading": "3. 결과 및 고찰",
                "content": "제안 모델의 결정계수는 0.97, RMSE는 3.2 MPa로 나타났다. 기준 모델 "
                "대비 오차가 23% 감소하였다.",
            },
            {
                "heading": "4. 결론",
                "content": "제안한 방법은 풍동 실험을 대체하는 실무적으로 유용한 대리 모델이다. "
                "향후 실측 자료로 검증할 필요가 있다.",
            },
        ]
    }


class TestResultsAndCitations:
    @pytest.mark.parametrize("path", _DEMOS)
    @pytest.mark.parametrize("limit", [150, 200, 250])
    def test_demo_abstract_keeps_quantitative_results(self, path, limit):
        paper = _load(path)
        abstract = generate_abstract(paper, max_words=limit)
        assert len(abstract.split()) <= limit
        assert re.search(r"\d+\.\d+|\d+(?:\.\d+)?\s*%", abstract)
        assert not _REF_RE.search(abstract)
        assert not abstract.startswith("This study addresses these gaps by:")
        assert improve_abstract(abstract, paper, max_words=limit)["has_results"]

    def test_citations_and_figure_refs_are_removed(self):
        abstract = generate_abstract(_cited_paper())
        assert not _REF_RE.search(abstract)
        assert "Kim" not in abstract and "Bre" not in abstract
        assert "The gradient boosting model was trained on 5184 samples" in abstract
        assert "0.97" in abstract and "23%" in abstract
        assert "Table 3 summarizes" not in abstract

    def test_clean_sentence(self):
        assert clean_sentence("As shown in Fig. 4, RF achieved R2 = 0.95 [7].") == (
            "RF achieved R2 = 0.95."
        )
        assert clean_sentence("RF reduced the error (Table 2; Fig. 3).") == "RF reduced the error."
        assert clean_sentence("Table 3 summarizes the errors.") == ""
        assert clean_sentence("Bre et al. (2018) used ANNs.") == ""
        assert clean_sentence("The following conclusions are drawn:") == ""
        kept = "RF scored 0.95 (R-squared = 0.95, RMSE = 0.1)."
        assert clean_sentence(kept) == kept

    def test_anaphoric_purpose_is_avoided_when_possible(self):
        paper = {
            "sections": [
                {
                    "heading": "Introduction",
                    "content": "Existing models ignore roof geometry. This study addresses these "
                    "gaps by developing a roof-aware model. We propose a geometry-aware "
                    "gradient boosting model for roof pressures.",
                },
            ]
        }
        assert generate_abstract(paper).startswith("We propose a geometry-aware")

    def test_results_sentence_guaranteed_under_long_method_text(self):
        long_method = " ".join(["The framework uses a detailed preprocessing stage"] * 12) + "."
        paper = {
            "sections": [
                {"heading": "Introduction", "content": "This study proposes a new framework."},
                {"heading": "Methodology", "content": long_method},
                {"heading": "Results", "content": "The model achieved an R2 of 0.93 on test data."},
            ]
        }
        assert "0.93" in generate_abstract(paper, max_words=60)


class TestJournalLimit:
    @pytest.mark.parametrize("journal", ["aci_sj", "autom_constr", "const_build_mat", "jweia"])
    def test_journal_limit_used(self, journal):
        limit = load_guideline(journal)["manuscript_structure"]["abstract_word_limit"]
        assert resolve_word_limit(None, journal) == limit
        abstract = generate_abstract(_load(_DEMOS[0]), journal_key=journal)
        assert 0 < len(abstract.split()) <= limit

    def test_explicit_max_words_wins(self):
        assert resolve_word_limit(300, "aci_sj") == 300
        assert resolve_word_limit(None, None) == 250

    def test_improve_uses_journal_limit(self):
        abstract = " ".join(["word"] * 180) + "."
        suggestions = improve_abstract(abstract, {}, journal_key="aci_sj")["suggestions"]
        assert any("180/150" in s for s in suggestions)

    def test_improve_flags_citations(self):
        abstract = "This study proposes a model [3]. It achieved 0.95 and 12% (Fig. 2)."
        suggestions = improve_abstract(abstract, {})["suggestions"]
        assert any("citations" in s for s in suggestions)


class TestKorean:
    def test_generate_from_korean_headings(self):
        abstract = generate_abstract(_korean_paper())
        assert abstract.startswith("본 연구는")
        assert "0.97" in abstract and "23%" in abstract
        assert "그림 2" not in abstract
        assert "향후" not in abstract
        assert "결정계수" in abstract

    def test_korean_word_limit_counts_eojeol(self):
        abstract = generate_abstract(_korean_paper(), max_words=25)
        assert 0 < len(abstract.split()) <= 25
        assert "0.97" in abstract

    def test_improve_recognises_korean_cues(self):
        abstract = (
            "본 연구는 최대 풍압 예측 모델을 제안한다. 랜덤 포레스트 모델을 교차 검증으로 "
            "학습하였다. 결정계수 0.97, RMSE 3.2 MPa를 얻었다. 제안 방법은 실무적으로 유용하다."
        )
        result = improve_abstract(abstract, _korean_paper())
        assert result["has_purpose"] and result["has_method"]
        assert result["has_results"] and result["has_conclusion"]

    def test_unusable_sections_warn(self):
        paper = {"sections": [{"heading": "Appendix", "content": "Some text here only."}]}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            assert generate_abstract(paper) == ""
        assert any(issubclass(w.category, AbstractWarning) for w in caught)
