"""pipe-11: the reviewer's content heuristics understand Korean manuscripts."""

from _paper_fixtures import GATE_FIELDS, author_date_references, real_tables

from utils.ai_reviewer import detect_study_type, review_paper


def _paper(lang: str) -> dict:
    if lang == "ko":
        texts = [
            (
                "1. 서론",
                "풍하중은 저층 건물 설계에서 중요한 하중이다. " * 120
                + "그러나 기존 연구에는 연구 공백이 남아 있다. 본 연구는 새로운 예측 모델을 제안한다.",
            ),
            (
                "2. 연구 방법",
                "랜덤 포레스트 모델을 10겹 교차 검증으로 학습하였으며 난수 시드는 42로 "
                "고정하였다. " * 40,
            ),
            (
                "3. 결과 및 고찰",
                "표 1과 그림 4에 나타낸 바와 같이 제안 모델은 기준 모델 대비 "
                "결정계수 0.99를 보였으며 선행 연구와 비교하여 우수하였다. " * 20,
            ),
            (
                "4. 결론",
                "본 연구는 정확한 예측이 가능함을 보였다. 본 연구의 한계와 향후 연구 "
                "방향을 제시한다. " * 20,
            ),
        ]
        abstract = "연구 결과 제안 모델의 결정계수는 0.99로 나타났다. " * 14
    else:
        texts = [
            (
                "1. Introduction",
                "Wind loads are critical for low-rise building design. " * 120
                + "However, a research gap remains. This study proposes a novel model.",
            ),
            (
                "2. Methodology",
                "A random forest was trained with 10-fold cross-validation and "
                "random seed 42. " * 40,
            ),
            (
                "3. Results and discussion",
                "Table 1 and Fig. 4 show that the proposed model "
                "achieved R2 of 0.99 against the baseline and compares well with prior studies. "
                * 20,
            ),
            (
                "4. Conclusions",
                "This study demonstrated accurate prediction. Limitations and "
                "future work are given. " * 20,
            ),
        ]
        abstract = "Results show that the proposed model achieved R2 of 0.99. " * 12
    sections = [{"heading": h, "content": c} for h, c in texts]
    sections.append({"heading": "Appendix A", "content": "Detail text. " * 2300})
    return {
        **GATE_FIELDS,
        "title": "Wind pressure prediction",
        "authors": "A. Author",
        "keywords": "wind; machine learning",
        "data_availability": "Data available on request.",
        "abstract": abstract,
        "sections": sections,
        "tables": real_tables(3),
        "references": author_date_references(24),
        "figure_captions": [f"Fig. {i}." for i in range(1, 8)],
    }  # fmt: skip


def _content_majors(paper):
    review = review_paper(paper, "not_a_journal", study_type="ml")
    return sorted(
        c["section"]
        for c in review["comments"]
        if c["severity"] == "major" and c["section"] not in ("References", "Figures", "Tables")
    )


def test_korean_paper_gets_no_extra_major_comments():
    english = _content_majors(_paper("en"))
    korean = _content_majors(_paper("ko"))
    assert korean == english == []


def test_korean_paper_minor_comments_match_english():
    def minors(paper):
        review = review_paper(paper, "not_a_journal", study_type="ml")
        return sorted(c["section"] for c in review["comments"] if c["severity"] == "minor")

    assert minors(_paper("ko")) == minors(_paper("en"))


def test_korean_ml_study_type_detected():
    assert detect_study_type(_paper("ko")) == "ml"


def test_missing_items_still_reported_in_korean():
    paper = _paper("ko")
    paper["sections"][0]["content"] = "풍하중은 저층 건물 설계에서 중요한 하중이다. " * 120
    paper["sections"][1]["content"] = "랜덤 포레스트 모델을 학습하였다. " * 60
    review = review_paper(paper, "not_a_journal", study_type="ml")
    text = " ".join(c["comment"] for c in review["comments"] if c["severity"] == "major")
    assert "research gaps" in text
    assert "validation strategy" in text
