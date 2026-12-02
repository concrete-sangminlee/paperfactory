from _paper_fixtures import GATE_FIELDS, add_citations, author_date_references, real_tables

from utils.ai_reviewer import review_paper


def _make_good_paper():
    paper = _good_paper_base()
    paper["sections"][2]["content"] += " Further analysis text." * 2400
    return add_citations(paper)


def _good_paper_base():
    return {
        **GATE_FIELDS,
        "highlights": ["Highlight one", "Highlight two", "Highlight three"],
        "data_availability": "Data available on request.",
        "title": "ML Wind Pressure Prediction",
        "authors": "A. Author",
        "abstract": (
            "This study proposes a novel ML framework for wind pressure prediction. "
            "Results show that Random Forest achieved R-squared of 0.999 and RMSE of 0.01. "
            "The proposed approach demonstrates significant improvement over existing methods."
        ),
        "keywords": "wind; ML",
        "sections": [
            {
                "heading": "INTRODUCTION",
                "content": (
                    "Wind loads are critical. "
                    * 200
                    + "Despite advances, gaps remain in this area. However, existing methods have limitations. "
                    "This study addresses these gaps by proposing a novel approach."
                ),
            },
            {
                "heading": "METHODOLOGY",
                "content": ("The proposed method uses cross-validation with random seed 42. " * 40),
            },
            {
                "heading": "RESULTS AND DISCUSSION",
                "content": (
                    "Table 1 shows results. Fig. 1 compares models. "
                    "The proposed method outperforms baseline approaches. "
                    "R-squared values exceed 0.99 for all models." + " Analysis text." * 30
                ),
            },
            {
                "heading": "CONCLUSIONS",
                "content": (
                    "This study demonstrated effective wind pressure prediction. "
                    "Limitations include synthetic data. Future work should extend to real data. "
                    * 10
                ),
            },
        ],
        "tables": real_tables(3),
        "references": author_date_references(24),
        "figure_captions": [f"Fig. {i}." for i in range(1, 8)],
    }


def _make_weak_paper():
    return {
        "title": "Short Paper",
        "authors": "A. Author",
        "abstract": "Brief abstract.",
        "keywords": "test",
        "sections": [
            {"heading": "INTRODUCTION", "content": "Short intro."},
            {"heading": "RESULTS", "content": "Some results."},
        ],
        "tables": [],
        "references": ["[1] Old ref (2010)."],
        "figure_captions": [],
    }


class TestReviewPaper:
    def test_good_paper_gets_minor_or_accept(self, figs):
        result = review_paper(_make_good_paper(), "jweia", figures=figs[:7])
        assert result["quality"]["passed"] is True
        assert result["major_issues"] == 0
        assert result["decision"].startswith(("Accept", "Minor"))

    def test_weak_paper_gets_major_or_reject(self):
        result = review_paper(_make_weak_paper(), "jweia")
        assert result["major_issues"] >= 3
        assert "Major" in result["decision"] or "Reject" in result["decision"]

    def test_missing_methodology_flagged(self):
        result = review_paper(_make_weak_paper(), "jweia")
        comments = [c["comment"] for c in result["comments"]]
        assert any("METHODOLOGY" in c for c in comments)

    def test_missing_conclusion_flagged(self):
        result = review_paper(_make_weak_paper(), "jweia")
        comments = [c["comment"] for c in result["comments"]]
        assert any("CONCLUSION" in c for c in comments)

    def test_few_references_flagged(self):
        result = review_paper(_make_weak_paper(), "jweia")
        comments = [c["comment"] for c in result["comments"]]
        assert any("reference" in c.lower() for c in comments)

    def test_summary_contains_decision(self):
        result = review_paper(_make_good_paper(), "jweia")
        assert "Decision" in result["summary"]

    def test_returns_structured_comments(self):
        result = review_paper(_make_good_paper(), "jweia")
        for c in result["comments"]:
            assert "severity" in c
            assert "section" in c
            assert "comment" in c
            assert c["severity"] in ("major", "minor")
