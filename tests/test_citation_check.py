"""Tests for utils/citation_check.py (in-text citation and float cross-reference checks)."""

import json
import os

import pytest

from utils.citation_check import (
    ISSUE_CODES,
    body_text,
    check_citations,
    extract_author_date_citations,
    extract_figure_references,
    extract_numeric_citations,
    extract_table_references,
    match_author_date,
)
from utils.guidelines import UnknownJournalError, list_journals, load_guideline

SAMPLE_PAPER = os.path.join(os.path.dirname(__file__), "..", "examples", "sample_paper.json")

NUMBERED_REFS = [
    "[1] F. Bre, J.M. Gimenez, V.D. Fachinotti, Prediction of wind pressure coefficients, Energy Build. 158 (2018) 1429-1441.",
    "[2] J. Tian, K.R. Gurley, Low-rise gable roof buildings pressure prediction, J. Wind Eng. Ind. Aerodyn. 196 (2020) 104026.",
    "[3] Y. Weng, S.G. Paal, Machine learning-based wind pressure prediction, Eng. Struct. 258 (2022) 114148.",
    "[4] D.P.P. Meddage, I.U. Ekanayake, Explainable ML to predict external wind pressure, J. Wind Eng. Ind. Aerodyn. 226 (2022) 105027.",
]

AUTHOR_DATE_REFS = [
    "Smith, J., and Lee, K. (2021). Seismic response of frames. J. Struct. Eng., 147(3), 04021001.",
    "Kim, B., Park, S., and Choi, H. (2020). Wind loads on tall buildings. Eng. Struct., 210, 110345.",
    "van der Berg, J. (2019). Steel connections under fire. J. Constr. Steel Res., 160, 1-12.",
    "Müller, H. (2018). Bridge bearings. Bauingenieur, 93, 1-5.",
]


def _codes(result, severity=None):
    return [i["code"] for i in result["issues"] if severity is None or i["severity"] == severity]


def _paper(text, references=None, captions=None, tables=None, **extra):
    paper = {
        "title": "A title",
        "abstract": "Abstract text.",
        "sections": [{"heading": "INTRODUCTION", "content": text}],
        "references": NUMBERED_REFS if references is None else references,
        "figure_captions": captions or [],
        "tables": tables or [],
    }
    paper.update(extra)
    return paper


# ── body_text ────────────────────────────────────────────────────────────────


class TestBodyText:
    def test_includes_nested_sections_tables_and_captions(self):
        paper = {
            "title": "Title cites [99]",
            "abstract": "The abstract must not cite [98].",
            "keywords": "wind [97]",
            "highlights": ["Highlight [96]"],
            "sections": [
                {
                    "heading": "METHODS",
                    "content": "Top level [1].",
                    "subsections": [
                        {
                            "heading": "Level 2",
                            "content": "Second level [2].",
                            "subsections": [
                                {
                                    "heading": "Level 3",
                                    "content": "Third level [3].",
                                    "subsections": [{"heading": "L4", "content": "Fourth [4]."}],
                                }
                            ],
                        }
                    ],
                }
            ],
            "tables": [
                {
                    "caption": "Table 1. Comparison with [5].",
                    "headers": ["Study", "R2"],
                    "rows": [["[6]", "0.9"], {"study": "[7]", "r2": "0.8"}],
                }
            ],
            "figure_captions": ["Fig. 1. Data from [8]."],
            "data_availability": "Data are available from [9].",
            "references": ["[10] A. Author, Title, J. 1 (2020) 1."],
        }
        text = body_text(paper)
        assert extract_numeric_citations(text) == [1, 2, 3, 4, 5, 6, 7, 8, 9]
        for excluded in ("[99]", "[98]", "[97]", "[96]", "[10]"):
            assert excluded not in text

    def test_caption_labels_are_stripped(self):
        paper = {
            "sections": [],
            "figure_captions": ["Fig. 1. Mean Cp.", "Figure 2: Same as Fig. 1 for RMS."],
            "tables": [{"caption": "Table 3. Parameters.", "headers": [], "rows": []}],
        }
        text = body_text(paper)
        assert extract_figure_references(text) == [1]  # only the cross-reference
        assert extract_table_references(text) == []

    def test_paragraph_lists_and_bad_input(self):
        paper = {"sections": [{"heading": "A", "content": ["First [1].", None, "Second [2]."]}]}
        assert extract_numeric_citations(body_text(paper)) == [1, 2]
        assert body_text(None) == ""
        assert body_text({"sections": None, "tables": None}) == ""
        assert "Plain" in body_text({"sections": ["Plain string section"]})

    def test_leading_table_cell_is_not_a_reference_label(self):
        paper = {"tables": [{"caption": "", "headers": [], "rows": [["[3] F. Bre, 2018", "0.9"]]}]}
        assert extract_numeric_citations(body_text(paper)) == [3]


# ── Numeric citations ────────────────────────────────────────────────────────


class TestExtractNumericCitations:
    @pytest.mark.parametrize(
        "text, expected",
        [
            ("as shown [1].", [1]),
            ("studies [1,2] agree", [1, 2]),
            ("studies [1, 3] agree", [1, 3]),
            ("see [2-5]", [2, 3, 4, 5]),
            ("see [2–5]", [2, 3, 4, 5]),
            ("see [3]–[6]", [3, 4, 5, 6]),
            ("see [3]-[6]", [3, 4, 5, 6]),
            ("see [1, 4-6]", [1, 4, 5, 6]),
            ("see [1; 2]", [1, 2]),
            ("Ref. [5] and [1][2]", [5, 1, 2]),
            ("[1] showed that the model works", [1]),
            ("[1]", [1]),
            ("studies[3] without a space", [3]),
            ("R2 = 0.99 [12]", [12]),
        ],
    )
    def test_positive(self, text, expected):
        assert extract_numeric_citations(text) == expected

    @pytest.mark.parametrize(
        "text",
        [
            "the year [2020] was hot",
            "dates [2020-2023]",
            "normalised to [0, 1]",
            "uniform on [0.8, 1.2]",
            "interval [-1, 1]",
            "x ∈ [1, 10]",
            "values in the range [1, 5]",
            "x = [1, 2]",
            "the equation $y = [1, 2] x$ holds",
            "display $$A = [1; 2]$$ here",
            "inline \\(v = [3, 4]\\) here",
            "x[1] + y[2]",
            "the matrix [K]{u} = {F}",
            "labels [a, b]",
            "big range [1-1000]",
            "reversed [5-2]",
            "number [1500]",
            "[12] F. Bre, J.M. Gimenez, Title, Energy Build. 158 (2018) 1429-1441.",
            "[3] Smith, J. (2020). Title. J. Struct. Eng., 1, 2.",
            "[2] Boore DM, Atkinson GM. Title. Earthquake Spectra 2008; 24:99-138.",
            "[5] 김철수, 이영희, 철근콘크리트 보, 2020.",
        ],
    )
    def test_negative(self, text):
        assert extract_numeric_citations(text) == []

    def test_order_and_duplicates_kept(self):
        text = "First [3], then [1, 2], again [3]."
        assert extract_numeric_citations(text) == [3, 1, 2, 3]

    def test_reference_label_only_at_line_start(self):
        text = "Body cites [2].\n[1] F. Bre, Title, Energy Build. 158 (2018) 1.\nMore [4]."
        assert extract_numeric_citations(text) == [2, 4]

    def test_dollar_amounts_are_not_math(self):
        assert extract_numeric_citations("costs $5 and $10 per unit [7]") == [7]


# ── Author-date citations ────────────────────────────────────────────────────


def _pairs(text):
    return [(c["surname"], c["year"]) for c in extract_author_date_citations(text)]


class TestExtractAuthorDateCitations:
    @pytest.mark.parametrize(
        "text, expected",
        [
            ("as shown by Smith (2020).", [("Smith", "2020")]),
            ("Smith et al. (2020) found", [("Smith", "2020")]),
            ("Smith et al (2020) found", [("Smith", "2020")]),
            ("Smith et al.(2020) found", [("Smith", "2020")]),
            ("Smith and Lee (2021) found", [("Smith", "2021")]),
            ("Smith & Lee (2021) found", [("Smith", "2021")]),
            ("Smith, Lee and Park (2021) found", [("Smith", "2021")]),
            ("Smith's (2020) model", [("Smith", "2020")]),
            ("Smith et al.'s (2020) model", [("Smith", "2020")]),
            ("is known (Smith, 2020).", [("Smith", "2020")]),
            ("is known (Smith 2020).", [("Smith", "2020")]),
            (
                "is known (Smith et al., 2020; Kim and Park, 2021a).",
                [("Smith", "2020"), ("Kim", "2021a")],
            ),
            ("(e.g., Smith 2020, p. 5)", [("Smith", "2020")]),
            ("(see also Smith, 2020)", [("Smith", "2020")]),
            ("(Smith 2019; 2020)", [("Smith", "2019"), ("Smith", "2020")]),
            ("Smith (2019, 2020a, b)", [("Smith", "2019"), ("Smith", "2020a"), ("Smith", "2020b")]),
            ("Smith (2020, p. 12)", [("Smith", "2020")]),
            ("van der Berg (2019) found", [("van der Berg", "2019")]),
            ("(see van der Berg, 2019)", [("van der Berg", "2019")]),
            ("De Luca et al. (2013)", [("De Luca", "2013")]),
            ("(Al-Kodmany, 2018)", [("Al-Kodmany", "2018")]),
            ("O'Brien (2015) showed", [("O'Brien", "2015")]),
            ("O’Brien and Keogh (2015)", [("O’Brien", "2015")]),
            ("Müller (2019) showed", [("Müller", "2019")]),
            ("Recent work by An and Jung (2024)", [("An", "2024")]),
            ("So et al. (2019) proposed", [("So", "2019")]),
            ("(FEMA, 2020)", [("FEMA", "2020")]),
            ("FEMA (2020) states", [("FEMA", "2020")]),
            ("(ASCE 7-22, 2022)", [("ASCE", "2022")]),
            ("(ACI Committee 318, 2019)", [("ACI", "2019")]),
            ("Moreover, Smith (2020) said", [("Smith", "2020")]),
            ("However, Smith and Lee (2021) said", [("Smith", "2021")]),
            ("In 2019, Smith (2020) said", [("Smith", "2020")]),
        ],
    )
    def test_positive(self, text, expected):
        assert _pairs(text) == expected

    @pytest.mark.parametrize(
        "text, expected",
        [
            ("김철수 등(2020)은 실험을 수행하였다.", [("김철수", "2020")]),
            ("김철수 외 (2020)에 따르면", [("김철수", "2020")]),
            ("김철수와 이영희(2021)는", [("김철수", "2021")]),
            ("기존 연구(김철수, 2020; 이영희 외, 2021)", [("김철수", "2020"), ("이영희", "2021")]),
            ("(박민수 등, 2019)", [("박민수", "2019")]),
        ],
    )
    def test_korean(self, text, expected):
        assert _pairs(text) == expected

    @pytest.mark.parametrize(
        "text",
        [
            "Fig. 3 (2020 data) shows",
            "Table (2) lists",
            "as shown in Figure (2020)",
            "the Northridge (1994) earthquake",
            "Kobe (1995) earthquake records",
            "ASCE 7-22 requires",
            "designed to ACI 318-19 (ACI 318-19)",
            "R-squared (0.9895) and RMSE (0.0395)",
            "significant (p = 0.0398)",
            "the 2011 event (March 2011)",
            "In (2020) we",
            "(In 2020, a test)",
            "lower-case words (results, 2020)",
            "the math $f(2020)$ value",
            "연구(2020)에서",
            "Japan (1990s) saw",
            "the boom (Japan, 1990s)",
        ],
    )
    def test_negative(self, text):
        assert extract_author_date_citations(text) == []

    def test_fields(self):
        cit = extract_author_date_citations("Earlier, Kim et al. (2021) showed")[0]
        assert cit["surname"] == "Kim"
        assert cit["year"] == "2021"
        assert cit["raw"] == "Kim et al. (2021)"
        assert cit["names"] == "Kim et al."
        assert cit["coauthor"] is None
        two = extract_author_date_citations("(Smith and Lee, 2021)")[0]
        assert two["coauthor"] == "Lee"
        assert two["raw"] == "Smith and Lee, 2021"

    def test_order_of_appearance_across_forms(self):
        text = "First (Lee, 2019), then Park (2020), then (Choi et al., 2021)."
        assert _pairs(text) == [("Lee", "2019"), ("Park", "2020"), ("Choi", "2021")]


# ── match_author_date ────────────────────────────────────────────────────────


class TestMatchAuthorDate:
    def test_numbered_list(self):
        cits = extract_author_date_citations("Bre et al. (2018) and Weng and Paal (2022)")
        assert match_author_date(cits[0], NUMBERED_REFS) == [1]
        assert match_author_date(cits[1], NUMBERED_REFS) == [3]

    def test_author_date_list_case_accent_particle(self):
        assert match_author_date("Smith and Lee (2021)", AUTHOR_DATE_REFS) == [1]
        assert match_author_date("Kim et al. (2020)", AUTHOR_DATE_REFS) == [2]
        assert match_author_date("Van Der Berg (2019)", AUTHOR_DATE_REFS) == [3]
        assert match_author_date({"surname": "Berg", "year": "2019"}, AUTHOR_DATE_REFS) == [3]
        assert match_author_date("Muller (2018)", AUTHOR_DATE_REFS) == [4]
        assert match_author_date({"surname": "SMITH", "year": "2021"}, AUTHOR_DATE_REFS) == [1]

    def test_year_must_match(self):
        assert match_author_date("Smith (2020)", AUTHOR_DATE_REFS) == []
        assert match_author_date("Nobody (2021)", AUTHOR_DATE_REFS) == []
        assert match_author_date("no citation here", AUTHOR_DATE_REFS) == []

    def test_suffix_only_used_to_disambiguate(self):
        refs = [
            "Lee, K. (2020a). First paper. Eng. Struct., 1, 1-2.",
            "Lee, K. (2020b). Second paper. Eng. Struct., 2, 3-4.",
        ]
        assert match_author_date("Lee (2020a)", refs) == [1]
        assert match_author_date("Lee (2020b)", refs) == [2]
        assert match_author_date("Lee (2020)", refs) == [1, 2]
        # A suffix on the citation is ignored when only one reference matches.
        assert match_author_date("Smith (2021b)", AUTHOR_DATE_REFS) == [1]

    def test_coauthor_disambiguates(self):
        refs = [
            "Smith, J., and Lee, K. (2021). One. J. Struct. Eng., 1, 1.",
            "Smith, J., and Park, S. (2021). Two. J. Struct. Eng., 2, 2.",
        ]
        assert match_author_date("Smith and Park (2021)", refs) == [2]
        assert match_author_date("Smith et al. (2021)", refs) == [1, 2]

    def test_corporate_and_korean(self):
        refs = [
            "FEMA, HAZUS-MH 2.1 Technical Manual, Washington DC, 2020.",
            "ASCE. 2022. Minimum design loads for buildings. ASCE/SEI 7-22. Reston, VA.",
            "김철수, 이영희 (2020). 철근콘크리트 보의 전단강도. 한국콘크리트학회 논문집, 32(1), 1-10.",
        ]
        assert match_author_date("(FEMA, 2020)", refs) == [1]
        assert match_author_date("(ASCE 7-22, 2022)", refs) == [2]
        assert match_author_date("김철수 등(2020)", refs) == [3]

    def test_compound_surname_without_particle(self):
        refs = [
            "Mohajeri Nav, F., Mirfakhar, S.F., Snaiki, R., 2025. A hybrid framework. "
            "Comput.-Aided Civ. Infrastruct. Eng. 40, 2816-2832.",
            "Weng, Y., German Paal, S., 2022. Wind pressure prediction. Eng. Struct. 258, 114148.",
            "Smith, J., 2020. Title. J. Wind Eng. 1, 2.",
        ]
        assert match_author_date("Most recently, Mohajeri Nav et al. (2025) proposed", refs) == [1]
        assert match_author_date("More recently, Weng and German Paal (2022) found", refs) == [2]
        # The plain reading still wins when it matches; a sentence word is not a name part.
        assert match_author_date("However Smith (2020) said", refs) == [3]
        assert match_author_date("Mohajeri Nav et al. (2024)", refs) == []

    def test_references_as_string(self):
        refs = "\n".join(AUTHOR_DATE_REFS)
        assert match_author_date("Kim et al. (2020)", refs) == [2]
        assert match_author_date("Kim et al. (2020)", None) == []


# ── Figure / table references ────────────────────────────────────────────────


class TestFloatReferences:
    @pytest.mark.parametrize(
        "text, expected",
        [
            ("Fig. 3 shows", [3]),
            ("Fig.3 shows", [3]),
            ("FIGURE 7 shows", [7]),
            ("Figs. 2 and 3 show", [2, 3]),
            ("Figs. 2–4 show", [2, 3, 4]),
            ("Figs. 2-4 show", [2, 3, 4]),
            ("Figures 2 to 4 show", [2, 3, 4]),
            ("Figs. 2, 5, and 7 show", [2, 5, 7]),
            ("Figure 5(a) shows", [5]),
            ("Fig. 3b shows", [3]),
            ("Fig. 3(a)–(c) show", [3]),
            ("Fig. 3a-c show", [3]),
            ("Fig. 3 and 4 show", [3, 4]),
            ("Fig. 3, 12 specimens failed", [3]),
            ("Fig. 2 to 4 kN", [2]),
            ("As in Fig. 3 and Table 2", [3]),
            ("그림 3은", [3]),
            ("그림 2~4", [2, 3, 4]),
            ("그림 2 및 3", [2, 3]),
            ("Fig. 1, then Fig. 2, then Fig. 1", [1, 2, 1]),
        ],
    )
    def test_figures(self, text, expected):
        assert extract_figure_references(text) == expected

    @pytest.mark.parametrize(
        "text, expected",
        [
            ("Table 2 lists", [2]),
            ("Table 1a lists", [1]),
            ("Tables 1 and 4 list", [1, 4]),
            ("Tables 1–3 list", [1, 2, 3]),
            ("Tables 2, 3 and 5 list", [2, 3, 5]),
            ("As in Fig. 3 and Table 2", [2]),
            ("표 2에 나타내었다", [2]),
            ("<표 1> 참조", [1]),
            ("표 1~3", [1, 2, 3]),
        ],
    )
    def test_tables(self, text, expected):
        assert extract_table_references(text) == expected

    @pytest.mark.parametrize(
        "text",
        [
            "Figure 3.2 in the thesis",
            "Fig. S1 in the supplement",
            "the configuration 3 case",
            "a figure of 3 kN",
            "대표 2명이 참석",
            "발표 3편",
            "timetable 2",
            "Table A1 in the appendix",
        ],
    )
    def test_negative(self, text):
        assert extract_figure_references(text) == []
        assert extract_table_references(text) == []


# ── check_citations ──────────────────────────────────────────────────────────


class TestCheckCitations:
    def test_clean_numbered_paper(self):
        text = "Prior work [1], [2] and [3, 4]. Fig. 1 and Table 1 show results; Fig. 2 too."
        paper = _paper(
            text,
            captions=["Fig. 1. A.", "Fig. 2. B."],
            tables=[{"caption": "Table 1. C.", "headers": ["a"], "rows": [["1"]]}],
        )
        result = check_citations(paper)
        assert result["system"] == "numbered"
        assert result["expected_system"] is None
        assert result["cited_missing"] == []
        assert result["uncited"] == []
        assert result["first_appearance"] == [1, 2, 3, 4]
        assert result["out_of_order"] is False
        assert result["figures"]["cited"] == [1, 2]
        assert result["tables"]["cited"] == [1]
        assert result["issues"] == []
        assert result["ok"] is True

    def test_cited_missing_numeric(self):
        result = check_citations(_paper("Work [1-4] and recent [25], [27]-[29] or [42]."))
        assert result["cited_missing"] == ["[25]", "[27]", "[28]", "[29]", "[42]"]
        assert "cited_missing" in _codes(result, "critical")
        assert result["ok"] is False

    def test_uncited_references(self):
        result = check_citations(_paper("Only [1] and [3] are cited."))
        assert result["uncited"] == [2, 4]
        assert "uncited_reference" in _codes(result, "critical")
        assert result["ok"] is False

    def test_no_citations_at_all(self):
        result = check_citations(_paper("No citations in this text."))
        assert result["system"] == "none"
        assert result["uncited"] == [1, 2, 3, 4]
        assert "uncited_reference" in _codes(result, "critical")

    def test_out_of_order_is_a_warning(self):
        result = check_citations(_paper("First [2], then [1], then [3, 4], again [1]."))
        assert result["first_appearance"] == [2, 1, 3, 4]
        assert result["out_of_order"] is True
        assert _codes(result) == ["reference_out_of_order"]
        assert result["ok"] is True

    def test_author_date_dangling_and_uncited(self):
        text = "Smith and Lee (2021) and Kim et al. (2020) differ from Nakamura et al. (2024)."
        result = check_citations(_paper(text, references=AUTHOR_DATE_REFS))
        assert result["system"] == "author_date"
        assert result["cited_missing"] == ["Nakamura et al. (2024)"]
        assert result["uncited"] == [3, 4]
        assert result["out_of_order"] is False  # only meaningful for numbered citations
        assert {"cited_missing", "uncited_reference"} <= set(_codes(result, "critical"))

    def test_ambiguous(self):
        refs = [
            "Lee, K. (2020a). First paper. Eng. Struct., 1, 1-2.",
            "Lee, K. (2020b). Second paper. Eng. Struct., 2, 3-4.",
        ]
        result = check_citations(_paper("Lee (2020) proposed it.", references=refs))
        assert result["ambiguous"] == ["Lee (2020) -> [1], [2]"]
        assert "ambiguous_citation" in _codes(result, "warning")
        assert result["uncited"] == []  # both candidates count as cited
        assert result["ok"] is True

    def test_mixed_systems(self):
        result = check_citations(_paper("Bre et al. (2018) and [2], [3], [4]."), "eng_structures")
        assert result["system"] == "mixed"
        assert result["expected_system"] == "numbered"
        assert {"mixed_systems", "system_mismatch"} <= set(_codes(result, "warning"))
        assert result["out_of_order"] is False
        assert result["ok"] is True

    def test_system_mismatch(self):
        text = (
            "Bre et al. (2018), Tian and Gurley (2020), Weng and Paal (2022) "
            "and Meddage et al. (2022)."
        )
        result = check_citations(_paper(text), "eng_structures")
        assert result["system"] == "author_date"
        assert result["uncited"] == []
        assert _codes(result) == ["system_mismatch"]
        assert "Bre et al. (2018)" in result["issues"][0]["message"]

        # JWEIA uses Elsevier Harvard (author-date) references: no mismatch there,
        # but numbered citations are one.
        assert _codes(check_citations(_paper(text), "jweia")) == []
        result = check_citations(_paper("Works [1-4].", references=NUMBERED_REFS), "jweia")
        assert result["expected_system"] == "author_date"
        assert _codes(result) == ["system_mismatch"]

        result = check_citations(_paper("Works [1-4].", references=NUMBERED_REFS), "asce_jse")
        assert result["expected_system"] == "author_date"
        assert _codes(result) == ["system_mismatch"]

    def test_figures_and_tables(self):
        text = "Table 2 first, then Fig. 2, Fig. 1 and Fig. 9; Table 5 and Table 1. Cites [1-4]."
        paper = _paper(
            text,
            captions=["Fig. 1. A.", "Fig. 2. B.", "Fig. 3. C."],
            tables=[{"caption": f"Table {i}. T.", "headers": [], "rows": []} for i in (1, 2, 3)],
        )
        result = check_citations(paper)
        figs, tabs = result["figures"], result["tables"]
        assert figs == {
            "count": 3,
            "cited": [1, 2, 9],
            "missing": [9],
            "uncited": [3],
            "out_of_order": True,
            "first_appearance": [2, 1],
        }
        assert tabs["count"] == 3
        assert tabs["cited"] == [1, 2, 5]
        assert tabs["missing"] == [5]
        assert tabs["uncited"] == [3]
        assert tabs["out_of_order"] is True
        assert set(_codes(result, "critical")) == {"figure_missing", "table_missing"}
        assert set(_codes(result, "warning")) == {
            "figure_uncited",
            "table_uncited",
            "figure_out_of_order",
            "table_out_of_order",
        }

    def test_figures_override_captions(self):
        paper = _paper("Fig. 1 to Fig. 8 [1-4]. Figs. 2-7 too.", captions=["Fig. 1. Only one."])
        assert check_citations(paper)["figures"]["missing"] == [2, 3, 4, 5, 6, 7, 8]
        figures = [f"outputs/figures/fig_{i}.png" for i in range(1, 9)]
        result = check_citations(paper, figures=figures)
        assert result["figures"]["count"] == 8
        assert result["figures"]["missing"] == []
        assert result["ok"] is True
        # An empty list counts as "not given" (as in check_paper).
        assert check_citations(paper, figures=[])["figures"]["count"] == 1

    def test_nested_subsections_count(self):
        paper = _paper("Intro [1].")
        paper["sections"].append(
            {
                "heading": "METHODS",
                "content": "",
                "subsections": [
                    {"heading": "a", "content": "See [2].", "subsections": [{"content": "[3, 4]"}]}
                ],
            }
        )
        result = check_citations(paper)
        assert result["uncited"] == []
        assert result["first_appearance"] == [1, 2, 3, 4]
        assert result["ok"] is True

    def test_abstract_citations_do_not_count(self):
        paper = _paper("Body cites [1-3].", abstract="The abstract cites [4].")
        assert check_citations(paper)["uncited"] == [4]

    def test_korean_paper(self):
        refs = [
            "[1] 김철수, 이영희, 철근콘크리트 보의 전단강도, 콘크리트학회논문집 32 (2020) 1-10.",
            "[2] B. Kim, S. Park, Wind loads on tall buildings, Eng. Struct. 210 (2020) 110345.",
        ]
        text = "기존 연구[1]에 따르면 그림 1과 같이 강도가 증가한다. 표 1에 결과를 나타내었다 [2]."
        paper = _paper(
            text,
            references=refs,
            captions=["그림 1. 하중-변위 곡선"],
            tables=[{"caption": "표 1. 실험 결과", "headers": ["a"], "rows": [["1"]]}],
        )
        result = check_citations(paper, "eng_structures")
        assert result["system"] == "numbered"
        assert result["expected_system"] == "numbered"
        assert result["figures"]["cited"] == [1]
        assert result["tables"]["cited"] == [1]
        assert result["issues"] == []
        # KSCE J. Civ. Eng. (Elsevier, 2025-) uses APA author-date references.
        assert _codes(check_citations(paper, "ksce_jce")) == ["system_mismatch"]

        ad = _paper("김철수 등(2020)은 실험을 수행하였다. 그림 1 참조.", references=refs[:1])
        ad["figure_captions"] = ["그림 1. 곡선"]
        result = check_citations(ad, "ksce_jce")
        assert result["system"] == "author_date"
        assert result["expected_system"] == "author_date"
        assert result["uncited"] == []
        assert _codes(result) == []
        assert _codes(check_citations(ad, "eng_structures")) == ["system_mismatch"]

    def test_labels_define_reference_numbers(self):
        refs = [
            "[1] A. Author, Title one, J. Eng. 1 (2020) 1.",
            "[2] B. Author, Title two, J. Eng. 2 (2021) 2.",
            "[5] C. Author, Title five, J. Eng. 5 (2022) 5.",
        ]
        result = check_citations(_paper("Cited [1], [2], [3] and [5].", references=refs))
        assert result["cited_missing"] == ["[3]"]
        assert result["uncited"] == []
        # Unlabelled (or partly labelled) lists are numbered by position.
        unlabelled = [r.split("] ", 1)[1] for r in refs]
        result = check_citations(_paper("Cited [1], [2] and [3].", references=unlabelled))
        assert result["cited_missing"] == [] and result["uncited"] == []

    def test_references_as_newline_string(self):
        paper = _paper("Works [1], [2], [3], [4].", references="\n".join(NUMBERED_REFS))
        result = check_citations(paper)
        assert result["counts"]["references"] == 4
        assert result["ok"] is True

    def test_issue_structure(self):
        paper = _paper(
            "Bre et al. (2018) [1] [9]. Fig. 3. Table 2.",
            captions=["Fig. 1. A."],
            tables=[{"caption": "Table 1. T.", "headers": [], "rows": []}],
        )
        result = check_citations(paper, "jweia")
        assert result["issues"]
        for issue in result["issues"]:
            assert set(issue) == {"severity", "code", "message"}
            assert issue["code"] in ISSUE_CODES
            assert issue["severity"] == ISSUE_CODES[issue["code"]]
            assert issue["message"]
        assert result["ok"] is (not _codes(result, "critical"))

    def test_handles_empty_input(self):
        for paper in (None, {}, {"sections": None, "references": None}):
            result = check_citations(paper)
            assert result["system"] == "none"
            assert result["ok"] is True
            assert result["figures"]["count"] == 0

    def test_unknown_journal_raises(self):
        with pytest.raises(UnknownJournalError):
            check_citations(_paper("[1-4]"), "not_a_journal")

    def test_guideline_dict_accepted(self):
        guideline = {"references": {"style": "Harvard", "format": "Author (Year) in text"}}
        result = check_citations(_paper("Works [1-4]."), guideline)
        assert result["expected_system"] == "author_date"

    def test_superscript_journal_without_detected_citations(self):
        result = check_citations(_paper("Superscript citations¹˒² only."), "aci_sj")
        # ACI accepts numerical or parenthetical (Harvard) references: no system enforced.
        assert result["expected_system"] is None
        assert result["system"] == "none"
        assert "uncited_reference" not in _codes(result)
        assert _codes(result) == ["citations_not_detected"]
        assert result["uncited"] == [1, 2, 3, 4]


# ── Journal guidelines ───────────────────────────────────────────────────────


def _expected_from_text(guideline):
    """Independent reading of the guideline text the module is expected to follow."""
    ref = guideline["references"]
    for text in (ref.get("format", ""), ref.get("style", "")):
        low = text.lower()
        numbered = any(k in low for k in ("numbered", "[1]", "vancouver", "superscript"))
        author_date = any(k in low for k in ("author-date", "author date", "harvard", "apa"))
        author_date = author_date or "author (year)" in low
        if numbered != author_date:
            return "numbered" if numbered else "author_date"
    return None


class TestExpectedSystem:
    @pytest.mark.parametrize(
        "key, expected",
        [
            ("jweia", "author_date"),  # Elsevier Harvard
            ("ksce_jce", "author_date"),  # APA (Elsevier, 2025-)
            ("asce_jse", "author_date"),
            ("eng_structures", "numbered"),  # Elsevier Vancouver
            ("struct_safety", "numbered"),
            ("const_build_mat", "numbered"),
            ("aci_sj", None),  # numerical or parenthetical accepted
        ],
    )
    def test_named_journals(self, key, expected):
        guideline = load_guideline(key)
        assert _expected_from_text(guideline) == expected
        assert check_citations(_paper("Works [1-4]."), key)["expected_system"] == expected

    @pytest.mark.parametrize("key", [j["key"] for j in list_journals()])
    def test_all_journals_allowed_and_consistent(self, key):
        result = check_citations(_paper("Works [1-4]."), key)
        assert result["expected_system"] in ("numbered", "author_date", None)
        assert result["expected_system"] == _expected_from_text(load_guideline(key))


# ── Bundled example ──────────────────────────────────────────────────────────


def test_sample_paper_runs():
    with open(SAMPLE_PAPER, encoding="utf-8") as f:
        paper = json.load(f)
    result = check_citations(paper, "jweia")
    for key in (
        "system",
        "expected_system",
        "cited_missing",
        "uncited",
        "ambiguous",
        "first_appearance",
        "out_of_order",
        "figures",
        "tables",
        "issues",
        "ok",
    ):
        assert key in result
    assert result["expected_system"] == "author_date"  # JWEIA: Elsevier Harvard
    assert result["figures"]["count"] == len(paper["figure_captions"])
    assert result["tables"]["count"] == len(paper["tables"])
    assert isinstance(result["ok"], bool)
    assert result["ok"], result["issues"]  # the bundled example cites every reference


@pytest.mark.parametrize(
    "demo,journal,system",
    [
        ("demo_seismic_dl", "eng_structures", "numbered"),
        ("demo_tpu_ml", "jweia", "author_date"),
        ("demo_ksce_kr", "ksce_kr", "author_date"),
    ],
)
def test_demo_manuscripts_cite_consistently(demo, journal, system):
    # The demo scripts write the manuscript they export; every citation must
    # resolve and every reference must be cited, in the journal's system.
    path = os.path.join(os.path.dirname(SAMPLE_PAPER), demo, "paper", "paper_content.json")
    with open(path, encoding="utf-8") as f:
        paper = json.load(f)
    result = check_citations(paper, journal)
    assert result["ok"], result["issues"]
    assert result["system"] == result["expected_system"] == system
    assert not [i for i in result["issues"] if i["code"] == "system_mismatch"]
