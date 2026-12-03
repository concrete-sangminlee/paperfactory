"""Regression tests for utils.submission_utils (bugs found in review)."""

import copy

import pytest
from _paper_fixtures import GATE_FIELDS, add_citations, author_date_references, real_tables

from utils.guidelines import UnknownJournalError
from utils.submission_utils import (
    _sentences,
    generate_cover_letter,
    reformat_paper,
    submission_checklist,
)

ELSEVIER_REFS = [
    "[1] F. Bre, J.M. Gimenez, V.D. Fachinotti, Prediction of wind pressure coefficients on "
    "building surfaces using artificial neural networks, Energy Build. 158 (2018) 1429-1441. "
    "https://doi.org/10.1016/j.enbuild.2017.11.045",
    "[2] Y. Weng, S.G. Paal, Machine learning-based wind pressure prediction of low-rise "
    "non-isolated buildings, Eng. Struct. 258 (2022) 114148. "
    "https://doi.org/10.1016/j.engstruct.2022.114148",
    "[3] A. Der Kiureghian, O. Ditlevsen, Aleatory or epistemic? Does it matter?, Struct. Saf. "
    "31 (2009) 105-112. https://doi.org/10.1016/j.strusafe.2008.06.020",
]


def _paper(**overrides):
    base = {
        **GATE_FIELDS,
        "title": "ML Wind Pressure Prediction",
        "authors": "S.M. Lee, J.H. Kim",
        "abstract": " ".join(["word"] * 200),
        "keywords": "wind pressure; machine learning; prediction",
        "highlights": ["Highlight one here", "Highlight two here", "Highlight three here"],
        "sections": [
            {"heading": "INTRODUCTION", "content": " ".join(["intro"] * 1500)},
            {"heading": "METHODOLOGY", "content": " ".join(["method"] * 1500)},
            {"heading": "RESULTS AND DISCUSSION", "content": " ".join(["result"] * 2000)},
            {"heading": "CONCLUSIONS", "content": " ".join(["text"] * 1100)},
        ],
        "tables": real_tables(4),
        "references": [
            f"[{i}] A. Author, Title {i}, J. Eng. {i} (2024) 1-10. https://doi.org/10.1000/test{i}"
            for i in range(1, 20)
        ],
        "figure_captions": [f"Fig. {i}." for i in range(1, 8)],
        "data_availability": "Data available on request.",
        "acknowledgments": "Thanks.",
    }
    base.update(overrides)
    return add_citations(base)


def _item(result, prefix):
    return next((i for i in result["items"] if i["description"].startswith(prefix)), None)


class TestChecklistRobustness:
    @pytest.mark.parametrize(
        "field",
        ["title", "authors", "abstract", "keywords", "highlights", "sections", "references"],
    )
    def test_none_field_does_not_crash(self, field):
        result = submission_checklist(_paper(**{field: None}), "jweia")
        assert not result["checks_passed"] and not result["ready"]

    def test_blank_lines_in_reference_string_not_counted(self):
        refs = "\n\n".join(
            f"[{i}] A. B, T{i}, J. 1 (2024) 1-10. https://doi.org/10.1/x{i}" for i in range(1, 9)
        )
        item = _item(
            submission_checklist(_paper(references=refs + "\n"), "jweia"), "References present"
        )
        assert item["passed"] is False  # 8 references, not 16 "lines"

    def test_page_range_is_not_a_doi(self):
        refs = [f"[{i}] A. Author, Title, J. Eng. 10 (2024) 1-10." for i in range(1, 20)]
        item = _item(
            submission_checklist(_paper(references=refs), "jweia"), "References include DOIs"
        )
        assert item["passed"] is False

    def test_highlights_as_newline_string(self):
        result = submission_checklist(_paper(highlights="First\nSecond\nThird"), "jweia")
        assert _item(result, "Highlights provided")["passed"] is True

    def test_highlight_character_limit_checks_each_highlight_not_each_character(self):
        result = submission_checklist(_paper(highlights="x" * 300), "jweia")
        assert _item(result, "Highlights within character limit")["passed"] is False

    def test_empty_abstract_is_not_within_limit(self):
        assert (
            _item(submission_checklist(_paper(abstract=""), "jweia"), "Abstract within")["passed"]
            is False
        )

    def test_empty_conflict_field_falls_back_to_acknowledgments(self):
        # Only acknowledgment text that actually declares competing interests counts.
        paper = _paper(
            conflict_of_interest="",
            acknowledgments="Thanks. The authors declare no competing interests.",
        )
        assert _item(submission_checklist(paper, "jweia"), "Conflict of interest")["passed"]


class TestChecklistJournalAware:
    def test_asce_specific_items(self):
        # ASCE: Practical Applications is optional and the abstract has no hard minimum;
        # the 250-300 words of the ASCE Word template are advisory.
        result = submission_checklist(_paper(abstract=" ".join(["w"] * 120)), "asce_jse")
        pa = _item(result, "Practical Applications")
        assert pa["passed"] is False and pa["required"] is False
        assert _item(result, "Abstract meets journal minimum") is None
        advisory = _item(result, "Abstract length as recommended (250-300 words)")
        assert advisory["passed"] is False and advisory["required"] is False
        assert _item(result, "Abstract within word limit")["passed"] is True

    def test_reference_style_must_match_journal(self):
        item = _item(submission_checklist(_paper(), "asce_jse"), "Reference list style")
        assert item["passed"] is False  # numbered list submitted to an author-date journal
        assert _item(submission_checklist(_paper(), "eng_structures"), "Reference list style")[
            "passed"
        ]
        # JWEIA (Elsevier Harvard) and KSCE J. Civ. Eng. (APA) are author-date journals.
        for key in ("jweia", "ksce_jce"):
            assert not _item(submission_checklist(_paper(), key), "Reference list style")["passed"]
            harvard = _paper(references=author_date_references())
            assert _item(submission_checklist(harvard, key), "Reference list style")["passed"]

    def test_aci_accepts_numerical_or_parenthetical_references(self):
        # ACI Author Guidelines: numerical (Vancouver) or parenthetical (Harvard) lists.
        for refs in (None, author_date_references()):
            paper = _paper(references=refs) if refs else _paper()
            assert _item(submission_checklist(paper, "aci_sj"), "Reference list style") is None

    def test_highlights_encouraged_journals_do_not_block_ready(self, figs):
        # Computers & Structures, Cement and Concrete Composites, JBE: highlights encouraged.
        for key in ("comput_struct", "cem_con_comp", "jbe"):
            result = submission_checklist(_paper(highlights=[]), key, figures=figs[:7])
            item = _item(result, "Highlights provided")
            assert item["passed"] is False and item["required"] is False
            assert result["checks_passed"] is True, key
        # ...but they stay required where the guide says so.
        result = submission_checklist(_paper(highlights=[]), "eng_structures", figures=figs[:7])
        assert _item(result, "Highlights provided")["required"] is True
        assert not result["checks_passed"] and not result["ready"]

    def test_duplicate_references_block_submission(self, figs):
        refs = _paper()["references"]
        refs[5] = refs[4].replace("[5]", "[6]")
        result = submission_checklist(_paper(references=refs), "jweia", figures=figs[:7])
        assert _item(result, "No duplicate references")["passed"] is False
        assert not result["checks_passed"] and not result["ready"]

    def test_advisory_section_items_do_not_block_ready(self, figs):
        paper = _paper(
            sections=[
                {"heading": "INTRODUCTION", "content": " ".join(["intro"] * 3000)},
                {"heading": "CONCLUSIONS", "content": " ".join(["text"] * 3100)},
            ]
        )
        result = submission_checklist(paper, "struct_safety", figures=figs[:7])
        advisory = [i for i in result["items"] if not i["required"]]
        assert any("Methodology" in i["description"] and not i["passed"] for i in advisory)
        assert result["checks_passed"] is True

    def test_highlight_limit_from_guideline_note(self):
        paper = _paper(highlights=["x" * 86, "ok", "ok"])
        item = _item(submission_checklist(paper, "eng_structures"), "Highlights within")
        assert item["passed"] is False and "#1 (86)" in item["note"]


class TestCoverLetter:
    def test_decimals_and_abbreviations_not_split(self):
        abstract = (
            "Wind loads matter. We propose a hybrid model. The model achieved R2 = 0.95 on the "
            "test set. The RMSE was 0.12 kPa, i.e. 30% lower than the baseline (Fig. 3)."
        )
        letter = generate_cover_letter(_paper(abstract=abstract), "jweia")
        assert "R2 = 0.95 on the test set." in letter
        assert "i.e. 30% lower" in letter
        assert "0. 95" not in letter and "0. 12" not in letter

    def test_sentence_splitter(self):
        assert _sentences("A is 1.5 m. B et al. found X. C") == [
            "A is 1.5 m.",
            "B et al. found X.",
            "C",
        ]

    def test_keywords_and_authors_as_lists(self):
        letter = generate_cover_letter(
            _paper(keywords=["wind engineering", "CFD"], authors=["S.M. Lee", "J.H. Kim"]), "jweia"
        )
        assert "S.M. Lee, J.H. Kim" in letter
        assert "['" not in letter

    def test_scope_match_ignores_stopwords(self):
        letter = generate_cover_letter(
            _paper(keywords="theory of everything; quantum gravity"), "jweia"
        )
        assert "specifically in the areas of" not in letter

    def test_scope_match_keeps_keyword_case(self):
        letter = generate_cover_letter(_paper(keywords="TPU database; wind tunnel"), "jweia")
        assert "wind tunnel" in letter

    def test_no_graphical_abstract_claim_without_one(self, figs):
        letter = generate_cover_letter(_paper(graphical_abstract=None), "jweia")
        assert "graphical abstract is provided" not in letter.lower()
        letter = generate_cover_letter(_paper(graphical_abstract=figs[0]), "jweia")
        assert "A graphical abstract is provided." in letter

    @pytest.mark.parametrize("value", ["outputs/figures/does_not_exist.png", True, "ga.txt"])
    def test_no_graphical_abstract_claim_for_missing_file(self, value):
        # pipe-12: any truthy value used to be accepted and claimed in the letter.
        paper = _paper(graphical_abstract=value)
        letter = generate_cover_letter(paper, "jweia")
        assert "graphical abstract is provided" not in letter.lower()
        item = _item(submission_checklist(paper, "jweia"), "Graphical abstract prepared")
        assert item["passed"] is False

    def test_editor_and_abstract_none(self):
        with pytest.warns(UserWarning, match="no abstract"):
            letter = generate_cover_letter(_paper(abstract=None), "jweia", editor_name=None)
        assert letter.startswith("Dear Editor-in-Chief,")

    def test_alias_key_uses_full_journal_name(self):
        letter = generate_cover_letter(_paper(), "JCSR")
        assert "Journal of Constructional Steel Research" in letter


class TestReformatPaper:
    def test_input_not_mutated(self):
        paper = _paper(_warnings=["pre-existing"], highlights=[])
        snapshot = copy.deepcopy(paper)
        new = reformat_paper(paper, "asce_jse", "jweia")
        new["sections"][0]["heading"] = "CHANGED"
        assert paper == snapshot
        assert new["_warnings"][0] == "pre-existing" and len(new["_warnings"]) > 1

    def test_numbered_to_author_date_converts_and_sorts(self):
        paper = _paper(references=list(reversed(ELSEVIER_REFS)))
        new = reformat_paper(paper, "jweia", "asce_jse")
        refs = new["references"]
        assert [r.split(",")[0] for r in refs] == ["Bre", "Der Kiureghian", "Weng"]
        # ASCE's own layout (chk-14): it used to be an APA-like "Bre, F., ... (2018)."
        assert refs[0].startswith(
            'Bre, F., J. M. Gimenez, and V. D. Fachinotti. 2018. "Prediction of wind pressure'
        )
        assert "Energy Build., 158, 1429-1441. https://doi.org/" in refs[0]
        assert new["_original_references"] == paper["references"]
        assert new["_reformatted"]["references_converted"] is True
        assert any("In-text citations updated" in w for w in new["_warnings"])

    def test_author_date_to_numbered(self):
        ad = reformat_paper(_paper(references=ELSEVIER_REFS), "jweia", "asce_jse")
        back = reformat_paper(ad, "asce_jse", "eng_structures")
        assert all(r.startswith(f"[{i}] ") for i, r in enumerate(back["references"], 1))
        # Engineering Structures is Elsevier Vancouver (minimal page ranges).
        assert "Energy Build 2018;158:1429\u201341" in back["references"][0]

    def test_numbered_to_numbered_converts_to_target_layout(self):
        # ref-05: numbered -> numbered used to leave the Elsevier strings unchanged.
        new = reformat_paper(_paper(references=ELSEVIER_REFS), "jweia", "eng_structures")
        assert new["references"][0].startswith("[1] Bre F, Gimenez JM, Fachinotti VD. Prediction")
        assert new["_original_references"] == ELSEVIER_REFS

    def test_same_style_not_converted(self):
        vancouver = reformat_paper(_paper(references=ELSEVIER_REFS), "jbe", "eng_structures")
        again = reformat_paper(vancouver, "eng_structures", "struct_safety")
        assert again["references"] == vancouver["references"]
        assert again["_reformatted"]["references_converted"] is False

    def test_conversion_can_be_disabled(self):
        new = reformat_paper(
            _paper(references=ELSEVIER_REFS), "jweia", "asce_jse", convert_references=False
        )
        assert new["references"] == ELSEVIER_REFS
        assert any("conversion was skipped" in w for w in new["_warnings"])

    def test_unknown_source_journal_warns(self):
        new = reformat_paper(_paper(), "not_a_journal", "jweia")
        assert any("Unknown source journal" in w for w in new["_warnings"])

    def test_unknown_target_journal_raises(self):
        with pytest.raises(UnknownJournalError):
            reformat_paper(_paper(), "jweia", "not_a_journal")

    def test_target_specific_warnings(self):
        # Thin-Walled Structures encourages (does not require) a graphical abstract.
        new = reformat_paper(_paper(graphical_abstract=None), "eng_structures", "thin_walled")
        assert not any("graphical abstract" in w for w in new.get("_warnings", []))
        new = reformat_paper(_paper(), "jweia", "asce_jse")
        assert any("recommends a Practical Applications" in w for w in new["_warnings"])
        new = reformat_paper(_paper(keywords="; ".join("abcdefgh")), "jweia", "eesd")
        assert any("keywords" in w for w in new["_warnings"])
        new = reformat_paper(_paper(highlights=[]), "eng_structures", "comput_struct")
        assert any("Computers & Structures encourages highlights" in w for w in new["_warnings"])

    def test_reformat_to_ksce_uses_apa_and_alphabetical_order(self):
        new = reformat_paper(_paper(references=ELSEVIER_REFS), "eng_structures", "ksce_jce")
        refs = new["references"]
        assert new["_reformatted"]["references_converted"] is True
        assert [r.split(",")[0] for r in refs] == ["Bre", "Der Kiureghian", "Weng"]
        assert "(2018)" in refs[0]  # APA: year in parentheses after the authors

    def test_reformat_to_jweia_converts_to_author_date(self):
        new = reformat_paper(_paper(references=ELSEVIER_REFS), "eng_structures", "jweia")
        assert new["_reformatted"]["references_converted"] is True
        assert not any(r.startswith("[") for r in new["references"])

    def test_warnings_use_journal_name(self):
        new = reformat_paper(_paper(highlights=[]), "asce_jse", "jweia")
        assert any(
            "Journal of Wind Engineering and Industrial Aerodynamics requires highlights" in w
            for w in new["_warnings"]
        )

    def test_alias_keys_resolved_in_metadata(self):
        new = reformat_paper(_paper(), "JWEIA", "jcsr")
        assert new["_reformatted"]["from"] == "jweia"
        assert new["_reformatted"]["to"] == "steel_comp_struct"
