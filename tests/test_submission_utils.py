import datetime

from _paper_fixtures import GATE_FIELDS, add_citations, author_date_references

from utils.submission_utils import generate_cover_letter, reformat_paper, submission_checklist

# Fixture years are relative to today so "recent reference" checks never expire.
THIS_YEAR = datetime.date.today().year


def _make_paper():
    return add_citations(_paper_base())


def _paper_base():
    return {
        **GATE_FIELDS,
        "title": "ML Wind Pressure Prediction",
        "authors": "S.M. Lee, J.H. Kim",
        "abstract": " ".join(["word"] * 200),
        "keywords": "wind pressure; machine learning; prediction",
        "highlights": ["Highlight one here", "Highlight two here", "Highlight three here"],
        "sections": [
            {"heading": "INTRODUCTION", "content": " ".join(["intro"] * 3000)},
            {"heading": "CONCLUSIONS", "content": " ".join(["text"] * 3100)},
        ],
        "tables": [{"caption": f"Table {i}.", "headers": ["A"], "rows": [["1"]]} for i in range(4)],
        "references": [
            f"[{i}] Author, Title, J. ({THIS_YEAR - 1}) 1-10. https://doi.org/10.1000/test{i}"
            for i in range(1, 20)
        ],
        "figure_captions": [f"Fig. {i}." for i in range(1, 8)],
        "data_availability": "Data available on request.",
        "acknowledgments": "Thanks.",
    }


class TestSubmissionChecklist:
    def test_valid_paper_passes_offline_checks(self, figs):
        result = submission_checklist(_make_paper(), "eng_structures", figures=figs[:7])
        assert result["checks_passed"] is True

    def test_jweia_ready_without_graphical_abstract(self, figs):
        # JWEIA encourages (does not require) a graphical abstract, and its references
        # are Elsevier Harvard (author-date).
        paper = add_citations({**_paper_base(), "references": author_date_references()})
        result = submission_checklist(paper, "jweia", figures=figs[:7])
        assert not any("Graphical abstract" in i["description"] for i in result["items"])
        assert result["checks_passed"] is True
        # A numbered list in an author-date journal is flagged, as advisory: Elsevier
        # accepts any consistent style at first submission ("Your Paper Your Way").
        numbered = submission_checklist(_make_paper(), "jweia", figures=figs[:7])
        style = next(i for i in numbered["items"] if "Reference list style" in i["description"])
        assert style["passed"] is False and style["required"] is False

    def test_missing_highlights_not_ready(self):
        paper = _make_paper()
        paper["highlights"] = []
        result = submission_checklist(paper, "jweia")
        hl_items = [
            i
            for i in result["items"]
            if "Highlights" in i["description"] and "provided" in i["description"]
        ]
        assert len(hl_items) > 0
        assert hl_items[0]["passed"] is False

    def test_no_highlights_check_for_non_required(self):
        paper = _make_paper()
        paper["highlights"] = []
        result = submission_checklist(paper, "asce_jse")
        hl_items = [i for i in result["items"] if "Highlights provided" in i["description"]]
        assert len(hl_items) == 0

    def test_returns_journal_name(self):
        result = submission_checklist(_make_paper(), "jweia")
        assert "Wind" in result["journal"]

    def test_all_items_have_description(self):
        result = submission_checklist(_make_paper(), "eng_structures")
        for item in result["items"]:
            assert "description" in item
            assert "passed" in item


class TestGenerateCoverLetter:
    def test_contains_title(self):
        letter = generate_cover_letter(_make_paper(), "jweia")
        assert "ML Wind Pressure Prediction" in letter

    def test_contains_journal_name(self):
        letter = generate_cover_letter(_make_paper(), "jweia")
        assert "Wind Engineering" in letter

    def test_contains_authors(self):
        letter = generate_cover_letter(_make_paper(), "jweia")
        assert "S.M. Lee" in letter

    def test_author_declarations_require_explicit_text(self):
        paper = _make_paper()
        for value in (None, True, "  "):
            if value is not None:
                paper["cover_letter_declaration"] = value
            letter = generate_cover_letter(paper, "jweia")
            assert "all authors have approved" not in letter.lower()
            assert "published previously" not in letter.lower()
            assert "under consideration for publication elsewhere" not in letter.lower()

    def test_only_includes_declaration_supplied_by_authors(self):
        paper = _make_paper()
        statement = "A preprint of this manuscript is publicly available."
        paper["cover_letter_declaration"] = f"  {statement}  "
        letter = generate_cover_letter(paper, "jweia")
        assert letter.split("\n\n").count(statement) == 1
        assert "all authors have approved" not in letter.lower()

    def test_custom_editor(self):
        letter = generate_cover_letter(_make_paper(), "jweia", editor_name="Prof. Smith")
        assert "Prof. Smith" in letter

    def test_contains_date(self):
        letter = generate_cover_letter(_make_paper(), "jweia")
        assert str(datetime.date.today().year) in letter

    def test_date_follows_the_clock(self, monkeypatch):
        # Regression (tst-05): the year used to be hard-coded as "2026" in this test,
        # which would have failed every run from 2027-01-01.
        import utils.submission_utils as su

        class FrozenClock(su.datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(2031, 3, 4, 9, 0, 0)

        monkeypatch.setattr(su, "datetime", FrozenClock)
        letter = generate_cover_letter(_make_paper(), "jweia")
        assert "March 4, 2031" in letter


class TestReformatPaper:
    def test_adds_metadata(self):
        paper = _make_paper()
        new = reformat_paper(paper, "jweia", "eng_structures")
        assert new["_reformatted"]["from"] == "jweia"
        assert new["_reformatted"]["to"] == "eng_structures"

    def test_warns_on_missing_highlights(self):
        paper = _make_paper()
        paper["highlights"] = []
        new = reformat_paper(paper, "asce_jse", "jweia")
        assert any("highlights" in w.lower() for w in new.get("_warnings", []))

    def test_warns_on_abstract_too_long(self):
        paper = _make_paper()
        paper["abstract"] = " ".join(["word"] * 300)  # Over 250 limit for jweia
        new = reformat_paper(paper, "eng_structures", "jweia")
        assert any("abstract" in w.lower() for w in new.get("_warnings", []))

    def test_preserves_content(self):
        paper = _make_paper()
        new = reformat_paper(paper, "jweia", "asce_jse")
        assert new["title"] == paper["title"]
        assert new["abstract"] == paper["abstract"]
