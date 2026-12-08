"""ana-12: track every field, honest letters, records that are not lost."""

import copy
import json
import os

import pytest

from utils.revision_tracker import (
    address_comment,
    create_revision,
    generate_response_letter,
    load_revision,
    save_revision,
    track_changes,
)

_DEMO = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "examples",
    "demo_seismic_dl",
    "paper",
    "paper_content.json",
)
_COMMENTS = [
    {"reviewer": "Reviewer 1", "comment": "Add references.", "type": "major"},
    {"reviewer": "Reviewer 2", "comment": "Fix Eq. 3.", "type": "minor"},
]


def _demo():
    with open(_DEMO, encoding="utf-8") as f:
        return json.load(f)


class TestTrackEveryField:
    def test_non_body_changes_are_detected(self):
        old = _demo()
        new = copy.deepcopy(old)
        new["title"] += " (revised)"
        new["abstract"] = "A completely rewritten abstract."
        new["tables"][0]["rows"][0][1] = "999"
        new["references"] = new["references"][:3]
        result = track_changes(old, new)
        assert result["added_words"] > 0 and result["removed_words"] > 0
        assert result["similarity"] < 1.0
        assert result["sections_changed"] == []
        assert {"title", "abstract", "tables", "references"} <= set(result["fields_changed"])
        assert result["tables_changed"] == [
            {"table": 1, "change": "modified", "cells_changed": 1, "caption_changed": False}
        ]
        assert len(result["references_removed"]) == len(old["references"]) - 3
        assert result["references_added"] == []

    def test_declarations_figures_and_keywords(self):
        old = {"keywords": "a; b", "figures": ["f1.png"], "conflict_of_interest": "None."}
        new = {
            "keywords": "a; c",
            "figures": ["f1.png", "f2.png"],
            "conflict_of_interest": "None.",
            "ai_declaration": "We used a tool.",
            "highlights": ["New highlight"],
        }
        fields = track_changes(old, new)["fields_changed"]
        assert {"keywords", "figures", "ai_declaration", "highlights"} <= set(fields)
        assert "conflict_of_interest" not in fields

    def test_renumbered_reference_is_not_added_or_removed(self):
        old = {"references": ["[1] Kim, A. Title one. 2020.", "[2] Lee, B. Title two. 2021."]}
        new = {
            "references": [
                "[1] Park, C. New one. 2023.",
                "[2] Kim, A. Title one. 2020.",
                "[3] Lee, B. Title two. 2021.",
            ]
        }
        result = track_changes(old, new)
        assert result["references_added"] == ["[1] Park, C. New one. 2023."]
        assert result["references_removed"] == []

    def test_table_added_and_identical_papers(self):
        paper = {"tables": [{"caption": "T1", "headers": ["A"], "rows": [["1"]]}]}
        more = copy.deepcopy(paper)
        more["tables"].append({"caption": "T2", "headers": ["B"], "rows": [["2"]]})
        assert track_changes(paper, more)["tables_changed"] == [{"table": 2, "change": "added"}]
        same = track_changes(paper, copy.deepcopy(paper))
        assert same["fields_changed"] == [] and same["similarity"] == 1.0


class TestHonestLetter:
    def test_partial_letter_does_not_claim_all_addressed(self):
        rev = create_revision({"title": "T"}, _COMMENTS)
        address_comment(rev, 1, "Added.", "Section 1.")
        letter = generate_response_letter(rev)
        assert "address all the comments" not in letter
        assert "addresses all the reviewers' concerns" not in letter
        assert "1 of 2 comments" in letter and "#2" in letter and "DRAFT" in letter

    def test_complete_letter_keeps_standard_wording(self):
        rev = create_revision({"title": "T"}, _COMMENTS)
        address_comment(rev, 1, "Added.", "Section 1.")
        address_comment(rev, 2, "Fixed.", "Eq. 3.")
        letter = generate_response_letter(rev, strict=True)
        assert "address all the comments" in letter and "DRAFT" not in letter

    def test_strict_refuses_pending(self):
        rev = create_revision({"title": "T"}, _COMMENTS)
        with pytest.raises(ValueError, match="#1, #2"):
            generate_response_letter(rev, strict=True)


class TestRecordsPersist:
    def test_rounds_are_never_overwritten(self, tmp_path):
        r1 = create_revision({"title": "T"}, _COMMENTS, output_dir=str(tmp_path))
        address_comment(r1, 1, "Round one answer.", "Sec. 1")
        r2 = create_revision({"title": "T"}, _COMMENTS[:1], output_dir=str(tmp_path))
        assert (r1["round"], r2["round"]) == (1, 2)
        round1 = load_revision(tmp_path / "revision_r1.json")
        assert round1["comments"][0]["response"] == "Round one answer."
        assert load_revision(tmp_path / "revision_record.json")["round"] == 2

    def test_address_comment_saves_to_disk(self, tmp_path):
        rev = create_revision({"title": "T"}, _COMMENTS, output_dir=str(tmp_path))
        address_comment(rev, 2, "Fixed.", "Eq. 3")
        for name in ("revision_r1.json", "revision_record.json"):
            loaded = load_revision(tmp_path / name)
            assert loaded["comments"][1]["status"] == "addressed"
            assert loaded["summary"]["addressed"] == 1

    def test_save_load_round_trip(self, tmp_path):
        rev = create_revision({"title": "제목"}, _COMMENTS)
        address_comment(rev, 1, "응답", "변경")
        path = save_revision(rev, str(tmp_path / "sub" / "rec.json"))
        assert load_revision(path) == rev
        address_comment(rev, 2, "x", "y", save_to=path)
        assert load_revision(path)["status"] == "complete"
        assert not [p for p in os.listdir(tmp_path / "sub") if p.startswith(".tmp")]

    def test_load_rejects_non_record(self, tmp_path):
        path = tmp_path / "x.json"
        path.write_text("[1, 2]", encoding="utf-8")
        with pytest.raises(ValueError, match="not a revision record"):
            load_revision(path)
