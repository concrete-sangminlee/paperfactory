"""Persistent claim identity through manuscript preparation, ZIPs and revision comparison."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

import cli
from utils.claim_ids import assign_claim_ids
from utils.claim_revisions import claim_field_rows, compare_claims
from utils.evidence_bundle import compare_verified_bundles, save_evidence_zip, verify_evidence_zip

NILE = Path(__file__).resolve().parents[1] / "examples/measured_nile/results"


def test_assign_claim_ids_keeps_existing_values_and_source_file(tmp_path, capsys):
    draft = {
        "claims": [{"text": "A", "claim_id": "가"}, {"text": "B"}, {"text": "C", "claim_id": None}]
    }
    source = tmp_path / "paper.json"
    source.write_text(json.dumps(draft))
    assert cli.main(["assign-claim-ids", "-p", str(source)]) == 0
    tracked = json.loads(capsys.readouterr().out)
    ids = [c["claim_id"] for c in tracked["claims"]]
    assert ids[0] == "가" and all(ids) and len(set(ids)) == 3
    assert json.loads(source.read_bytes()) == draft
    assert assign_claim_ids(tracked) == tracked
    tracked["claims"].append({"text": "D"})
    extended = assign_claim_ids(tracked)
    assert [c["claim_id"] for c in extended["claims"][:3]] == ids
    assert extended["claims"][-1]["claim_id"] not in ids


@pytest.mark.parametrize(
    ("claims", "message"),
    [
        ([], "at least one"),
        ([{"text": "A"}, 1], "Claim 2 must be an object"),
        ([{"claim_id": value} for value in ("a", "a")], "Claims 1, 2 share"),
        ([{"claim_id": []}], "Claim 1 has an invalid"),
        ([{"claim_id": "  "}], "Claim 1 has an invalid"),
        ([{"claim_id": "id\nline"}], "Claim 1 has an invalid"),
    ],
)
def test_assignment_errors_are_actionable_and_atomic(claims, message):
    paper = {"claims": deepcopy(claims)}
    with pytest.raises(ValueError, match=message):
        assign_claim_ids(paper)
    assert paper["claims"] == claims


def test_rewritten_moved_claim_reopens_its_source_reviews(tmp_path, capsys):
    before = json.loads((NILE / "reviewed_paper.json").read_bytes())
    after = deepcopy(before)
    claim = after["claims"].pop(2)
    original_text = claim["text"]
    claim["text"] = original_text.replace("near 1898", "around 1898")
    after["sections"][2]["content"] = after["sections"][2]["content"].replace(
        original_text, claim["text"]
    )
    after["claims"].insert(0, claim)
    archives = [tmp_path / name for name in ("before.zip", "after.zip")]
    for archive, paper in zip(archives, [before, after], strict=True):
        save_evidence_zip(archive, paper, NILE)
        assert cli.main(["verify-bundle", str(archive), "--strict", "--json"]) == 0
        verified = json.loads(capsys.readouterr().out)
        assert all(verified["reports_match"].values())
        assert "claim_id" not in verified["report"]["claims"][0]
    args = ["compare-bundles", *map(str, archives), "--claims-only"]
    assert cli.main([*args, "--json", "--fail-on-change"]) == 1
    result = json.loads(capsys.readouterr().out)["claim_diff"]
    (row,) = result["changes"]
    assert result["total"] == 1 and result["counts"]["unchanged"] == 3
    assert (row["claim_id"], row["kind"], row["before_claim"], row["after_claim"]) == (
        "nile-period-means",
        "moved_and_edited",
        3,
        1,
    )
    fields = row["field_diff"]["changes"]
    assert {"path": "/text", "before": original_text, "after": claim["text"]} in fields
    assert {"path": "/evidence/3/review_state", "before": "current", "after": "outdated"} in fields
    assert cli.main(args) == 0
    assert "Claim 3 → 1 · ID nile-period-means" in capsys.readouterr().out


def test_migration_and_distinct_ids_when_evidence_is_identical(tmp_path, capsys):
    old = json.loads((NILE / "paper_content.json").read_bytes())
    tracked = deepcopy(old)
    for claim in old["claims"]:
        del claim["claim_id"]
    changed = deepcopy(tracked)
    changed["claims"][0]["claim_id"] = "a-different-claim"
    for name, paper in (("old", old), ("tracked", tracked), ("changed", changed)):
        save_evidence_zip(tmp_path / f"{name}.zip", paper, NILE)

    def compare(left, right, *extra):
        code = cli.main(
            [
                "compare-bundles",
                str(tmp_path / f"{left}.zip"),
                str(tmp_path / f"{right}.zip"),
                "--fail-on-change",
                "--json",
                *extra,
            ]
        )
        return code, json.loads(capsys.readouterr().out)

    for left, right in (("old", "tracked"), ("tracked", "old")):
        code, result = compare(left, right)
        assert code == result["claim_diff"]["total"] == result["report_diff"]["total"] == 0
    code, result = compare("tracked", "changed")
    assert code == 1 and result["report_diff"]["total"] == 0
    assert [(c["kind"], c["claim_id"]) for c in result["claim_diff"]["changes"]] == [
        ("added", "a-different-claim"),
        ("removed", "nile-mae-training_mean"),
    ]
    code, limited = compare("tracked", "changed", "--max-differences", "0")
    assert (
        code == 1 and limited["claim_diff"]["total"] == 2 and not limited["claim_diff"]["changes"]
    )


def test_duplicate_ids_do_not_join_rewrites_or_hide_other_valid_ids(tmp_path):
    claims = [
        {"text": text, "passage": "/abstract", "claim_id": value}
        for text, value in [("A", "one"), ("B", "one"), ("C", "three"), ("D", [])]
    ]
    old = {"abstract": "ABCD", "claims": claims}
    new = deepcopy(old)
    new["claims"][0]["text"] = "AA"
    new["claims"][2]["text"] = "CC"
    new["abstract"] = "AABCCD"
    verified = []
    for number, paper in enumerate([old, new]):
        archive = tmp_path / f"{number}.zip"
        save_evidence_zip(archive, paper, tmp_path)
        verified.append(verify_evidence_zip(archive))
    result = compare_verified_bundles(*verified)
    assert all(result["before"]["reports_match"].values())
    assert result["before"]["claim_id_warnings"] == result["after"]["claim_id_warnings"]
    assert len(result["before"]["claim_id_warnings"]) == 2
    assert [(c["kind"], c.get("claim_id")) for c in result["claim_diff"]["changes"]] == [
        ("added", None),
        ("edited", "three"),
        ("removed", None),
    ]


def test_ambiguous_legacy_claims_and_full_rewritten_text():
    claim = {"text": "Repeated", "passage": "/abstract"}
    for old_ids, new_ids in [([None, None], ["a", "b"]), (["a", "b"], [None, None])]:
        changes = compare_claims(
            [claim, claim], [claim, claim], 10, before_ids=old_ids, after_ids=new_ids
        )
        assert changes["counts"]["added"] == changes["counts"]["removed"] == 2
    prefix = "Earlier and revised results agree for most of the period. " * 5
    old, new = {**claim, "text": prefix + "Old ending."}, {**claim, "text": prefix + "New ending."}
    diff = compare_claims([old], [new], 1, before_ids=["test-id"], after_ids=["test-id"])
    (field,) = claim_field_rows(diff["changes"][0])
    assert json.loads(field["Earlier value"]) == old["text"]
    assert json.loads(field["Revised value"]) == new["text"]
