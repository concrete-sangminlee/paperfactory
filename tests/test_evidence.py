"""Regression tests for rule provenance, claim review and the measured-data example."""

import csv
import json
import shlex
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from zipfile import ZipFile

import pytest
from lxml import html

import cli
from utils.claim_evidence import record_source_review, review_claims
from utils.claim_revisions import compare_claims
from utils.evidence_diff import compare_saved_report, difference_row
from utils.guidelines import available_journal_keys
from utils.quality_checker import check_paper
from utils.submission_utils import submission_checklist

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "measured_nile"


@pytest.mark.parametrize(("data", "exit_code"), [('{"x":1}', 0), ('{"x":2}', 1), ("invalid", 1)])
def test_evidence_bundle_rechecks_from_extracted_files(
    data, exit_code, tmp_path, capsys, monkeypatch
):
    # This result's basename collides with the default archived manuscript name.
    directory = tmp_path / "original"
    nested = directory / "fold"
    nested.mkdir(parents=True)
    result = "paper_content.json"
    inputs = {result: b'{"x":1}', "fold/" + result: data.encode("utf-16")}
    for name, raw in inputs.items():
        (directory / name).write_bytes(raw)
    links = [{"artifact": name, "pointer": "/x", "value": 1} for name in inputs]
    paper = {
        "abstract": "Score.",
        "claims": [{"text": "Score.", "passage": "/abstract", "evidence": links}],
    }
    source = directory / "draft.json"
    source.write_text(json.dumps(paper))
    (directory / "private.json").write_text("{}")
    target = tmp_path / "exports" / "review.zip"
    args = ["check-evidence", "-p", str(source), "--bundle", str(target), "--strict", "--json"]
    assert cli.main(args) == exit_code
    report = capsys.readouterr().out
    original_zip = target.read_bytes()
    assert cli.main(args) == exit_code and target.read_bytes() == original_zip
    capsys.readouterr()

    with ZipFile(target) as archive:
        assert set(archive.namelist()) == {
            "README.md",
            "manifest.json",
            "evidence.json",
            "evidence.html",
            "inputs/paper_content_2.json",
            *("inputs/" + name for name in inputs),
        }
        for name, raw in inputs.items():
            assert archive.read("inputs/" + name) == raw
        assert archive.read("evidence.json") == report.encode()
        expected_html = archive.read("evidence.html")
        assert json.loads(archive.read("inputs/paper_content_2.json")) == paper
        command = next(
            line
            for line in archive.read("README.md").decode().splitlines()
            if line.startswith("paperfactory ")
        )
        archive.extractall(tmp_path / "reader")
        legacy = tmp_path / "legacy.zip"
        with ZipFile(legacy, "w") as old:
            for name in archive.namelist():
                if name != "manifest.json":
                    old.writestr(name, archive.read(name))
    for bundle in (target, legacy):
        args = ["verify-bundle", str(bundle), "--json"]
        assert cli.main(args) == 0
        checked = json.loads(capsys.readouterr().out)
        assert checked["manuscript"] == "inputs/paper_content_2.json"
        assert checked["reports_match"] == {"evidence.html": True, "evidence.json": True}
        assert checked["json_diff"] == {"total": 0, "changes": []}
        assert checked["report"] == json.loads(report)
        assert cli.main([*args, "--strict"]) == exit_code
        capsys.readouterr()
    assert (
        cli.main(["compare-bundles", str(legacy), str(target), "--fail-on-change", "--json"]) == 0
    )
    assert json.loads(capsys.readouterr().out)["report_diff"] == {"total": 0, "changes": []}
    monkeypatch.chdir(tmp_path / "reader")
    assert cli.main(shlex.split(command)[1:]) == exit_code
    assert capsys.readouterr().out == report
    assert cli.main(["check-evidence", "-p", "inputs/paper_content_2.json", "--html"]) == 0
    assert capsys.readouterr().out.encode() == expected_html


@pytest.mark.parametrize(
    ("changed", "json_matches", "html_matches"),
    [
        ("evidence.json", False, True),
        ("evidence.html", True, False),
        ("inputs/results.json", False, False),
    ],
)
def test_verify_bundle_reports_differences(changed, json_matches, html_matches, tmp_path, capsys):
    source = EXAMPLE / "results" / "reviewed_paper.json"
    original, altered = tmp_path / "original.zip", tmp_path / "altered.zip"
    assert cli.main(["check-evidence", "-p", str(source), "--bundle", str(original)]) == 0
    capsys.readouterr()
    with ZipFile(original) as src, ZipFile(altered, "w") as dst:
        for name in src.namelist():
            data = src.read(name)
            if name == changed:
                if name == "evidence.json":
                    saved = json.loads(data)
                    saved["claims"][0]["index"] = True
                    data = json.dumps(saved)
                elif name == "evidence.html":
                    data = b"Older report"
                else:
                    results = json.loads(data)
                    results["scores"]["training_mean"]["mae"] = 42
                    data = json.dumps(results)
            dst.writestr(name, data)
    assert cli.main(["verify-bundle", str(altered), "--json"]) == 1
    checked = json.loads(capsys.readouterr().out)
    assert checked["reports_match"] == {
        "evidence.json": json_matches,
        "evidence.html": html_matches,
    }
    assert checked["report"]["complete_links"] == (changed != "inputs/results.json")
    diff = checked["json_diff"]
    if changed == "evidence.json":
        assert diff == {
            "total": 1,
            "changes": [{"path": "/claims/0/index", "saved": True, "recomputed": 1}],
        }
        assert cli.main(["verify-bundle", str(altered), "--max-differences", "0"]) == 1
        assert "JSON differences (0 of 1)" in capsys.readouterr().out
    elif changed == "evidence.html":
        assert diff == {"total": 0, "changes": []}
    else:
        assert {"path": "/claims/0/evidence/0/observed_value", "recomputed": 42} in diff["changes"]
        assert cli.main(["verify-bundle", str(altered)]) == 1
        assert (
            "Claim 1 · Evidence 1 · /claims/0/evidence/0/observed_value  (absent) → 42"
            in capsys.readouterr().out
        )


def test_compare_revisions_uses_recomputed_claims(tmp_path, capsys):
    before, after = tmp_path / "before.zip", tmp_path / "after.zip"
    for archive, manuscript in ((before, "paper_content.json"), (after, "reviewed_paper.json")):
        source = EXAMPLE / "results" / manuscript
        assert cli.main(["check-evidence", "-p", str(source), "--bundle", str(archive)]) == 0
    capsys.readouterr()
    args = ["compare-bundles", str(before), str(after)]
    assert cli.main([*args, "--json"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert (
        result["before"]
        == result["after"]
        == {
            "manuscript": "inputs/paper_content.json",
            "claim_count": 4,
            "complete_links": True,
            "reports_match": {"evidence.json": True, "evidence.html": True},
        }
    )
    diff = result["report_diff"]
    claims = result["claim_diff"]
    assert claims["total"] == 1 and claims["counts"]["unchanged"] == 3
    (edited,) = claims["changes"]
    assert (edited["kind"], edited["before_claim"], edited["after_claim"]) == ("edited", 3, 3)
    assert edited["field_diff"]["total"] == 7
    assert cli.main([*args, "--claims-only", "--max-differences", "1", "--json"]) == 0
    limited = json.loads(capsys.readouterr().out)
    assert limited["report_diff"] == {"total": 8, "changes": []}
    assert limited["claim_diff"]["changes"][0]["field_diff"]["changes"] == [
        {"path": "/status", "before": "source_review", "after": "source_supported"}
    ]
    assert diff["total"] == len(diff["changes"]) == 8
    assert {"path": "/review/0", "before": 3} in diff["changes"]
    assert cli.main(args) == 0
    assert (
        'Claim 3 · Evidence 4 · /claims/2/evidence/3/status  "source_review" → "source_supported"'
        in capsys.readouterr().out
    )
    assert cli.main([*args, "--fail-on-change", "--max-differences", "0", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["report_diff"] == {"total": 8, "changes": []}
    assert cli.main([*args, "--max-differences", "-1"]) == 1
    assert "zero or greater" in capsys.readouterr().err
    assert cli.main(["compare-bundles", str(after), str(before), "--json"]) == 0
    reverse = json.loads(capsys.readouterr().out)["report_diff"]
    assert reverse["total"] == diff["total"]
    assert {"path": "/review/0", "after": 3} in reverse["changes"]


def test_claim_summary_separates_moves_edits_and_shifted_positions():
    def claim(text, position, value):
        return {
            "text": text,
            "passage": "/abstract",
            "index": position,
            "evidence": [{"value": value}],
        }

    before = [claim(text, i, 1) for i, text in enumerate("ABCD", 1)]
    after = [
        claim(text, i, value)
        for i, (text, value) in enumerate(zip("XCAB", [0, True, 1, 2], strict=True), 1)
    ]
    result = compare_claims(before, after, 20)
    assert result["total"] == 4 and result["counts"]["unchanged"] == 1
    assert [(r["kind"], r["before_claim"], r["after_claim"]) for r in result["changes"]] == [
        ("added", None, 1),
        ("moved_and_edited", 3, 2),
        ("edited", 2, 4),
        ("removed", 4, None),
    ]
    assert result["changes"][1]["field_diff"]["changes"] == [
        {"path": "/evidence/0/value", "before": 1, "after": True}
    ]
    assert compare_claims(before, after, 0) == {**result, "changes": []}
    inserted = compare_claims(before, [after[0], *before], 1)
    assert inserted["total"] == 1 and inserted["counts"]["unchanged"] == 4
    removed = compare_claims(before, before[1:], 1)
    assert removed["total"] == 1 and removed["counts"]["unchanged"] == 3


def test_matching_repeated_or_rewritten_text_and_field_budget():
    a = {"text": "Shared", "passage": "/a", "value": None}
    b = {**a, "passage": "/b"}
    c = {**a, "text": "Unique"}
    after = [b, {**a, "value": 1}, {**a, "value": 2}, {**c, "passage": "/c"}]
    diff = compare_claims([a, a, b, c], after, 2)
    assert diff["total"] == 4
    assert [r["kind"] for r in diff["changes"]] == ["moved", "edited"]
    full = compare_claims([a, a, b, c], after, 10)
    assert [r["before_claim"] for r in full["changes"]] == [3, 1, 2, 4]
    assert full["changes"][-1]["field_diff"]["changes"] == [
        {"path": "/passage", "before": "/a", "after": "/c"}
    ]
    # Two changed claims share a global field budget. Each keeps its exact total.
    edits = compare_claims([a, b], [{**a, "value": False, "extra": None}, {**b, "value": 3}], 2)
    assert [r["field_diff"]["total"] for r in edits["changes"]] == [2, 1]
    assert edits["changes"][1]["field_diff"]["changes"] == []
    rewrite = compare_claims([a], [{**a, "text": "Reworded"}], 2)
    assert [r["kind"] for r in rewrite["changes"]] == ["added", "removed"]
    odd = {**c, "text": {"invalid": True}, "passage": ["invalid"]}
    assert compare_claims([odd], [odd], 0)["total"] == 0


@pytest.mark.parametrize("side", ["before", "after"])
def test_compare_revisions_identifies_stale_or_invalid_side(side, tmp_path, capsys):
    original, changed = tmp_path / "original.zip", tmp_path / "changed.zip"
    source = EXAMPLE / "results" / "paper_content.json"
    assert cli.main(["check-evidence", "-p", str(source), "--bundle", str(original)]) == 0
    capsys.readouterr()
    with ZipFile(original) as src, ZipFile(changed, "w") as dst:
        for name in src.namelist():
            dst.writestr(name, b"unreadable report" if name == "evidence.json" else src.read(name))
    paths = (changed, original) if side == "before" else (original, changed)
    args = ["compare-bundles", *map(str, paths)]
    assert cli.main([*args, "--json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["report_diff"] == {"total": 0, "changes": []}
    assert result[side]["reports_match"] == {"evidence.json": False, "evidence.html": True}
    assert cli.main([*args, "--claims-only", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["claim_diff"]["total"] == 0
    with ZipFile(changed, "a") as dst:
        dst.writestr("extra.txt", b" " * 1024**2)
    assert cli.main([*args, "--max-mib", "1"]) == 1
    message = capsys.readouterr().err
    assert f"{side.capitalize()} ZIP" in message and "exceeds 1 MiB" in message
    changed.write_bytes(b"invalid ZIP")
    assert cli.main(args) == 1
    message = capsys.readouterr().err
    assert f"{side.capitalize()} ZIP" in message and str(changed) in message


def test_json_diff_preserves_types_paths_and_missing_sides():
    before = {"a/b~c": [False, None, 5], "deleted": None, "same": 3.0}
    after = {"a/b~c": [0, None], "inserted": None, "same": 3}
    expected = [
        {"path": "/a~1b~0c/0", "saved": False, "recomputed": 0},
        {"path": "/a~1b~0c/2", "saved": 5},
        {"path": "/inserted", "recomputed": None},
        {"path": "/deleted", "saved": None},
    ]
    raw = json.dumps(before).encode()
    assert compare_saved_report(raw, after, 10) == {"total": 4, "changes": expected}
    assert compare_saved_report(raw, after, 1) == {"total": 4, "changes": expected[:1]}
    assert difference_row(expected[2]) == {
        "Location": "/inserted",
        "Saved": "(absent)",
        "Recomputed": "null",
    }


def test_json_diff_handles_unreadable_report_and_whole_document_change():
    invalid = compare_saved_report(b"incomplete JSON", {"claims": []}, 10)
    assert invalid["total"] is None and invalid["changes"] == []
    assert "evidence.json" in invalid["error"]
    changed = compare_saved_report(b"null", {"claims": []}, 10)
    assert changed == {
        "total": 1,
        "changes": [{"path": "", "saved": None, "recomputed": {"claims": []}}],
    }
    assert difference_row(changed["changes"][0])["Location"] == "(report root)"


def test_verify_bundle_rejects_incomplete_and_unreadable_inputs(tmp_path, capsys):
    path = tmp_path / "partial.zip"
    path.write_bytes(b"unfinished download")
    assert cli.main(["verify-bundle", str(path)]) == 1
    assert "Could not read evidence ZIP" in capsys.readouterr().err
    with ZipFile(path, "w") as z:
        z.writestr("manifest.json", '{"version":1,"manuscript":"inputs/paper_content.json"}')
    assert cli.main(["verify-bundle", str(path)]) == 1
    assert "inputs/paper_content.json" in capsys.readouterr().err


def test_verify_bundle_size_limit_is_configurable(tmp_path, capsys):
    source = EXAMPLE / "results" / "reviewed_paper.json"
    target = tmp_path / "review.zip"
    assert cli.main(["check-evidence", "-p", str(source), "--bundle", str(target)]) == 0
    capsys.readouterr()
    with ZipFile(target, "a") as archive:
        archive.writestr("notes.txt", b" " * (1024 * 1024))
    assert cli.main(["verify-bundle", str(target), "--max-mib", "1"]) == 1
    assert "exceeds 1 MiB" in capsys.readouterr().err
    assert cli.main(["verify-bundle", str(target), "--max-mib", "2", "--strict"]) == 0
    assert "evidence.html: matches" in capsys.readouterr().out


@pytest.mark.parametrize(
    "name", ["missing.json", "../outside.json", "linked.json", "CON/result.json", "A.json"]
)
def test_failure_to_bundle_preserves_previous_output(name, tmp_path, capsys):
    directory = tmp_path / "paper"
    directory.mkdir()
    (tmp_path / "outside.json").write_text("{}")
    if name == "linked.json":
        try:
            (directory / name).symlink_to(tmp_path / "outside.json")
        except OSError as error:
            if getattr(error, "winerror", None) == 1314:
                pytest.skip("Creating symlinks requires Windows Developer Mode or a privilege")
            raise
    if name == "CON/result.json" and sys.platform != "win32":
        (directory / "CON").mkdir()
        (directory / name).write_text("{}")
    (directory / "A.json").write_text("{}")
    (directory / "a.json").write_text("{}")
    links = [{"artifact": path, "pointer": "/x", "value": 1} for path in (name, "a.json")]
    source = directory / "paper.json"
    source.write_text(json.dumps({"claims": [{"evidence": links}]}))
    target = directory / "previous.zip"
    target.write_bytes(b"previous export")
    assert cli.main(["check-evidence", "-p", str(source), "--bundle", str(target)]) == 1
    assert "Error:" in capsys.readouterr().err and target.read_bytes() == b"previous export"


def test_saved_nile_review_covers_the_current_reproducible_manuscript():
    results = EXAMPLE / "results"
    paper = json.loads((results / "reviewed_paper.json").read_text(encoding="utf-8"))
    report = review_claims(paper, results)
    assert report["complete_links"] and report["review"] == []
    assert [claim["status"] for claim in report["claims"]] == [
        "matched",
        "matched",
        "source_supported",
        "matched",
    ]
    sources = [link for link in paper["claims"][2]["evidence"] if "url" in link]
    assert len(sources) == 2
    for source in sources:
        record = source.pop("source_review")
        assert record["reviewer"] == "OpenAI Codex (AI source review)"
    assert paper == json.loads((results / "paper_content.json").read_text(encoding="utf-8"))


def test_saved_run_bundle_keeps_its_source_assessments(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("PAPERFACTORY_RUNS_DIR", str(tmp_path / "runs"))
    assert cli.main(["new", "-t", "Nile", "-j", "jweia", "--json"]) == 0
    run = json.loads(capsys.readouterr().out)
    results = EXAMPLE / "results"
    source = results / "reviewed_paper.json"
    for _ in range(4):  # advance the saved run to paper_writing
        assert cli.main(["step", "complete", "-r", run["run_id"]]) == 0
    assert cli.main(["step", "save", "-r", run["run_id"], "--paper", str(source)]) == 0
    (Path(run["output_dir"]) / "results.json").write_bytes((results / "results.json").read_bytes())
    target = tmp_path / "review.zip"
    capsys.readouterr()
    assert (
        cli.main(
            ["check-evidence", "-r", run["run_id"], "--bundle", str(target), "--json", "--strict"]
        )
        == 0
    )
    report = json.loads(capsys.readouterr().out)
    with ZipFile(target) as archive:
        assert json.loads(archive.read("inputs/paper_content.json")) == json.loads(
            source.read_bytes()
        )
        assert json.loads(archive.read("evidence.json")) == report
    assert report["claims"][2]["status"] == "source_supported" and report["review"] == []


def test_source_review_round_trip_and_partial_disagreement(tmp_path, capsys):
    directory = EXAMPLE / "results"
    path = tmp_path / "paper.json"
    path.write_bytes((directory / "paper_content.json").read_bytes())
    (tmp_path / "results.json").write_bytes((directory / "results.json").read_bytes())
    original = path.read_bytes()
    args = [
        "record-source-review",
        "-p",
        str(path),
        "--claim",
        "3",
        "--reviewer",
        "Test reader",
        "--note",
        "Comparison of the quoted passage with the claim.",
    ]
    assert cli.main([*args, "--evidence", "3", "--decision", "supports"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert path.read_bytes() == original
    partial = review_claims(first, tmp_path)
    assert partial["review"] == [3]
    assert [link["status"] for link in partial["claims"][2]["evidence"]][-2:] == [
        "source_supported",
        "source_review",
    ]
    record_source_review(first, 3, 4, "needs_revision", "Second reader", "Recheck <Table 1>.")
    path.write_text(json.dumps(first))
    assert cli.main(["check-evidence", "-p", str(path), "--html", "--strict"]) == 1
    doc = html.fromstring(capsys.readouterr().out)
    assert doc.xpath("//article[3]/@class") == ["needs_attention"]
    assert len(doc.xpath("//article[3]//a")) == 2
    assert "Second reader" in doc.text_content() and "Recheck <Table 1>." in doc.text_content()
    assert cli.main([*args, "--evidence", "4", "--decision", "supports"]) == 0
    both = json.loads(capsys.readouterr().out)
    result = review_claims(both, tmp_path)
    assert result["complete_links"] and result["review"] == []
    assert result["claims"][2]["status"] == "source_supported"
    both["claims"][2]["evidence"][0]["value"] = 0
    result = review_claims(both, tmp_path)
    assert result["claims"][2]["status"] == "needs_attention" and not result["complete_links"]


@pytest.mark.parametrize(
    "changed", ["title", "text", "passage", "passage_text", "url", "locator", "quote"]
)
def test_changed_source_or_passage_requires_fresh_review(changed):
    directory = EXAMPLE / "results"
    paper = json.loads((directory / "paper_content.json").read_text())
    record_source_review(paper, 3, 3, "supports", "Test reader", "Matches the description.")
    claim = paper["claims"][2]
    link = claim["evidence"][2]
    if changed == "passage_text":
        paper["sections"][2]["content"] += " A new qualification."
    elif changed == "passage":
        paper["abstract"] = paper["sections"][2]["content"]
        claim["passage"] = "/abstract"
    elif changed == "text":
        claim["text"] = claim["text"].split(". ")[0] + "."
    elif changed == "title":
        paper["title"] += " (revised)"
    else:
        link[changed] += "2"
    result = review_claims(paper, directory)
    checked = result["claims"][2]["evidence"][2]
    assert result["review"] == [3] and checked["status"] == "source_review"
    assert ("claim" if changed == "text" else changed) in checked["review_changes"]
    assert (
        checked["review_state"] == "outdated"
        and checked["source_review"]["reviewer"] == "Test reader"
    )


def test_malformed_or_unrecorded_review_cannot_confirm_source():
    directory = EXAMPLE / "results"
    paper = json.loads((directory / "paper_content.json").read_text())
    link = paper["claims"][2]["evidence"][2]
    link.update({"status": "source_supported", "review_state": "current"})
    checked = review_claims(paper, directory)["claims"][2]["evidence"][2]
    assert "review_state" not in checked and checked["status"] == "source_review"
    link["source_review"] = {"decision": "supports"}
    result = review_claims(paper, directory)
    assert not result["complete_links"] and result["claims"][2]["status"] == "needs_attention"
    assert result["claims"][2]["evidence"][2]["review_state"] == "invalid"
    with pytest.raises(ValueError, match="missing source review field: note"):
        record_source_review(paper, 3, 3, "supports", "Reader", "  ")
    with pytest.raises(ValueError, match="external source"):
        record_source_review(paper, 3, 1, "supports", "Reader", "test")


@pytest.mark.parametrize("demo", ["demo_tpu_ml", "demo_seismic_dl"])
def test_manuscript_highlights_against_computed_results(demo):
    directory = EXAMPLE.parent / demo / "paper"
    paper = json.loads((directory / "paper_content.json").read_text(encoding="utf-8"))
    results = json.loads((directory / "analysis_results.json").read_text(encoding="utf-8"))
    report = review_claims(paper, directory)
    assert report["complete_links"] and not report["review"]
    assert [c["status"] for c in report["claims"]] == ["matched"] * 3
    highlights = paper["highlights"]
    if demo == "demo_tpu_ml":
        gain = 100 * (1 - results["best_rmse"] / results["gaussian_rmse"])
        assert results["gaussian_rmse_reduction_percent"] == pytest.approx(gain)
        assert f"{results['best_model']} cuts RMSE by {gain:.0f}%" in highlights[2]
        assert f"{results['signal_r2']:.3f}" in highlights[3]
        assert f"{results['spatial_r2']:.3f}" in highlights[3]
    else:
        importance = results["permutation_importance"]
        top = max(importance, key=importance.get)
        assert top == results["most_informative_input"] and top in highlights[4]
        assert f"{results['best_model']} reaches {results['best_accuracy']:.1%}" in highlights[2]
        assert f"{results['baseline_accuracy']:.1%}" in highlights[2]


@pytest.mark.parametrize("journal", available_journal_keys())
def test_each_blocker_has_provenance(journal):
    quality = check_paper({}, journal)
    checks = {c["name"]: c for c in quality["checks"]}
    assert checks["body_word_count"]["rule_source"]["kind"] == "PaperFactory rule"
    assert checks["figure_count"]["source"] == "captions"
    assert checks["figure_count"]["rule_source"]["kind"] == "PaperFactory rule"
    assert all(c["rule_source"]["url"].startswith("https://") for c in checks.values())
    if journal == "jweia":
        assert checks["data_availability"]["rule_source"]["open_question"]
        assert checks["highlights"]["rule_source"]["checked_on"] == "2026-12-02"
    for item in submission_checklist({}, journal, quality=quality)["items"]:
        assert item["rule_source"]["url"], item["description"]


def test_examples_and_missing_links(tmp_path, monkeypatch, capsys):
    subprocess.run(
        [sys.executable, str(EXAMPLE / "reproduce.py"), "--out", str(tmp_path)], check=True
    )
    with (tmp_path / "table_1.csv").open() as f:
        scores = list(csv.DictReader(f))
    assert [r["baseline"] for r in scores] == ["training_mean", "persistence"]
    assert [float(r["MAE_km3"]) for r in scores] == pytest.approx(
        [10.801250, 13.0], abs=1e-6, rel=0
    )
    assert [float(r["RMSE_km3"]) for r in scores] == pytest.approx(
        [13.331321, 15.308560], abs=1e-6, rel=0
    )
    assert (tmp_path / "figure_1.png").read_bytes().startswith(b"\x89PNG")
    path = tmp_path / "paper_content.json"
    monkeypatch.chdir(EXAMPLE)
    assert cli.main(["check-evidence", "-p", str(path), "--json", "--strict"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert [c["status"] for c in report["claims"]] == [
        "matched",
        "matched",
        "source_review",
        "matched",
    ]
    assert report["review"] == [3]
    assert [link["status"] for link in report["claims"][2]["evidence"]] == [
        "matched",
        "matched",
        "source_review",
        "source_review",
    ]
    paper = json.loads(path.read_text())
    paper["claims"][0]["evidence"][0]["value"] = -1
    paper["claims"][1]["evidence"] = []
    paper["claims"][2]["text"] = "Changed manuscript wording."
    path.write_text(json.dumps(paper))
    assert cli.main(["check-evidence", "-p", str(path), "--json", "--strict"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["review"] == [1, 2, 3]
    assert [c["status"] for c in report["claims"]] == ["needs_attention"] * 3 + ["matched"]
    assert "Missing supporting evidence" in report["claims"][1]["issues"]
    assert (tmp_path / "annual_forecasts.csv").read_bytes() == (
        EXAMPLE / "results" / "annual_forecasts.csv"
    ).read_bytes()


def test_nile_annual_forecasts_against_source_observations():
    with (EXAMPLE / "nile.csv").open(newline="", encoding="utf-8") as stream:
        observed = {int(r["year"]): Decimal(r["volume"]) / 10 for r in csv.DictReader(stream)}
    fixed = sum(observed[y] for y in range(1871, 1951)) / 80
    with (EXAMPLE / "results" / "annual_forecasts.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert [int(r["year"]) for r in rows] == list(range(1951, 1971))
    counts = {"training_mean": 0, "persistence": 0, "tie": 0}
    for row in rows:
        year = int(row["year"])
        actual, previous = observed[year], observed[year - 1]
        assert Decimal(row["observed_km3"]) == actual
        assert Decimal(row["training_mean_km3"]) == fixed
        assert Decimal(row["persistence_km3"]) == previous
        fixed_error, previous_error = abs(actual - fixed), abs(actual - previous)
        assert Decimal(row["training_mean_abs_error_km3"]) == fixed_error
        assert Decimal(row["persistence_abs_error_km3"]) == previous_error
        closer = row["closer_forecast"]
        errors = {"training_mean": fixed_error, "persistence": previous_error}
        assert closer == ("tie" if fixed_error == previous_error else min(errors, key=errors.get))
        counts[closer] += 1
    results = json.loads((EXAMPLE / "results" / "results.json").read_text(encoding="utf-8"))
    assert results["closer_years"] == counts == {"training_mean": 12, "persistence": 8, "tie": 0}


@pytest.mark.parametrize(
    "link",
    [
        {"artifact": "../another.json", "pointer": "/x", "value": 1},
        {"artifact": "absent.json", "pointer": "/x", "value": 1},
        {"url": "https://example.org/article", "locator": ""},
        {"url": 10, "locator": "Table 1"},
        {"url": "https://example.org/article", "locator": "Table 1", "quote": " "},
    ],
)
def test_invalid_support_is_reviewable(link, tmp_path):
    claim = {"text": "Measurement.", "passage": "/abstract", "evidence": [link]}
    result = review_claims({"abstract": "Measurement.", "claims": [claim]}, tmp_path)
    assert result["review"] == [1] and not result["complete_links"]


def test_nested_artifact_values_preserve_json_types(tmp_path):
    (tmp_path / "metrics.json").write_text('{"scores": {"folds": [0.8, 1]}}')
    link = {"artifact": "metrics.json", "pointer": "/scores", "value": {"folds": [0.8, 1.0]}}
    claim = {"text": "Model scores.", "passage": "/abstract", "evidence": [link]}
    paper = {"abstract": "Model scores.", "claims": [claim]}
    assert review_claims(paper, tmp_path)["complete_links"]
    link["value"]["folds"][-1] = True
    assert review_claims(paper, tmp_path)["review"] == [1]


def test_strict_html_report_preserves_values_and_source_context(tmp_path, capsys):
    phrase = "유량 < 기준값 & 측정값"
    paper = {
        "title": "<em>Flow & volume</em>",
        "abstract": phrase,
        "claims": [
            {
                "text": phrase,
                "passage": "/abstract",
                "evidence": [
                    {"artifact": "scores.json", "pointer": "/score", "value": 0},
                    {
                        "url": "https://example.org/nile?a=1&b=2",
                        "locator": "Table 2",
                        "quote": phrase,
                    },
                    {"url": "local-file", "locator": "Unavailable"},
                ],
            }
        ],
    }
    actual = {"series": list(range(20)), "note": "<em>flow</em>"}
    (tmp_path / "scores.json").write_text(json.dumps({"score": actual}))
    path = tmp_path / "paper.json"
    path.write_text(json.dumps(paper))
    assert cli.main(["check-evidence", "-p", str(path), "--strict", "--html"]) == 1
    document = html.fromstring(capsys.readouterr().out)
    assert document.xpath("string(//h1)") == paper["title"]
    assert document.xpath("string(//article/h2)") == phrase
    assert document.xpath("string(//article/@class)") == "needs_attention"
    assert [json.loads(s) for s in document.xpath("//pre/text()")] == [0, actual]
    assert document.xpath("//a/@href") == [paper["claims"][0]["evidence"][1]["url"]]
    assert document.xpath("string(//blockquote)") == phrase
    assert "Table 2" in document.text_content()
    assert "expected a public source URL" in document.text_content()
    assert not document.xpath("//em")


@pytest.mark.parametrize(
    "claims, message", [([], "No registered claims."), (False, "claims must be a list")]
)
def test_html_report_for_empty_or_invalid_claims(tmp_path, capsys, claims, message):
    path = tmp_path / "paper.json"
    path.write_text(json.dumps({"claims": claims}))
    assert cli.main(["check-evidence", "-p", str(path), "--html", "--strict"]) == 1
    document = html.fromstring(capsys.readouterr().out)
    assert message in document.text_content()
    assert not document.xpath("//fieldset | //article")


def test_finalize_links_evidence_from_separate_report_folder(tmp_path, capsys):
    result_dir = EXAMPLE / "results"
    code = cli.main(
        [
            "finalize",
            "-p",
            str(result_dir / "paper_content.json"),
            "-j",
            "eng_structures",
            "-o",
            str(tmp_path),
            "--no-export",
        ]
    )
    assert code == 1  # The short reproducibility note is not a submission manuscript.
    report = json.loads((tmp_path / "submission_report.json").read_text())
    evidence = report["claim_evidence"]
    figure_check = next(c for c in report["quality"]["checks"] if c["name"] == "figure_files")
    assert figure_check["passed"] and figure_check["value"] == 1
    assert report["blocking"] == [item["message"] for item in report["blocking_details"]]
    assert all(item["rule_source"]["url"] for item in report["blocking_details"])
    assert evidence["review"] == [3]
    assert (tmp_path / evidence["artifact_directory"]).resolve() == result_dir
    md = (tmp_path / "submission_report.md").read_text()
    assert "Open result" in md and "DESCRLONG" in md and "[PaperFactory rule]" in md
    assert "There is an apparent changepoint near 1898." in md
