"""tst-03: the CLI flags do what CLAUDE.md promises, each with a positive and a negative case.

``--strict`` turns a gate into the exit code (0 on a passing paper, 1 on a failing one),
``--json`` has a fixed shape, ``-r RUN_ID`` takes the run's paper, figures and journal,
``-f`` accepts paths / comma lists / globs / folders and overrides the defaults,
``convert-refs`` / ``reformat`` honour their target, ``step complete`` rejects outputs
of another step, and failures are ``Error: ...`` lines, never tracebacks.
"""

from __future__ import annotations

import json
import os

import pytest
from _paper_fixtures import journal_references, passing_paper

import cli
from pipeline import PaperPipeline
from utils.citation_converter import convert_style, format_references
from utils.submission_utils import reformat_paper


def run(capsys, *argv):
    code = cli.main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return str(path)


def check_of(result, name):
    return next(c for c in result["checks"] if c["name"] == name)


def mock_crossref(monkeypatch, status="verified"):
    def verify(refs, *, online):
        return {
            "results": [{"index": i, "status": status} for i in range(1, len(refs) + 1)],
            "counts": {status: len(refs)},
            "ok": status == "verified",
        }

    monkeypatch.setattr("utils.reference_verifier.verify_references", verify)


@pytest.fixture
def good_path(tmp_path):
    return write(tmp_path / "good.json", passing_paper("eng_structures"))


@pytest.fixture
def bad_path(tmp_path):
    """Fails exactly one critical gate (the generative-AI declaration)."""
    return write(tmp_path / "bad.json", passing_paper("eng_structures", ai_declaration=""))


# ── --strict exit codes ──────────────────────────────────────────────────────


class TestStrict:
    def test_check(self, capsys, good_path, bad_path, figs):
        f = ["-f", *figs[:7]]
        assert run(capsys, "check", "-p", good_path, "-j", "eng_structures", *f, "--strict")[0] == 0
        assert run(capsys, "check", "-p", bad_path, "-j", "eng_structures", *f, "--strict")[0] == 1
        # Without --strict a failing paper is reported, not an error.
        code, out, _ = run(capsys, "check", "-p", bad_path, "-j", "eng_structures", *f)
        assert code == 0 and "FAIL" in out

    def test_checklist(self, capsys, good_path, bad_path, figs, monkeypatch):
        mock_crossref(monkeypatch)
        args = ["-j", "eng_structures", "-f", *figs[:7], "--online", "--strict"]
        assert run(capsys, "checklist", "-p", good_path, *args)[0] == 0
        code, out, _ = run(capsys, "checklist", "-p", bad_path, *args)
        assert code == 1 and "Ready to submit: NO" in out
        # Offline, references are not verified: not ready, so --strict fails ...
        offline = ["-j", "eng_structures", "-f", *figs[:7]]
        assert run(capsys, "checklist", "-p", good_path, *offline, "--strict")[0] == 1
        # ... and without --strict it never fails.
        assert run(capsys, "checklist", "-p", bad_path, *offline)[0] == 0

    def test_validate_refs_errors_fail_warnings_do_not(self, capsys, tmp_path):
        numbered = journal_references("eng_structures", 3)
        asce = journal_references("asce_jse", 3)
        # ASCE (non-Elsevier): wrong entry format is an error.
        path = write(tmp_path / "n.json", {"references": numbered})
        code, out, _ = run(capsys, "validate-refs", "-p", path, "-j", "asce_jse", "--json")
        data = json.loads(out)
        assert code == 0 and data["errors"] > 0
        assert {i["code"] for i in data["issues"]} >= {"format"}
        assert run(capsys, "validate-refs", "-p", path, "-j", "asce_jse", "--strict")[0] == 1
        # --no-style skips the format checks entirely.
        code, _, _ = run(
            capsys, "validate-refs", "-p", path, "-j", "asce_jse", "--strict", "--no-style"
        )
        assert code == 0
        # Correctly formatted ASCE entries pass --strict.
        ok = write(tmp_path / "a.json", {"references": asce})
        code, out, _ = run(capsys, "validate-refs", "-p", ok, "-j", "asce_jse", "--strict")
        assert code == 0 and "No issues found" in out
        # Elsevier accepts any style at submission: format deviations are warnings.
        code, out, _ = run(capsys, "validate-refs", "-p", ok, "-j", "jweia", "--json")
        data = json.loads(out)
        assert data["errors"] == 0 and data["warnings"] == 3
        assert run(capsys, "validate-refs", "-p", ok, "-j", "jweia", "--strict")[0] == 0

    def test_export_strict_refuses_placeholders(self, capsys, tmp_path, figs):
        paper = passing_paper()
        paper["sections"][0]["content"] += " [FILL in the gap]"
        path = write(tmp_path / "p.json", paper)
        out = tmp_path / "out"
        args = ["-p", path, "-j", "eng_structures", "-f", *figs[:7], "-o", out]
        code, _, err = run(capsys, "export", *args, "--strict")
        assert code == 1 and "Export refused" in err and not out.exists()
        code, _, err = run(capsys, "export", *args)
        assert code == 0 and "placeholders" in err and any(out.glob("*.docx"))


# ── --json shapes ────────────────────────────────────────────────────────────


class TestJsonShapes:
    def test_check(self, capsys, good_path, figs):
        code, out, _ = run(
            capsys, "check", "-p", good_path, "-j", "eng_structures", "-f", *figs[:7], "--json"
        )
        data = json.loads(out)
        assert code == 0
        assert {"passed", "score", "checks", "summary", "journal", "critical_failures"} <= set(data)
        assert data["passed"] is True and data["critical_failures"] == []
        assert data["journal"] == "Engineering Structures"
        for check in data["checks"]:
            assert {"name", "passed", "severity", "message"} <= set(check)
            assert check["severity"] in ("critical", "warning", "info")

    def test_checklist(self, capsys, good_path, figs):
        code, out, _ = run(
            capsys, "checklist", "-p", good_path, "-j", "eng_structures", "-f", *figs[:7], "--json"
        )
        data = json.loads(out)
        assert code == 0 and data["checks_passed"] is True and data["ready"] is False
        assert data["reference_verification"] == "not_run"
        assert all({"description", "passed", "required"} <= set(i) for i in data["items"])

    def test_status_includes_progress_and_gate(self, capsys, tmp_path):
        code, out, _ = run(capsys, "new", "-t", "Topic", "-j", "jweia", "--json")
        state = json.loads(out)
        assert code == 0 and state["journal_key"] == "jweia" and os.path.isfile(state["state_path"])
        run_id = state["run_id"]
        code, out, _ = run(capsys, "status", "-r", run_id, "--json")
        status = json.loads(out)
        assert status["progress"] == 0.0 and status["current_step"] == "literature_review"
        assert status["gate_warnings"] and all(isinstance(w, str) for w in status["gate_warnings"])
        refs = write(tmp_path / "r.json", journal_references("jweia", 15))
        run(capsys, "step", "complete", "-r", run_id, "--references", refs)
        status = json.loads(run(capsys, "status", "-r", run_id, "--json")[1])
        assert status["progress"] == 0.2 and status["current_step"] == "research_design"
        assert status["steps_completed"] == ["literature_review"]

    def test_journals(self, capsys):
        data = json.loads(run(capsys, "journals", "--json")[1])
        assert len(data) == 18
        jcsr = next(j for j in data if j["key"] == "steel_comp_struct")
        assert jcsr["name"] == "Journal of Constructional Steel Research"
        assert jcsr["highlights_required"] is True and jcsr["abstract_word_limit"] == 250


# ── -r RUN_ID takes the run's paper, figures and journal ─────────────────────


class TestRunId:
    @pytest.fixture
    def run_id(self, figs):
        pipeline = PaperPipeline("Wind pressure ML", "eng_structures")
        pipeline.complete_step(references=journal_references("eng_structures", 15))
        pipeline.complete_step(research_design={"title": "x"})
        pipeline.complete_step(code_outputs={"ok": True}, figure_paths=list(figs[:7]))
        pipeline.complete_step(analysis_results={"r2": 0.9})
        paper = passing_paper("eng_structures", title="Run Stored Title for Wind Roof Pressure")
        pipeline.update_outputs(paper_content=paper)
        return pipeline.state.run_id

    def test_check_uses_run_paper_journal_and_figures(self, capsys, run_id):
        code, out, _ = run(capsys, "check", "-r", run_id, "--json", "--strict")
        data = json.loads(out)
        assert code == 0 and data["journal"] == "Engineering Structures"
        count = check_of(data, "figure_count")
        assert count["value"] == 7 and count["source"] == "files"
        assert check_of(data, "title")["value"] == len("Run Stored Title for Wind Roof Pressure")

    def test_explicit_journal_and_figures_override_the_run(self, capsys, run_id, figs):
        data = json.loads(run(capsys, "check", "-r", run_id, "-j", "asce_jse", "--json")[1])
        assert data["journal"] == "ASCE Journal of Structural Engineering"
        code, out, _ = run(capsys, "check", "-r", run_id, "-f", *figs[:3], "--json", "--strict")
        data = json.loads(out)
        assert code == 1 and check_of(data, "figure_count")["value"] == 3

    def test_export_writes_into_the_run_folder(self, capsys, run_id):
        code, out, _ = run(capsys, "export", "-r", run_id, "--format", "docx", "--json")
        docx = json.loads(out)["docx"]
        assert code == 0 and os.path.basename(os.path.dirname(docx)) == run_id
        assert (
            os.path.basename(docx) == "Run_Stored_Title_for_Wind_Roof_Pressure_eng_structures.docx"
        )

    def test_unknown_run_is_a_clean_error(self, capsys):
        code, _, err = run(capsys, "check", "-r", "run_does_not_exist")
        assert code == 1 and err.startswith("Error:") and "Traceback" not in err


# ── -f handling ──────────────────────────────────────────────────────────────


class TestFiguresFlag:
    def test_figure_count_follows_f(self, capsys, good_path, figs):
        def count(*f):
            out = run(capsys, "check", "-p", good_path, "-j", "eng_structures", *f, "--json")[1]
            return check_of(json.loads(out), "figure_count")

        assert count("-f", *figs[:7])["value"] == 7
        assert count("-f", *figs[:4])["value"] == 4
        assert count("-f", ",".join(figs[:5]))["value"] == 5
        assert count("-f", figs[0], ",".join(figs[1:3]))["value"] == 3
        folder = os.path.dirname(figs[0])
        assert count("-f", folder)["value"] == len(os.listdir(folder))
        assert count("-f", os.path.join(folder, "fig_[1-6].png"))["value"] == 6
        assert count()["source"] == "captions"

    def test_missing_files_fail_the_gate(self, capsys, good_path, figs, tmp_path):
        missing = str(tmp_path / "nope.png")
        code, out, err = run(
            capsys,
            "check",
            "-p",
            good_path,
            "-j",
            "eng_structures",
            "-f",
            *figs[:7],
            missing,
            "--json",
            "--strict",
        )
        data = json.loads(out)
        assert code == 1 and "figure_files" in data["critical_failures"]
        assert "not found" in err and missing in err
        glob_no_match = os.path.join(str(tmp_path), "none_*.png")
        data = json.loads(
            run(capsys, "check", "-p", good_path, "-j", "eng_structures", "-f", glob_no_match,
                "--json")[1]
        )  # fmt: skip
        assert check_of(data, "figure_count")["value"] == 0

    def test_f_overrides_paper_figures(self, capsys, tmp_path, figs):
        path = write(tmp_path / "p.json", passing_paper(figures=list(figs[:7])))
        data = json.loads(run(capsys, "check", "-p", path, "-j", "eng_structures", "--json")[1])
        assert check_of(data, "figure_count")["value"] == 7
        data = json.loads(
            run(capsys, "check", "-p", path, "-j", "eng_structures", "-f", figs[0], "--json")[1]
        )
        assert check_of(data, "figure_count")["value"] == 1


# ── convert-refs / reformat honour their target ──────────────────────────────


class TestConversion:
    @pytest.mark.parametrize("style", ["apa", "author_date", "numbered", "asce_jse", "jweia"])
    def test_convert_refs_matches_library(self, capsys, tmp_path, style):
        refs = journal_references("eng_structures", 5)
        path = write(tmp_path / "p.json", {"references": refs})
        code, out, _ = run(capsys, "convert-refs", "-p", path, "-s", style, "--json")
        assert code == 0
        assert json.loads(out) == convert_style(refs, style)
        if style == "asce_jse":
            assert json.loads(out) == format_references(refs, "asce_jse")
            assert json.loads(out) != refs

    def test_reformat_targets_the_requested_journal(self, capsys, tmp_path):
        paper = passing_paper("eng_structures")
        path = write(tmp_path / "p.json", paper)
        out_path = tmp_path / "new.json"
        code, _, _ = run(
            capsys, "reformat", "-p", path, "--from", "eng_structures", "--to", "jweia",
            "-o", out_path,
        )  # fmt: skip
        new = json.loads(out_path.read_text(encoding="utf-8"))
        assert code == 0
        assert new["_reformatted"]["to"] == "jweia"
        assert new["_reformatted"]["from"] == "eng_structures"
        assert new["references"] == reformat_paper(paper, "eng_structures", "jweia")["references"]
        # JWEIA is author-date: no "[n]" numbering, alphabetical, cited by name in the text.
        assert not any(r.lstrip().startswith("[") for r in new["references"])
        assert new["references"] == sorted(new["references"])
        assert "(Adams" in new["sections"][0]["content"]
        assert "[1]" not in new["sections"][0]["content"]

    def test_reformat_unknown_target_is_clean_error(self, capsys, good_path):
        code, _, err = run(capsys, "reformat", "-p", good_path, "--from", "eng_structures",
                           "--to", "jwiea")  # fmt: skip
        assert code == 1 and "Did you mean: jweia" in err and "Traceback" not in err


# ── step complete rejects another step's outputs ─────────────────────────────


class TestStepOutputs:
    def _new(self, capsys):
        return json.loads(run(capsys, "new", "-t", "T", "-j", "eng_structures", "--json")[1])[
            "run_id"
        ]

    def test_wrong_outputs_rejected_at_every_step(self, capsys, tmp_path, figs):
        run_id = self._new(capsys)
        refs = write(tmp_path / "r.json", journal_references("eng_structures", 15))
        design = write(tmp_path / "d.json", {"novelty": "N", "figures": list("abcdef"),
                                              "tables": list("abc")})  # fmt: skip
        wrong = {
            "literature_review": ["--design", design],
            "research_design": ["--references", refs],
            "code_execution": ["--design", design],
        }
        right = {
            "literature_review": ["--references", refs],
            "research_design": ["--design", design],
            "code_execution": ["--figures", ",".join(figs[:6])],
        }
        for step, args in wrong.items():
            code, _, err = run(capsys, "step", "complete", "-r", run_id, *args)
            assert code == 1 and "Allowed:" in err, step
            status = json.loads(run(capsys, "status", "-r", run_id, "--json")[1])
            assert status["current_step"] == step
            assert run(capsys, "step", "complete", "-r", run_id, *right[step])[0] == 0
        state = json.loads(run(capsys, "status", "-r", run_id, "--json")[1])
        assert state["current_step"] == "result_analysis"
        assert state["figure_paths"] == list(figs[:6])
        assert len(state["references"]) == 15

    def test_strict_figure_gate_counts_existing_files(self, capsys, tmp_path, figs):
        run_id = self._new(capsys)
        refs = write(tmp_path / "r.json", journal_references("eng_structures", 15))
        design = write(tmp_path / "d.json", {"novelty": "N", "figures": list("abcdef"),
                                              "tables": list("abc")})  # fmt: skip
        run(capsys, "step", "complete", "-r", run_id, "--references", refs, "--strict")
        run(capsys, "step", "complete", "-r", run_id, "--design", design, "--strict")
        fake = [str(tmp_path / f"fake_{i}.png") for i in range(6)]
        code, _, err = run(capsys, "step", "complete", "-r", run_id, "--figures", *fake,
                           "--strict")  # fmt: skip
        assert code == 1 and "NOT completed" in err
        code, _, err = run(capsys, "step", "complete", "-r", run_id, "--figures", *figs[:5],
                           "--strict")  # fmt: skip
        assert code == 1 and "NOT completed" in err
        assert json.loads(run(capsys, "status", "-r", run_id, "--json")[1])["figure_paths"] == []
        code, _, _ = run(capsys, "step", "complete", "-r", run_id, "--figures", *figs[:6],
                         "--strict")  # fmt: skip
        assert code == 0


# ── failures are clean errors ────────────────────────────────────────────────


class TestCleanErrors:
    def test_export_failure_is_an_error_line(self, capsys, tmp_path, good_path, figs):
        blocker = tmp_path / "afile"
        blocker.write_text("", encoding="utf-8")
        code, out, err = run(
            capsys, "export", "-p", good_path, "-j", "eng_structures", "-f", *figs[:7],
            "-o", blocker / "sub",
        )  # fmt: skip
        assert code == 1 and err.startswith("Error:") and "Traceback" not in err
        assert not out.strip()

    def test_generator_exception_becomes_error(self, capsys, good_path, figs, monkeypatch):
        def boom(*a, **k):
            raise ValueError("bad table")

        monkeypatch.setattr("utils.word_generator.generate_word", boom)
        code, _, err = run(capsys, "export", "-p", good_path, "-j", "eng_structures",
                           "-f", *figs[:7])  # fmt: skip
        assert code == 1 and "docx export failed: ValueError: bad table" in err
        assert "Traceback" not in err
