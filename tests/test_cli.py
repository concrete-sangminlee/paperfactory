"""End-to-end tests for the command-line interface (cli.py)."""

import datetime
import json
import os
import subprocess
import sys

import pytest

import cli

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = os.path.join(ROOT, "examples", "sample_paper.json")


def run(capsys, *argv):
    code = cli.main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


@pytest.fixture
def bad_json(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    return str(path)


class TestBasics:
    def test_no_command_prints_help(self, capsys):
        code, out, _ = run(capsys)
        assert code == 0
        assert "paperfactory" in out

    def test_version(self, capsys):
        with pytest.raises(SystemExit) as exc:
            cli.main(["--version"])
        assert exc.value.code == 0
        assert cli.__version__ in capsys.readouterr().out

    def test_all_commands_have_help(self, capsys):
        parser = cli.build_parser()
        sub = next(a for a in parser._actions if a.dest == "command")
        assert len(sub.choices) >= 18
        for name in sub.choices:
            with pytest.raises(SystemExit) as exc:
                cli.main([name, "--help"])
            assert exc.value.code == 0
        capsys.readouterr()


class TestJournals:
    def test_text(self, capsys):
        code, out, _ = run(capsys, "journals")
        assert code == 0
        assert "jweia" in out and "Journal of Constructional Steel Research" in out
        assert len(out.strip().splitlines()) == 15

    def test_json(self, capsys):
        code, out, _ = run(capsys, "journals", "--json")
        assert code == 0
        assert len(json.loads(out)) == 15


class TestPaperCommands:
    def test_check(self, capsys):
        code, out, _ = run(capsys, "check", "-p", SAMPLE, "-j", "jweia")
        assert code == 0
        assert "Quality Score" in out

    def test_check_strict_fails_short_paper(self, capsys):
        code, _, _ = run(capsys, "check", "-p", SAMPLE, "-j", "jweia", "--strict")
        assert code == 1

    def test_check_json(self, capsys):
        code, out, _ = run(capsys, "check", "-p", SAMPLE, "-j", "JWEIA", "--json")
        data = json.loads(out)
        assert code == 0 and "score" in data and "checks" in data

    def test_unknown_journal_is_clean_error(self, capsys):
        code, out, err = run(capsys, "check", "-p", SAMPLE, "-j", "jweai")
        assert code == 1
        assert "Did you mean: jweia" in err
        assert "Traceback" not in err

    def test_missing_file(self, capsys):
        code, _, err = run(capsys, "check", "-p", "nope.json", "-j", "jweia")
        assert code == 1 and "File not found" in err

    def test_invalid_json(self, capsys, bad_json):
        code, _, err = run(capsys, "review", "-p", bad_json, "-j", "jweia")
        assert code == 1 and "Invalid JSON" in err

    def test_non_object_json(self, capsys, tmp_path):
        path = tmp_path / "list.json"
        path.write_text("[1, 2]", encoding="utf-8")
        code, _, err = run(capsys, "analytics", "-p", str(path))
        assert code == 1 and "JSON object" in err

    def test_review(self, capsys):
        code, out, _ = run(capsys, "review", "-p", SAMPLE, "-j", "eng_structures")
        assert code == 0 and out.strip()

    def test_review_forwards_figures(self, capsys, tmp_path):
        # The sample paper lists 6 figure captions; passing only 2 figure files must be
        # reflected in the review, proving --figures reaches review_paper.
        figs = []
        for i in range(2):
            f = tmp_path / f"fig_{i}.png"
            f.write_bytes(b"\x89PNG\r\n\x1a\n")
            figs.append(str(f))
        code, out, _ = run(
            capsys, "review", "-p", SAMPLE, "-j", "jweia", "-f", ",".join(figs), "--json"
        )
        comments = [c["comment"] for c in json.loads(out)["comments"]]
        assert code == 0
        assert any(c.startswith("Figures: 2 (min: 6)") for c in comments)
        _, out2, _ = run(capsys, "review", "-p", SAMPLE, "-j", "jweia", "--json")
        assert not any("Figures: 2 " in c["comment"] for c in json.loads(out2)["comments"])

    def test_review_json(self, capsys):
        code, out, _ = run(capsys, "review", "-p", SAMPLE, "-j", "jweia", "--json")
        assert code == 0 and "decision" in json.loads(out)

    def test_checklist(self, capsys):
        code, out, _ = run(capsys, "checklist", "-p", SAMPLE, "-j", "jweia")
        assert code == 0 and "Ready to submit" in out

    def test_checklist_json(self, capsys):
        code, out, _ = run(capsys, "checklist", "-p", SAMPLE, "-j", "jweia", "--json")
        assert code == 0 and "ready" in json.loads(out)

    def test_cover_letter_to_file(self, capsys, tmp_path):
        out_file = tmp_path / "sub" / "letter.txt"
        code, out, _ = run(
            capsys, "cover-letter", "-p", SAMPLE, "-j", "jweia", "-e", "Prof. Kim", "-o", out_file
        )
        assert code == 0
        assert "Prof. Kim" in out_file.read_text(encoding="utf-8")

    def test_analytics_verbose(self, capsys):
        code, out, _ = run(capsys, "analytics", "-p", SAMPLE, "-v")
        assert code == 0 and "Section balance" in out

    def test_analytics_json(self, capsys):
        code, out, _ = run(capsys, "analytics", "-p", SAMPLE, "--json")
        assert code == 0 and "readability" in json.loads(out)

    def test_abstract_improve(self, capsys):
        code, out, _ = run(capsys, "abstract", "-p", SAMPLE)
        assert code == 0 and "Abstract score" in out

    def test_abstract_generate(self, capsys):
        code, out, _ = run(capsys, "abstract", "-p", SAMPLE, "-g", "-m", "120")
        assert code == 0 and "Generated abstract" in out

    def test_abstract_missing(self, capsys, tmp_path):
        path = tmp_path / "p.json"
        path.write_text(json.dumps({"title": "T", "sections": []}), encoding="utf-8")
        code, _, err = run(capsys, "abstract", "-p", str(path))
        assert code == 1 and "No abstract" in err

    def test_convert_refs(self, capsys):
        code, out, _ = run(capsys, "convert-refs", "-p", SAMPLE, "-s", "apa")
        assert code == 0 and out.strip()

    def test_validate_refs(self, capsys):
        code, out, _ = run(capsys, "validate-refs", "-p", SAMPLE, "-j", "jweia", "--json")
        data = json.loads(out)
        assert code == 0 and data["count"] > 0

    def test_validate_refs_strict_detects_duplicates(self, capsys, tmp_path):
        ref = "[1] A. Kim, Wind loads, J. Wind Eng. 1 (2023) 1-2. https://doi.org/10.1/x"
        path = tmp_path / "p.json"
        path.write_text(json.dumps({"references": [ref, ref]}), encoding="utf-8")
        code, out, _ = run(capsys, "validate-refs", "-p", str(path), "-j", "jweia", "--strict")
        assert code == 1 and "duplicate" in out

    def test_reformat(self, capsys, tmp_path):
        out_file = tmp_path / "re.json"
        code, _, _ = run(
            capsys, "reformat", "-p", SAMPLE, "--from", "jweia", "--to", "asce_jse", "-o", out_file
        )
        assert code == 0
        assert json.loads(out_file.read_text(encoding="utf-8"))["title"]


class TestExport:
    @pytest.mark.parametrize(
        "fmt,suffixes", [("docx", [".docx"]), ("latex", [".tex", ".bib"]), ("pdf", [".pdf"])]
    )
    def test_each_format(self, capsys, tmp_path, fmt, suffixes):
        code, out, _ = run(
            capsys, "export", "-p", SAMPLE, "-j", "jweia", "--format", fmt, "-o", str(tmp_path)
        )
        assert code == 0, out
        produced = {os.path.splitext(f)[1] for f in os.listdir(tmp_path)}
        for s in suffixes:
            assert s in produced

    def test_json_and_multiple_formats(self, capsys, tmp_path):
        code, out, _ = run(
            capsys,
            "export",
            "-p",
            SAMPLE,
            "-j",
            "eng_structures",
            "--format",
            "docx",
            "pdf",
            "docx",
            "-o",
            str(tmp_path),
            "--json",
        )
        data = json.loads(out)
        assert code == 0 and set(data) == {"docx", "pdf"}
        assert all(os.path.exists(p) for p in data.values())

    def test_missing_figure_warns(self, capsys, tmp_path):
        code, _, err = run(
            capsys, "export", "-p", SAMPLE, "-j", "jweia", "-f", "nope.png", "-o", str(tmp_path)
        )
        assert code == 0 and "not found" in err


class TestBib:
    def test_import_bib(self, capsys, tmp_path):
        bib = tmp_path / "r.bib"
        bib.write_text(
            "@article{kim2023,\n  author={Kim, A. and Lee, B.},\n  title={Wind loads},\n"
            "  journal={J. Wind Eng.},\n  year={2023},\n  volume={1},\n  pages={1--2}\n}\n",
            encoding="utf-8",
        )
        out_json = tmp_path / "refs.json"
        code, out, _ = run(capsys, "import-bib", "-b", str(bib), "-o", str(out_json))
        assert code == 0 and "Imported 1" in out
        assert len(json.loads(out_json.read_text(encoding="utf-8"))["references"]) == 1

    def test_import_bib_missing(self, capsys):
        code, _, err = run(capsys, "import-bib", "-b", "missing.bib")
        assert code == 1 and "File not found" in err


class TestTemplates:
    def test_list(self, capsys):
        code, out, _ = run(capsys, "templates")
        assert code == 0 and "ml_comparison" in out

    def test_generate(self, capsys, tmp_path):
        out_file = tmp_path / "s.json"
        code, _, _ = run(
            capsys, "templates", "-g", "ml_comparison", "-t", "Wind", "-j", "jweia", "-o", out_file
        )
        assert code == 0
        assert "sections" in json.loads(out_file.read_text(encoding="utf-8"))

    def test_unknown_template(self, capsys):
        code, _, err = run(capsys, "templates", "-g", "nope")
        assert code == 1 and "Unknown template" in err


class TestSources:
    def test_sources(self, capsys):
        code, out, _ = run(capsys, "sources", "-t", "wind pressure on low-rise buildings")
        assert code == 0 and "TPU" in out

    def test_sources_json(self, capsys):
        code, out, _ = run(capsys, "sources", "-t", "earthquake ground motion", "--json")
        assert code == 0 and isinstance(json.loads(out), list)

    def test_sources_new_fields(self, capsys):
        code, out, _ = run(capsys, "sources", "--field", "building_materials", "--json")
        keys = {s["key"] for s in json.loads(out)}
        assert code == 0 and "uci_concrete" in keys and "tpu" not in keys
        code, out, _ = run(capsys, "sources", "-t", "concrete compressive strength", "--json")
        data = json.loads(out)
        assert data[0]["key"] == "uci_concrete" and data[0]["license"] == "CC BY 4.0"
        code, out, _ = run(capsys, "sources", "-t", "building energy prediction", "-n", "1")
        assert code == 0 and "Building Data Genome" in out and "License:" in out

    def test_sources_all_and_list_fields(self, capsys):
        from utils.data_sources import SOURCES

        code, out, _ = run(capsys, "sources", "--all", "--json")
        assert code == 0 and len(json.loads(out)) == len(SOURCES)
        code, out, _ = run(capsys, "sources", "--list-fields", "--json")
        fields = {f["field"] for f in json.loads(out)}
        assert code == 0 and "structural_reliability" in fields

    def test_sources_unknown_field_and_no_match(self, capsys):
        code, _, err = run(capsys, "sources", "--field", "matrials")
        assert code == 1 and "building_materials" in err
        code, out, _ = run(capsys, "sources", "-t", "lateral earth pressure on retaining walls")
        assert code == 0 and "TPU" not in out and "zenodo.org" in out


class TestPipelineCommands:
    def test_lifecycle(self, capsys):
        code, out, _ = run(capsys, "new", "-t", "Wind pressure ML", "-j", "jweia")
        assert code == 0 and "Pipeline created" in out
        run_id = out.split("Pipeline created: ")[1].split()[0]

        code, out, _ = run(capsys, "status")
        assert code == 0 and run_id in out
        code, out, _ = run(capsys, "status", "-r", run_id, "--json")
        assert json.loads(out)["run_id"] == run_id
        code, out, _ = run(capsys, "resume", "-r", run_id)
        assert code == 0 and "literature" in out.lower()
        code, out, _ = run(capsys, "runs")
        assert code == 0 and run_id in out
        code, out, _ = run(capsys, "runs", "--json")
        assert json.loads(out)[0]["run_id"] == run_id

    def test_status_without_runs(self, capsys):
        code, _, err = run(capsys, "status")
        assert code == 1 and "No pipeline found" in err

    def test_resume_unknown(self, capsys):
        code, _, err = run(capsys, "resume", "-r", "run_missing")
        assert code == 1 and "not found" in err

    def test_new_invalid_journal(self, capsys):
        code, _, err = run(capsys, "new", "-t", "Topic", "-j", "bogus")
        assert code == 1 and "Guideline not found" in err

    def test_runs_empty(self, capsys):
        code, out, _ = run(capsys, "runs")
        assert code == 0 and "No pipeline runs" in out


class TestReferenceVerificationCommands:
    """verify-refs / ref-from-doi / check-citations with Crossref faked offline."""

    FIXTURES = os.path.join(ROOT, "tests", "fixtures", "crossref")
    BRE = "10.1016/j.enbuild.2017.11.045"

    @pytest.fixture(autouse=True)
    def _fake_crossref(self, monkeypatch):
        import urllib.parse

        import utils.reference_verifier as rv

        def fetch(url):
            if "/works/" in url and "query" not in url:
                doi = urllib.parse.unquote(url.split("/works/", 1)[1]).lower()
                path = os.path.join(self.FIXTURES, doi.replace("/", "_") + ".json")
                if os.path.exists(path):
                    with open(path, encoding="utf-8") as f:
                        return 200, json.load(f)
                return 404, None
            if "doi.org" in url:
                return 404, None
            return 200, {"status": "ok", "message": {"items": []}}

        monkeypatch.setattr(rv, "_default_fetch", fetch)

    def _paper(self, tmp_path, refs, text="Wind loads were studied [1]."):
        path = tmp_path / "p.json"
        paper = {"sections": [{"heading": "Introduction", "content": text}], "references": refs}
        path.write_text(json.dumps(paper), encoding="utf-8")
        return str(path)

    def _bre_ref(self):
        return (
            "[1] F. Bre, J.M. Gimenez, V.D. Fachinotti, Prediction of wind pressure "
            "coefficients on building surfaces using artificial neural networks, Energy Build. "
            f"158 (2018) 1429-1441. https://doi.org/{self.BRE}"
        )

    def test_verify_refs_verified(self, capsys, tmp_path):
        code, out, _ = run(capsys, "verify-refs", "-p", self._paper(tmp_path, [self._bre_ref()]))
        assert code == 0 and "[1] OK" in out and "verified: 1" in out

    def test_verify_refs_strict_fails_on_fabricated_doi(self, capsys, tmp_path):
        fake = "[1] A. Author, Invented study, J. Wind Eng. 1 (2099) 1-2. https://doi.org/10.1016/j.jweia.2099.999999"
        paper = self._paper(tmp_path, [self._bre_ref(), fake])
        code, out, _ = run(capsys, "verify-refs", "-p", paper, "--strict", "--json")
        data = json.loads(out)
        assert code == 1 and data["ok"] is False
        assert [r["status"] for r in data["results"]] == ["verified", "not_found"]

    def test_verify_refs_requires_references(self, capsys, tmp_path):
        code, _, err = run(capsys, "verify-refs", "-p", self._paper(tmp_path, []))
        assert code == 1 and "no references" in err

    def test_verify_refs_offline_skips(self, capsys, tmp_path):
        code, out, _ = run(
            capsys, "verify-refs", "-p", self._paper(tmp_path, [self._bre_ref()]), "--offline"
        )
        assert code == 0 and "SKIP" in out and "Offline mode" in out

    def test_ref_from_doi_formats_and_numbers(self, capsys):
        code, out, _ = run(capsys, "ref-from-doi", self.BRE, "-j", "eng_structures", "-n", "7")
        assert code == 0
        assert out.startswith("[7] ") and "artificial neural networks" in out
        assert f"https://doi.org/{self.BRE}" in out

    def test_ref_from_doi_unknown_doi_is_error(self, capsys):
        code, _, err = run(capsys, "ref-from-doi", "10.1016/j.jweia.2099.999999")
        assert code == 1 and "not registered" in err

    def test_check_with_verify_refs_flag(self, capsys, tmp_path):
        code, out, _ = run(
            capsys,
            "check",
            "-p",
            self._paper(tmp_path, [self._bre_ref()]),
            "-j",
            "jweia",
            "--verify-refs",
            "--json",
        )
        check = next(c for c in json.loads(out)["checks"] if c["name"] == "references_verified")
        assert code == 0 and check["passed"] is True

    def test_check_citations_reports_dangling_and_uncited(self, capsys, tmp_path):
        paper = self._paper(
            tmp_path,
            [self._bre_ref(), "[2] B. Other, Unused, J. 2 (2020) 1."],
            text="As shown in [1] and [5].",
        )
        code, out, _ = run(capsys, "check-citations", "-p", paper, "-j", "jweia", "--strict")
        assert code == 1
        assert "[5]" in out and "2" in out


# ── Hardening regressions ────────────────────────────────────────────────────

THIS_YEAR = datetime.date.today().year


def _write_json(path, value, encoding="utf-8"):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding=encoding)
    return str(path)


def _subprocess_cli(*args, encoding):
    """Run the CLI in a child process whose stdout uses *encoding* (a non-UTF-8 pipe)."""
    env = dict(os.environ, PYTHONIOENCODING=encoding)
    env.pop("PYTHONUTF8", None)
    return subprocess.run(
        [sys.executable, os.path.join(ROOT, "cli.py"), *args],
        capture_output=True,
        env=env,
        timeout=120,
    )


class TestNonUtf8Pipes:
    """cli-04: em dashes / Korean / Greek must not crash on cp949 or cp1252 pipes."""

    @pytest.mark.parametrize("encoding", ["cp949", "cp1252"])
    def test_checklist_and_korean_topic(self, encoding):
        proc = _subprocess_cli("checklist", "-p", SAMPLE, "-j", "jweia", encoding=encoding)
        assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
        assert "—" in proc.stdout.decode("utf-8")
        proc = _subprocess_cli("new", "-t", "풍압 예측 σ", "-j", "jweia", encoding=encoding)
        assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
        assert "풍압 예측 σ" in proc.stdout.decode("utf-8")


class TestInputRobustness:
    """cli-08 / cli-09: common input and I/O problems give 'Error: ...', never a traceback."""

    def test_bom_utf16_and_cp949_json_are_accepted(self, capsys, tmp_path):
        with open(SAMPLE, encoding="utf-8") as f:
            paper = json.load(f)
        for name, enc in (("bom", "utf-8-sig"), ("u16", "utf-16")):
            path = _write_json(tmp_path / f"{name}.json", paper, encoding=enc)
            code, out, err = run(capsys, "check", "-p", path, "-j", "jweia")
            assert code == 0 and "Quality Score" in out, (name, err)
        kr = _write_json(tmp_path / "kr.json", {"title": "풍압 예측", "sections": []}, "cp949")
        code, out, err = run(capsys, "analytics", "-p", kr, "--json")
        assert code == 0 and "CP949" in err

    def test_docx_is_a_clean_error(self, capsys, tmp_path):
        path = tmp_path / "paper.docx"
        path.write_bytes(b"PK\x03\x04" + b"\x00\xff" * 50)
        code, _, err = run(capsys, "check", "-p", path, "-j", "jweia")
        assert code == 1 and "not JSON" in err and "Traceback" not in err

    def test_null_references_are_empty(self, capsys, tmp_path):
        path = _write_json(tmp_path / "p.json", {"title": "T", "references": None})
        code, out, _ = run(capsys, "validate-refs", "-p", path, "-j", "jweia")
        assert code == 0 and "References: 0" in out
        code, _, _ = run(capsys, "convert-refs", "-p", path, "-s", "apa")
        assert code == 0

    def test_non_list_references_are_a_clean_error(self, capsys, tmp_path):
        path = _write_json(tmp_path / "p.json", {"references": 5})
        code, _, err = run(capsys, "validate-refs", "-p", path, "-j", "jweia")
        assert code == 1 and "must be a list" in err

    def test_unwritable_runs_dir_is_a_clean_error(self, capsys, tmp_path, monkeypatch):
        blocker = tmp_path / "afile"
        blocker.write_text("", encoding="utf-8")
        monkeypatch.setenv("PAPERFACTORY_RUNS_DIR", str(blocker / "runs"))
        code, _, err = run(capsys, "new", "-t", "T", "-j", "jweia")
        assert code == 1 and err.startswith("Error:") and "Traceback" not in err
        code, _, err = run(capsys, "--debug", "new", "-t", "T", "-j", "jweia")
        assert code == 1 and "Traceback" in err

    def test_output_under_a_file_is_a_clean_error(self, capsys, tmp_path):
        blocker = tmp_path / "afile"
        blocker.write_text("", encoding="utf-8")
        code, _, err = run(
            capsys, "cover-letter", "-p", SAMPLE, "-j", "jweia", "-o", blocker / "letter.txt"
        )
        assert code == 1 and "Cannot write" in err

    def test_missing_journal_without_run_is_a_clean_error(self, capsys):
        code, _, err = run(capsys, "check", "-p", SAMPLE)
        assert code == 1 and "--journal" in err


def _recent_refs(n):
    return [
        f"[{i}] A. Author, Title {i}, J. Wind Eng. {i} ({THIS_YEAR - 1}) 1-10. "
        f"https://doi.org/10.1016/j.x.{i}"
        for i in range(1, n + 1)
    ]


class TestStepCommands:
    """cli-05 / pipe-07: steps are completed, saved, reverted and annotated from the shell,
    and paper commands read a run's paper_content, figures and journal with -r."""

    def _new(self, capsys):
        code, out, _ = run(capsys, "new", "-t", "Wind pressure ML", "-j", "eng_structures")
        assert code == 0
        return out.split("Pipeline created: ")[1].split()[0]

    def test_full_lifecycle(self, capsys, tmp_path):
        run_id = self._new(capsys)
        refs = _write_json(tmp_path / "refs.json", _recent_refs(15))
        code, out, err = run(
            capsys, "step", "complete", "-r", run_id, "--references", refs, "-n", "approved"
        )
        assert code == 0 and "Completed: literature_review" in out and not err

        design = {"novelty": "N", "figures": list("abcdef"), "tables": list("abc")}
        code, out, _ = run(
            capsys,
            "step",
            "complete",
            "-r",
            run_id,
            "--design",
            _write_json(tmp_path / "d.json", design),
        )
        assert code == 0 and "Current step: code_execution" in out

        figdir = tmp_path / "figs"
        figdir.mkdir()
        for i in range(6):
            (figdir / f"fig_{i}.png").write_bytes(b"\x89PNG\r\n\x1a\n")
        code, out, _ = run(
            capsys,
            "step",
            "complete",
            "-r",
            run_id,
            "--figures",
            figdir,
            "--code-outputs",
            _write_json(tmp_path / "c.json", {"r2": 0.93}),
            "--json",
        )
        data = json.loads(out)
        assert code == 0 and data["gate_warnings"] == [] and data["progress"] == 0.6

        analysis = {"comparisons": [1, 2, 3], "limitations": [1, 2, 3]}
        code, _, _ = run(
            capsys,
            "step",
            "complete",
            "-r",
            run_id,
            "--analysis",
            _write_json(tmp_path / "a.json", analysis),
            "--strict",
        )
        assert code == 0

        # Step 5: store the manuscript, then run paper commands against the run.
        code, out, _ = run(capsys, "step", "save", "-r", run_id, "--paper", SAMPLE)
        assert code == 0 and "paper_content" in out
        code, out, _ = run(capsys, "check", "-r", run_id, "--json")
        result = json.loads(out)
        assert code == 0 and "Engineering Structures" in result["journal"]
        fig_check = next(c for c in result["checks"] if c["name"] == "figure_count")
        assert fig_check["value"] == 6  # the run's figure_paths were used
        code, out, _ = run(capsys, "export", "-r", run_id, "--format", "docx", "--json")
        docx = json.loads(out)["docx"]
        assert code == 0 and os.path.dirname(docx).endswith(run_id)

        code, _, _ = run(capsys, "step", "complete", "-r", run_id, "-n", "submitted")
        code, out, _ = run(capsys, "status", "-r", run_id, "--json")
        state = json.loads(out)
        assert state["current_step"] == "complete" and state["progress"] == 1.0
        assert len(state["references"]) == 15 and len(state["figure_paths"]) == 6
        assert state["paper_content"]["title"] and state["step_notes"]["paper_writing"]

    def test_wrong_step_output_is_rejected(self, capsys, tmp_path):
        run_id = self._new(capsys)
        code, _, err = run(capsys, "step", "complete", "-r", run_id, "--paper", SAMPLE)
        assert code == 1 and "Allowed: references" in err
        bad = _write_json(tmp_path / "o.json", {"refs": ["a"]})
        code, _, err = run(capsys, "step", "complete", "-r", run_id, "--outputs", bad)
        assert code == 1 and "refs" in err
        code, out, _ = run(capsys, "status", "-r", run_id, "--json")
        assert json.loads(out)["steps_completed"] == []

    def test_strict_gate_blocks_completion(self, capsys, tmp_path):
        run_id = self._new(capsys)
        refs = _write_json(tmp_path / "r.json", {"references": _recent_refs(3)})
        code, _, err = run(
            capsys, "step", "complete", "-r", run_id, "--references", refs, "--strict"
        )
        assert code == 1 and "NOT completed" in err and "at least 15" in err
        code, out, _ = run(capsys, "status", "-r", run_id)
        assert "literature_review" in out and "Progress: 0%" in out

    def test_gate_warnings_without_strict(self, capsys, tmp_path):
        run_id = self._new(capsys)
        refs = tmp_path / "refs.txt"
        refs.write_text("\n".join(_recent_refs(3)), encoding="utf-8")
        code, _, err = run(capsys, "step", "complete", "-r", run_id, "--references", refs)
        assert code == 0 and "quality gate" in err

    def test_revert_and_note(self, capsys, tmp_path):
        run_id = self._new(capsys)
        run(capsys, "step", "complete", "-r", run_id, "--references", SAMPLE)
        code, out, _ = run(
            capsys, "step", "revert", "-r", run_id, "--to", "literature_review", "-n", "redo"
        )
        assert code == 0 and "literature_review" in out
        code, _, _ = run(capsys, "step", "note", "-r", run_id, "searching Scopus")
        assert code == 0
        code, out, _ = run(capsys, "status", "-r", run_id, "--json")
        state = json.loads(out)
        assert state["references"] == [] and state["step_notes"] == {
            "literature_review": "searching Scopus"
        }

    def test_step_commands_require_run_id(self, capsys):
        with pytest.raises(SystemExit) as exc:
            cli.main(["step", "complete"])
        assert exc.value.code == 2
        capsys.readouterr()

    def test_run_without_paper_content(self, capsys):
        run_id = self._new(capsys)
        code, _, err = run(capsys, "check", "-r", run_id)
        assert code == 1 and "no paper_content" in err

    def test_resume_defaults_to_latest(self, capsys):
        run_id = self._new(capsys)
        code, out, _ = run(capsys, "resume")
        assert code == 0 and run_id in out

    def test_runs_skips_corrupt_state(self, capsys, tmp_path, monkeypatch):
        monkeypatch.setenv("PAPERFACTORY_RUNS_DIR", str(tmp_path))
        run_id = self._new(capsys)
        bad = tmp_path / "run_bad"
        bad.mkdir()
        _write_json(
            bad / "pipeline_state.json",
            {"topic": "t", "journal_key": "jweia", "steps_completed": 5},
        )
        code, out, err = run(capsys, "runs")
        assert code == 0 and run_id in out and "run_bad" in err
        code, _, err = run(capsys, "status", "-r", "run_bad")
        assert code == 1 and "Corrupt pipeline state" in err and "Traceback" not in err


class TestAbstractJournalLimit:
    """cli-14: -j uses the journal's abstract word limit; -m overrides it."""

    def _paper(self, tmp_path, words=175):
        abstract = " ".join(["word"] * words) + "."
        return _write_json(tmp_path / "p.json", {"title": "T", "abstract": abstract})

    def test_journal_limit_applies(self, capsys, tmp_path):
        path = self._paper(tmp_path)
        code, out, _ = run(capsys, "abstract", "-p", path, "-j", "aci_sj")
        assert code == 0 and "limit: 150" in out and "exceeds limit (175/150" in out
        code, out, _ = run(capsys, "abstract", "-p", path)
        assert "limit: 250" in out and "exceeds" not in out

    def test_explicit_max_words_wins(self, capsys, tmp_path):
        code, out, _ = run(
            capsys, "abstract", "-p", self._paper(tmp_path), "-j", "aci_sj", "-m", "300", "--json"
        )
        assert code == 0 and json.loads(out)["max_words"] == 300

    def test_generate_respects_limit_and_writes_back(self, capsys, tmp_path):
        out_path = tmp_path / "new.json"
        code, out, _ = run(
            capsys, "abstract", "-p", SAMPLE, "-g", "-j", "aci_sj", "-o", out_path, "--json"
        )
        data = json.loads(out)
        assert code == 0 and data["max_words"] == 150 and data["word_count"] <= 150
        assert json.loads(out_path.read_text(encoding="utf-8"))["abstract"] == data["abstract"]

    def test_generate_without_usable_sections_is_an_error(self, capsys, tmp_path):
        # ana-14: an empty "Generated abstract:" used to be printed with exit 0.
        path = _write_json(
            tmp_path / "p.json",
            {"title": "T", "sections": [{"heading": "Appendix", "content": "Only an appendix."}]},
        )
        code, _, err = run(capsys, "abstract", "-p", path, "-g")
        assert code == 1 and "Could not generate an abstract" in err

    def test_generate_korean_paper(self, capsys, tmp_path):
        sections = [
            {"heading": "1. 서론", "content": "본 연구는 최대 풍압 예측 모델을 제안한다."},
            {
                "heading": "2. 연구 방법",
                "content": "랜덤 포레스트 모델을 교차 검증으로 학습하였다.",
            },
            {"heading": "3. 결과", "content": "결정계수는 0.97로 나타났다."},
        ]
        path = _write_json(tmp_path / "p.json", {"title": "T", "sections": sections})
        code, out, _ = run(capsys, "abstract", "-p", path, "-g", "--json")
        assert code == 0 and "0.97" in json.loads(out)["abstract"]


class TestRevisionCommands:
    """cli-12: response-to-reviewers workflow from the CLI."""

    def test_workflow(self, capsys, tmp_path):
        comments = _write_json(
            tmp_path / "c.json",
            [
                {"reviewer": "Reviewer 1", "comment": "Add refs.", "type": "major"},
                {"reviewer": "Reviewer 2", "comment": "Typo in Eq. 3.", "type": "minor"},
            ],
        )
        record = str(tmp_path / "rev.json")
        code, out, _ = run(
            capsys, "revision", "init", "-p", SAMPLE, "-c", comments, "--record", record
        )
        assert code == 0 and "2 comments: 1 major, 1 minor" in out
        code, _, err = run(
            capsys, "revision", "init", "-p", SAMPLE, "-c", comments, "--record", record
        )
        assert code == 1 and "already exists" in err

        resp = tmp_path / "resp.txt"
        resp.write_text("We added 5 references.\nSee Section 1.", encoding="utf-8")
        code, out, _ = run(
            capsys,
            "revision",
            "address",
            "--record",
            record,
            "--id",
            "1",
            "--response-file",
            resp,
            "--changes",
            "Section 1 revised.",
        )
        assert code == 0 and "(1/2)" in out
        code, _, err = run(
            capsys,
            "revision",
            "address",
            "--record",
            record,
            "--id",
            "9",
            "--response",
            "x",
            "--changes",
            "y",
        )
        assert code == 1 and "Available: 1, 2" in err

        letter = tmp_path / "letter.txt"
        code, _, err = run(
            capsys, "revision", "letter", "--record", record, "-o", letter, "--strict"
        )
        assert code == 1 and "#2" in err
        assert "We added 5 references." in letter.read_text(encoding="utf-8")
        run(
            capsys,
            "revision",
            "address",
            "--record",
            record,
            "--id",
            "2",
            "--response",
            "Fixed.",
            "--changes",
            "Eq. 3 corrected.",
        )
        code, out, _ = run(capsys, "revision", "status", "--record", record, "--json")
        assert code == 0 and json.loads(out)["status"] == "complete"
        code, _, _ = run(capsys, "revision", "letter", "--record", record, "--strict")
        assert code == 0

    def test_bad_comments_file(self, capsys, tmp_path):
        bad = _write_json(tmp_path / "c.json", {"comments": [{"reviewer": "R1"}]})
        code, _, err = run(
            capsys, "revision", "init", "-p", SAMPLE, "-c", bad, "--record", tmp_path / "r.json"
        )
        assert code == 1 and "without text" in err

    def test_diff(self, capsys, tmp_path):
        with open(SAMPLE, encoding="utf-8") as f:
            paper = json.load(f)
        revised = json.loads(json.dumps(paper))
        revised["sections"][0]["content"] += " An added sentence about wind tunnels."
        new = _write_json(tmp_path / "new.json", revised)
        code, out, _ = run(capsys, "revision", "diff", "--old", SAMPLE, "--new", new, "--json")
        data = json.loads(out)
        assert code == 0 and data["added_words"] == 6 and len(data["sections_changed"]) == 1


class TestConsistentFlags:
    """cli-15: --strict/--json/-o/--field where the other commands already had them."""

    def test_review_strict(self, capsys):
        code, out, _ = run(capsys, "review", "-p", SAMPLE, "-j", "jweia", "--json")
        decision = json.loads(out)["decision"].lower()
        expected = 0 if decision.startswith(("accept", "minor")) else 1
        code, _, _ = run(capsys, "review", "-p", SAMPLE, "-j", "jweia", "--strict")
        assert code == expected

    def test_convert_refs_writes_paper(self, capsys, tmp_path):
        out_path = tmp_path / "apa.json"
        code, _, _ = run(capsys, "convert-refs", "-p", SAMPLE, "-s", "apa", "-o", out_path)
        converted = json.loads(out_path.read_text(encoding="utf-8"))
        assert code == 0 and converted["title"] and converted["references"]
        code, out, _ = run(capsys, "convert-refs", "-p", SAMPLE, "-s", "apa", "--json")
        assert json.loads(out) == converted["references"]

    def test_import_bib_into_paper(self, capsys, tmp_path):
        bib = tmp_path / "r.bib"
        bib.write_text(
            "@article{kim2023,\n  author={Kim, A.},\n  title={Wind loads},\n"
            "  journal={J. Wind Eng.},\n  year={2023}\n}\n",
            encoding="utf-8",
        )
        paper = _write_json(tmp_path / "p.json", {"title": "T", "references": []})
        code, out, _ = run(capsys, "import-bib", "-b", bib, "--into", paper, "--json")
        assert code == 0 and len(json.loads(out)) == 1
        with open(paper, encoding="utf-8") as f:
            assert len(json.load(f)["references"]) == 1

    def test_sources_by_field(self, capsys):
        code, out, _ = run(capsys, "sources", "--field", "earthquake_engineering", "--json")
        keys = {s["key"] for s in json.loads(out)}
        assert code == 0 and {"peer_nga", "knet"} <= keys and "tpu" not in keys
        code, out, _ = run(capsys, "sources", "--field", "wind_engineering")
        assert code == 0 and "TPU" in out
        code, _, err = run(capsys, "sources")
        assert code == 1 and "--topic" in err

    def test_cover_letter_json(self, capsys):
        code, out, _ = run(capsys, "cover-letter", "-p", SAMPLE, "-j", "jweia", "--json")
        assert code == 0 and "Dear" in json.loads(out)["letter"]

    def test_journals_skip_broken_custom_guideline(self, capsys, tmp_path, monkeypatch):
        (tmp_path / "broken.json").write_text('{"journal_name": ', encoding="utf-8")
        monkeypatch.setenv("PAPERFACTORY_GUIDELINES_DIR", str(tmp_path))
        code, out, err = run(capsys, "journals")
        assert code == 0 and len(out.strip().splitlines()) == 15
        assert "broken" in err and "Traceback" not in err
        code, _, err = run(capsys, "check", "-p", SAMPLE, "-j", "broken")
        assert code == 1 and "broken.json" in err
