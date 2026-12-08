"""tst-10: the documented CLAUDE.md workflow, run through the real ``paperfactory`` CLI.

``python cli.py`` is started as a separate process for every command (as Claude Code
does from Bash): ``new`` -> ``step complete`` x4 with real files (references JSON,
design.json, real PNG figures, code/analysis JSON) -> ``step save --paper`` ->
``finalize`` (offline) -> ``step complete``.  The submission report, the exported
Word file and the cover letter are checked for content, and a manuscript that fails
a critical gate must block the export.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest
from _paper_fixtures import journal_references, passing_paper
from docx import Document

from pipeline import PaperPipeline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLI = os.path.join(ROOT, "cli.py")
JOURNAL = "eng_structures"


def paperfactory(*args, cwd, expect=0):
    proc = subprocess.run(
        [sys.executable, CLI, *map(str, args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        cwd=cwd,
        env=dict(os.environ, PYTHONIOENCODING="utf-8"),
        timeout=300,
    )
    assert proc.returncode == expect, f"{args}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "Traceback" not in proc.stderr
    return proc


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    return path


@pytest.fixture
def workspace(tmp_path):
    """Files a real Step 1-4 would produce, in the session's working folder."""
    import matplotlib
    import matplotlib.pyplot as plt

    from utils.figure_utils import save_figure, setup_style

    figdir = tmp_path / "outputs" / "figures"
    figdir.mkdir(parents=True)
    with matplotlib.rc_context():  # setup_style() must not leak into other tests
        setup_style()
        for i in range(1, 7):
            fig, ax = plt.subplots(figsize=(3.5, 2.8))
            ax.plot([0, 1, 2], [0, i, 2 * i])
            ax.set_xlabel("x")
            save_figure(fig, f"fig_{i}", output_dir=str(figdir))
    files = {
        "refs": write(tmp_path / "refs.json", journal_references(JOURNAL, 19)),
        "design": write(
            tmp_path / "design.json",
            {
                "title": "Machine Learning Prediction of Wind Pressure on Low-Rise Roofs",
                "hypothesis": "Gradient boosting predicts mean Cp within 5% RMSE.",
                "methodology": "TPU database, 10-fold cross-validation.",
                "novelty": "First roof-zone-aware model across all TPU roof pitches.",
                "figures": [f"Fig. {i}" for i in range(1, 7)],
                "tables": ["Table 1", "Table 2", "Table 3"],
            },
        ),
        "code": write(tmp_path / "code.json", {"r2": 0.95, "rmse": 0.041}),
        "analysis": write(
            tmp_path / "analysis.json",
            {
                "comparisons": ["vs [1]", "vs [2]", "vs [3]"],
                "limitations": ["one roof shape", "no interference", "synthetic noise"],
                "p_value": 0.003,
            },
        ),
        "paper": write(
            tmp_path / "paper.json",
            passing_paper(JOURNAL, figure_captions=[f"Fig. {i}. Result {i}." for i in range(1, 7)]),
        ),
    }
    return tmp_path, figdir, files


def _head(path):
    with open(path, "rb") as f:
        return f.read(8)


def test_cli_workflow_new_to_finalize(workspace):
    cwd, figdir, files = workspace
    figures = sorted(str(p) for p in figdir.glob("*.png"))
    assert len(figures) == 6 and all(_head(p) == b"\x89PNG\r\n\x1a\n" for p in figures)

    created = json.loads(
        paperfactory(
            "new", "-t", "ML wind pressure on roofs", "-j", JOURNAL, "--json", cwd=cwd
        ).stdout
    )
    run_id = created["run_id"]
    run_dir = os.path.dirname(created["state_path"])
    assert os.path.basename(run_dir) == run_id

    steps = [
        ("literature_review", ["--references", files["refs"]], 0.2),
        ("research_design", ["--design", files["design"]], 0.4),
        ("code_execution", ["--figures", figdir, "--code-outputs", files["code"]], 0.6),
        ("result_analysis", ["--analysis", files["analysis"]], 0.8),
    ]
    for step, options, progress in steps:
        out = paperfactory(
            "step", "complete", "-r", run_id, *options, "--note", f"approved {step}",
            "--strict", "--json", cwd=cwd,
        )  # fmt: skip
        result = json.loads(out.stdout)
        assert result["completed"] == step and result["gate_warnings"] == []
        assert result["progress"] == pytest.approx(progress)

    paperfactory("step", "save", "-r", run_id, "--paper", files["paper"], cwd=cwd)
    state = json.loads(paperfactory("status", "-r", run_id, "--json", cwd=cwd).stdout)
    assert state["current_step"] == "paper_writing"
    assert state["figure_paths"] == figures
    assert len(state["references"]) == 19
    assert state["research_design"]["novelty"].startswith("First roof-zone-aware")
    assert state["analysis_results"]["p_value"] == 0.003
    assert state["step_notes"]["code_execution"] == "approved code_execution"
    with open(files["paper"], encoding="utf-8") as f:
        paper = json.load(f)
    assert state["paper_content"] == paper

    # Step 5 gate: offline finalize passes every check but cannot claim "ready".
    out = paperfactory("finalize", "-r", run_id, "--json", cwd=cwd)
    report = json.loads(out.stdout)
    assert report["checks_passed"] is True and report["blocking"] == []
    assert report["ready"] is False and report["reference_verification"] == "not_run"
    assert report["journal"] == "Engineering Structures" and report["journal_key"] == JOURNAL
    figure_check = next(c for c in report["quality"]["checks"] if c["name"] == "figure_count")
    assert figure_check["value"] == 6 and figure_check["source"] == "files"
    assert report["quality"]["passed"] is True
    assert report["review"]["decision"].startswith("Accept")

    outputs = report["outputs"]
    assert set(outputs) == {"docx", "cover_letter"}
    assert os.path.dirname(outputs["docx"]) == run_dir
    doc = Document(outputs["docx"])
    text = [p.text for p in doc.paragraphs]
    assert paper["title"] in text
    assert paper["references"][-1] in text
    assert len(doc.inline_shapes) == 6
    with open(outputs["cover_letter"], encoding="utf-8") as f:
        letter = f.read()
    assert paper["title"] in letter and "Engineering Structures" in letter

    with open(os.path.join(run_dir, "submission_report.md"), encoding="utf-8") as f:
        markdown = f.read()
    assert "**Ready to submit: NO**" in markdown
    assert "Crossref verification: not run" in markdown
    assert "Blocking issues" not in markdown
    with open(os.path.join(run_dir, "submission_report.json"), encoding="utf-8") as f:
        assert json.load(f)["checks_passed"] is True

    # The user approves: the pipeline is complete and resumable with the same manuscript.
    paperfactory("step", "complete", "-r", run_id, "--note", "approved manuscript", cwd=cwd)
    resumed = PaperPipeline.resume(run_id=run_id)
    assert resumed.is_complete and resumed.progress == 1.0
    assert resumed.state.paper_content == paper
    assert resumed.state.step_notes["paper_writing"] == "approved manuscript"


def test_cli_finalize_blocks_failing_manuscript(workspace):
    """A run whose manuscript fails a critical gate exports nothing (exit 1)."""
    cwd, figdir, files = workspace
    with open(files["paper"], encoding="utf-8") as f:
        paper = json.load(f)
    paper["ai_declaration"] = ""
    pipeline = PaperPipeline("T", JOURNAL)
    pipeline.complete_step(references=journal_references(JOURNAL, 19))
    pipeline.complete_step(research_design={"novelty": "N"})
    pipeline.complete_step(figure_paths=sorted(str(p) for p in figdir.glob("*.png")))
    pipeline.complete_step(analysis_results={"comparisons": [1, 2, 3]})
    pipeline.update_outputs(paper_content=paper)

    run_id = pipeline.state.run_id
    out = paperfactory("finalize", "-r", run_id, "-o", cwd / "submit", "--json", cwd=cwd, expect=1)
    report = json.loads(out.stdout)
    assert report["checks_passed"] is False and report["outputs"] == {}
    assert report["quality"]["critical_failures"] == ["ai_declaration"]
    assert any("ai_declaration" in b for b in report["blocking"])
    assert sorted(os.listdir(cwd / "submit")) == ["submission_report.json", "submission_report.md"]
    with open(cwd / "submit" / "submission_report.md", encoding="utf-8") as f:
        assert "## Blocking issues" in f.read()
